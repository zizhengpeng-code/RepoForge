#!/usr/bin/env python3
"""Stage 1: Zero-LLM Automated Candidate Collector + Comp-UT Hunk/File Sensitivity Gate."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath

from config import (
    BASE_ENV_PROFILE,
    BASE_RUNNER_IMAGE,
    CONTAINER_PYTHON_BIN,
    DOCKER_PLATFORM,
    MAX_REPO_IMAGE_DEP_RETRIES,
    UV_CACHE_DIR,
    WHEELHOUSE_DIR,
    ensure_comp_ut_on_path,
    safe_slug,
    utc_now,
    write_json,
)
from env_deps import (
    compute_dep_manifest_hash,
    detect_repo_execution_spec,
    docker_build_proxy_args,
    docker_buildkit_available,
    extract_repo_test_deps,
    render_repo_dockerfile,
    resolve_base_env_packages,
)
from failure_cards import load_failure_cards, score_candidate_against_failure_cards
from experience_plugins import (
    ExperienceProfile,
    evaluate_candidate_plugins,
    load_profile,
    prompt_allows_commit_issue_fallback,
)
from issue_diff_precheck import check_issue_diff_alignment
from llm_client import call_llm_unified, resolve_role_endpoint
from strict_contract import (
    build_deidentified_commit_fallback_reports,
    effective_churn,
    fetch_independent_issues,
    load_github_token,
)

ensure_comp_ut_on_path()
from hunk_ablation import (  # noqa: E402
    build_subset_patch,
    generate_single_hunk_reversions,
    parse_unified_diff_hunks,
)

EXCLUDE_SUBJECT_RE = re.compile(
    r"(?i)(?:^(?:chore|docs|ci|build|style|test|tests|refactor|deps|bump|release|revert|typing|lint|perf|remove|drop|delete|feat)\b"
    r"|\bCVE-\d+|\bvulnerabilit\w*|\bsecurity\b|\bdeprecat\w*|\bruff\b|\bmypy\b|\bpre-commit\b|\btype[- ]?hint|\bannotation|\bchangelog|\bworkflow|\bdependabot\b|\bbreaking\b|\bbump(?:up)?\b|\brelease[- ]note)"
)

FEATURE_PENALTY_RE = re.compile(
    r"(?i)^(?:feat(?:\([^)]+\))?:|add(?:ing)?\s+(?:support|new|option|flag|method|class|endpoint|command)|support\s+for\b|introduce\b|implement\s+new\b)"
)

BUGFIX_SIGNAL_RE = re.compile(
    r"(?i)\b(fix|fixes|fixed|bug|incorrect|wrong|broken|preserve|missing|prevent|ensure|handle|crash|fail|mismatch|duplicate|leak|lost|cycle|infinite|order|corrupt|inconsisten\w*|regression|edge[- ]?case|properly|correctly)\b"
)

INVARIANT_SIGNAL_RE = re.compile(
    r"(?i)\b(serializ\w*|deserializ\w*|pickle|round[-_ ]?trip|cache|caching|state|graph|dag|cycle|topo\w*|copy|deepcopy|clone|async|sync|merge|prune|inherit\w*|subclass|schema|resolv\w*|normaliz\w*|parse|format|encode|decode|parent|child|scope|context|lifecycle|cleanup|rollback|lock|transaction|dispatch|propagate|bubble|select|filter|slice|align|escape|quote|alias|union|generic|directive|federation|storage|trial|study|sampler|version|constraint|solver|dependency|override|middleware|dto|openapi)\b"
)


def is_test_path(path: str) -> bool:
    p = Path(path)
    parts = {x.lower() for x in p.parts}
    parent_parts = {x.lower() for x in p.parts[:-1]}
    name = p.name.lower()
    return (
        bool(parts & {"tests", "test", "testing", "test cases", "test_cases", "unittests", "utest"})
        or any(x.endswith(("_test", "_tests")) for x in parent_parts)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name in {"conftest.py", "tests.py"}
    )


def is_doc_or_non_code(path: str) -> bool:
    parts = {x.lower() for x in Path(path).parts}
    return bool(parts & {"docs", "doc", "examples", "benchmarks", "scripts", "tools", ".github", "vendor", "_vendor", "e2e", "e2e_playwright", "atest"})


def git_out(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, errors="replace")


def count_new_public_defs(diff_text: str) -> int:
    cnt = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            m = re.match(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z][A-Za-z0-9_]*)", line)
            if m and not m.group(1).startswith("_"):
                cnt += 1
    return cnt


def count_new_exception_classes(diff_text: str) -> int:
    cnt = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            if re.match(r"^\+\s*class\s+\w+(?:Error|Exception)\b", line):
                cnt += 1
    return cnt


def collect_previously_archived_commits(runs_root: Path, current_run_dir: Path | None = None) -> set[tuple[str, str]]:
    """Collect `(repo_lower, commit_sha_12)` pairs already frozen in prior runs so re-mining the
    same repository under a new profile skips already-packaged commits instead of rejecting the whole repo."""
    seen: set[tuple[str, str]] = set()
    if not runs_root or not runs_root.is_dir():
        return seen
    cur_res = current_run_dir.resolve() if current_run_dir else None
    for s2_file in runs_root.glob("*/stage2_report*.json"):
        if cur_res and s2_file.parent.resolve() == cur_res:
            continue
        try:
            data = json.loads(s2_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        for t in data.get("tasks") or []:
            if t.get("status") in ("FROZEN_PASS", "FROZEN_BUCKETED"):
                repo_l = str(t.get("repo") or "").strip().lower()
                sha = str(t.get("commit_sha") or "").strip().lower()[:12]
                if repo_l and sha:
                    seen.add((repo_l, sha))
    return seen


def precheck_candidate_before_docker(
    cand: dict,
    profile: ExperienceProfile,
    *,
    llm_ask=None,
) -> tuple[bool, dict]:
    """Stage 1A.5 cheap read-only gate BEFORE building repo images or running Stage 1B Docker probes:
    catches `empty_issue` (when commit fallback is disabled) and PR-Issue semantic mismatches early,
    caching the verdict on `cand["precheck_verdict"]` so Stage 2 reuses it without duplicate calls."""
    if not profile.params.get("issue_diff_precheck_enabled", True):
        return True, {"checked": False, "passed": True, "reason": "precheck_disabled"}
    allow_fallback = prompt_allows_commit_issue_fallback(profile)
    pre_hard = bool(profile.params.get("issue_diff_precheck_hard_gate", False))
    pre_min_conf = float(profile.params.get("issue_diff_precheck_min_confidence", 0.75))

    reports = list(cand.get("prefetched_reports") or [])
    if not reports:
        members = cand["cluster_members"] if cand.get("is_cluster") and cand.get("cluster_members") else [cand]
        for m in members:
            reps = fetch_independent_issues(
                cand["repo"],
                m.get("commit_body", ""),
                m.get("subject", ""),
                commit_sha=m.get("sha") or m.get("commit_sha") or "",
            )
            if not reps and allow_fallback:
                reps = build_deidentified_commit_fallback_reports([m])
            reports.extend(reps)
    if reports:
        cand["prefetched_reports"] = reports

    verdict = check_issue_diff_alignment(
        reports,
        cand.get("src_files") or [],
        cand.get("golden_patch") or "",
        subject=cand.get("subject") or "",
        llm_ask=llm_ask,
        hard_gate=pre_hard,
        min_confidence=pre_min_conf,
    )
    cand["precheck_verdict"] = verdict
    return bool(verdict.get("passed", True)), verdict


def mine_repo_commits_static(
    repo_rec: dict,
    max_commits: int = 300,
    top_k: int = 5,
    min_func_files: int = 3,
    min_func_hunks: int = 5,
    profile: ExperienceProfile | None = None,
    anchor_sha: str | None = None,
    skip_commits: set[str] | None = None,
    failure_cards: list[dict] | None = None,
) -> dict:
    prof = profile or load_profile("code_sense")
    repo_path = Path(repo_rec["local_path"])
    slug = repo_rec["repo"]
    if anchor_sha:
        raw_log = git_out(
            repo_path,
            "show",
            "-s",
            "--format=%H%x1f%P%x1f%ad%x1f%s",
            "--date=short",
            anchor_sha,
        )
    else:
        raw_log = git_out(
            repo_path,
            "log",
            "--first-parent",
            f"-n{max_commits}",
            "--format=%H%x1f%P%x1f%ad%x1f%s",
            "--date=short",
        )
    rows = [ln.split("\x1f") for ln in raw_log.splitlines() if "\x1f" in ln]
    scanned = 0
    funnel = {
        "commits_scanned": 0,
        "reject_subject_noise": 0,
        "reject_file_shape": 0,
        "reject_churn_bounds": 0,
        "reject_hunk_count": 0,
        "reject_plugin_gate": 0,
        "reject_new_api_feature": 0,
        "static_passed": 0,
    }
    candidates = []

    skip_shas = {s.lower()[:12] for s in (skip_commits or set()) if s}
    for parts in rows:
        if len(parts) < 4:
            continue
        sha, parents_str, cdate, subject = parts[0], parts[1], parts[2], parts[3]
        if skip_shas and sha.lower()[:12] in skip_shas:
            continue
        parents = parents_str.split()
        if not parents:
            continue
        base = parents[0]
        scanned += 1

        # For GitHub merge commits, inspect the second line (actual PR title) too when checking noise
        if subject.startswith("Merge pull request #") or subject.startswith("Merge branch"):
            body_preview = git_out(repo_path, "show", "-s", "--format=%B", sha).strip()
            non_empty_lines = [ln.strip() for ln in body_preview.splitlines() if ln.strip()]
            pr_title = non_empty_lines[1] if len(non_empty_lines) >= 2 else subject
            effective_subject = pr_title
        else:
            body_preview = None
            effective_subject = subject

        if EXCLUDE_SUBJECT_RE.search(effective_subject) or EXCLUDE_SUBJECT_RE.search(subject):
            funnel["reject_subject_noise"] += 1
            continue

        numstat = git_out(repo_path, "diff", "--numstat", "--no-renames", base, sha)
        src_py, test_py = [], []
        src_churn = 0
        test_churn = 0
        has_non_py_code = False
        for ln in numstat.splitlines():
            cols = ln.split("\t")
            if len(cols) != 3:
                continue
            a_s, d_s, fpath = cols
            if a_s == "-" or d_s == "-":
                continue
            churn = int(a_s) + int(d_s)
            if not fpath.endswith(".py"):
                if Path(fpath).suffix in {".c", ".cpp", ".h", ".rs", ".js", ".ts", ".pyx"}:
                    has_non_py_code = True
                continue
            if is_doc_or_non_code(fpath):
                continue
            if is_test_path(fpath):
                test_py.append(fpath)
                test_churn += churn
            else:
                src_py.append(fpath)
                src_churn += churn

        if has_non_py_code or not (min_func_files <= len(src_py) <= 6) or len(test_py) < 1 or len(test_py) > 8:
            funnel["reject_file_shape"] += 1
            continue

        min_src_churn = int(prof.params.get("stage1a_min_src_churn", 20))
        min_test_churn = int(prof.params.get("stage1a_min_test_churn", 10))
        if not (min_src_churn <= src_churn <= 420) or not (min_test_churn <= test_churn <= 700):
            funnel["reject_churn_bounds"] += 1
            continue

        src_diff = git_out(repo_path, "diff", "--no-renames", base, sha, "--", *src_py)
        test_diff = git_out(repo_path, "diff", "--no-renames", base, sha, "--", *test_py)

        try:
            parsed = parse_unified_diff_hunks(src_diff)
        except Exception:
            funnel["reject_hunk_count"] += 1
            continue

        func_hunks = [h for f in parsed for h in f["hunks"] if h["is_functional"]]
        func_files = sorted({h["file"] for h in func_hunks})
        if len(func_hunks) < min_func_hunks or len(func_files) < min_func_files:
            funnel["reject_hunk_count"] += 1
            continue

        body = body_preview if body_preview is not None else git_out(repo_path, "show", "-s", "--format=%B", sha).strip()
        plug_ok, plug_reason, plug_bonus, plug_meta = evaluate_candidate_plugins(
            prof,
            src_files=func_files,
            n_func_hunks=len(func_hunks),
            src_diff=src_diff,
            subject=effective_subject,
            commit_body=body,
        )
        if not plug_ok:
            funnel["reject_plugin_gate"] += 1
            continue

        new_pub_defs = count_new_public_defs(src_diff)
        new_exc = count_new_exception_classes(src_diff)
        if new_exc > 0 or new_pub_defs >= 4:
            funnel["reject_new_api_feature"] += 1
            continue

        # Ensure test_patch does NOT add brand-new test files only importing non-existent helpers; existing or new test file is fine
        is_feat_like = bool(FEATURE_PENALTY_RE.search(effective_subject))
        bug_hits = len(set(m.group(0).lower() for m in BUGFIX_SIGNAL_RE.finditer(effective_subject + "\n" + body[:600])))
        if bug_hits == 0 or is_feat_like:
            funnel["reject_new_api_feature"] += 1
            continue
        inv_hits = len(set(m.group(0).lower() for m in INVARIANT_SIGNAL_RE.finditer(effective_subject + "\n" + body[:600] + "\n" + " ".join(func_files))))
        has_issue_or_pr_ref = bool(re.search(r"#\d+", effective_subject + "\n" + body[:800]))
        has_explicit_issue_ref = bool(re.search(r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed))\s*:?\s*#\d+", effective_subject + "\n" + body[:800]))

        fc_bonus = 0.0
        fc_meta: dict = {}
        if failure_cards and prof.params.get("failure_pattern_targeting_enabled", True):
            fc_bonus, fc_meta = score_candidate_against_failure_cards(
                failure_cards,
                src_files=func_files,
                n_func_hunks=len(func_hunks),
                src_diff=src_diff,
                subject=effective_subject,
                commit_body=body,
            )

        score = (
            3.0 * len(func_files)
            + 2.0 * min(len(func_hunks), 10)
            + 2.5 * min(bug_hits, 4)
            + 2.0 * min(inv_hits, 6)
            + (4.5 if has_explicit_issue_ref else (2.0 if has_issue_or_pr_ref else 0.0))
            + plug_bonus
            + fc_bonus
            - (10.0 if is_feat_like else 0.0)
            - 2.0 * new_pub_defs
        )
        if score < 8.0:
            funnel["reject_new_api_feature"] += 1
            continue

        funnel["static_passed"] += 1
        candidates.append(
            {
                "candidate_id": f"{safe_slug(slug)}__{sha[:10]}",
                "repo": slug,
                "local_repo": str(repo_path),
                "commit_sha": sha,
                "base_sha": base,
                "commit_date": cdate,
                "subject": effective_subject,
                "commit_body": body[:2000],
                "src_files": func_files,
                "test_files": sorted(test_py),
                "n_func_files": len(func_files),
                "n_func_hunks": len(func_hunks),
                "src_churn": src_churn,
                "effective_churn": effective_churn(src_diff),
                "test_churn": test_churn,
                "new_public_defs": new_pub_defs,
                "bug_hits": bug_hits,
                "inv_hits": inv_hits,
                "has_explicit_issue_ref": has_explicit_issue_ref,
                "plugin_meta": plug_meta,
                "failure_card_meta": fc_meta,
                "static_score": round(score, 2),
                "golden_patch": src_diff,
                "test_patch": test_diff,
            }
        )

    funnel["commits_scanned"] = scanned
    candidates.sort(key=lambda c: (-c["static_score"], c["src_churn"], c["commit_sha"]))

    # Optional zero-LLM GraphQL `closingIssuesReferences` enrichment when a GitHub token is configured:
    # boosts PRs with real sidebar-linked independent end-user Issues into top_k without spending Docker/LLM budget.
    gh_tok = load_github_token()
    if gh_tok and candidates:
        import concurrent.futures as cf

        enrich_n = min(len(candidates), max(12, top_k * 3))
        slice_cands = candidates[:enrich_n]

        def _enrich_one(c: dict) -> list[dict]:
            try:
                return fetch_independent_issues(
                    slug,
                    c.get("commit_body", ""),
                    c.get("subject", ""),
                    commit_sha=c.get("commit_sha", ""),
                    token=gh_tok,
                )
            except Exception:
                return []

        with cf.ThreadPoolExecutor(max_workers=min(6, len(slice_cands))) as ex:
            all_reps = list(ex.map(_enrich_one, slice_cands))
        for c, reps in zip(slice_cands, all_reps):
            c["linked_independent_issues"] = [r["issue_number"] for r in reps]
            if reps:
                c["prefetched_reports"] = reps
                c["has_explicit_issue_ref"] = True
                # Boost multi-issue & sidebar-linked PRs that passed static filters
                bonus = 6.0 + min(6.0, 2.0 * (len(reps) - 1))
                c["static_score"] = round(c["static_score"] + bonus, 2)
        candidates.sort(key=lambda c: (-c["static_score"], c["src_churn"], c["commit_sha"]))

    return {
        "repo": slug,
        "funnel": funnel,
        "selected_for_exec": candidates[:top_k],
        "all_static_passed_count": len(candidates),
    }


def extract_lightweight_test_deps(repo_path: Path) -> list[str]:
    """Extract all lightweight repo-declared test deps (PEP621/PEP735/Poetry/Hatch/PDM/setup.cfg/requirements)."""
    return extract_repo_test_deps(repo_path)


def build_repo_docker_image(
    repo_slug: str,
    repo_path: Path,
    build_log_dir: Path,
    *,
    base_env_profile: str | None = None,
    wheelhouse_dir: str | Path | None = None,
    uv_cache_dir: str | Path | None = None,
    reuse_legacy_v2: bool | None = None,
) -> tuple[str | None, str]:
    """Build a reusable isolated runner image keyed by `(repo, dep_manifest_hash, base_env_profile)`.

    - Zero global pytest11 plugin pollution by default (`base_env_profile="minimal"`).
    - Supports host Wheelhouse cache staging (`CS_WHEELHOUSE_DIR`) for fast offline-friendly builds.
    - Preserves compatibility with existing warm `cs-auto-<slug>:v2` images when `CS_REUSE_LEGACY_IMAGES=1`.
    """
    env_prof = (base_env_profile or BASE_ENV_PROFILE or "minimal").strip()
    extra_test_deps = extract_lightweight_test_deps(repo_path)
    dep_hash = compute_dep_manifest_hash(repo_path, base_env_profile=env_prof, extra_test_deps=extra_test_deps)
    tag = f"cs-auto-{safe_slug(repo_slug)}:v3-{env_prof}-{dep_hash}"

    chk = subprocess.run(["docker", "image", "inspect", tag], capture_output=True)
    if chk.returncode == 0:
        return tag, f"reused_v3_image({env_prof}:{dep_hash})"

    # Optional warm-image backward compatibility (avoids throwing away already-validated legacy v2 images)
    allow_legacy = (
        reuse_legacy_v2
        if reuse_legacy_v2 is not None
        else (os.environ.get("CS_REUSE_LEGACY_IMAGES", "0").strip().lower() in ("1", "true", "yes"))
    )
    if allow_legacy:
        legacy_tag = f"cs-auto-{safe_slug(repo_slug)}:v2"
        if subprocess.run(["docker", "image", "inspect", legacy_tag], capture_output=True).returncode == 0:
            return legacy_tag, "reused_legacy_v2_image"

    build_log_dir.mkdir(parents=True, exist_ok=True)
    base_pkgs = resolve_base_env_packages(env_prof)
    dep_list = list(dict.fromkeys(base_pkgs + extra_test_deps))
    req_lines = "\n".join(dep_list) + "\n"

    wh_src = Path(wheelhouse_dir).expanduser() if wheelhouse_dir else (Path(WHEELHOUSE_DIR).expanduser() if WHEELHOUSE_DIR else None)
    use_wh = bool(wh_src and wh_src.is_dir())
    use_bk = docker_buildkit_available()
    uv_src = Path(uv_cache_dir).expanduser() if uv_cache_dir else (Path(UV_CACHE_DIR).expanduser() if UV_CACHE_DIR else None)
    use_uv_ctx = bool(use_bk and uv_src and uv_src.is_dir())

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        tar_path = td / "repo.tar"
        subprocess.run(["git", "-C", str(repo_path), "archive", "--format=tar", "-o", str(tar_path), "HEAD"], check=True)
        (td / "repo").mkdir()
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(td / "repo")], check=True)
        tar_path.unlink()
        (td / "test_deps.txt").write_text(req_lines, encoding="utf-8")
        if use_wh and wh_src is not None:
            import shutil

            shutil.copytree(wh_src, td / "wheelhouse")

        dockerfile = render_repo_dockerfile(
            base_runner_image=BASE_RUNNER_IMAGE,
            python_bin=CONTAINER_PYTHON_BIN,
            use_wheelhouse=use_wh,
            use_buildkit_cache=use_bk,
            use_uv_cache_context=use_uv_ctx,
        )
        (td / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        env = dict(os.environ)
        env["DOCKER_BUILDKIT"] = "1" if use_bk else "0"
        build_timeout = int(os.environ.get("CS_DOCKER_BUILD_TIMEOUT_SEC", "300"))
        build_cmd = ["docker", "build", "--platform", DOCKER_PLATFORM, *docker_build_proxy_args()]
        if use_uv_ctx and uv_src is not None:
            build_cmd += ["--build-context", f"uv_cache={uv_src.resolve()}"]
        build_cmd += ["-t", tag, str(td)]
        try:
            proc = subprocess.run(
                build_cmd,
                capture_output=True,
                text=True,
                timeout=build_timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            (build_log_dir / f"docker_build_{safe_slug(repo_slug)}_{dep_hash}.log").write_text(
                out_s + f"\n[TIMEOUT after {build_timeout}s]\n" + err_s,
                encoding="utf-8",
            )
            return None, f"docker_build_timeout:{build_timeout}s"
        (build_log_dir / f"docker_build_{safe_slug(repo_slug)}_{dep_hash}.log").write_text(
            (proc.stdout or "") + "\n[STDERR]\n" + (proc.stderr or ""),
            encoding="utf-8",
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
            return None, "docker_build_failed: " + " | ".join(tail)
    return tag, f"built_fresh({env_prof}:{dep_hash}, deps={len(dep_list)}, wheelhouse={use_wh})"


IMPORT_TO_PYPI = {
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "PIL": "Pillow",
    "dotenv": "python-dotenv",
    "jwt": "PyJWT",
    "multipart": "python-multipart",
    "OpenSSL": "pyOpenSSL",
    "zstd": "zstandard",
    "attr": "attrs",
    "pkg_resources": "setuptools",
    "toml": "toml",
    "tomli": "tomli",
    "ujson": "ujson",
    "orjson": "orjson",
    "pytest_cov": "pytest-cov",
    "pytest_mock": "pytest-mock",
    "pytest_asyncio": "pytest-asyncio",
    "pytest_httpx": "pytest-httpx",
    "pytest_timeout": "pytest-timeout",
    "pytest_xdist": "pytest-xdist",
    "pytest_freezegun": "pytest-freezegun",
    "github": "PyGithub",
    "Crypto": "pycryptodome",
    "dns": "dnspython",
    "magic": "python-magic",
    "docx": "python-docx",
    "sklearn": "scikit-learn",
    "poetry.core": "poetry-core",
    "zope.interface": "zope.interface",
}

FORBIDDEN_PATCH_DEPS = {
    "psycopg", "psycopg2", "asyncpg", "pymysql", "mysqlclient", "pymongo",
    "pyspark", "py4j", "jpype", "jpype1", "jaydebeapi", "cassandra", "neo4j",
    "torch", "tensorflow", "jax", "cuda", "triton", "playwright", "selenium",
    "grpc", "grpcio", "docker", "testcontainers",
}


def _collect_local_repo_top_modules(repo_path: Path, slug: str = "") -> set[str]:
    """Collect the target repository's own top-level package names so dep-patch never tries
    to `pip install` the repo itself when a commit adds a brand-new internal submodule."""
    mods: set[str] = set()
    if slug:
        tail = slug.split("/")[-1].lower()
        mods.add(tail)
        mods.add(tail.replace("-", "_"))
    for base in (repo_path, repo_path / "src", repo_path / "lib"):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and (child / "__init__.py").exists():
                mods.add(child.name.lower())
            elif child.is_file() and child.suffix == ".py" and child.stem != "setup":
                mods.add(child.stem.lower())
    return mods


def extract_missing_modules_from_probe(tail: str, *, local_repo_modules: set[str] | None = None) -> list[str]:
    """Parse ModuleNotFoundError module names from a failed Stage 1B probe tail,
    supporting dotted namespace packages (`poetry.core` -> `poetry-core`) and
    filtering out local test helpers (`test_*` / `*_test`), the target repo itself, and heavy/external packages."""
    if not tail:
        return []
    mods = re.findall(r"ModuleNotFoundError:\s*No module named ['\"]([A-Za-z0-9_.-]+)['\"]", tail)
    local_set = {m.lower() for m in (local_repo_modules or set())}
    pkgs: list[str] = []
    seen = set()
    for mod in mods:
        parts = [p.strip() for p in mod.split(".") if p.strip()]
        if not parts:
            continue
        dotted2 = ".".join(parts[:2]) if len(parts) >= 2 else ""
        top = parts[0]
        low = top.lower()
        # Never try to pip-install local test modules, conftest helpers, or the target repo itself
        if low.startswith("test_") or low.endswith("_test") or low in ("conftest", "tests", "test", "utest"):
            continue
        if low in local_set and dotted2 not in IMPORT_TO_PYPI:
            continue
        if low in FORBIDDEN_PATCH_DEPS:
            continue
        if dotted2 and dotted2 in IMPORT_TO_PYPI:
            pkg = IMPORT_TO_PYPI[dotted2]
        else:
            pkg = IMPORT_TO_PYPI.get(top, top)
        key = pkg.lower()
        if key in seen:
            continue
        seen.add(key)
        pkgs.append(pkg)
    return pkgs[:4]


def patch_repo_image_once(
    base_img: str,
    repo_slug: str,
    missing_pkgs: list[str],
    build_log_dir: Path,
    *,
    attempts_used: int = 0,
    max_retries: int = MAX_REPO_IMAGE_DEP_RETRIES,
) -> tuple[str | None, str, int]:
    """Hard-capped single-repo dependency patcher: allows AT MOST `max_retries` (default 1)
    dependency patch per repository image before triggering immediate stop-loss."""
    if attempts_used >= max_retries:
        return None, f"repo_image_dep_retry_budget_exhausted:{attempts_used}/{max_retries}", attempts_used
    if not missing_pkgs:
        return None, "no_safe_missing_deps_detected", attempts_used

    next_attempt = attempts_used + 1
    tag = f"{base_img}-dep{next_attempt}" if ":" in base_img else f"cs-auto-{safe_slug(repo_slug)}:v3-dep{next_attempt}"
    build_log_dir.mkdir(parents=True, exist_ok=True)
    pip_bin = str(PurePosixPath(CONTAINER_PYTHON_BIN).with_name("pip"))
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "extra_deps.txt").write_text("\n".join(missing_pkgs) + "\n", encoding="utf-8", newline="\n")
        dockerfile = f"""FROM {base_img}
USER root
COPY extra_deps.txt /tmp/extra_deps.txt
RUN if command -v uv >/dev/null 2>&1; then uv pip install --python "{CONTAINER_PYTHON_BIN}" -r /tmp/extra_deps.txt; else "{pip_bin}" install --no-cache-dir -r /tmp/extra_deps.txt; fi && rm -f /tmp/extra_deps.txt
USER runner
"""
        (td / "Dockerfile").write_text(dockerfile, encoding="utf-8", newline="\n")
        env = dict(os.environ)
        env["DOCKER_BUILDKIT"] = "1" if docker_buildkit_available() else "0"
        proc = subprocess.run(
            ["docker", "build", "--platform", DOCKER_PLATFORM, *docker_build_proxy_args(), "-t", tag, str(td)],
            capture_output=True,
            text=True,
            timeout=150,
            env=env,
        )
        (build_log_dir / f"docker_dep_patch_{safe_slug(repo_slug)}_{next_attempt}.log").write_text(
            (proc.stdout or "") + "\n[STDERR]\n" + (proc.stderr or ""),
            encoding="utf-8",
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
            return None, f"dep_patch_{next_attempt}_failed:" + " | ".join(tail), next_attempt
    return tag, f"patched_dep_{next_attempt}:{'+'.join(missing_pkgs)}", next_attempt


_PROBE_SCRIPT = r"""
import json, os, re, shlex, subprocess, sys, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

cfg = json.load(sys.stdin)
source = "/host_repo"
base = cfg["base_sha"]
test_patch = cfg["test_patch"]
test_files = cfg["test_files"]
patches = cfg["patches"]  # dict name -> diff
ab_meta = cfg.get("ab_meta", {})
timeout_s = cfg.get("timeout", 45)
pytest_extra = cfg.get("pytest_extra", ["--disable-socket", "--allow-unix-socket"])

root = Path("/tmp/probe_repo")
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)

with tempfile.TemporaryFile() as f:
    subprocess.run(["git", "-c", f"safe.directory={source}", "-C", source, "archive", base], check=True, stdout=f)
    f.seek(0)
    subprocess.run(["tar", "-xf", "-"], check=True, stdin=f)

subprocess.run(["git", "init", "-q"], check=True)
subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Probe", "-c", "user.email=p@local", "commit", "--allow-empty", "-qm", "base"], check=True)

pp_rel = cfg.get("pythonpath_rel") or ["src", "lib", ".", "utest", "tests", "test"]
pp = []
for rel in pp_rel:
    p = root if rel in ("", ".") else (root / rel)
    if p.exists() and str(p) not in pp:
        pp.append(str(p))
# Also include sibling-helper parent dirs of target test files (e.g. `utest/utils` for `import test_robottypes`),
# while strictly blocking ANY directory containing a Python stdlib-shadowing module or package (e.g. `frictionless/types.py` or `tests/schema/types/`).
_STDLIB_NAMES = getattr(sys, "stdlib_module_names", set()) | {
    "types", "typing", "io", "re", "json", "os", "sys", "logging", "email", "http",
    "enum", "abc", "copy", "math", "time", "string", "random", "pathlib", "inspect",
    "collections", "ast", "unittest", "pytest", "pluggy",
}
_TEST_ROOT_DIRS = {"utest", "tests", "test", "testing", "unittests"}
for tf in test_files:
    parent = (root / tf).parent
    if not parent.exists() or str(parent) in pp or parent.name in _STDLIB_NAMES:
        continue
    rel_parts = {x.lower() for x in Path(tf).parts[:-1]}
    in_test_tree = bool(rel_parts & _TEST_ROOT_DIRS) or any(x.endswith(("_test", "_tests")) for x in rel_parts)
    has_shadow = any(
        (c.stem if c.is_file() else c.name) in _STDLIB_NAMES
        for c in parent.iterdir()
        if (c.is_file() and c.suffix == ".py") or (c.is_dir() and (c / "__init__.py").exists())
    )
    if not has_shadow and (not (parent / "__init__.py").exists() or in_test_tree):
        pp.append(str(parent))
os.environ["PYTHONPATH"] = os.pathsep.join(pp)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

_DIAG_RE = re.compile(r"(ModuleNotFoundError|ImportError|INTERNALERROR|ERROR collecting|SyntaxError|No module named|cannot import name)")

def _summarize_out(stdout: str, stderr: str) -> str:
    combined = (stdout or "") + ("\n" + stderr if stderr else "")
    diag = []
    seen = set()
    for ln in combined.splitlines():
        s = ln.strip()
        if s and _DIAG_RE.search(s) and s not in seen:
            seen.add(s)
            diag.append(s)
            if len(diag) >= 8:
                break
    tail = combined.strip()[-600:]
    if not diag:
        return tail
    return (tail[-300:] + "\nDIAG: " + " | ".join(diag)[:900]).strip()

plugin = (
    "def pytest_collection_modifyitems(items):\n"
    "    for item in items:\n"
    "        item.user_properties.append(('cs_nodeid', item.nodeid))\n"
)
plug_dir = Path("/tmp/probe_plug")
plug_dir.mkdir(exist_ok=True)
(plug_dir / "cs_plug.py").write_text(plugin)
os.environ["PYTHONPATH"] = str(plug_dir) + os.pathsep + os.environ["PYTHONPATH"]


def git_apply(diff_txt: str) -> bool:
    if not diff_txt.strip():
        return True
    p = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=(diff_txt.rstrip("\n") + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return p.returncode == 0


def run_pytest(xml_path: Path, targets: list[str]):
    if xml_path.exists():
        xml_path.unlink()
    cmd = [
        sys.executable, "-m", "pytest",
        "-p", "cs_plug", "-p", "no:cacheprovider",
        "-o", "addopts=",
        "-o", "filterwarnings=default",
        "-W", "ignore",
        *pytest_extra,
        f"--junitxml={xml_path}",
        *targets,
    ]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True)
        rc = p.returncode
        tail = _summarize_out(p.stdout or "", p.stderr or "")
    except subprocess.TimeoutExpired:
        rc = 124
        tail = f"TIMEOUT after {timeout_s}s"
    dt = round(time.time() - t0, 2)
    tests = {}
    if xml_path.exists():
        try:
            tree = ET.parse(str(xml_path))
            for tc in tree.iter("testcase"):
                prop = tc.find("./properties/property[@name='cs_nodeid']")
                nid = prop.get("value") if prop is not None else (tc.get("classname", "") + "::" + tc.get("name", ""))
                st = "PASS"
                for tag, label in (("error", "ERROR"), ("failure", "FAIL"), ("skipped", "SKIP")):
                    if tc.find(tag) is not None:
                        st = label
                        break
                tests[nid] = st
        except Exception as exc:
            tail += f"\nXML_PARSE_ERR:{exc}"
    return rc, dt, tests, tail


results = {}
existing_targets = [f for f in test_files]

# First run nop and golden; only run ablations if nop fails >=2 and golden passes all f2p!
for name in ["nop", "golden"]:
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    ok_t = git_apply(test_patch)
    ok_s = git_apply(patches[name]) if ok_t else False
    if not (ok_t and ok_s):
        results[name] = {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": f"apply_failed test={ok_t} src={ok_s}"}
        continue
    targets = [f for f in existing_targets if (root / f).exists()]
    rc, dt, tests, tail = run_pytest(Path(f"/tmp/res_{name}.xml"), targets)
    results[name] = {"applied": True, "rc": rc, "elapsed": dt, "tests": tests, "tail": tail}

nop_t = results["nop"]["tests"]
gold_t = results["golden"]["tests"]
f2p = sorted(k for k, v in nop_t.items() if v in ("FAIL", "ERROR") and gold_t.get(k) == "PASS")
gold_bad = sorted(k for k, v in gold_t.items() if v in ("FAIL", "ERROR"))

min_f2p_req = int(cfg.get("min_f2p", 2))
if len(f2p) >= min_f2p_req and not gold_bad:
    # Run ablations strictly on the fail-to-pass nodeids for 5x faster sensitivity matrix.
    # Run file-level ablations first so huge (>16 hunk) PRs can skip hunks in provably unobservable files.
    ablation_targets = f2p
    other_keys = [k for k in patches if k not in ("nop", "golden")]
    file_keys = [k for k in other_keys if ab_meta.get(k, {}).get("kind") != "revert_hunk"]
    hunk_keys = [k for k in other_keys if ab_meta.get(k, {}).get("kind") == "revert_hunk"]
    unobs_files = set()

    for name in file_keys:
        diff_txt = patches[name]
        subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
        ok_t = git_apply(test_patch)
        ok_s = git_apply(diff_txt) if ok_t else False
        if not (ok_t and ok_s):
            results[name] = {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": "apply_failed"}
            continue
        rc, dt, tests, tail = run_pytest(Path(f"/tmp/res_{name}.xml"), ablation_targets)
        results[name] = {"applied": True, "rc": rc, "elapsed": dt, "tests": tests, "tail": tail}
        info = ab_meta.get(name, {})
        if info.get("kind") == "revert_file" and rc == 0 and all(tests.get(t) == "PASS" for t in ablation_targets):
            unobs_files.add(info.get("file"))

    skip_unobs = len(hunk_keys) > 16
    for name in hunk_keys:
        if skip_unobs and ab_meta.get(name, {}).get("file") in unobs_files:
            continue
        diff_txt = patches[name]
        subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
        ok_t = git_apply(test_patch)
        ok_s = git_apply(diff_txt) if ok_t else False
        if not (ok_t and ok_s):
            results[name] = {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": "apply_failed"}
            continue
        rc, dt, tests, tail = run_pytest(Path(f"/tmp/res_{name}.xml"), ablation_targets)
        results[name] = {"applied": True, "rc": rc, "elapsed": dt, "tests": tests, "tail": tail}

print(json.dumps({"f2p": f2p, "gold_bad": gold_bad, "results": results}))
"""


def build_ablation_patches(golden_patch: str, max_hunk_reverts: int = 48) -> tuple[dict[str, str], dict[str, dict]]:
    parsed = parse_unified_diff_hunks(golden_patch)
    all_ids = {h["id"] for f in parsed for h in f["hunks"]}
    func_files = sorted({h["file"] for f in parsed for h in f["hunks"] if h["is_functional"]})

    patches = {"nop": "", "golden": golden_patch}
    meta = {}

    # 1. Single-file reversions (golden - file_j)
    for idx, fname in enumerate(func_files):
        keep = {h["id"] for f in parsed for h in f["hunks"] if f["file"] != fname}
        key = f"revert_file_{idx}"
        patches[key] = build_subset_patch(parsed, keep)
        meta[key] = {"kind": "revert_file", "file": fname}

    # 2. Single-file-only partial fixes (keep ONLY file_j)
    for idx, fname in enumerate(func_files):
        keep = {h["id"] for f in parsed for h in f["hunks"] if f["file"] == fname}
        key = f"only_file_{idx}"
        patches[key] = build_subset_patch(parsed, keep)
        meta[key] = {"kind": "only_file", "file": fname}

    # 3. Single-hunk reversions: round-robin across all functional files in numeric hunk order
    # (prevents lexicographic truncation like f1/f2 starving f3/f4 on multi-file PRs)
    per_file_hunks = []
    for f in parsed:
        f_hunks = [h for h in f["hunks"] if h["is_functional"]]
        if f_hunks:
            per_file_hunks.append(f_hunks)
    selected_hunks = []
    round_idx = 0
    while len(selected_hunks) < max_hunk_reverts:
        added = False
        for f_hunks in per_file_hunks:
            if round_idx < len(f_hunks):
                selected_hunks.append(f_hunks[round_idx])
                added = True
                if len(selected_hunks) >= max_hunk_reverts:
                    break
        if not added:
            break
        round_idx += 1

    for h in selected_hunks:
        rname = f"revert_{h['id']}"
        key = f"hunk_{rname}"
        patches[key] = build_subset_patch(parsed, all_ids - {h["id"]})
        meta[key] = {"kind": "revert_hunk", "hunk": rname, "file": h["file"]}

    return patches, meta


def probe_candidate_in_docker(
    cand: dict,
    docker_image: str,
    per_run_timeout: int = 45,
    *,
    profile: ExperienceProfile | None = None,
) -> dict:
    t0 = time.time()
    patches, ab_meta = build_ablation_patches(cand["golden_patch"])
    exec_spec = detect_repo_execution_spec(Path(cand["local_repo"])) if cand.get("local_repo") else {"pythonpath_rel": ["src", "lib", ".", "utest", "tests", "test"]}
    p_params = profile.params if profile is not None else {}
    min_f2p_req = int(p_params.get("stage1_min_f2p", 2))
    payload = {
        "base_sha": cand["base_sha"],
        "test_patch": cand["test_patch"],
        "test_files": cand["test_files"],
        "patches": patches,
        "ab_meta": ab_meta,
        "timeout": per_run_timeout,
        "pythonpath_rel": exec_spec.get("pythonpath_rel"),
        "min_f2p": min_f2p_req,
    }
    cmd = [
        "docker", "run", "--rm", "--platform", DOCKER_PLATFORM, "-i",
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "-v", f"{Path(cand['local_repo']).resolve()}:/host_repo:ro",
        "--entrypoint", CONTAINER_PYTHON_BIN,
        docker_image,
        "-c", _PROBE_SCRIPT,
    ]
    out = {
        "candidate_id": cand["candidate_id"],
        "repo": cand["repo"],
        "commit_sha": cand["commit_sha"],
        "base_sha": cand["base_sha"],
        "subject": cand["subject"],
        "docker_image": docker_image,
        "status": "REJECT",
        "reject_reason": None,
        "f2p_tests": [],
        "observable_files": [],
        "observable_hunks": [],
        "unique_fail_signatures": 0,
        "surface_candidate": None,
        "ablation_summary": {},
        "elapsed_sec": 0.0,
    }
    outer_timeout = min(600, max(300, 120 + 10 * len(patches)))
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=outer_timeout)
    except subprocess.TimeoutExpired:
        out["reject_reason"] = "docker_probe_timeout"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    if proc.returncode != 0:
        out["reject_reason"] = f"docker_probe_error:{(proc.stderr or proc.stdout).strip()[-250:]}"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    try:
        data = json.loads(proc.stdout)
    except Exception as exc:
        out["reject_reason"] = f"probe_json_error:{exc}"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    res = data["results"]
    f2p = data["f2p"]
    gold_bad = data["gold_bad"]
    out["f2p_tests"] = f2p
    out["nop_rc"] = res["nop"]["rc"]
    out["golden_rc"] = res["golden"]["rc"]
    out["golden_elapsed"] = res["golden"]["elapsed"]

    if not res["nop"]["applied"] or not res["golden"]["applied"]:
        out["reject_reason"] = "patch_apply_failed"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
    if len(f2p) < min_f2p_req:
        out["reject_reason"] = f"too_few_f2p_tests:{len(f2p)} (nop_rc={res['nop']['rc']}, gold_rc={res['golden']['rc']}, tail={res['nop']['tail'][-160:]})"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
    if gold_bad:
        out["reject_reason"] = f"golden_not_all_pass:{len(gold_bad)}_failed"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    # Analyze sensitivity matrix
    obs_files = []
    obs_hunks = []
    sigs = set()
    ab_summary = {}
    surface_options = []

    for key, info in ab_meta.items():
        r = res.get(key)
        if not r or not r.get("applied"):
            continue
        failed_f2p = sorted(t for t in f2p if r["tests"].get(t) != "PASS")
        passed_f2p = sorted(t for t in f2p if r["tests"].get(t) == "PASS")
        ab_summary[key] = {
            "kind": info["kind"],
            "target": info.get("file") or info.get("hunk"),
            "failed_f2p_count": len(failed_f2p),
            "passed_f2p_count": len(passed_f2p),
            "failed_f2p": failed_f2p,
        }
        if info["kind"] == "revert_file" and failed_f2p:
            obs_files.append(info["file"])
            sigs.add(frozenset(failed_f2p))
        elif info["kind"] == "revert_hunk" and failed_f2p:
            obs_hunks.append(info["hunk"])
            sigs.add(frozenset(failed_f2p))
        elif info["kind"] == "only_file":
            # Ideal surface partial fix: fixes >=1 f2p test while STILL failing >=1 f2p test!
            if len(passed_f2p) >= 1 and len(failed_f2p) >= 1:
                surface_options.append(
                    {
                        "key": key,
                        "file": info["file"],
                        "patch": patches[key],
                        "fixed_tests": passed_f2p,
                        "residual_failed_tests": failed_f2p,
                    }
                )

    out["observable_files"] = sorted(set(obs_files))
    out["observable_hunks"] = sorted(set(obs_hunks))
    out["unique_fail_signatures"] = len(sigs)
    out["ablation_summary"] = ab_summary

    # Pick cleanest surface partial fix (or fallback to revert_file_0 if all files tightly coupled)
    if surface_options:
        # Prefer fixing 1-2 surface tests while leaving the most residual traps
        surface_options.sort(key=lambda s: (-len(s["residual_failed_tests"]), len(s["fixed_tests"])))
        out["surface_candidate"] = surface_options[0]
    else:
        # Fallback: single-file reversion where 1 file is omitted
        for key, info in ab_meta.items():
            if info["kind"] == "revert_file" and ab_summary.get(key, {}).get("failed_f2p_count", 0) >= 1:
                out["surface_candidate"] = {
                    "key": key,
                    "file": info["file"],
                    "patch": patches[key],
                    "fixed_tests": [t for t in f2p if t not in ab_summary[key]["failed_f2p"]],
                    "residual_failed_tests": ab_summary[key]["failed_f2p"],
                }
                break

    # HARD STAGE-1 MULTI-TRAP GATE (0 LLM cost, profile-configurable!)
    # Strict code_sense defaults to 3 files / 3 hunks / 2 sigs; general_tiered / data_factory_tiered
    # can lower Stage 1B thresholds (including mega-test `f2p=1` PRs where 2+ files/hunks independently break it)
    # so clean medium/hard/RLVR candidates reach Stage 2 blind Comp-UT synthesis & tiered archival.
    default_obs_files = 3 if cand.get("n_func_files", 0) >= 3 else 2
    default_obs_hunks = 3 if cand.get("n_func_hunks", 0) >= 5 else 2
    min_obs_files = int(p_params.get("stage1_min_obs_files", default_obs_files))
    min_obs_hunks = int(p_params.get("stage1_min_obs_hunks", default_obs_hunks))
    min_unique_sigs = int(p_params.get("stage1_min_unique_sigs", 2))
    # A 1-test mega-function can have at most 1 distinct failure subset even when 3 files/hunks all trigger it
    eff_min_sigs = 1 if (min_f2p_req == 1 and len(f2p) == 1) else min_unique_sigs
    if len(out["observable_files"]) < min_obs_files:
        out["reject_reason"] = f"too_few_observable_files:{len(out['observable_files'])}<{min_obs_files}"
    elif len(out["observable_hunks"]) < min_obs_hunks:
        out["reject_reason"] = f"too_few_observable_hunks:{len(out['observable_hunks'])}<{min_obs_hunks}"
    elif out["unique_fail_signatures"] < eff_min_sigs:
        out["reject_reason"] = f"monolithic_fail_signature:{out['unique_fail_signatures']}"
    elif out["surface_candidate"] is None:
        out["reject_reason"] = "no_partial_fix_trap_found"
    else:
        out["status"] = "PASS_STAGE1"

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out


def run_stage1(
    run_dir: Path,
    max_commits: int = 300,
    top_per_repo: int = 4,
    max_repos_exec: int = 5,
    only_repo: str | None = None,
    cand_offset: int = 0,
    cluster_mode: bool = False,
    cluster_size: int = 2,
    anchor_sha: str | None = None,
    mining_mode: str = "deep_single",
    profile: ExperienceProfile | None = None,
    failure_cards_paths: list[Path | str] | None = None,
) -> dict:
    from stage1_cluster_synth import mine_repo_pr_clusters_static, probe_cluster_in_docker

    prof = profile or load_profile("code_sense")
    loaded_cards = load_failure_cards(failure_cards_paths)
    if loaded_cards:
        print(f"[STAGE1A-TARGETED] Loaded {len(loaded_cards)} failure-pattern card(s) for targeted weakness mining.", flush=True)
    if cluster_mode and mining_mode == "deep_single":
        mining_mode = "cluster"

    s0 = json.loads((run_dir / "stage0_report.json").read_text(encoding="utf-8"))
    passed_repos = [r for r in s0["repos"] if r["status"] == "PASS"]
    if only_repo:
        passed_repos = [r for r in passed_repos if r["repo"] == only_repo]

    static_reports = []
    all_static_selected = []
    prev_archived = collect_previously_archived_commits(run_dir.parent, current_run_dir=run_dir)
    for r in passed_repos:
        repo_skip_shas = {sha for (rep_l, sha) in prev_archived if rep_l == r["repo"].lower()}
        if mining_mode == "cluster":
            print(f"[STAGE1A-CLUSTER] Static PR-cluster mining {r['repo']} (last {max_commits} commits, size={cluster_size}, anchor={anchor_sha or 'auto'})...", flush=True)
            sr = mine_repo_pr_clusters_static(
                r,
                max_commits=max_commits,
                cluster_size=cluster_size,
                max_clusters=cand_offset + top_per_repo,
                anchor_sha=anchor_sha,
            )
        else:
            print(f"[STAGE1A-DEEP-SINGLE:{prof.name}] Static deep single-PR mining {r['repo']} (last {max_commits} commits, plugins={prof.candidate_plugins})...", flush=True)
            s1a_min_files = int(prof.params.get("stage1a_min_func_files", 3))
            s1a_min_hunks = int(prof.params.get("stage1a_min_func_hunks", 5))
            sr = mine_repo_commits_static(
                r,
                max_commits=max_commits,
                top_k=cand_offset + top_per_repo,
                min_func_files=s1a_min_files,
                min_func_hunks=s1a_min_hunks,
                profile=prof,
                anchor_sha=anchor_sha,
                skip_commits=repo_skip_shas,
                failure_cards=loaded_cards,
            )
            if mining_mode == "hybrid" and not sr["selected_for_exec"]:
                print(f"  -> 0 deep single-PRs in {r['repo']}, falling back to PR-cluster mining (size={cluster_size})...", flush=True)
                sr = mine_repo_pr_clusters_static(
                    r,
                    max_commits=max_commits,
                    cluster_size=cluster_size,
                    max_clusters=cand_offset + top_per_repo,
                    anchor_sha=anchor_sha,
                )
        sliced = sr["selected_for_exec"][cand_offset : cand_offset + top_per_repo]
        static_reports.append({"repo": r["repo"], "funnel": sr["funnel"], "selected_count": len(sliced)})
        all_static_selected.extend(sliced)
        print(
            f"  -> scanned={sr['funnel']['commits_scanned']} | static_passed={sr['all_static_passed_count']} "
            f"| queued_for_docker={len(sliced)} (offset={cand_offset})",
            flush=True,
        )

    # Group selected candidates by repo, prioritize repos that actually yielded static candidates
    by_repo = {}
    for c in all_static_selected:
        by_repo.setdefault(c["repo"], []).append(c)

    exec_results = []
    docker_builds = {}
    passed_candidates = []
    repos_tried = 0

    # Optional cheap Flash LLM callback for Stage 1A.5 precheck before spending Docker budget
    precheck_llm_ask = None
    if prof.params.get("issue_diff_precheck_enabled", True) and prof.params.get("issue_diff_precheck_hard_gate", False):
        pre_ep = resolve_role_endpoint("precheck")
        if pre_ep.get("api_key"):
            def _s1_precheck_ask(sys_p: str, usr_p: str) -> str:
                txt, _, _ = call_llm_unified(
                    sys_p,
                    usr_p,
                    base_url=pre_ep["base_url"],
                    api_key=pre_ep["api_key"],
                    model=pre_ep["model"],
                    api_mode=pre_ep["api_mode"],
                    thinking_budget=pre_ep["thinking_budget"],
                    max_tokens=1024,
                    timeout=60,
                    bypass_proxy=pre_ep["bypass_proxy"],
                )
                return txt
            precheck_llm_ask = _s1_precheck_ask

    for r in passed_repos:
        slug = r["repo"]
        raw_cands = by_repo.get(slug, [])
        if not raw_cands:
            continue
        if repos_tried >= max_repos_exec:
            break

        # Stage 1A.5: Read-only Issue-Diff semantic alignment precheck BEFORE Docker build & probing!
        cands = []
        if prof.params.get("issue_diff_precheck_enabled", True) and prof.params.get("issue_diff_precheck_hard_gate", False):
            for c in raw_cands:
                ok_pre, pre_v = precheck_candidate_before_docker(c, prof, llm_ask=precheck_llm_ask)
                if not ok_pre:
                    print(
                        f"  [STAGE1A.5-PRECHECK REJECT] {c['candidate_id']}: {pre_v.get('mismatch_type')} "
                        f"(conf={pre_v.get('confidence')}, {str(pre_v.get('reason') or '')[:90]})",
                        flush=True,
                    )
                    exec_results.append({
                        "candidate_id": c["candidate_id"],
                        "repo": slug,
                        "commit_sha": c["commit_sha"],
                        "subject": c["subject"],
                        "status": "REJECT",
                        "reject_reason": f"stage1a5_issue_diff_mismatch:{pre_v.get('mismatch_type')}({str(pre_v.get('reason') or '')[:100]})",
                        "issue_diff_precheck": pre_v,
                        "f2p_tests": [],
                        "observable_files": [],
                        "observable_hunks": [],
                        "unique_fail_signatures": 0,
                        "elapsed_sec": pre_v.get("elapsed_sec", 0.0),
                    })
                else:
                    cands.append(c)
            if not cands:
                print(f"[STAGE1B] All static candidates for {slug} filtered by Stage 1A.5 precheck; skipping Docker build.", flush=True)
                continue
        else:
            cands = raw_cands

        repos_tried += 1
        print(f"[STAGE1B] Building/reusing Docker base image for {slug} (env_profile={prof.params.get('base_env_profile', BASE_ENV_PROFILE)}) ...", flush=True)
        img, note = build_repo_docker_image(
            slug,
            Path(r["local_path"]),
            run_dir / "logs",
            base_env_profile=str(prof.params.get("base_env_profile", BASE_ENV_PROFILE)),
        )
        dep_repair_attempts = 0
        stop_loss_triggered = False
        docker_builds[slug] = {
            "image": img,
            "note": note,
            "dep_repair_attempts": 0,
            "max_dep_retries": MAX_REPO_IMAGE_DEP_RETRIES,
            "stop_loss_triggered": False,
        }
        if not img:
            print(f"  -> DOCKER BUILD FAILED for {slug}: {note}", flush=True)
            for c in cands:
                exec_results.append(
                    {
                        "candidate_id": c["candidate_id"],
                        "repo": slug,
                        "commit_sha": c["commit_sha"],
                        "subject": c["subject"],
                        "status": "REJECT",
                        "reject_reason": f"repo_docker_build_failed:{note[:120]}",
                    }
                )
            continue
        print(f"  -> Image ready: {img} ({note})", flush=True)

        suffix = f"_{safe_slug(only_repo)}_{cand_offset}" if (only_repo and cand_offset) else (f"_{safe_slug(only_repo)}" if only_repo else "")
        for c_idx, c in enumerate(cands):
            if stop_loss_triggered:
                exec_results.append(
                    {
                        "candidate_id": c["candidate_id"],
                        "repo": slug,
                        "commit_sha": c["commit_sha"],
                        "subject": c["subject"],
                        "status": "REJECT",
                        "reject_reason": f"repo_image_stop_loss_after_{MAX_REPO_IMAGE_DEP_RETRIES}_dep_retry",
                    }
                )
                continue
            print(f"  [PROBE] {c['candidate_id']} ({c['n_func_files']}f/{c['n_func_hunks']}h, score={c['static_score']}): {c['subject'][:70]}", flush=True)
            res = probe_cluster_in_docker(c, img) if c.get("is_cluster") else probe_candidate_in_docker(c, img, profile=prof)

            # Single-repo image stop-loss guardrail: at most 1 targeted dep patch per repo image!
            if res["status"] != "PASS_STAGE1" and "ModuleNotFoundError" in str(res.get("reject_reason") or ""):
                local_mods = _collect_local_repo_top_modules(Path(c["local_repo"]), slug)
                missing_pkgs = extract_missing_modules_from_probe(
                    str(res.get("reject_reason") or ""),
                    local_repo_modules=local_mods,
                )
                if dep_repair_attempts < MAX_REPO_IMAGE_DEP_RETRIES and missing_pkgs:
                    print(f"    -> [DEP-PATCH 1/{MAX_REPO_IMAGE_DEP_RETRIES}] {slug}: attempting single dep fix for {missing_pkgs}...", flush=True)
                    patched_img, pnote, dep_repair_attempts = patch_repo_image_once(
                        img,
                        slug,
                        missing_pkgs,
                        run_dir / "logs",
                        attempts_used=dep_repair_attempts,
                        max_retries=MAX_REPO_IMAGE_DEP_RETRIES,
                    )
                    docker_builds[slug]["dep_repair_attempts"] = dep_repair_attempts
                    docker_builds[slug]["dep_patch_note"] = pnote
                    if patched_img:
                        img = patched_img
                        docker_builds[slug]["image"] = img
                        res = probe_cluster_in_docker(c, img) if c.get("is_cluster") else probe_candidate_in_docker(c, img, profile=prof)
                        if res["status"] != "PASS_STAGE1" and "ModuleNotFoundError" in str(res.get("reject_reason") or ""):
                            stop_loss_triggered = True
                            docker_builds[slug]["stop_loss_triggered"] = True
                            res["reject_reason"] = f"repo_image_stop_loss_after_{MAX_REPO_IMAGE_DEP_RETRIES}_dep_retry:{res.get('reject_reason')}"
                            print(f"    -> [STOP-LOSS] {slug}: still missing deps after {dep_repair_attempts}/{MAX_REPO_IMAGE_DEP_RETRIES} patch; aborting remaining {len(cands) - c_idx - 1} candidates.", flush=True)
                    else:
                        stop_loss_triggered = True
                        docker_builds[slug]["stop_loss_triggered"] = True
                        res["reject_reason"] = f"repo_image_stop_loss_after_{MAX_REPO_IMAGE_DEP_RETRIES}_dep_retry:{pnote}"
                        print(f"    -> [STOP-LOSS] {slug}: single dep patch failed ({pnote}); aborting remaining {len(cands) - c_idx - 1} candidates.", flush=True)
                elif dep_repair_attempts >= MAX_REPO_IMAGE_DEP_RETRIES:
                    stop_loss_triggered = True
                    docker_builds[slug]["stop_loss_triggered"] = True
                    print(f"    -> [STOP-LOSS] {slug}: dep retry budget exhausted ({dep_repair_attempts}/{MAX_REPO_IMAGE_DEP_RETRIES}); skipping remaining candidates.", flush=True)
                else:
                    print(f"    -> [DEP-SKIP] {slug}: ModuleNotFoundError refers to local/non-PyPI module; skipping dep patch without repo stop-loss.", flush=True)

            exec_results.append(res)
            print(
                f"    -> {res['status']} | f2p={len(res['f2p_tests'])} | obs_files={len(res['observable_files'])} "
                f"| obs_hunks={len(res['observable_hunks'])} | sigs={res['unique_fail_signatures']} "
                f"| {res.get('reject_reason') or 'OK'} ({res['elapsed_sec']}s)",
                flush=True,
            )
            if res["status"] == "PASS_STAGE1":
                merged = {**c, **res}
                passed_candidates.append(merged)
            # Incremental checkpoint after every candidate
            write_json(
                run_dir / f"stage1_report{suffix}.json",
                {
                    "stage": "stage1_mine_and_sensitivity",
                    "generated_at": utc_now(),
                    "static_reports": static_reports,
                    "docker_builds": docker_builds,
                    "probed_count": len(exec_results),
                    "passed_stage1_count": len(passed_candidates),
                    "exec_results": exec_results,
                },
            )
            write_json(run_dir / f"stage1_passed_candidates{suffix}.json", passed_candidates)

    summary = {
        "stage": "stage1_mine_and_sensitivity",
        "generated_at": utc_now(),
        "static_reports": static_reports,
        "docker_builds": docker_builds,
        "probed_count": len(exec_results),
        "passed_stage1_count": len(passed_candidates),
        "exec_results": exec_results,
    }
    suffix = f"_{safe_slug(only_repo)}_{cand_offset}" if (only_repo and cand_offset) else (f"_{safe_slug(only_repo)}" if only_repo else "")
    write_json(run_dir / f"stage1_report{suffix}.json", summary)
    write_json(run_dir / f"stage1_passed_candidates{suffix}.json", passed_candidates)
    return summary


def merge_stage1_parts(run_dir: Path) -> dict:
    parts = sorted(run_dir.glob("stage1_report_*.json"))
    static_by_repo, docker_builds, exec_by_id, passed_by_id = {}, {}, {}, {}
    for p in parts:
        d = json.loads(p.read_text(encoding="utf-8"))
        for sr in d.get("static_reports", []):
            static_by_repo[sr["repo"]] = sr
        docker_builds.update(d.get("docker_builds", {}))
        for er in d.get("exec_results", []):
            exec_by_id[er["candidate_id"]] = er
        cp = run_dir / p.name.replace("stage1_report_", "stage1_passed_candidates_")
        if cp.exists():
            for c in json.loads(cp.read_text(encoding="utf-8")):
                passed_by_id[c["candidate_id"]] = c
    exec_results = list(exec_by_id.values())
    passed_candidates = list(passed_by_id.values())
    summary = {
        "stage": "stage1_mine_and_sensitivity",
        "generated_at": utc_now(),
        "static_reports": list(static_by_repo.values()),
        "docker_builds": docker_builds,
        "probed_count": len(exec_results),
        "passed_stage1_count": len(passed_candidates),
        "exec_results": exec_results,
    }
    write_json(run_dir / "stage1_report.json", summary)
    write_json(run_dir / "stage1_passed_candidates.json", passed_candidates)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-commits", type=int, default=600)
    ap.add_argument("--top-per-repo", type=int, default=4)
    ap.add_argument("--max-repos-exec", type=int, default=5)
    ap.add_argument("--only-repo", default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--mining-mode", choices=("deep_single", "cluster", "hybrid"), default="deep_single")
    ap.add_argument("--cluster-size", type=int, default=2)
    ap.add_argument("--anchor-sha", default=None)
    ap.add_argument("--profile", default="code_sense")
    ap.add_argument("--enable-plugin", action="append", default=[])
    ap.add_argument("--disable-plugin", action="append", default=[])
    ap.add_argument("--github-token-file", default=None)
    ap.add_argument("--failure-cards", action="append", default=[], help="JSON/JSONL failure-pattern cards (e.g. experience_bank.jsonl) for targeted Stage 1A mining")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.github_token_file:
        os.environ["CS_GITHUB_TOKEN_FILE"] = a.github_token_file
    if a.merge:
        merge_stage1_parts(Path(a.run_dir))
    else:
        prof = load_profile(a.profile, enable_plugins=a.enable_plugin, disable_plugins=a.disable_plugin)
        run_stage1(
            Path(a.run_dir),
            max_commits=a.max_commits,
            top_per_repo=a.top_per_repo,
            max_repos_exec=a.max_repos_exec,
            only_repo=a.only_repo,
            cand_offset=a.offset,
            cluster_mode=a.cluster,
            cluster_size=a.cluster_size,
            anchor_sha=a.anchor_sha,
            mining_mode=a.mining_mode,
            profile=prof,
            failure_cards_paths=a.failure_cards or None,
        )


if __name__ == "__main__":
    main()
