#!/usr/bin/env python3
"""Stage 1: Zero-LLM Automated Candidate Collector + Comp-UT Hunk/File Sensitivity Gate."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any

from _container_runner import run_python_in_container
from config import (
    BASE_ENV_PROFILE, BASE_RUNNER_IMAGE, CONTAINER_PYTHON_BIN, DOCKER_PLATFORM,
    MAX_REPO_IMAGE_DEP_RETRIES, UV_CACHE_DIR, WHEELHOUSE_DIR, safe_slug, utc_now, write_json,
)
from env_deps import (
    compute_dep_manifest_hash, detect_repo_execution_spec, docker_build_proxy_args,
    docker_buildkit_available, extract_repo_test_deps, render_repo_dockerfile, resolve_base_env_packages,
)
from experience_plugins import ExperienceProfile, evaluate_candidate_plugins, load_profile, prompt_allows_commit_issue_fallback
from failure_cards import load_failure_cards, score_candidate_against_failure_cards
from hunk_ablation import build_subset_patch, parse_unified_diff_hunks
from issue_diff_precheck import check_issue_diff_alignment
from llm_client import call_llm_unified, resolve_role_endpoint
from rules_registry import NON_CODE_DIR_NAMES, PYTEST_SAFE_FLAGS, STAGE1A_DEFAULTS, is_test_path
from strict_contract import (
    build_deidentified_commit_fallback_reports,
    effective_churn,
    extract_linked_issue_ids,
    fetch_independent_issues,
    load_github_token,
)

EXCLUDE_SUBJECT_RE = re.compile(
    r"(?i)(?:^(?:chore|docs|ci|build|style|test|tests|refactor|deps|bump|release|revert|typing|lint|perf|remove|drop|delete|feat)\b"
    r"|\bCVE-\d+|\bvulnerabilit\w*|\bsecurity\b|\bdeprecat\w*|\bruff\b|\bmypy\b|\bpre-commit\b|\btype[- ]?hint|\bannotation|\bchangelog|\bworkflow|\bdependabot\b|\bbreaking\b|\bbump(?:up)?\b|\brelease[- ]note)"
)
FEATURE_PENALTY_RE = re.compile(r"(?i)^(?:feat(?:\([^)]+\))?:|add(?:ing)?\s+(?:support|new|option|flag|method|class|endpoint|command)|support\s+for\b|introduce\b|implement\s+new\b)")
BUGFIX_SIGNAL_RE = re.compile(r"(?i)\b(fix|fixes|fixed|bug|incorrect|wrong|broken|preserve|missing|prevent|ensure|handle|crash|fail|mismatch|duplicate|leak|lost|cycle|infinite|order|corrupt|inconsisten\w*|regression|edge[- ]?case|properly|correctly)\b")
INVARIANT_SIGNAL_RE = re.compile(
    r"(?i)\b(serializ\w*|deserializ\w*|pickle|round[-_ ]?trip|cache|caching|state|graph|dag|cycle|topo\w*|copy|deepcopy|clone|async|sync|merge|prune|inherit\w*|subclass|schema|resolv\w*|normaliz\w*|parse|format|encode|decode|parent|child|scope|context|lifecycle|cleanup|rollback|lock|transaction|dispatch|propagate|bubble|select|filter|slice|align|escape|quote|alias|union|generic|directive|federation|storage|trial|study|sampler|version|constraint|solver|dependency|override|middleware|dto|openapi)\b"
)
_GITHUB_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_NON_PY_CODE_EXTS = frozenset({".c", ".cpp", ".h", ".rs", ".js", ".ts", ".pyx"})

IMPORT_TO_PYPI = {
    "yaml": "PyYAML", "bs4": "beautifulsoup4", "dateutil": "python-dateutil", "PIL": "Pillow", "dotenv": "python-dotenv",
    "jwt": "PyJWT", "multipart": "python-multipart", "OpenSSL": "pyOpenSSL", "zstd": "zstandard", "attr": "attrs",
    "pkg_resources": "setuptools", "toml": "toml", "tomli": "tomli", "ujson": "ujson", "orjson": "orjson",
    "pytest_cov": "pytest-cov", "pytest_mock": "pytest-mock", "pytest_asyncio": "pytest-asyncio", "pytest_httpx": "pytest-httpx",
    "pytest_timeout": "pytest-timeout", "pytest_xdist": "pytest-xdist", "pytest_freezegun": "pytest-freezegun",
    "github": "PyGithub", "Crypto": "pycryptodome", "dns": "dnspython", "magic": "python-magic",
    "docx": "python-docx", "sklearn": "scikit-learn", "poetry.core": "poetry-core", "zope.interface": "zope.interface",
}
FORBIDDEN_PATCH_DEPS = {
    "psycopg", "psycopg2", "asyncpg", "pymysql", "mysqlclient", "pymongo", "pyspark", "py4j", "jpype", "jpype1",
    "jaydebeapi", "cassandra", "neo4j", "torch", "tensorflow", "jax", "cuda", "triton", "playwright", "selenium",
    "grpc", "grpcio", "docker", "testcontainers",
}


def is_doc_or_non_code(path: str) -> bool:
    return bool({x.lower() for x in Path(path).parts} & NON_CODE_DIR_NAMES)
def git_run(repo: Path, *args: str, input_bytes: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=check)
def git_out(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, errors="replace")
def count_new_public_defs(diff_text: str) -> int:
    return sum(1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++") and (m := re.match(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z][A-Za-z0-9_]*)", ln)) and not m.group(1).startswith("_"))
def count_new_exception_classes(diff_text: str) -> int:
    return sum(1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++") and re.match(r"^\+\s*class\s+\w+(?:Error|Exception)\b", ln))
def _is_github_repo_slug(slug: str) -> bool:
    return bool(slug and _GITHUB_SLUG_RE.match(slug.strip()) and not Path(slug).exists())


def parse_numstat_py(numstat: str) -> tuple[list[str], list[str], int, int, bool]:
    """Classify `git diff --numstat` into `(src_py, test_py, src_churn, test_churn, has_non_py_code)`."""
    src_py, test_py, src_churn, test_churn, has_non_py = [], [], 0, 0, False
    for ln in numstat.splitlines():
        cols = ln.split("\t")
        if len(cols) != 3 or cols[0] == "-" or cols[1] == "-":
            continue
        churn, fp = int(cols[0]) + int(cols[1]), cols[2]
        if not fp.endswith(".py"):
            has_non_py = has_non_py or (Path(fp).suffix in _NON_PY_CODE_EXTS)
            continue
        if is_doc_or_non_code(fp):
            continue
        if is_test_path(fp):
            test_py.append(fp)
            test_churn += churn
        else:
            src_py.append(fp)
            src_churn += churn
    return src_py, test_py, src_churn, test_churn, has_non_py


def collect_previously_archived_commits(runs_root: Path, current_run_dir: Path | None = None) -> set[tuple[str, str]]:
    """Collect `(repo_lower, commit_sha_12)` pairs already frozen in prior runs."""
    seen: set[tuple[str, str]] = set()
    if not runs_root or not runs_root.is_dir():
        return seen
    cur_res = current_run_dir.resolve() if current_run_dir else None
    try:
        children = list(runs_root.iterdir())
    except OSError:
        return seen
    for child in children:
        try:
            if not child.is_dir() or (cur_res and child.resolve() == cur_res):
                continue
            reports = list(child.glob("stage2_report*.json"))
        except OSError:
            continue
        for s2 in reports:
            try:
                tasks = json.loads(s2.read_text(encoding="utf-8")).get("tasks") or []
            except Exception:
                continue
            for t in tasks:
                if t.get("status") in ("FROZEN_PASS", "FROZEN_BUCKETED"):
                    if (rl := str(t.get("repo") or "").strip().lower()) and (sha := str(t.get("commit_sha") or "").strip().lower()[:12]):
                        seen.add((rl, sha))
    return seen


def precheck_candidate_before_docker(cand: dict, profile: ExperienceProfile, *, llm_ask=None) -> tuple[bool, dict]:
    """Stage 1A.5 read-only Issue-Diff gate BEFORE Docker builds/probes, caching verdict on `cand`."""
    if not profile.params.get("issue_diff_precheck_enabled", True):
        return True, {"checked": False, "passed": True, "reason": "precheck_disabled"}
    allow_fb, reports = prompt_allows_commit_issue_fallback(profile), list(cand.get("prefetched_reports") or [])
    if not reports:
        members = cand["cluster_members"] if cand.get("is_cluster") and cand.get("cluster_members") else [cand]
        for m in members:
            reps = fetch_independent_issues(
                cand["repo"],
                m.get("commit_body", ""),
                m.get("subject", ""),
                commit_sha=m.get("sha") or m.get("commit_sha") or "",
            )
            reports.extend(reps or (build_deidentified_commit_fallback_reports([m]) if allow_fb else []))
    if reports:
        cand["prefetched_reports"] = reports
    verdict = check_issue_diff_alignment(
        reports, cand.get("src_files") or [], cand.get("golden_patch") or "", subject=cand.get("subject") or "", llm_ask=llm_ask,
        hard_gate=bool(profile.params.get("issue_diff_precheck_hard_gate", False)),
        min_confidence=float(profile.params.get("issue_diff_precheck_min_confidence", 0.75)),
    )
    cand["precheck_verdict"] = verdict
    return bool(verdict.get("passed", True)), verdict


def mine_repo_commits_static(
    repo_rec: dict, max_commits: int = 300, top_k: int = 5, min_func_files: int = 3, min_func_hunks: int = 5,
    profile: ExperienceProfile | None = None, anchor_sha: str | None = None,
    skip_commits: set[str] | None = None, failure_cards: list[dict] | None = None,
) -> dict:
    prof, repo_path, slug = profile or load_profile("code_sense"), Path(repo_rec["local_path"]), repo_rec["repo"]
    log_args = ("show", "-s", "--format=%H%x1f%P%x1f%ad%x1f%s", "--date=short", anchor_sha) if anchor_sha else (
        "log",
        "--first-parent",
        f"-n{max_commits}",
        "--format=%H%x1f%P%x1f%ad%x1f%s",
        "--date=short",
    )
    funnel = {k: 0 for k in (
        "commits_scanned",
        "reject_subject_noise",
        "reject_file_shape",
        "reject_churn_bounds",
        "reject_hunk_count",
        "reject_plugin_gate",
        "reject_new_api_feature",
        "static_passed",
    )}
    min_src_c = int(prof.params.get("stage1a_min_src_churn", STAGE1A_DEFAULTS["min_src_churn"]))
    min_tst_c = int(prof.params.get("stage1a_min_test_churn", STAGE1A_DEFAULTS["min_test_churn"]))
    skip_shas = {s.lower()[:12] for s in (skip_commits or set()) if s}
    candidates = []

    for parts in (ln.split("\x1f") for ln in git_out(repo_path, *log_args).splitlines() if "\x1f" in ln):
        if len(parts) < 4:
            continue
        sha, parents_str, cdate, subject = parts[:4]
        if (skip_shas and sha.lower()[:12] in skip_shas) or not (parents := parents_str.split()):
            continue
        base = parents[0]
        funnel["commits_scanned"] += 1
        body_prev = git_out(
            repo_path,
            "show",
            "-s",
            "--format=%B",
            sha,
        ).strip() if subject.startswith(("Merge pull request #", "Merge branch")) else None
        ne = [ln.strip() for ln in body_prev.splitlines() if ln.strip()] if body_prev is not None else []
        eff_subj = ne[1] if len(ne) >= 2 else subject
        if EXCLUDE_SUBJECT_RE.search(eff_subj) or EXCLUDE_SUBJECT_RE.search(subject):
            funnel["reject_subject_noise"] += 1
            continue
        src_py, test_py, src_c, test_c, has_non_py = parse_numstat_py(git_out(repo_path, "diff", "--numstat", "--no-renames", base, sha))
        if has_non_py or not (min_func_files <= len(src_py) <= STAGE1A_DEFAULTS["max_func_files"]) or not (1 <= len(test_py) <= STAGE1A_DEFAULTS["max_test_files"]):
            funnel["reject_file_shape"] += 1
            continue
        if not (min_src_c <= src_c <= STAGE1A_DEFAULTS["max_src_churn"]) or not (min_tst_c <= test_c <= STAGE1A_DEFAULTS["max_test_churn"]):
            funnel["reject_churn_bounds"] += 1
            continue

        src_diff = git_out(repo_path, "diff", "--no-renames", base, sha, "--", *src_py)
        test_diff = git_out(repo_path, "diff", "--no-renames", base, sha, "--", *test_py)
        try:
            func_hunks = [h for f in parse_unified_diff_hunks(src_diff) for h in f["hunks"] if h["is_functional"]]
        except Exception:
            funnel["reject_hunk_count"] += 1
            continue
        func_files = sorted({h["file"] for h in func_hunks})
        if len(func_hunks) < min_func_hunks or len(func_files) < min_func_files:
            funnel["reject_hunk_count"] += 1
            continue

        body = body_prev if body_prev is not None else git_out(repo_path, "show", "-s", "--format=%B", sha).strip()
        plug_ok, _, plug_bonus, plug_meta = evaluate_candidate_plugins(
            prof,
            src_files=func_files,
            n_func_hunks=len(func_hunks),
            src_diff=src_diff,
            subject=eff_subj,
            commit_body=body,
        )
        if not plug_ok:
            funnel["reject_plugin_gate"] += 1
            continue

        new_pub, new_exc = count_new_public_defs(src_diff), count_new_exception_classes(src_diff)
        bug_hits = len({m.group(0).lower() for m in BUGFIX_SIGNAL_RE.finditer(f"{eff_subj}\n{body[:600]}")})
        if new_exc > 0 or new_pub >= 4 or bug_hits == 0 or FEATURE_PENALTY_RE.search(eff_subj):
            funnel["reject_new_api_feature"] += 1
            continue

        inv_hits = len({m.group(0).lower() for m in INVARIANT_SIGNAL_RE.finditer(f"{eff_subj}\n{body[:600]}\n{' '.join(func_files)}")})
        ref_blob = f"{eff_subj}\n{body[:800]}"
        has_expl = bool(extract_linked_issue_ids(ref_blob, slug, include_refs=False))
        fc_bonus, fc_meta = score_candidate_against_failure_cards(
            failure_cards,
            src_files=func_files,
            n_func_hunks=len(func_hunks),
            src_diff=src_diff,
            subject=eff_subj,
            commit_body=body,
        ) if (failure_cards and prof.params.get("failure_pattern_targeting_enabled", True)) else (0.0, {})
        score = 3.0 * len(func_files) + 2.0 * min(len(func_hunks), 10) + 2.5 * min(bug_hits, 4) + 2.0 * min(inv_hits, 6) + (4.5 if has_expl else (2.0 if re.search(r"#\d+", ref_blob) else 0.0)) + plug_bonus + fc_bonus - 2.0 * new_pub
        if score < 8.0:
            funnel["reject_new_api_feature"] += 1
            continue

        funnel["static_passed"] += 1
        candidates.append({
            "candidate_id": f"{safe_slug(slug)}__{sha[:10]}", "repo": slug, "local_repo": str(repo_path), "commit_sha": sha, "base_sha": base,
            "commit_date": cdate, "subject": eff_subj, "commit_body": body[:2000], "src_files": func_files, "test_files": sorted(test_py),
            "n_func_files": len(func_files), "n_func_hunks": len(func_hunks), "src_churn": src_c, "effective_churn": effective_churn(src_diff),
            "test_churn": test_c, "new_public_defs": new_pub, "bug_hits": bug_hits, "inv_hits": inv_hits, "has_explicit_issue_ref": has_expl,
            "plugin_meta": plug_meta, "failure_card_meta": fc_meta, "static_score": round(score, 2), "golden_patch": src_diff, "test_patch": test_diff,
        })

    candidates.sort(key=lambda c: (-c["static_score"], c["src_churn"], c["commit_sha"]))
    gh_tok = load_github_token()
    if gh_tok and candidates and _is_github_repo_slug(slug):
        slice_c = candidates[: min(len(candidates), max(12, top_k * 3))]
        def _enrich(c: dict) -> list[dict]:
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
        with cf.ThreadPoolExecutor(max_workers=min(6, len(slice_c))) as ex:
            for c, reps in zip(slice_c, ex.map(_enrich, slice_c)):
                c["linked_independent_issues"] = [r["issue_number"] for r in reps]
                if reps:
                    c.update(
                        prefetched_reports=reps,
                        has_explicit_issue_ref=True,
                        static_score=round(c["static_score"] + 6.0 + min(6.0, 2.0 * (len(reps) - 1)), 2),
                    )
        candidates.sort(key=lambda c: (-c["static_score"], c["src_churn"], c["commit_sha"]))
    return {"repo": slug, "funnel": funnel, "selected_for_exec": candidates[:top_k], "all_static_passed_count": len(candidates)}


extract_lightweight_test_deps = extract_repo_test_deps


def _docker_build(cmd: list[str], log_p: Path, timeout_s: int, use_bk: bool) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "DOCKER_BUILDKIT": "1" if use_bk else "0"},
        )
    except subprocess.TimeoutExpired as exc:
        so = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        se = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log_p.write_text(f"{so}\n[TIMEOUT after {timeout_s}s]\n{se}", encoding="utf-8")
        return False, f"timeout:{timeout_s}s"
    log_p.write_text((proc.stdout or "") + "\n[STDERR]\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        return False, " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-4:])
    return True, "ok"


def build_repo_docker_image(
    repo_slug: str, repo_path: Path, build_log_dir: Path, *,
    base_env_profile: str | None = None, wheelhouse_dir: str | Path | None = None,
    uv_cache_dir: str | Path | None = None, reuse_legacy_v2: bool | None = None,
) -> tuple[str | None, str]:
    """Build or reuse an isolated runner image keyed by `(repo, dep_manifest_hash, base_env_profile)`."""
    env_p = (base_env_profile or BASE_ENV_PROFILE or "minimal").strip()
    extra_deps = extract_lightweight_test_deps(repo_path)
    dep_hash = compute_dep_manifest_hash(repo_path, base_env_profile=env_p, extra_test_deps=extra_deps)
    tag = f"cs-auto-{safe_slug(repo_slug)}:v3-{env_p}-{dep_hash}"
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
        return tag, f"reused_v3_image({env_p}:{dep_hash})"
    allow_leg = reuse_legacy_v2 if reuse_legacy_v2 is not None else (os.environ.get("CS_REUSE_LEGACY_IMAGES", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    ))
    if allow_leg and subprocess.run(
        ["docker", "image", "inspect", leg := f"cs-auto-{safe_slug(repo_slug)}:v2"],
        capture_output=True,
    ).returncode == 0:
        return leg, "reused_legacy_v2_image"

    build_log_dir.mkdir(parents=True, exist_ok=True)
    dep_list = list(dict.fromkeys(resolve_base_env_packages(env_p) + extra_deps))
    wh_src = Path(wheelhouse_dir or WHEELHOUSE_DIR).expanduser() if (wheelhouse_dir or WHEELHOUSE_DIR) else None
    use_wh, use_bk = bool(wh_src and wh_src.is_dir()), docker_buildkit_available()
    uv_src = Path(uv_cache_dir or UV_CACHE_DIR).expanduser() if (uv_cache_dir or UV_CACHE_DIR) else None
    use_uv = bool(use_bk and uv_src and uv_src.is_dir())
    with tempfile.TemporaryDirectory() as tmp:
        td, tar_p = Path(tmp), Path(tmp) / "repo.tar"
        subprocess.run(["git", "-C", str(repo_path), "archive", "--format=tar", "-o", str(tar_p), "HEAD"], check=True)
        (td / "repo").mkdir()
        subprocess.run(["tar", "-xf", str(tar_p), "-C", str(td / "repo")], check=True)
        tar_p.unlink()
        (td / "test_deps.txt").write_text("\n".join(dep_list) + "\n", encoding="utf-8")
        if use_wh and wh_src is not None:
            shutil.copytree(wh_src, td / "wheelhouse")
        (td / "Dockerfile").write_text(
            render_repo_dockerfile(
                base_runner_image=BASE_RUNNER_IMAGE,
                python_bin=CONTAINER_PYTHON_BIN,
                use_wheelhouse=use_wh,
                use_buildkit_cache=use_bk,
                use_uv_cache_context=use_uv,
            ),
            encoding="utf-8",
        )
        cmd = [
            "docker",
            "build",
            "--platform",
            DOCKER_PLATFORM,
            *docker_build_proxy_args(),
            *(["--build-context", f"uv_cache={uv_src.resolve()}"] if use_uv and uv_src else []),
            "-t",
            tag,
            str(td),
        ]
        ok, msg = _docker_build(
            cmd,
            build_log_dir / f"docker_build_{safe_slug(repo_slug)}_{dep_hash}.log",
            int(os.environ.get("CS_DOCKER_BUILD_TIMEOUT_SEC", "300")),
            use_bk,
        )
        if not ok:
            return None, (f"docker_build_{msg}" if msg.startswith("timeout:") else f"docker_build_failed: {msg}")
    return tag, f"built_fresh({env_p}:{dep_hash}, deps={len(dep_list)}, wheelhouse={use_wh})"


def _collect_local_repo_top_modules(repo_path: Path, slug: str = "") -> set[str]:
    mods = {slug.split("/")[-1].lower(), slug.split("/")[-1].lower().replace("-", "_")} if slug else set()
    for base in (repo_path, repo_path / "src", repo_path / "lib"):
        if base.is_dir():
            mods.update(c.stem.lower() if c.is_file() else c.name.lower() for c in base.iterdir() if (c.is_dir() and (c / "__init__.py").exists()) or (c.is_file() and c.suffix == ".py" and c.stem != "setup"))
    return mods


def extract_missing_modules_from_probe(tail: str, *, local_repo_modules: set[str] | None = None) -> list[str]:
    """Parse ModuleNotFoundError names from probe output, skipping local test helpers and heavy deps."""
    if not tail:
        return []
    local_set, pkgs, seen = {m.lower() for m in (local_repo_modules or set())}, [], set()
    for mod in re.findall(r"ModuleNotFoundError:\s*No module named ['\"]([A-Za-z0-9_.-]+)['\"]", tail):
        if not (parts := [p.strip() for p in mod.split(".") if p.strip()]):
            continue
        d2, top, low = (".".join(parts[:2]) if len(parts) >= 2 else ""), parts[0], parts[0].lower()
        if low.startswith("test_") or low.endswith("_test") or low in (
            "conftest",
            "tests",
            "test",
            "utest",
        ) or low in FORBIDDEN_PATCH_DEPS or (low in local_set and d2 not in IMPORT_TO_PYPI):
            continue
        pkg = IMPORT_TO_PYPI.get(d2, IMPORT_TO_PYPI.get(top, top))
        if pkg.lower() not in seen:
            seen.add(pkg.lower())
            pkgs.append(pkg)
    return pkgs[:4]


def patch_repo_image_once(
    base_img: str, repo_slug: str, missing_pkgs: list[str], build_log_dir: Path, *,
    attempts_used: int = 0, max_retries: int = MAX_REPO_IMAGE_DEP_RETRIES,
) -> tuple[str | None, str, int]:
    """Hard-capped single-repo dependency patcher (`max_retries` stop-loss)."""
    if attempts_used >= max_retries:
        return None, f"repo_image_dep_retry_budget_exhausted:{attempts_used}/{max_retries}", attempts_used
    if not missing_pkgs:
        return None, "no_safe_missing_deps_detected", attempts_used
    att = attempts_used + 1
    tag = f"{base_img}-dep{att}" if ":" in base_img else f"cs-auto-{safe_slug(repo_slug)}:v3-dep{att}"
    build_log_dir.mkdir(parents=True, exist_ok=True)
    pip_bin = str(PurePosixPath(CONTAINER_PYTHON_BIN).with_name("pip"))
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "extra_deps.txt").write_text("\n".join(missing_pkgs) + "\n", encoding="utf-8", newline="\n")
        (td / "Dockerfile").write_text(
            f'FROM {base_img}\nUSER root\nCOPY extra_deps.txt /tmp/extra_deps.txt\n'
            f'RUN if command -v uv >/dev/null 2>&1; then uv pip install --python "{CONTAINER_PYTHON_BIN}" -r /tmp/extra_deps.txt; else "{pip_bin}" install --no-cache-dir -r /tmp/extra_deps.txt; fi && rm -f /tmp/extra_deps.txt\nUSER runner\n',
            encoding="utf-8", newline="\n",
        )
        ok, msg = _docker_build(
            ["docker", "build", "--platform", DOCKER_PLATFORM, *docker_build_proxy_args(), "-t", tag, str(td)],
            build_log_dir / f"docker_dep_patch_{safe_slug(repo_slug)}_{att}.log", 150, docker_buildkit_available(),
        )
        if not ok:
            return None, f"dep_patch_{att}_failed:{msg}", att
    return tag, f"patched_dep_{att}:{'+'.join(missing_pkgs)}", att


_STAGE1_PROBE_SCRIPT = r"""
import json, os, re, subprocess, sys, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path
cfg = json.load(sys.stdin)
src, base, tpatch, tfiles, patches = "/host_repo", cfg["base_sha"], cfg["test_patch"], cfg["test_files"], cfg["patches"]
ab_meta, to_s, sflags = cfg.get("ab_meta", {}), int(cfg.get("timeout", 45)), list(cfg.get("pytest_safe_flags") or ["--disable-socket", "--allow-unix-socket", "-W", "ignore", "-o", "addopts=", "-o", "filterwarnings=default", "-p", "no:cacheprovider"])
root = Path("/tmp/probe_repo"); root.mkdir(parents=True, exist_ok=True); os.chdir(root)
with tempfile.TemporaryFile() as f:
    subprocess.run(["git", "-c", f"safe.directory={src}", "-C", src, "archive", base], check=True, stdout=f)
    f.seek(0); subprocess.run(["tar", "-xf", "-"], check=True, stdin=f)
for a in (("init", "-q"), ("add", "-f", "."), ("-c", "user.name=Probe", "-c", "user.email=p@local", "commit", "--allow-empty", "-qm", "base")):
    subprocess.run(["git", *a], check=True)
pp = [str(p) for rel in (cfg.get("pythonpath_rel") or ["src", "lib", ".", "utest", "tests", "test"]) if (p := (root if rel in ("", ".") else root / rel)).exists()]
_STD = getattr(sys, "stdlib_module_names", set()) | {"types","typing","io","re","json","os","sys","logging","email","http","enum","abc","copy","math","time","string","random","pathlib","inspect","collections","ast","unittest","pytest","pluggy"}
for tf in tfiles:
    par = (root / tf).parent
    if not par.exists() or str(par) in pp or par.name in _STD: continue
    rp = {x.lower() for x in Path(tf).parts[:-1]}
    in_t = bool(rp & {"utest","tests","test","testing","unittests"}) or any(x.endswith(("_test","_tests")) for x in rp)
    if not any((c.stem if c.is_file() else c.name) in _STD for c in par.iterdir() if (c.is_file() and c.suffix == ".py") or (c.is_dir() and (c / "__init__.py").exists())) and (not (par / "__init__.py").exists() or in_t):
        pp.append(str(par))
pdir = Path("/tmp/probe_plug"); pdir.mkdir(exist_ok=True)
(pdir / "cs_plug.py").write_text("def pytest_collection_modifyitems(items):\n for i in items: i.user_properties.append(('cs_nodeid', i.nodeid))\n", encoding="utf-8")
os.environ["PYTHONPATH"] = os.pathsep.join([str(pdir), *dict.fromkeys(pp)]); os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
_DRE = re.compile(r"(ModuleNotFoundError|ImportError|INTERNALERROR|ERROR collecting|SyntaxError|No module named|cannot import name)")
def _apply(d): return (not d.strip()) or subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=(d.rstrip("\n") + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
def _eval(nm, d, tgts, ke=None):
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL); subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    ok_t = _apply(tpatch); ok_s = _apply(d) if ok_t else False
    if not (ok_t and ok_s): return {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": f"apply_failed test={ok_t} src={ok_s}"}
    xp = Path(f"/tmp/res_{nm}.xml"); xp.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "pytest", "-p", "cs_plug", *sflags, f"--junitxml={xp}", *(["-k", ke] if ke else []), *([f for f in tgts if (root / f).exists()] if nm in ("nop", "golden") else tgts)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, timeout=to_s, capture_output=True, text=True); rc = p.returncode; comb = (p.stdout or "") + ("\n" + p.stderr if p.stderr else "")
        diag = list(dict.fromkeys(s for ln in comb.splitlines() if (s := ln.strip()) and _DRE.search(s)))[:8]
        tail = (comb.strip()[-300:] + "\nDIAG: " + " | ".join(diag)[:900]).strip() if diag else comb.strip()[-600:]
    except subprocess.TimeoutExpired: rc, tail = 124, f"TIMEOUT after {to_s}s"
    tests = {}
    if xp.exists():
        try:
            for tc in ET.parse(str(xp)).iter("testcase"):
                pr = tc.find("./properties/property[@name='cs_nodeid']")
                nid = pr.get("value") if pr is not None else (tc.get("classname", "") + "::" + tc.get("name", ""))
                tests[nid] = next((lb for tg, lb in (("error", "ERROR"), ("failure", "FAIL"), ("skipped", "SKIP")) if tc.find(tg) is not None), "PASS")
        except Exception as exc: tail += f"\nXML_PARSE_ERR:{exc}"
    return {"applied": True, "rc": rc, "elapsed": round(time.time() - t0, 2), "tests": tests, "tail": tail}
ke = " or ".join(cfg.get("touched_test_funcs") or []) or None
res = {nm: _eval(nm, patches[nm], tfiles, ke=ke) for nm in ("nop", "golden")}
f2p = sorted(k for k, v in res["nop"]["tests"].items() if v in ("FAIL", "ERROR") and res["golden"]["tests"].get(k) == "PASS")
gbad = sorted(k for k, v in res["golden"]["tests"].items() if v in ("FAIL", "ERROR"))
if len(f2p) >= int(cfg.get("min_f2p", 2)) and not gbad:
    others = [k for k in patches if k not in ("nop", "golden")]
    fks, hks, unobs = [k for k in others if ab_meta.get(k, {}).get("kind") != "revert_hunk"], [k for k in others if ab_meta.get(k, {}).get("kind") == "revert_hunk"], set()
    for nm in fks:
        r = res[nm] = _eval(nm, patches[nm], f2p)
        if ab_meta.get(nm, {}).get("kind") == "revert_file" and r["applied"] and r["rc"] == 0 and all(r["tests"].get(t) == "PASS" for t in f2p): unobs.add(ab_meta[nm].get("file"))
    for nm in hks:
        if len(hks) <= 16 or ab_meta.get(nm, {}).get("file") not in unobs: res[nm] = _eval(nm, patches[nm], f2p)
print(json.dumps({"f2p": f2p, "gold_bad": gbad, "results": res}))
"""


def run_stage1_probe_container(
    docker_image: str, local_repo: Path | str, payload: dict[str, Any], *, timeout_sec: int = 300, name_prefix: str = "rf-s1-probe"
) -> dict[str, Any]:
    """Execute `_STAGE1_PROBE_SCRIPT` inside a hardened offline container via `_container_runner`."""
    return run_python_in_container(
        docker_image, script=_STAGE1_PROBE_SCRIPT, payload={**payload, "pytest_safe_flags": list(PYTEST_SAFE_FLAGS)},
        timeout_sec=timeout_sec, name_prefix=name_prefix, mounts=[f"{Path(local_repo).resolve()}:/host_repo:ro"],
    )


def _analyze_ablation_matrix(
    res: dict[str, dict],
    ab_meta: dict[str, dict],
    f2p: list[str],
) -> tuple[dict[str, dict], dict[str, Any], set[frozenset]]:
    """Shared ablation sensitivity analyzer used by both single-PR and cluster Stage 1B probes."""
    ab_summary, buckets, sigs = {}, {"files": [], "hunks": [], "members": [], "only_file": [], "only_member": {}}, set()
    for key, info in ab_meta.items():
        if not (r := res.get(key)) or not r.get("applied"):
            continue
        failed, passed, kind = sorted(t for t in f2p if r["tests"].get(t) != "PASS"), sorted(t for t in f2p if r["tests"].get(t) == "PASS"), info["kind"]
        ab_summary[key] = {
            "kind": kind,
            "target": info.get("file") or info.get("hunk") or f"member_{info.get('member_idx')}",
            "failed_f2p_count": len(failed),
            "passed_f2p_count": len(passed),
            "failed_f2p": failed,
        }
        if kind == "revert_file" and failed:
            buckets["files"].append(info["file"])
            sigs.add(frozenset(failed))
        elif kind == "revert_hunk" and failed:
            buckets["hunks"].append(info["hunk"])
            sigs.add(frozenset(failed))
        elif kind == "revert_member" and failed:
            buckets["members"].append(info["member_idx"])
            sigs.add(frozenset(failed))
        elif kind == "only_file" and passed and failed:
            buckets["only_file"].append((key, info["file"], passed, failed))
        elif kind == "only_member":
            buckets["only_member"][info["member_idx"]] = {"passed": passed, "failed": failed}
    return ab_summary, buckets, sigs


def build_ablation_patches(golden_patch: str, max_hunk_reverts: int = 48) -> tuple[dict[str, str], dict[str, dict]]:
    """Build nop/golden/revert_file/only_file/round-robin revert_hunk ablation patches."""
    parsed = parse_unified_diff_hunks(golden_patch)
    all_ids, patches, meta = {h["id"] for f in parsed for h in f["hunks"]}, {"nop": "", "golden": golden_patch}, {}
    for idx, fn in enumerate(sorted({h["file"] for f in parsed for h in f["hunks"] if h["is_functional"]})):
        patches[f"revert_file_{idx}"], meta[f"revert_file_{idx}"] = build_subset_patch(parsed, {h["id"] for f in parsed for h in f["hunks"] if f["file"] != fn}), {"kind": "revert_file", "file": fn}
        patches[f"only_file_{idx}"], meta[f"only_file_{idx}"] = build_subset_patch(parsed, {h["id"] for f in parsed for h in f["hunks"] if f["file"] == fn}), {"kind": "only_file", "file": fn}
    per_file, selected, ridx = [fh for f in parsed if (fh := [h for h in f["hunks"] if h["is_functional"]])], [], 0
    while len(selected) < max_hunk_reverts and (added := [fh[ridx] for fh in per_file if ridx < len(fh)]):
        selected.extend(added[: max_hunk_reverts - len(selected)])
        ridx += 1
    for h in selected:
        rname = f"revert_{h['id']}"
        patches[f"hunk_{rname}"], meta[f"hunk_{rname}"] = build_subset_patch(parsed, all_ids - {h["id"]}), {
            "kind": "revert_hunk",
            "hunk": rname,
            "file": h["file"],
        }
    return patches, meta


def probe_candidate_in_docker(
    cand: dict,
    docker_image: str,
    per_run_timeout: int = 45,
    *,
    profile: ExperienceProfile | None = None,
) -> dict:
    t0, (patches, ab_meta) = time.time(), build_ablation_patches(cand["golden_patch"])
    exec_spec = detect_repo_execution_spec(Path(cand["local_repo"])) if cand.get("local_repo") else {"pythonpath_rel": [
        "src",
        "lib",
        ".",
        "utest",
        "tests",
        "test",
    ]}
    p_params = profile.params if profile is not None else {}
    min_f2p_req = int(p_params.get("stage1_min_f2p", 2))
    out: dict[str, Any] = {
        "candidate_id": cand["candidate_id"], "repo": cand["repo"], "commit_sha": cand["commit_sha"], "base_sha": cand["base_sha"],
        "subject": cand["subject"], "docker_image": docker_image, "status": "REJECT", "reject_reason": None, "f2p_tests": [],
        "observable_files": [], "observable_hunks": [], "unique_fail_signatures": 0, "surface_candidate": None, "ablation_summary": {}, "elapsed_sec": 0.0,
    }
    def _done(reason: str | None = None, status: str = "REJECT") -> dict:
        out.update(status=status, reject_reason=reason, elapsed_sec=round(time.time() - t0, 2))
        return out
    try:
        data = run_stage1_probe_container(
            docker_image, cand["local_repo"],
            {
                "base_sha": cand["base_sha"],
                "test_patch": cand["test_patch"],
                "test_files": cand["test_files"],
                "patches": patches,
                "ab_meta": ab_meta,
                "timeout": per_run_timeout,
                "pythonpath_rel": exec_spec.get("pythonpath_rel"),
                "min_f2p": min_f2p_req,
            },
            timeout_sec=min(600, max(300, 120 + 10 * len(patches))),
        )
    except subprocess.TimeoutExpired:
        return _done("docker_probe_timeout")
    except RuntimeError as exc:
        return _done(f"docker_probe_error:{str(exc)[-250:]}")
    except Exception as exc:
        return _done(f"probe_json_error:{exc}")
    res, f2p, gold_bad = data["results"], data["f2p"], data["gold_bad"]
    out.update(f2p_tests=f2p, nop_rc=res["nop"]["rc"], golden_rc=res["golden"]["rc"], golden_elapsed=res["golden"]["elapsed"])
    if not res["nop"]["applied"] or not res["golden"]["applied"]:
        return _done("patch_apply_failed")
    if len(f2p) < min_f2p_req:
        return _done(f"too_few_f2p_tests:{len(f2p)} (nop_rc={res['nop']['rc']}, gold_rc={res['golden']['rc']}, tail={res['nop']['tail'][-160:]})")
    if gold_bad:
        return _done(f"golden_not_all_pass:{len(gold_bad)}_failed")

    ab_summary, b, sigs = _analyze_ablation_matrix(res, ab_meta, f2p)
    out.update(
        observable_files=sorted(set(b["files"])),
        observable_hunks=sorted(set(b["hunks"])),
        unique_fail_signatures=len(sigs),
        ablation_summary=ab_summary,
    )
    if b["only_file"]:
        k, fn, fixed, resid = sorted(b["only_file"], key=lambda x: (-len(x[3]), len(x[2])))[0]
        out["surface_candidate"] = {"key": k, "file": fn, "patch": patches[k], "fixed_tests": fixed, "residual_failed_tests": resid}
    else:
        for k, info in ab_meta.items():
            if info["kind"] == "revert_file" and ab_summary.get(k, {}).get("failed_f2p_count", 0) >= 1:
                ff = ab_summary[k]["failed_f2p"]
                out["surface_candidate"] = {
                    "key": k,
                    "file": info["file"],
                    "patch": patches[k],
                    "fixed_tests": [t for t in f2p if t not in ff],
                    "residual_failed_tests": ff,
                }
                break

    min_of = int(p_params.get("stage1_min_obs_files", 3 if cand.get("n_func_files", 0) >= 3 else 2))
    min_oh = int(p_params.get("stage1_min_obs_hunks", 3 if cand.get("n_func_hunks", 0) >= 5 else 2))
    min_sg = 1 if (min_f2p_req == 1 and len(f2p) == 1) else int(p_params.get("stage1_min_unique_sigs", 2))
    if len(out["observable_files"]) < min_of:
        return _done(f"too_few_observable_files:{len(out['observable_files'])}<{min_of}")
    if len(out["observable_hunks"]) < min_oh:
        return _done(f"too_few_observable_hunks:{len(out['observable_hunks'])}<{min_oh}")
    if out["unique_fail_signatures"] < min_sg:
        return _done(f"monolithic_fail_signature:{out['unique_fail_signatures']}")
    if out["surface_candidate"] is None:
        return _done("no_partial_fix_trap_found")
    return _done(None, status="PASS_STAGE1")


def _stage1_summary(static_reports: list, docker_builds: dict, exec_results: list, passed_candidates: list) -> dict:
    return {
        "stage": "stage1_mine_and_sensitivity",
        "generated_at": utc_now(),
        "static_reports": static_reports,
        "docker_builds": docker_builds,
        "probed_count": len(exec_results),
        "passed_stage1_count": len(passed_candidates),
        "exec_results": exec_results,
    }


def _rej_exec(c: dict, slug: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "candidate_id": c["candidate_id"],
        "repo": slug,
        "commit_sha": c["commit_sha"],
        "subject": c["subject"],
        "status": "REJECT",
        "reject_reason": reason,
        **extra,
    }


def run_stage1(
    run_dir: Path, max_commits: int = 300, top_per_repo: int = 4, max_repos_exec: int = 5,
    only_repo: str | None = None, cand_offset: int = 0, cluster_mode: bool = False,
    cluster_size: int = 2, anchor_sha: str | None = None, mining_mode: str = "deep_single",
    profile: ExperienceProfile | None = None, failure_cards_paths: list[Path | str] | None = None,
) -> dict:
    from stage1_cluster_synth import mine_repo_pr_clusters_static, probe_cluster_in_docker

    prof, cards = profile or load_profile("code_sense"), load_failure_cards(failure_cards_paths)
    if cluster_mode and mining_mode == "deep_single":
        mining_mode = "cluster"
    passed_repos = [r for r in json.loads((run_dir / "stage0_report.json").read_text(encoding="utf-8"))["repos"] if r["status"] == "PASS" and (not only_repo or r["repo"] == only_repo)]
    static_reports, by_repo = [], {}
    prev_arch = collect_previously_archived_commits(run_dir.parent, current_run_dir=run_dir)
    for r in passed_repos:
        if mining_mode == "cluster":
            sr = mine_repo_pr_clusters_static(
                r,
                max_commits=max_commits,
                cluster_size=cluster_size,
                max_clusters=cand_offset + top_per_repo,
                anchor_sha=anchor_sha,
            )
        else:
            sr = mine_repo_commits_static(
                r, max_commits=max_commits, top_k=cand_offset + top_per_repo,
                min_func_files=int(prof.params.get("stage1a_min_func_files", STAGE1A_DEFAULTS["min_func_files"])),
                min_func_hunks=int(prof.params.get("stage1a_min_func_hunks", STAGE1A_DEFAULTS["min_func_hunks"])),
                profile=prof, anchor_sha=anchor_sha, skip_commits={sha for rl, sha in prev_arch if rl == r["repo"].lower()}, failure_cards=cards,
            )
            if mining_mode == "hybrid" and not sr["selected_for_exec"]:
                sr = mine_repo_pr_clusters_static(
                    r,
                    max_commits=max_commits,
                    cluster_size=cluster_size,
                    max_clusters=cand_offset + top_per_repo,
                    anchor_sha=anchor_sha,
                )
        sliced = sr["selected_for_exec"][cand_offset : cand_offset + top_per_repo]
        static_reports.append({"repo": r["repo"], "funnel": sr["funnel"], "selected_count": len(sliced)})
        by_repo.setdefault(r["repo"], []).extend(sliced)
        print(
            f"[STAGE1A:{prof.name}] {r['repo']} scanned={sr['funnel']['commits_scanned']} passed={sr['all_static_passed_count']} queued={len(sliced)}",
            flush=True,
        )

    exec_results, docker_builds, passed_candidates, repos_tried = [], {}, [], 0
    pre_hard = bool(prof.params.get("issue_diff_precheck_enabled", True) and prof.params.get("issue_diff_precheck_hard_gate", False))
    pre_ask = (
        (lambda sp, up: call_llm_unified(sp, up, base_url=ep["base_url"], api_key=ep["api_key"], model=ep["model"], api_mode=ep["api_mode"], thinking_budget=ep["thinking_budget"], max_tokens=1024, timeout=60, bypass_proxy=ep["bypass_proxy"])[0])
        if (pre_hard and (ep := resolve_role_endpoint("precheck")).get("api_key")) else None
    )
    suffix = f"_{safe_slug(only_repo)}_{cand_offset}" if (only_repo and cand_offset) else (f"_{safe_slug(only_repo)}" if only_repo else "")

    for r in passed_repos:
        slug, raw_cands = r["repo"], by_repo.get(r["repo"], [])
        if not raw_cands or repos_tried >= max_repos_exec:
            continue
        cands = []
        for c in raw_cands:
            if pre_hard:
                ok_p, pv = precheck_candidate_before_docker(c, prof, llm_ask=pre_ask)
                if not ok_p:
                    exec_results.append(_rej_exec(
                        c,
                        slug,
                        f"stage1a5_issue_diff_mismatch:{pv.get('mismatch_type')}({str(pv.get('reason') or '')[:100]})",
                        issue_diff_precheck=pv,
                        f2p_tests=[],
                        observable_files=[],
                        observable_hunks=[],
                        unique_fail_signatures=0,
                        elapsed_sec=pv.get("elapsed_sec", 0.0),
                    ))
                    continue
            cands.append(c)
        if not cands:
            continue

        repos_tried += 1
        t_build0 = time.monotonic()
        img, note = build_repo_docker_image(
            slug,
            Path(r["local_path"]),
            run_dir / "logs",
            base_env_profile=str(prof.params.get("base_env_profile", BASE_ENV_PROFILE)),
        )
        dep_att, stop_loss = 0, False
        docker_builds[slug] = {
            "image": img,
            "note": note,
            "build_elapsed_sec": round(time.monotonic() - t_build0, 2),
            "dep_repair_attempts": 0,
            "max_dep_retries": MAX_REPO_IMAGE_DEP_RETRIES,
            "stop_loss_triggered": False,
        }
        if not img:
            exec_results.extend(_rej_exec(c, slug, f"repo_docker_build_failed:{note[:120]}") for c in cands)
            continue

        for c in cands:
            if stop_loss:
                exec_results.append(_rej_exec(c, slug, f"repo_image_stop_loss_after_{MAX_REPO_IMAGE_DEP_RETRIES}_dep_retry"))
                continue
            probe = lambda im: probe_cluster_in_docker(c, im) if c.get("is_cluster") else probe_candidate_in_docker(c, im, profile=prof)
            res = probe(img)
            if res["status"] != "PASS_STAGE1" and "ModuleNotFoundError" in str(res.get("reject_reason") or ""):
                missing = extract_missing_modules_from_probe(
                    str(res.get("reject_reason") or ""),
                    local_repo_modules=_collect_local_repo_top_modules(Path(c["local_repo"]), slug),
                )
                if dep_att < MAX_REPO_IMAGE_DEP_RETRIES and missing:
                    t_patch0 = time.monotonic()
                    p_img, pnote, dep_att = patch_repo_image_once(
                        img,
                        slug,
                        missing,
                        run_dir / "logs",
                        attempts_used=dep_att,
                        max_retries=MAX_REPO_IMAGE_DEP_RETRIES,
                    )
                    docker_builds[slug].update(
                        dep_repair_attempts=dep_att,
                        dep_patch_note=pnote,
                        dep_patch_elapsed_sec=round(time.monotonic() - t_patch0, 2),
                    )
                    if p_img:
                        img = docker_builds[slug]["image"] = p_img
                        res = probe(img)
                    if not p_img or (res["status"] != "PASS_STAGE1" and "ModuleNotFoundError" in str(res.get("reject_reason") or "")):
                        stop_loss = docker_builds[slug]["stop_loss_triggered"] = True
                        res["reject_reason"] = f"repo_image_stop_loss_after_{MAX_REPO_IMAGE_DEP_RETRIES}_dep_retry:{res.get('reject_reason') if p_img else pnote}"
                elif dep_att >= MAX_REPO_IMAGE_DEP_RETRIES:
                    stop_loss = docker_builds[slug]["stop_loss_triggered"] = True
            exec_results.append(res)
            print(
                f"  [PROBE] {c['candidate_id']} -> {res['status']} | f2p={len(res['f2p_tests'])} | {res.get('reject_reason') or 'OK'} ({res['elapsed_sec']}s)",
                flush=True,
            )
            if res["status"] == "PASS_STAGE1":
                passed_candidates.append({**c, **res})
            write_json(
                run_dir / f"stage1_report{suffix}.json",
                _stage1_summary(static_reports, docker_builds, exec_results, passed_candidates),
            )
            write_json(run_dir / f"stage1_passed_candidates{suffix}.json", passed_candidates)

    summary = _stage1_summary(static_reports, docker_builds, exec_results, passed_candidates)
    write_json(run_dir / f"stage1_report{suffix}.json", summary)
    write_json(run_dir / f"stage1_passed_candidates{suffix}.json", passed_candidates)
    return summary


def merge_stage1_parts(run_dir: Path) -> dict:
    static_r, builds, exec_by_id, pass_by_id = {}, {}, {}, {}
    for p in sorted(run_dir.glob("stage1_report_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for sr in d.get("static_reports", []):
            static_r[sr["repo"]] = sr
        builds.update(d.get("docker_builds", {}))
        for er in d.get("exec_results", []):
            exec_by_id[er["candidate_id"]] = er
        if (cp := run_dir / p.name.replace("stage1_report_", "stage1_passed_candidates_")).exists():
            for c in json.loads(cp.read_text(encoding="utf-8")):
                pass_by_id[c["candidate_id"]] = c
    summary = _stage1_summary(list(static_r.values()), builds, list(exec_by_id.values()), list(pass_by_id.values()))
    write_json(run_dir / "stage1_report.json", summary)
    write_json(run_dir / "stage1_passed_candidates.json", list(pass_by_id.values()))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    for name, kw in (
        ("--run-dir", {"required": True}), ("--max-commits", {"type": int, "default": 600}), ("--top-per-repo", {"type": int, "default": 4}),
        ("--max-repos-exec", {"type": int, "default": 5}), ("--only-repo", {"default": None}), ("--offset", {"type": int, "default": 0}),
        ("--cluster", {"action": "store_true"}), (
            "--mining-mode",
            {"choices": ("deep_single", "cluster", "hybrid"), "default": "deep_single"},
        ),
        ("--cluster-size", {"type": int, "default": 2}), ("--anchor-sha", {"default": None}), ("--profile", {"default": "code_sense"}),
        ("--enable-plugin", {"action": "append", "default": []}), ("--disable-plugin", {"action": "append", "default": []}),
        ("--github-token-file", {"default": None}), (
            "--failure-cards",
            {"action": "append", "default": [], "help": "JSON/JSONL failure-pattern cards for targeted Stage 1A mining"},
        ),
        ("--merge", {"action": "store_true"}),
    ):
        ap.add_argument(name, **kw)
    a = ap.parse_args()
    if a.github_token_file:
        os.environ["CS_GITHUB_TOKEN_FILE"] = a.github_token_file
    if a.merge:
        merge_stage1_parts(Path(a.run_dir))
    else:
        run_stage1(
            Path(a.run_dir), max_commits=a.max_commits, top_per_repo=a.top_per_repo, max_repos_exec=a.max_repos_exec,
            only_repo=a.only_repo, cand_offset=a.offset, cluster_mode=a.cluster, cluster_size=a.cluster_size, anchor_sha=a.anchor_sha,
            mining_mode=a.mining_mode, profile=load_profile(a.profile, enable_plugins=a.enable_plugin, disable_plugins=a.disable_plugin),
            failure_cards_paths=a.failure_cards or None,
        )


if __name__ == "__main__":
    main()
