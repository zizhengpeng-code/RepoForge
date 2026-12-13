#!/usr/bin/env python3
"""Zero-LLM Automated PR-Cluster Synthesizer & Causal Independence Prober for Stage 1.

Given a repository, discovers cohesive 2-3 PR bugfix clusters sharing subsystems/files,
materializes a leak-free synthetic baseline commit (all member source fixes AND member
regression tests removed) under refs/cs_clusters/<cluster_id>, and verifies in offline
Docker that every member PR is independently broken on baseline and independently required.
"""
from __future__ import annotations

import ast
from strict_contract import cluster_ok, effective_churn, independent
import itertools
import json
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from config import CONTAINER_PYTHON_BIN, DOCKER_PLATFORM, ensure_comp_ut_on_path, safe_slug, utc_now

ensure_comp_ut_on_path()
from hunk_ablation import build_subset_patch, parse_unified_diff_hunks  # noqa: E402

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

DOMAIN_SIGNAL_RE = re.compile(
    r"(?i)\b(dto|di|dependency|dependencies|openapi|schema|handler|handlers|route|router|routing|middleware|plugin|plugins|pydantic|msgspec|dataclass|cache|caching|ref|refs|registry|serializ\w*|deserializ\w*|pickle|state|graph|dag|cycle|copy|clone|async|sync|merge|prune|inherit\w*|subclass|resolv\w*|normaliz\w*|parse|encode|decode|scope|context|lifecycle|cleanup|rollback|lock|transaction|dispatch|propagate|filter|slice|align|union|generic|directive|storage|trial|study|solver|override|return_dto|body|request|response|cookie|session|multipart|upload|websocket|channel|channels|store|stores)\b"
)


ISSUE_REF_RE = re.compile(r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?)\s*:?\s*#(\d+)")

_ISSUE_KIND_CACHE: dict[tuple[str, int], bool] = {}


def _is_independent_github_issue(repo_slug: str, issue_num: int) -> bool:
    """Verify via GitHub HEAD redirect (0 REST API quota) that #N is an Issue, not a Pull Request."""
    key = (repo_slug.lower(), int(issue_num))
    if key in _ISSUE_KIND_CACHE:
        return _ISSUE_KIND_CACHE[key]
    url = f"https://github.com/{repo_slug}/issues/{int(issue_num)}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cs-auto-pipeline"})
    ok = False
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            final_url = r.geturl()
            ok = (r.status == 200) and ("/issues/" in final_url) and ("/pull/" not in final_url)
    except urllib.error.HTTPError:
        ok = False
    except Exception:
        ok = False
    _ISSUE_KIND_CACHE[key] = ok
    return ok


def _extract_issue_refs(body: str) -> list[int]:
    return [int(n) for n in dict.fromkeys(ISSUE_REF_RE.findall(body or ""))]


def _is_test_path(path: str) -> bool:
    p = Path(path)
    parts = {x.lower() for x in p.parts}
    name = p.name.lower()
    return (
        bool(parts & {"tests", "test", "testing", "test_cases", "unittests", "utest"})
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name in {"conftest.py", "tests.py"}
    )


def _is_non_code(path: str) -> bool:
    parts = {x.lower() for x in Path(path).parts}
    return bool(parts & {"docs", "doc", "examples", "benchmarks", "scripts", "tools", ".github", "vendor", "_vendor", "e2e", "e2e_playwright", "atest"})


def _git(repo: Path, *args: str, input_bytes: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def _git_out(repo: Path, *args: str) -> str:
    return _git(repo, *args).stdout.decode("utf-8", errors="replace")


def _extract_subsystems(src_files: list[str]) -> set[str]:
    subs = set()
    for f in src_files:
        parts = Path(f).parts
        if len(parts) >= 3 and parts[0] in ("src", "lib"):
            subs.add(parts[2])
        elif len(parts) >= 2:
            subs.add(parts[1])
        else:
            subs.add(parts[0])
    return subs


def _extract_domain_tokens(subject: str, body: str, src_files: list[str], test_files: list[str]) -> set[str]:
    toks = set()
    m = re.match(r"^[a-z]+\(([^)]+)\)", subject.strip(), re.I)
    if m:
        for piece in re.split(r"[/,\s_-]+", m.group(1).lower()):
            if len(piece) >= 2:
                toks.add(piece)
    blob = subject + "\n" + body[:400] + "\n" + " ".join(src_files + test_files)
    for hit in DOMAIN_SIGNAL_RE.finditer(blob):
        w = hit.group(0).lower().rstrip("s")
        if len(w) >= 2:
            toks.add(w)
    # Normalize common aliases
    if "dependencie" in toks:
        toks.add("dependency")
    return toks


def extract_added_test_funcs(test_diff: str) -> list[str]:
    names = []
    for ln in test_diff.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            m = re.match(r"^\+\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", ln)
            if m and m.group(1) not in names:
                names.append(m.group(1))
    return names


def extract_touched_test_funcs(test_diff: str) -> list[str]:
    names = []
    for ln in test_diff.splitlines():
        m = re.match(r"^[+ ]?\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", ln)
        if m and m.group(1) not in names:
            names.append(m.group(1))
        m2 = re.match(r"^@@.*@@.*\bdef\s+(test_[A-Za-z0-9_]+)\s*\(", ln)
        if m2 and m2.group(1) not in names:
            names.append(m2.group(1))
    return names


def _count_new_public_defs(diff_text: str) -> int:
    cnt = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            m = re.match(r"^\+\s*(?:async\s+)?(?:def|class)\s+([A-Za-z][A-Za-z0-9_]*)", ln)
            if m and not m.group(1).startswith("_"):
                cnt += 1
    return cnt


def _count_new_exceptions(diff_text: str) -> int:
    cnt = 0
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            if re.match(r"^\+\s*class\s+\w+(?:Error|Exception)\b", ln):
                cnt += 1
    return cnt


def collect_fix_commits_for_clustering(repo_rec: dict, max_commits: int = 350, require_issue_ref: bool = True) -> list[dict]:
    repo_path = Path(repo_rec["local_path"])
    raw_log = _git_out(
        repo_path,
        "log",
        "--first-parent",
        f"-n{max_commits}",
        "--format=%H%x1f%P%x1f%ad%x1f%s%x1f%B%x1e",
        "--date=short",
    )
    pool = []
    for idx, rec_txt in enumerate(raw_log.split("\x1e")):
        rec_txt = rec_txt.strip("\n")
        if "\x1f" not in rec_txt:
            continue
        parts = rec_txt.split("\x1f", 4)
        if len(parts) < 5:
            continue
        sha, parents_str, cdate, subject, body = parts[0], parts[1], parts[2], parts[3], parts[4].strip()
        parents = parents_str.split()
        if not parents:
            continue
        base = parents[0]

        if subject.startswith(("Merge pull request #", "Merge branch")):
            non_empty = [x.strip() for x in body.splitlines() if x.strip()]
            eff_subj = non_empty[1] if len(non_empty) >= 2 else subject
        else:
            eff_subj = subject

        # Fast-reject commits without issue refs BEFORE running any git diff subprocesses
        issue_refs = _extract_issue_refs(body)
        if require_issue_ref and not issue_refs:
            continue

        # Skip breaking-change commits and non-bugfix noise
        if re.match(r"^[a-z]+(?:\([^)]+\))?!:", eff_subj.strip(), re.I):
            continue
        if EXCLUDE_SUBJECT_RE.search(eff_subj) or EXCLUDE_SUBJECT_RE.search(subject):
            continue
        if re.search(r'(?i)CVE-|GHSA-|vulnerab|security|exploit|injection|traversal|privilege|malicious|untrusted|denial.of.service|XSS|SSRF|bypass', body):
            continue
        if FEATURE_PENALTY_RE.search(eff_subj):
            continue
        bug_hits = len(set(m.group(0).lower() for m in BUGFIX_SIGNAL_RE.finditer(eff_subj + "\n" + body[:400])))
        if bug_hits == 0:
            continue

        numstat = _git_out(repo_path, "diff", "--numstat", "--no-renames", base, sha)
        src_py, test_py = [], []
        src_churn, test_churn = 0, 0
        has_non_py = False
        for nln in numstat.splitlines():
            cols = nln.split("\t")
            if len(cols) != 3 or cols[0] == "-" or cols[1] == "-":
                continue
            churn = int(cols[0]) + int(cols[1])
            fp = cols[2]
            if not fp.endswith(".py"):
                if Path(fp).suffix in {".c", ".cpp", ".h", ".rs", ".js", ".ts", ".pyx"}:
                    has_non_py = True
                continue
            if _is_non_code(fp):
                continue
            if _is_test_path(fp):
                test_py.append(fp)
                test_churn += churn
            else:
                src_py.append(fp)
                src_churn += churn

        if has_non_py or not (1 <= len(src_py) <= 6) or not (1 <= len(test_py) <= 8):
            continue
        if not (15 <= src_churn <= 320) or not (5 <= test_churn <= 600):
            continue

        src_diff = _git_out(repo_path, "diff", "--no-renames", base, sha, "--", *src_py)
        test_diff = _git_out(repo_path, "diff", "--no-renames", base, sha, "--", *test_py)
        if effective_churn(src_diff) < 15:
            continue
        if _count_new_exceptions(src_diff) > 0 or _count_new_public_defs(src_diff) >= 4:
            continue

        try:
            parsed = parse_unified_diff_hunks(src_diff)
        except Exception:
            continue
        func_hunks = [h for f in parsed for h in f["hunks"] if h["is_functional"]]
        func_files = sorted({h["file"] for h in func_hunks})
        if not func_hunks:
            continue

        subsystems = _extract_subsystems(func_files)
        domain_tokens = _extract_domain_tokens(eff_subj, body, func_files, test_py)
        test_dirs = {str(Path(t).parent) for t in test_py}
        added_tfuncs = extract_added_test_funcs(test_diff)
        touched_tfuncs = extract_touched_test_funcs(test_diff)

        anchor_score = (
            3.0 * len(func_files)
            + 2.0 * min(len(func_hunks), 8)
            + 2.0 * min(bug_hits, 4)
            + 1.5 * min(len(domain_tokens), 6)
        )
        ref_tail = " ".join(f"Fixes #{n}" for n in issue_refs[:5])
        compact_body = body[:1200]
        if ref_tail and not _extract_issue_refs(compact_body[:550]):
            compact_body = f"{ref_tail}\n{compact_body}"[:1200]
        pool.append(
            {
                "idx": idx,
                "sha": sha,
                "base": base,
                "commit_date": cdate,
                "subject": eff_subj,
                "commit_body": compact_body,
                "issue_refs": issue_refs,
                "src_files": func_files,
                "all_src_py": sorted(src_py),
                "test_files": sorted(test_py),
                "n_func_files": len(func_files),
                "n_func_hunks": len(func_hunks),
                "src_churn": src_churn,
                "test_churn": test_churn,
                "subsystems": subsystems,
                "domain_tokens": domain_tokens,
                "test_dirs": test_dirs,
                "added_test_funcs": added_tfuncs,
                "touched_test_funcs": touched_tfuncs,
                "src_diff": src_diff,
                "test_diff": test_diff,
                "anchor_score": round(anchor_score, 2),
            }
        )
    return pool


def _cohesion_score(anchor: dict, partner: dict) -> tuple[float, dict]:
    file_ov = len(set(anchor["src_files"]) & set(partner["src_files"]))
    subsys_ov = len(anchor["subsystems"] & partner["subsystems"])
    test_dir_ov = len(anchor["test_dirs"] & partner["test_dirs"])
    dom_ov = len(anchor["domain_tokens"] & partner["domain_tokens"])
    gap = abs(partner["idx"] - anchor["idx"])
    recency = 3.0 if gap <= 50 else (1.5 if gap <= 150 else (0.5 if gap <= 320 else 0.0))

    # Anti-Frankenstein hard requirement: must share files, subsystem, or strong domain/test linkage
    coherent = (
        file_ov > 0
        or subsys_ov > 0
        or (test_dir_ov > 0 and dom_ov >= 1)
        or dom_ov >= 2
    )
    if not file_ov:
        return -1.0, {}

    score = (
        6.0 * file_ov
        + 3.5 * subsys_ov
        + 3.5 * test_dir_ov
        + 2.5 * min(dom_ov, 4)
        + 0.5 * recency
        + 2.5 * min(partner["n_func_files"], 4)
        + 0.8 * min(partner["n_func_hunks"], 5)
    )
    return round(score, 2), {
        "file_overlap": file_ov,
        "subsys_overlap": subsys_ov,
        "test_dir_overlap": test_dir_ov,
        "domain_overlap": dom_ov,
        "commit_gap": gap,
        "shared_domains": sorted(anchor["domain_tokens"] & partner["domain_tokens"]),
    }


def _strip_test_functions_ast(src_text: str, func_names: set[str]) -> str:
    """Remove specified top-level test functions/decorated blocks cleanly without corrupting the file."""
    if not func_names:
        return src_text
    try:
        tree = ast.parse(src_text)
    except SyntaxError:
        return src_text
    lines = src_text.splitlines(True)
    drop_ranges = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in func_names:
            start = node.lineno
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
            end = node.end_lineno or node.lineno
            drop_ranges.append((start, end))
    if not drop_ranges:
        return src_text
    drop_lines = set()
    for s, e in drop_ranges:
        for ln in range(s, e + 1):
            drop_lines.add(ln)
    kept = [ln for idx, ln in enumerate(lines, 1) if idx not in drop_lines]
    out = "".join(kept)
    try:
        ast.parse(out)
        return out
    except SyntaxError:
        return src_text


def materialize_cluster_base_commit(
    local_repo: Path,
    cluster_id: str,
    members: list[dict],
) -> dict | None:
    """Create a leak-free synthetic git commit B_cluster in local_repo under refs/cs_clusters/<cluster_id>.

    B_cluster starts from members[0]['sha'] (the newest anchor commit) and cleanly reverts:
      1. Every member's source diff (zero conflicts required);
      2. Every member's regression test diff (via git apply -R, falling back to AST removal of added test_* defs).

    Then computes exact unified diffs on B_cluster for:
      - golden_patch (all members' source fixes)
      - test_patch (all members' regression tests, for Stage 1B offline probe only)
      - only_member_<i> (fixes ONLY member i on B_cluster)
      - revert_member_<i> (fixes all members EXCEPT member i on B_cluster)
    """
    anchor_sha = members[0]["sha"]
    all_src_files = sorted({f for m in members for f in m["src_files"]})
    all_diff_src_files = sorted({f for m in members for f in m.get("all_src_py", m["src_files"])})
    all_test_files = sorted({f for m in members for f in m["test_files"]})

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        subprocess.run(["git", "clone", "-q", "--no-checkout", str(local_repo), str(td)], check=True)
        _git(td, "checkout", "-q", "-f", anchor_sha)

        # Ensure all member test files exist at anchor_sha
        existing_test_files = [f for f in all_test_files if (td / f).exists()]
        if not existing_test_files:
            return None

        # Step 1: Build clean src-reverted + test-stripped baseline tree
        for m in members:
            r = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=m["src_diff"].encode("utf-8"), check=False)
            if r.returncode != 0:
                return None

        # Remove member regression tests from workspace baseline so agent NEVER sees leaked tests!
        test_leak_modes = {}
        for m in members:
            rt = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=m["test_diff"].encode("utf-8"), check=False)
            if rt.returncode == 0:
                test_leak_modes[m["sha"][:10]] = "git_apply_R"
            else:
                return None  # Incomplete regression-test removal is not blind.
                # AST-strip added test functions from each touched test file
                added_set = set(m["added_test_funcs"])
                stripped_any = False
                for tf in m["test_files"]:
                    tfp = td / tf
                    if tfp.exists() and added_set:
                        old_txt = tfp.read_text(encoding="utf-8", errors="replace")
                        new_txt = _strip_test_functions_ast(old_txt, added_set)
                        if new_txt != old_txt:
                            tfp.write_text(new_txt, encoding="utf-8")
                            stripped_any = True
                test_leak_modes[m["sha"][:10]] = "ast_strip" if stripped_any else "unchanged_fallback"

        _git(td, "add", "-A")
        _git(
            td,
            "-c", "user.name=CodeSenseCluster",
            "-c", "user.email=cluster@local",
            "commit", "--allow-empty", "-qm", f"Synthetic cluster baseline {cluster_id}",
        )
        base_sha = _git_out(td, "rev-parse", "HEAD").strip()

        # Compute exact diffs from base_sha -> anchor_sha (split strictly into src golden_patch and test_patch)
        golden_patch = _git_out(td, "diff", "--no-renames", base_sha, anchor_sha, "--", *all_diff_src_files)
        test_patch = _git_out(td, "diff", "--no-renames", base_sha, anchor_sha, "--", *existing_test_files)
        if not golden_patch.strip():
            return None

        # Compute exact per-member patches (only_member_i and revert_member_i) on base_sha!
        only_member_patches = {}
        revert_member_patches = {}
        for i in range(len(members)):
            # revert_member_i: start from anchor_sha (all fixed), revert ONLY member i's src_diff
            _git(td, "checkout", "-q", "-f", anchor_sha)
            r = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=members[i]["src_diff"].encode("utf-8"), check=False)
            if r.returncode != 0:
                return None
            # Diff from base_sha -> current working tree (restricted to all_diff_src_files)
            rev_diff = _git_out(td, "diff", "--no-renames", base_sha, "--", *all_diff_src_files)
            revert_member_patches[f"revert_member_{i}"] = rev_diff

            # only_member_i: start from anchor_sha (all fixed), revert EVERY member j != i
            _git(td, "checkout", "-q", "-f", anchor_sha)
            ok_only = True
            for j in range(len(members)):
                if j == i:
                    continue
                rj = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=members[j]["src_diff"].encode("utf-8"), check=False)
                if rj.returncode != 0:
                    ok_only = False
                    break
            if not ok_only:
                return None
            only_diff = _git_out(td, "diff", "--no-renames", base_sha, "--", *all_diff_src_files)
            only_member_patches[f"only_member_{i}"] = only_diff

        # Sanity-check every patch applies cleanly onto base_sha
        for pname, pdiff in [("golden", golden_patch), *only_member_patches.items(), *revert_member_patches.items()]:
            _git(td, "checkout", "-q", "-f", base_sha)
            if pdiff.strip():
                chk = _git(td, "apply", "--check", "--whitespace=nowarn", "-", input_bytes=pdiff.encode("utf-8"), check=False)
                if chk.returncode != 0:
                    return None

        # Push/fetch synthetic base commit into local_repo under refs/cs_clusters/<cluster_id>
        ref_name = f"refs/cs_clusters/{cluster_id}"
        subprocess.run(
            ["git", "-C", str(local_repo), "fetch", "-q", str(td), f"+{base_sha}:{ref_name}"],
            check=True,
        )

    return {
        "base_sha": base_sha,
        "cluster_ref": ref_name,
        "golden_patch": golden_patch,
        "test_patch": test_patch,
        "all_src_files": all_src_files,
        "all_test_files": existing_test_files,
        "only_member_patches": only_member_patches,
        "revert_member_patches": revert_member_patches,
        "test_leak_modes": test_leak_modes,
    }


def mine_repo_pr_clusters_static(
    repo_rec: dict,
    *,
    max_commits: int = 350,
    cluster_size: int = 3,
    max_clusters: int = 3,
    anchor_sha: str | None = None,
) -> dict:
    repo_path = Path(repo_rec["local_path"])
    slug = repo_rec["repo"]
    pool = collect_fix_commits_for_clustering(repo_rec, max_commits=max_commits)

    if anchor_sha:
        anchors = [c for c in pool if c["sha"].startswith(anchor_sha)]
    else:
        anchors = [c for c in pool if c["n_func_files"] >= 1 and c["n_func_hunks"] >= 1]
        anchors.sort(key=lambda c: (-c["anchor_score"], c["idx"]))
        anchors = anchors[:30]

    candidates = []
    seen_member_sets = set()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        subprocess.run(["git", "clone", "-q", "--no-checkout", str(repo_path), str(td)], check=True)

        for anc in anchors:
            if len(candidates) >= max_clusters:
                break
            # Rank coherent older partners
            scored_partners = []
            for p in pool:
                if p["idx"] <= anc["idx"]:
                    continue
                sc, meta = _cohesion_score(anc, p)
                if sc > 0:
                    scored_partners.append((sc, meta, p))
            scored_partners.sort(key=lambda x: (-x[0], x[2]["idx"]))

            # Filter partners that individually clean-revert alongside anchor on anchor HEAD and keep test files present
            compat = []
            _git(td, "checkout", "-q", "-f", anc["sha"])
            r_anc = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=anc["src_diff"].encode("utf-8"), check=False)
            if r_anc.returncode != 0:
                continue
            for sc, meta, p in scored_partners[:20]:
                if not any((td / tf).exists() for tf in p["test_files"]):
                    continue
                _git(td, "reset", "--hard", "-q", anc["sha"])
                _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=anc["src_diff"].encode("utf-8"), check=True)
                rp = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=p["src_diff"].encode("utf-8"), check=False)
                if rp.returncode == 0:
                    compat.append((sc, meta, p))

            if len(compat) < max(1, cluster_size - 1):
                continue

            # Try top combinations of size (cluster_size - 1) from compatible partners
            k_part = cluster_size - 1
            combos = list(itertools.combinations(compat[: min(len(compat), 6)], k_part))
            combos.sort(key=lambda grp: -sum(x[0] for x in grp))

            for grp in combos:
                if len(candidates) >= max_clusters:
                    break
                members = [anc] + [x[2] for x in grp]
                mkey = frozenset(m["sha"] for m in members)
                if mkey in seen_member_sets:
                    continue
                union_src = sorted({f for m in members for f in m["src_files"]})
                total_churn = sum(m["src_churn"] for m in members)
                if not cluster_ok(members) or total_churn > 550:
                    continue

                # Verify joint reverse-apply of all members together
                _git(td, "reset", "--hard", "-q", anc["sha"])
                ok_all = True
                for m in members:
                    rm = _git(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=m["src_diff"].encode("utf-8"), check=False)
                    if rm.returncode != 0:
                        ok_all = False
                        break
                if not ok_all:
                    continue

                # Zero-LLM, zero-REST-quota Stage 1A check: every member must link >=1 independent GitHub Issue (not a PR)
                verified_issues_per_member = []
                all_have_issue = True
                for m in members:
                    ver = [n for n in m.get("issue_refs", []) if _is_independent_github_issue(slug, n)]
                    if not ver:
                        all_have_issue = False
                        break
                    verified_issues_per_member.append(ver)
                if not all_have_issue:
                    continue

                seen_member_sets.add(mkey)
                short_ids = "_".join(m["sha"][:6] for m in members)
                cluster_id = f"{safe_slug(slug)}__cluster_{short_ids}"
                mat = materialize_cluster_base_commit(repo_path, cluster_id, members)
                if not mat:
                    continue

                parsed = parse_unified_diff_hunks(mat["golden_patch"])
                func_hunks = [h for f in parsed for h in f["hunks"] if h["is_functional"]]
                cohesion_total = round(sum(x[0] for x in grp), 2)
                member_summaries = [
                    {
                        "member_idx": i,
                        "sha": m["sha"],
                        "commit_date": m["commit_date"],
                        "subject": m["subject"],
                        "commit_body": (" ".join(f"Fixes #{n}" for n in verified_issues_per_member[i]) + "\n" + m["commit_body"])[:600],
                        "verified_issues": verified_issues_per_member[i],
                        "src_files": m["src_files"],
                        "test_files": m["test_files"],
                        "added_test_funcs": m["added_test_funcs"],
                        "touched_test_funcs": m["touched_test_funcs"],
                    }
                    for i, m in enumerate(members)
                ]
                combined_subject = " + ".join(m["subject"] for m in members)
                combined_body = "\n\n".join(
                    f"[PR {i+1}: {m['sha'][:10]} ({m['commit_date']})] {m['subject']}\n{m['commit_body'][:500]}"
                    for i, m in enumerate(members)
                )
                all_tfuncs = list(dict.fromkeys(fn for m in members for fn in m["touched_test_funcs"]))

                candidates.append(
                    {
                        "candidate_id": cluster_id,
                        "is_cluster": True,
                        "cluster_size": len(members),
                        "repo": slug,
                        "local_repo": str(repo_path),
                        "commit_sha": anc["sha"],
                        "base_sha": mat["base_sha"],
                        "cluster_ref": mat["cluster_ref"],
                        "commit_date": anc["commit_date"],
                        "subject": combined_subject,
                        "commit_body": combined_body,
                        "src_files": mat["all_src_files"],
                        "test_files": mat["all_test_files"],
                        "touched_test_funcs": all_tfuncs,
                        "n_func_files": len(mat["all_src_files"]),
                        "n_func_hunks": len(func_hunks),
                        "src_churn": total_churn,
                        "static_score": round(anc["anchor_score"] + cohesion_total, 2),
                        "cohesion_details": [x[1] for x in grp],
                        "test_leak_modes": mat["test_leak_modes"],
                        "cluster_members": member_summaries,
                        "golden_patch": mat["golden_patch"],
                        "test_patch": mat["test_patch"],
                        "only_member_patches": mat["only_member_patches"],
                        "revert_member_patches": mat["revert_member_patches"],
                    }
                )

    return {
        "repo": slug,
        "funnel": {
            "commits_scanned": max_commits,
            "fix_pool_size": len(pool),
            "anchors_checked": len(anchors),
            "static_passed": len(candidates),
        },
        "selected_for_exec": candidates,
        "all_static_passed_count": len(candidates),
    }


_CLUSTER_PROBE_SCRIPT = r"""
import json, os, re, subprocess, sys, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path

cfg = json.load(sys.stdin)
source = "/host_repo"
base = cfg["base_sha"]
test_patch = cfg["test_patch"]
test_files = cfg["test_files"]
tfuncs = cfg.get("touched_test_funcs") or []
patches = cfg["patches"]
timeout_s = cfg.get("timeout", 45)

root = Path("/tmp/probe_cluster")
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)

with tempfile.TemporaryFile() as f:
    subprocess.run(["git", "-c", f"safe.directory={source}", "-C", source, "archive", base], check=True, stdout=f)
    f.seek(0)
    subprocess.run(["tar", "-xf", "-"], check=True, stdin=f)

subprocess.run(["git", "init", "-q"], check=True)
subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Probe", "-c", "user.email=p@local", "commit", "--allow-empty", "-qm", "base"], check=True)

pp = [str(p) for p in (root / "src", root / "lib", root, root / "utest", root / "tests", root / "test") if p.exists()]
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

def run_pytest(xml_path: Path, targets: list[str], k_expr: str | None = None):
    if xml_path.exists():
        xml_path.unlink()
    cmd = [
        "/opt/eval/bin/python3", "-m", "pytest",
        "-p", "cs_plug", "-p", "no:cacheprovider",
        "-o", "addopts=", "-o", "filterwarnings=default", "-W", "ignore",
        "--disable-socket", "--allow-unix-socket",
        f"--junitxml={xml_path}",
    ]
    if k_expr:
        cmd.extend(["-k", k_expr])
    cmd.extend(targets)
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

k_expr = " or ".join(tfuncs) if tfuncs else None
results = {}
for name in ["nop", "golden"]:
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    ok_t = git_apply(test_patch)
    ok_s = git_apply(patches[name]) if ok_t else False
    if not (ok_t and ok_s):
        results[name] = {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": f"apply_failed test={ok_t} src={ok_s}"}
        continue
    targets = [f for f in test_files if (root / f).exists()]
    rc, dt, tests, tail = run_pytest(Path(f"/tmp/res_{name}.xml"), targets, k_expr=k_expr)
    results[name] = {"applied": True, "rc": rc, "elapsed": dt, "tests": tests, "tail": tail}

nop_t = results["nop"]["tests"]
gold_t = results["golden"]["tests"]
f2p = sorted(k for k, v in nop_t.items() if v in ("FAIL", "ERROR") and gold_t.get(k) == "PASS")
gold_bad = sorted(k for k, v in gold_t.items() if v in ("FAIL", "ERROR"))

if len(f2p) >= 2 and not gold_bad:
    for name, diff_txt in patches.items():
        if name in ("nop", "golden"):
            continue
        subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
        ok_t = git_apply(test_patch)
        ok_s = git_apply(diff_txt) if ok_t else False
        if not (ok_t and ok_s):
            results[name] = {"applied": False, "rc": -1, "elapsed": 0.0, "tests": {}, "tail": "apply_failed"}
            continue
        rc, dt, tests, tail = run_pytest(Path(f"/tmp/res_{name}.xml"), f2p, k_expr=None)
        results[name] = {"applied": True, "rc": rc, "elapsed": dt, "tests": tests, "tail": tail}

print(json.dumps({"f2p": f2p, "gold_bad": gold_bad, "results": results}))
"""


def probe_cluster_in_docker(cand: dict, docker_image: str, per_run_timeout: int = 45) -> dict:
    """Zero-LLM offline Docker verification proving every PR member is independently causal & observable."""
    t0 = time.time()
    parsed = parse_unified_diff_hunks(cand["golden_patch"])
    func_files = sorted({h["file"] for f in parsed for h in f["hunks"] if h["is_functional"]})

    patches = {"nop": "", "golden": cand["golden_patch"]}
    ab_meta = {}
    for k, d in cand["only_member_patches"].items():
        patches[k] = d
        ab_meta[k] = {"kind": "only_member", "member_idx": int(k.split("_")[-1])}
    for k, d in cand["revert_member_patches"].items():
        patches[k] = d
        ab_meta[k] = {"kind": "revert_member", "member_idx": int(k.split("_")[-1])}
    for fi, fname in enumerate(func_files):
        keep = {h["id"] for f in parsed for h in f["hunks"] if f["file"] != fname}
        key = f"revert_file_{fi}"
        patches[key] = build_subset_patch(parsed, keep)
        ab_meta[key] = {"kind": "revert_file", "file": fname}

    payload = {
        "base_sha": cand["base_sha"],
        "test_patch": cand["test_patch"],
        "test_files": cand["test_files"],
        "touched_test_funcs": cand.get("touched_test_funcs", []),
        "patches": patches,
        "timeout": per_run_timeout,
    }
    cmd = [
        "docker", "run", "--rm", "--platform", DOCKER_PLATFORM, "-i",
        "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "-v", f"{Path(cand['local_repo']).resolve()}:/host_repo:ro",
        "--entrypoint", CONTAINER_PYTHON_BIN,
        docker_image, "-c", _CLUSTER_PROBE_SCRIPT,
    ]
    out = {
        "candidate_id": cand["candidate_id"],
        "is_cluster": True,
        "cluster_size": cand["cluster_size"],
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
        "observable_members": [],
        "unique_fail_signatures": 0,
        "surface_candidate": None,
        "ablation_summary": {},
        "elapsed_sec": 0.0,
    }
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        out["reject_reason"] = "docker_cluster_probe_timeout"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
    if proc.returncode != 0:
        out["reject_reason"] = f"docker_cluster_probe_error:{(proc.stderr or proc.stdout).strip()[-250:]}"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    data = json.loads(proc.stdout)
    res = data["results"]
    f2p = data["f2p"]
    gold_bad = data["gold_bad"]
    out["f2p_tests"] = f2p
    out["nop_rc"] = res["nop"]["rc"]
    out["golden_rc"] = res["golden"]["rc"]
    out["golden_elapsed"] = res["golden"]["elapsed"]

    if not res["nop"]["applied"] or not res["golden"]["applied"]:
        out["reject_reason"] = "cluster_patch_apply_failed"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
    if res["golden"]["rc"] != 0 or len(f2p) < cand["cluster_size"]:
        out["reject_reason"] = f"too_few_cluster_f2p:{len(f2p)}<{cand['cluster_size']}"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out
    if gold_bad:
        out["reject_reason"] = f"cluster_golden_not_all_pass:{len(gold_bad)}_failed"
        out["elapsed_sec"] = round(time.time() - t0, 2)
        return out

    obs_files, obs_members = [], []
    sigs = set()
    ab_summary = {}
    only_member_obs = {}

    for key, info in ab_meta.items():
        r = res.get(key)
        if not r or not r.get("applied"):
            continue
        failed = sorted(t for t in f2p if r["tests"].get(t) != "PASS")
        passed = sorted(t for t in f2p if r["tests"].get(t) == "PASS")
        ab_summary[key] = {
            "kind": info["kind"],
            "target": info.get("file") if "file" in info else f"member_{info['member_idx']}",
            "failed_f2p_count": len(failed),
            "passed_f2p_count": len(passed),
            "failed_f2p": failed,
        }
        if info["kind"] == "revert_file" and failed:
            obs_files.append(info["file"])
            sigs.add(frozenset(failed))
        elif info["kind"] == "revert_member" and failed:
            obs_members.append(info["member_idx"])
            sigs.add(frozenset(failed))
        elif info["kind"] == "only_member":
            only_member_obs[info["member_idx"]] = {"passed": passed, "failed": failed}

    out["observable_files"] = sorted(set(obs_files))
    out["observable_members"] = sorted(set(obs_members))
    out["observable_hunks"] = [f"member_{i}" for i in out["observable_members"]]
    out["unique_fail_signatures"] = len(sigs)
    out["ablation_summary"] = ab_summary

    # Surface partial fix: fixing ONLY member 0 leaves all partner members failing!
    m0 = only_member_obs.get(0, {"passed": [], "failed": []})
    if m0["passed"] and m0["failed"]:
        out["surface_candidate"] = {
            "key": "only_member_0",
            "file": cand["cluster_members"][0]["subject"][:60],
            "patch": cand["only_member_patches"]["only_member_0"],
            "fixed_tests": m0["passed"],
            "residual_failed_tests": m0["failed"],
        }

    # HARD ZERO-LLM CLUSTER INDEPENDENCE GATE:
    # 1. Every member in the cluster MUST be independently observable on revert_member_i
    # 2. Every member's only_member_i MUST fix >=1 test AND leave >=1 other member's test failing!
    # 3. Observable files >= 3 and distinct failure signatures >= cluster_size
    n_members = cand["cluster_size"]
    all_independent = all(
        len(only_member_obs.get(i, {}).get("passed", [])) >= 1
        and len(only_member_obs.get(i, {}).get("failed", [])) >= 1
        for i in range(n_members)
    )
    matrix = {k:r['tests'] for k,r in res.items() if r['applied'] and r['rc'] in (0,1)}
    evidence = independent(matrix,[t for t in f2p if res['nop']['tests'].get(t)=='FAIL'],n_members)
    out['exclusive_f2p'] = evidence
    if not evidence or min(map(len,evidence.values()))<2:
        out['reject_reason']='insufficient_exclusive_f2p'
    elif len(out["observable_members"]) < n_members:
        out["reject_reason"] = f"cluster_member_unobservable:{len(out['observable_members'])}/{n_members}"
    elif not all_independent:
        out["reject_reason"] = "cluster_members_not_mutually_independent"
    elif len(out["observable_files"]) < 3:
        out["reject_reason"] = f"too_few_cluster_observable_files:{len(out['observable_files'])}"
    elif out["unique_fail_signatures"] < n_members:
        out["reject_reason"] = f"too_few_cluster_signatures:{out['unique_fail_signatures']}<{n_members}"
    elif out["surface_candidate"] is None:
        out["reject_reason"] = "cluster_missing_surface_partial_fix"
    else:
        out["status"] = "PASS_STAGE1"

    out["elapsed_sec"] = round(time.time() - t0, 2)
    return out
