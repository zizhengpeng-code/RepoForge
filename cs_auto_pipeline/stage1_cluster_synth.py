#!/usr/bin/env python3
"""Zero-LLM Automated PR-Cluster Synthesizer & Causal Independence Prober for Stage 1."""
from __future__ import annotations

import itertools
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from config import safe_slug
from env_deps import detect_repo_execution_spec
from hunk_ablation import build_subset_patch, parse_unified_diff_hunks
from rules_registry import is_test_path
from stage1_mine_candidates import (
    BUGFIX_SIGNAL_RE, EXCLUDE_SUBJECT_RE, FEATURE_PENALTY_RE, _analyze_ablation_matrix,
    _is_github_repo_slug, count_new_exception_classes, count_new_public_defs, git_out,
    git_run, is_doc_or_non_code, parse_numstat_py, run_stage1_probe_container,
)
from strict_contract import cluster_ok, effective_churn, independent

DOMAIN_SIGNAL_RE = re.compile(
    r"(?i)\b(dto|di|dependency|dependencies|openapi|schema|handler|handlers|route|router|routing|middleware|plugin|plugins|pydantic|msgspec|dataclass|cache|caching|ref|refs|registry|serializ\w*|deserializ\w*|pickle|state|graph|dag|cycle|copy|clone|async|sync|merge|prune|inherit\w*|subclass|resolv\w*|normaliz\w*|parse|encode|decode|scope|context|lifecycle|cleanup|rollback|lock|transaction|dispatch|propagate|filter|slice|align|union|generic|directive|storage|trial|study|solver|override|return_dto|body|request|response|cookie|session|multipart|upload|websocket|channel|channels|store|stores)\b"
)
ISSUE_REF_RE = re.compile(r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?)\s*:?\s*#(\d+)")
_SEC_BODY_RE = re.compile(r"(?i)CVE-|GHSA-|vulnerab|security|exploit|injection|traversal|privilege|malicious|untrusted|denial.of.service|XSS|SSRF|bypass")
_ISSUE_KIND_CACHE: dict[tuple[str, int], bool] = {}

_is_test_path, _is_non_code, _git, _git_out = is_test_path, is_doc_or_non_code, git_run, git_out


def _is_independent_github_issue(repo_slug: str, issue_num: int) -> bool:
    """Verify via GitHub HEAD redirect (0 REST quota) that #N is an Issue, not a PR."""
    if not _is_github_repo_slug(repo_slug):
        return False
    key = (repo_slug.lower(), int(issue_num))
    if key in _ISSUE_KIND_CACHE:
        return _ISSUE_KIND_CACHE[key]
    req = urllib.request.Request(
        f"https://github.com/{repo_slug}/issues/{int(issue_num)}",
        method="HEAD",
        headers={"User-Agent": "cs-auto-pipeline"},
    )
    ok = False
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            ok = (r.status == 200) and ("/issues/" in r.geturl()) and ("/pull/" not in r.geturl())
    except (urllib.error.HTTPError, Exception):
        ok = False
    _ISSUE_KIND_CACHE[key] = ok
    return ok


def _extract_issue_refs(body: str) -> list[int]:
    return [int(n) for n in dict.fromkeys(ISSUE_REF_RE.findall(body or ""))]


def _extract_subsystems(src_files: list[str]) -> set[str]:
    return {(p[2] if len(p) >= 3 and p[0] in ("src", "lib") else (p[1] if len(p) >= 2 else p[0])) for f in src_files if (p := Path(f).parts)}


def _extract_domain_tokens(subject: str, body: str, src_files: list[str], test_files: list[str]) -> set[str]:
    toks = {p for p in re.split(r"[/,\s_-]+", m.group(1).lower()) if len(p) >= 2} if (m := re.match(
        r"^[a-z]+\(([^)]+)\)",
        subject.strip(),
        re.I,
    )) else set()
    toks.update(w for h in DOMAIN_SIGNAL_RE.finditer(f"{subject}\n{body[:400]}\n{' '.join(src_files + test_files)}") if len(w := h.group(0).lower().rstrip("s")) >= 2)
    if "dependencie" in toks:
        toks.add("dependency")
    return toks


def extract_added_test_funcs(test_diff: str) -> list[str]:
    return list(dict.fromkeys(m.group(1) for ln in test_diff.splitlines() if ln.startswith("+") and not ln.startswith("+++") and (m := re.match(r"^\+\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(", ln))))


def extract_touched_test_funcs(test_diff: str) -> list[str]:
    return list(dict.fromkeys(m.group(1) for ln in test_diff.splitlines() for pat in (
        r"^[+ ]?\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(",
        r"^@@.*@@.*\bdef\s+(test_[A-Za-z0-9_]+)\s*\(",
    ) if (m := re.match(pat, ln))))


def collect_fix_commits_for_clustering(repo_rec: dict, max_commits: int = 350, require_issue_ref: bool = True) -> list[dict]:
    repo_path, pool = Path(repo_rec["local_path"]), []
    raw_log = git_out(repo_path, "log", "--first-parent", f"-n{max_commits}", "--format=%H%x1f%P%x1f%ad%x1f%s%x1f%B%x1e", "--date=short")
    for idx, rec_txt in enumerate(raw_log.split("\x1e")):
        parts = rec_txt.strip("\n").split("\x1f", 4)
        if len(parts) < 5 or not (parents := parts[1].split()):
            continue
        sha, base, cdate, subject, body = parts[0], parents[0], parts[2], parts[3], parts[4].strip()
        ne = [x.strip() for x in body.splitlines() if x.strip()] if subject.startswith(("Merge pull request #", "Merge branch")) else []
        eff_subj, issue_refs = (ne[1] if len(ne) >= 2 else subject), _extract_issue_refs(body)
        if (require_issue_ref and not issue_refs) or re.match(
            r"^[a-z]+(?:\([^)]+\))?!:",
            eff_subj.strip(),
            re.I,
        ) or EXCLUDE_SUBJECT_RE.search(eff_subj) or EXCLUDE_SUBJECT_RE.search(subject) or _SEC_BODY_RE.search(body) or FEATURE_PENALTY_RE.search(eff_subj):
            continue
        if not (bug_hits := len({m.group(0).lower() for m in BUGFIX_SIGNAL_RE.finditer(f"{eff_subj}\n{body[:400]}")})):
            continue
        src_py, test_py, src_c, test_c, has_non_py = parse_numstat_py(git_out(repo_path, "diff", "--numstat", "--no-renames", base, sha))
        if has_non_py or not (1 <= len(src_py) <= 6) or not (1 <= len(test_py) <= 8) or not (15 <= src_c <= 320) or not (5 <= test_c <= 600):
            continue
        src_diff, test_diff = git_out(repo_path, "diff", "--no-renames", base, sha, "--", *src_py), git_out(
            repo_path,
            "diff",
            "--no-renames",
            base,
            sha,
            "--",
            *test_py,
        )
        if effective_churn(src_diff) < 15 or count_new_exception_classes(src_diff) > 0 or count_new_public_defs(src_diff) >= 4:
            continue
        try:
            func_hunks = [h for f in parse_unified_diff_hunks(src_diff) for h in f["hunks"] if h["is_functional"]]
        except Exception:
            continue
        if not func_hunks:
            continue
        func_files = sorted({h["file"] for h in func_hunks})
        dom_toks = _extract_domain_tokens(eff_subj, body, func_files, test_py)
        ref_tail = " ".join(f"Fixes #{n}" for n in issue_refs[:5])
        compact_body = f"{ref_tail}\n{body[:1200]}"[:1200] if (ref_tail and not _extract_issue_refs(body[:550])) else body[:1200]
        pool.append({
            "idx": idx, "sha": sha, "base": base, "commit_date": cdate, "subject": eff_subj, "commit_body": compact_body, "issue_refs": issue_refs,
            "src_files": func_files, "all_src_py": sorted(src_py), "test_files": sorted(test_py), "n_func_files": len(func_files), "n_func_hunks": len(func_hunks),
            "src_churn": src_c, "test_churn": test_c, "subsystems": _extract_subsystems(func_files), "domain_tokens": dom_toks,
            "test_dirs": {str(Path(t).parent) for t in test_py}, "added_test_funcs": extract_added_test_funcs(test_diff),
            "touched_test_funcs": extract_touched_test_funcs(test_diff), "src_diff": src_diff, "test_diff": test_diff,
            "anchor_score": round(3.0 * len(func_files) + 2.0 * min(len(func_hunks), 8) + 2.0 * min(bug_hits, 4) + 1.5 * min(len(dom_toks), 6), 2),
        })
    return pool


def _cohesion_score(anchor: dict, partner: dict) -> tuple[float, dict]:
    if not (file_ov := len(set(anchor["src_files"]) & set(partner["src_files"]))):
        return -1.0, {}
    sub_ov, td_ov = len(anchor["subsystems"] & partner["subsystems"]), len(anchor["test_dirs"] & partner["test_dirs"])
    shared_dom = sorted(anchor["domain_tokens"] & partner["domain_tokens"])
    dom_ov, gap = len(shared_dom), abs(partner["idx"] - anchor["idx"])
    rec = 3.0 if gap <= 50 else (1.5 if gap <= 150 else (0.5 if gap <= 320 else 0.0))
    sc = 6.0 * file_ov + 3.5 * sub_ov + 3.5 * td_ov + 2.5 * min(dom_ov, 4) + 0.5 * rec + 2.5 * min(partner["n_func_files"], 4) + 0.8 * min(partner["n_func_hunks"], 5)
    return round(sc, 2), {
        "file_overlap": file_ov,
        "subsys_overlap": sub_ov,
        "test_dir_overlap": td_ov,
        "domain_overlap": dom_ov,
        "commit_gap": gap,
        "shared_domains": shared_dom,
    }


def _apply_rev(td: Path, diff_txt: str) -> bool:
    return git_run(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=diff_txt.encode("utf-8"), check=False).returncode == 0


def materialize_cluster_base_commit(local_repo: Path, cluster_id: str, members: list[dict]) -> dict | None:
    """Create a leak-free synthetic git commit B_cluster in local_repo under refs/cs_clusters/<cluster_id>."""
    anchor_sha = members[0]["sha"]
    all_src = sorted({f for m in members for f in m["src_files"]})
    all_diff_src = sorted({f for m in members for f in m.get("all_src_py", m["src_files"])})
    all_tests = sorted({f for m in members for f in m["test_files"]})

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        subprocess.run(["git", "clone", "-q", "--no-checkout", str(local_repo), str(td)], check=True)
        git_run(td, "checkout", "-q", "-f", anchor_sha)
        existing_tests = [f for f in all_tests if (td / f).exists()]
        if not existing_tests or not all(_apply_rev(td, m["src_diff"]) for m in members) or not all(_apply_rev(td, m["test_diff"]) for m in members):
            return None
        test_leak_modes = {m["sha"][:10]: "git_apply_R" for m in members}
        git_run(td, "add", "-A")
        git_run(
            td,
            "-c",
            "user.name=CodeSenseCluster",
            "-c",
            "user.email=cluster@local",
            "commit",
            "--allow-empty",
            "-qm",
            f"Synthetic cluster baseline {cluster_id}",
        )
        base_sha = git_out(td, "rev-parse", "HEAD").strip()
        golden_patch = git_out(td, "diff", "--no-renames", base_sha, anchor_sha, "--", *all_diff_src)
        test_patch = git_out(td, "diff", "--no-renames", base_sha, anchor_sha, "--", *existing_tests)
        if not golden_patch.strip():
            return None

        only_m, rev_m = {}, {}
        for i in range(len(members)):
            git_run(td, "checkout", "-q", "-f", anchor_sha)
            if not _apply_rev(td, members[i]["src_diff"]):
                return None
            rev_m[f"revert_member_{i}"] = git_out(td, "diff", "--no-renames", base_sha, "--", *all_diff_src)
            git_run(td, "checkout", "-q", "-f", anchor_sha)
            if not all(_apply_rev(td, members[j]["src_diff"]) for j in range(len(members)) if j != i):
                return None
            only_m[f"only_member_{i}"] = git_out(td, "diff", "--no-renames", base_sha, "--", *all_diff_src)

        for pdiff in (golden_patch, *only_m.values(), *rev_m.values()):
            git_run(td, "checkout", "-q", "-f", base_sha)
            if pdiff.strip() and git_run(
                td,
                "apply",
                "--check",
                "--whitespace=nowarn",
                "-",
                input_bytes=pdiff.encode("utf-8"),
                check=False,
            ).returncode != 0:
                return None

        ref_name = f"refs/cs_clusters/{cluster_id}"
        subprocess.run(["git", "-C", str(local_repo), "fetch", "-q", str(td), f"+{base_sha}:{ref_name}"], check=True)
    return {
        "base_sha": base_sha,
        "cluster_ref": ref_name,
        "golden_patch": golden_patch,
        "test_patch": test_patch,
        "all_src_files": all_src,
        "all_test_files": existing_tests,
        "only_member_patches": only_m,
        "revert_member_patches": rev_m,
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
    repo_path, slug, pool = Path(repo_rec["local_path"]), repo_rec["repo"], collect_fix_commits_for_clustering(repo_rec, max_commits=max_commits)
    anchors = [c for c in pool if c["sha"].startswith(anchor_sha)] if anchor_sha else sorted(
        (c for c in pool if c["n_func_files"] >= 1 and c["n_func_hunks"] >= 1),
        key=lambda c: (-c["anchor_score"], c["idx"]),
    )[:30]
    candidates, seen_sets = [], set()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        subprocess.run(["git", "clone", "-q", "--no-checkout", str(repo_path), str(td)], check=True)
        for anc in anchors:
            if len(candidates) >= max_clusters:
                break
            scored = sorted(
                ((sc, meta, p) for p in pool if p["idx"] > anc["idx"] for sc, meta in [_cohesion_score(anc, p)] if sc > 0),
                key=lambda x: (-x[0], x[2]["idx"]),
            )
            git_run(td, "checkout", "-q", "-f", anc["sha"])
            if not _apply_rev(td, anc["src_diff"]):
                continue
            compat = []
            for sc, meta, p in scored[:20]:
                if not any((td / tf).exists() for tf in p["test_files"]):
                    continue
                git_run(td, "reset", "--hard", "-q", anc["sha"])
                git_run(td, "apply", "-R", "--whitespace=nowarn", "-", input_bytes=anc["src_diff"].encode("utf-8"), check=True)
                if _apply_rev(td, p["src_diff"]):
                    compat.append((sc, meta, p))
            if len(compat) < max(1, cluster_size - 1):
                continue

            for grp in sorted(itertools.combinations(compat[: min(len(compat), 6)], cluster_size - 1), key=lambda g: -sum(x[0] for x in g)):
                if len(candidates) >= max_clusters:
                    break
                members = [anc, *(x[2] for x in grp)]
                mkey, total_churn = frozenset(m["sha"] for m in members), sum(m["src_churn"] for m in members)
                if mkey in seen_sets or not cluster_ok(members) or total_churn > 550:
                    continue
                git_run(td, "reset", "--hard", "-q", anc["sha"])
                if not all(_apply_rev(td, m["src_diff"]) for m in members):
                    continue
                verified = [[n for n in m.get("issue_refs", []) if _is_independent_github_issue(slug, n)] for m in members]
                if not all(verified):
                    continue

                seen_sets.add(mkey)
                cid = f"{safe_slug(slug)}__cluster_{'_'.join(m['sha'][:6] for m in members)}"
                if not (mat := materialize_cluster_base_commit(repo_path, cid, members)):
                    continue
                func_hunks = [h for f in parse_unified_diff_hunks(mat["golden_patch"]) for h in f["hunks"] if h["is_functional"]]
                summaries = [
                    {
                        "member_idx": i,
                        "sha": m["sha"],
                        "commit_date": m["commit_date"],
                        "subject": m["subject"],
                        "commit_body": (" ".join(f"Fixes #{n}" for n in verified[i]) + "\n" + m["commit_body"])[:600],
                        "verified_issues": verified[i],
                        "src_files": m["src_files"],
                        "test_files": m["test_files"],
                        "added_test_funcs": m["added_test_funcs"],
                        "touched_test_funcs": m["touched_test_funcs"],
                    }
                    for i, m in enumerate(members)
                ]
                candidates.append({
                    "candidate_id": cid, "is_cluster": True, "cluster_size": len(members), "repo": slug, "local_repo": str(repo_path),
                    "commit_sha": anc["sha"], "base_sha": mat["base_sha"], "cluster_ref": mat["cluster_ref"], "commit_date": anc["commit_date"],
                    "subject": " + ".join(m["subject"] for m in members),
                    "commit_body": "\n\n".join(f"[PR {i+1}: {m['sha'][:10]} ({m['commit_date']})] {m['subject']}\n{m['commit_body'][:500]}" for i, m in enumerate(members)),
                    "src_files": mat["all_src_files"], "test_files": mat["all_test_files"], "touched_test_funcs": list(dict.fromkeys(fn for m in members for fn in m["touched_test_funcs"])),
                    "n_func_files": len(mat["all_src_files"]), "n_func_hunks": len(func_hunks), "src_churn": total_churn,
                    "static_score": round(anc["anchor_score"] + sum(x[0] for x in grp), 2), "cohesion_details": [x[1] for x in grp],
                    "test_leak_modes": mat["test_leak_modes"], "cluster_members": summaries, "golden_patch": mat["golden_patch"], "test_patch": mat["test_patch"],
                    "only_member_patches": mat["only_member_patches"], "revert_member_patches": mat["revert_member_patches"],
                })
    return {
        "repo": slug,
        "funnel": {"commits_scanned": max_commits, "fix_pool_size": len(pool), "anchors_checked": len(anchors), "static_passed": len(candidates)},
        "selected_for_exec": candidates,
        "all_static_passed_count": len(candidates),
    }


def probe_cluster_in_docker(cand: dict, docker_image: str, per_run_timeout: int = 45) -> dict:
    """Zero-LLM offline Docker verification proving every PR member is independently causal & observable."""
    t0, parsed = time.time(), parse_unified_diff_hunks(cand["golden_patch"])
    patches, ab_meta = {"nop": "", "golden": cand["golden_patch"]}, {}
    for k, d in cand["only_member_patches"].items():
        patches[k], ab_meta[k] = d, {"kind": "only_member", "member_idx": int(k.split("_")[-1])}
    for k, d in cand["revert_member_patches"].items():
        patches[k], ab_meta[k] = d, {"kind": "revert_member", "member_idx": int(k.split("_")[-1])}
    for fi, fn in enumerate(sorted({h["file"] for f in parsed for h in f["hunks"] if h["is_functional"]})):
        patches[f"revert_file_{fi}"] = build_subset_patch(parsed, {h["id"] for f in parsed for h in f["hunks"] if f["file"] != fn})
        ab_meta[f"revert_file_{fi}"] = {"kind": "revert_file", "file": fn}

    out: dict[str, Any] = {
        "candidate_id": cand["candidate_id"], "is_cluster": True, "cluster_size": cand["cluster_size"], "repo": cand["repo"],
        "commit_sha": cand["commit_sha"], "base_sha": cand["base_sha"], "subject": cand["subject"], "docker_image": docker_image,
        "status": "REJECT", "reject_reason": None, "f2p_tests": [], "observable_files": [], "observable_hunks": [],
        "observable_members": [], "unique_fail_signatures": 0, "surface_candidate": None, "ablation_summary": {}, "elapsed_sec": 0.0,
    }
    def _done(reason: str | None = None, status: str = "REJECT") -> dict:
        out.update(status=status, reject_reason=reason, elapsed_sec=round(time.time() - t0, 2))
        return out

    exec_spec = detect_repo_execution_spec(Path(cand["local_repo"])) if cand.get("local_repo") else {"pythonpath_rel": [
        "src",
        "lib",
        ".",
        "utest",
        "tests",
        "test",
    ]}
    try:
        data = run_stage1_probe_container(
            docker_image, cand["local_repo"],
            {
                "base_sha": cand["base_sha"],
                "test_patch": cand["test_patch"],
                "test_files": cand["test_files"],
                "touched_test_funcs": cand.get("touched_test_funcs", []),
                "patches": patches,
                "ab_meta": ab_meta,
                "timeout": per_run_timeout,
                "pythonpath_rel": exec_spec.get("pythonpath_rel"),
                "min_f2p": 2,
            },
            timeout_sec=300, name_prefix="rf-s1-cluster",
        )
    except subprocess.TimeoutExpired:
        return _done("docker_cluster_probe_timeout")
    except Exception as exc:
        return _done(f"docker_cluster_probe_error:{str(exc)[-250:]}")

    res, f2p, gold_bad = data["results"], data["f2p"], data["gold_bad"]
    out.update(f2p_tests=f2p, nop_rc=res["nop"]["rc"], golden_rc=res["golden"]["rc"], golden_elapsed=res["golden"]["elapsed"])
    if not res["nop"]["applied"] or not res["golden"]["applied"]:
        return _done("cluster_patch_apply_failed")
    if res["golden"]["rc"] != 0 or len(f2p) < cand["cluster_size"]:
        return _done(f"too_few_cluster_f2p:{len(f2p)}<{cand['cluster_size']}")
    if gold_bad:
        return _done(f"cluster_golden_not_all_pass:{len(gold_bad)}_failed")

    ab_summary, b, sigs = _analyze_ablation_matrix(res, ab_meta, f2p)
    obs_members = sorted(set(b["members"]))
    out.update(
        observable_files=sorted(set(b["files"])),
        observable_members=obs_members,
        observable_hunks=[f"member_{i}" for i in obs_members],
        unique_fail_signatures=len(sigs),
        ablation_summary=ab_summary,
    )
    only_obs = b["only_member"]
    if (m0 := only_obs.get(0, {"passed": [], "failed": []}))["passed"] and m0["failed"]:
        out["surface_candidate"] = {
            "key": "only_member_0",
            "file": cand["cluster_members"][0]["subject"][:60],
            "patch": cand["only_member_patches"]["only_member_0"],
            "fixed_tests": m0["passed"],
            "residual_failed_tests": m0["failed"],
        }

    n_m = cand["cluster_size"]
    evidence = independent(
        {k: r["tests"] for k, r in res.items() if r["applied"] and r["rc"] in (0, 1)},
        [t for t in f2p if res["nop"]["tests"].get(t) == "FAIL"],
        n_m,
    )
    out["exclusive_f2p"] = evidence
    if not evidence or min(map(len, evidence.values())) < 2:
        return _done("insufficient_exclusive_f2p")
    if len(obs_members) < n_m:
        return _done(f"cluster_member_unobservable:{len(obs_members)}/{n_m}")
    if not all(only_obs.get(i, {}).get("passed") and only_obs.get(i, {}).get("failed") for i in range(n_m)):
        return _done("cluster_members_not_mutually_independent")
    if len(out["observable_files"]) < 3:
        return _done(f"too_few_cluster_observable_files:{len(out['observable_files'])}")
    if out["unique_fail_signatures"] < n_m:
        return _done(f"too_few_cluster_signatures:{out['unique_fail_signatures']}<{n_m}")
    if out["surface_candidate"] is None:
        return _done("cluster_missing_surface_partial_fix")
    return _done(None, status="PASS_STAGE1")
