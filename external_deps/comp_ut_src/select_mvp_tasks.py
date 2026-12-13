#!/usr/bin/env python3
"""Phase 0/1: Download SWE-bench Verified metadata & select 10 diverse multi-hunk MVP tasks."""
from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset
from unidiff import PatchSet

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def parse_patch_stats(patch_text: str) -> Dict[str, int]:
    try:
        ps = PatchSet(patch_text)
        num_files = len(ps)
        num_hunks = sum(len(f) for f in ps)
        added = sum(f.added for f in ps)
        removed = sum(f.removed for f in ps)
        return {
            "num_files": num_files,
            "num_hunks": num_hunks,
            "added_lines": added,
            "removed_lines": removed,
        }
    except Exception:
        return {"num_files": 0, "num_hunks": 0, "added_lines": 0, "removed_lines": 0}


def parse_json_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def fetch_verified_submissions_index() -> List[str]:
    out_path = DATA_DIR / "verified_submissions_index.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    url = "https://api.github.com/repos/SWE-bench/experiments/contents/evaluation/verified"
    req = urllib.request.Request(url, headers={"User-Agent": "comp-ut-paper"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    names = sorted(x["name"] for x in items if x.get("type") == "dir")
    out_path.write_text(json.dumps(names, indent=2, ensure_ascii=False), encoding="utf-8")
    return names


def main() -> None:
    cache_path = DATA_DIR / "swebench_verified.jsonl"
    if cache_path.exists():
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        print("[1/3] Downloading princeton-nlp/SWE-bench_Verified (split=test)...")
        ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
        rows = [dict(r) for r in ds]
        with cache_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"      Saved {len(rows)} instances to {cache_path}")

    print("[2/3] Indexing SWE-bench/experiments verified submissions...")
    subs = fetch_verified_submissions_index()
    print(f"      Found {len(subs)} public verified submissions.")

    print("[3/3] Analyzing multi-hunk candidates across repositories...")
    enriched: List[Dict[str, Any]] = []
    diff_counts = Counter()
    repo_counts = Counter()
    for r in rows:
        pstats = parse_patch_stats(r.get("patch", ""))
        f2p = parse_json_list(r.get("FAIL_TO_PASS", "[]"))
        p2p = parse_json_list(r.get("PASS_TO_PASS", "[]"))
        diff = r.get("difficulty", "unknown")
        diff_counts[diff] += 1
        repo_counts[r["repo"]] += 1
        enriched.append(
            {
                "instance_id": r["instance_id"],
                "repo": r["repo"],
                "version": r.get("version", ""),
                "difficulty": diff,
                "num_files": pstats["num_files"],
                "num_hunks": pstats["num_hunks"],
                "added_lines": pstats["added_lines"],
                "removed_lines": pstats["removed_lines"],
                "num_f2p": len(f2p),
                "num_p2p": len(p2p),
                "problem_len": len(r.get("problem_statement", "")),
                "docker_image": f"swebench/sweb.eval.x86_64.{r['instance_id'].replace('__', '_1776_').lower()}:latest",
            }
        )

    print("\nDifficulty distribution (all 500):", dict(diff_counts))
    print("Repo distribution (all 500):", dict(repo_counts.most_common()))

    # Filter for ideal Phase 1 MVP tasks:
    # - Non-trivial difficulty ("15 min - 1 hour" or "1-4 hours")
    # - Multi-hunk (num_hunks >= 2) and meaningful change (added+removed >= 12 lines)
    # - Sparse original FAIL_TO_PASS (1 <= num_f2p <= 4) so Orig-UT vs Comp-UT contrast is sharp
    # - Reasonable problem statement length (300..5000 chars)
    # - Prefer fast pure-Python pytest repos first for ultra-fast Phase 1 Docker turnaround
    fast_pytest_repos = {
        "scikit-learn/scikit-learn",
        "sympy/sympy",
        "astropy/astropy",
        "pytest-dev/pytest",
        "pydata/xarray",
        "pylint-dev/pylint",
        "psf/requests",
        "sphinx-doc/sphinx",
        "django/django",
        "matplotlib/matplotlib",
    }

    candidates = [
        x
        for x in enriched
        if x["difficulty"] in {"15 min - 1 hour", "1-4 hours"}
        and x["num_hunks"] >= 2
        and (x["added_lines"] + x["removed_lines"]) >= 12
        and 1 <= x["num_f2p"] <= 4
        and 300 <= x["problem_len"] <= 5000
        and x["repo"] in fast_pytest_repos
    ]

    # Sort by: multi-file first, then more hunks, then sparser f2p
    candidates.sort(
        key=lambda x: (
            -(1 if x["num_files"] >= 2 else 0),
            -min(x["num_hunks"], 6),
            x["num_f2p"],
            x["instance_id"],
        )
    )

    # Pick diverse 10 tasks (at most 1 per repo until we have 10, prioritizing clean pytest repos)
    selected: List[Dict[str, Any]] = []
    used_repos = Counter()
    for c in candidates:
        if used_repos[c["repo"]] >= 1:
            continue
        selected.append(c)
        used_repos[c["repo"]] += 1
        if len(selected) == 10:
            break
    # Fill remaining if fewer than 10 distinct repos matched
    if len(selected) < 10:
        selected_ids = {s["instance_id"] for s in selected}
        for c in candidates:
            if c["instance_id"] in selected_ids:
                continue
            if used_repos[c["repo"]] >= 2:
                continue
            selected.append(c)
            selected_ids.add(c["instance_id"])
            used_repos[c["repo"]] += 1
            if len(selected) == 10:
                break

    out_summary = {
        "total_verified": len(rows),
        "total_multi_hunk_candidates": len(candidates),
        "selected_mvp10": selected,
        "top_30_candidates": candidates[:30],
    }
    out_file = DATA_DIR / "mvp10_candidates.json"
    out_file.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nFound {len(candidates)} qualified multi-hunk candidates. Top 10 diverse MVP selection:")
    print(f"{'Instance ID':<38} {'Diff':<16} {'Files':>5} {'Hunks':>5} {'+/-':>7} {'F2P':>4}")
    print("-" * 82)
    for s in selected:
        print(
            f"{s['instance_id']:<38} {s['difficulty']:<16} {s['num_files']:>5} "
            f"{s['num_hunks']:>5} {s['added_lines']+s['removed_lines']:>7} {s['num_f2p']:>4}"
        )
    print(f"\nSaved to {out_file}")


if __name__ == "__main__":
    main()
