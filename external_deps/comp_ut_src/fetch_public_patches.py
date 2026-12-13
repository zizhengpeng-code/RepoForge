#!/usr/bin/env python3
"""Download public SWE-bench Verified (bash-only mini-swe-agent) patches & Orig-UT reports for MVP tasks."""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUB_DIR = DATA_DIR / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)

S3_BASE = "https://swe-bench-submissions.s3.amazonaws.com/bash-only"

# 12 standardized public models across Strong / Mid / Weak tiers (all mini-swe-agent bash-only)
PANEL_MODELS: List[Tuple[str, str, str]] = [
    # (short_name, tier, s3_run_dir)
    ("claude-4.6-opus", "strong", "20260217_mini-v2.0.0_claude-4-6-opus"),
    ("gpt-5.2-high", "strong", "20260217_mini-v2.0.0_gpt-5-2-high"),
    ("gemini-3-pro", "strong", "20260226_mini-v2.0.0_gemini-3-pro-high"),
    ("claude-4.5-sonnet", "strong", "20260217_mini-v2.0.0_claude-4-5-sonnet-high"),
    ("deepseek-3.2", "mid", "20260217_mini-v2.0.0_deepseek-3-2-high"),
    ("kimi-k2.5", "mid", "20260217_mini-v2.0.0_kimi-k2-5-high"),
    ("glm-5", "mid", "20260217_mini-v2.0.0_glm-5-high"),
    ("qwen3-coder-480b", "mid", "20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct"),
    ("gpt-5-mini", "weak", "20260217_mini-v2.0.0_gpt-5-mini"),
    ("devstral-small", "weak", "20251209_mini-v1.17.2_devstral-small-2512"),
    ("qwen2.5-coder-32b", "weak", "20250803_mini-v1.0.0_qwen2-5-coder-32b-instruct"),
    ("gpt-4o", "weak", "20250720_mini-v0.0.0-gpt-4o-2024-11-20"),
]


def fetch_text(url: str) -> str | None:
    for attempt in range(4):
        try:
            r = requests.get(url, headers={"User-Agent": "comp-ut-paper"}, timeout=25)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == 3:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_one(short: str, tier: str, run_dir: str, instance_id: str) -> Dict[str, Any]:
    out_dir = SUB_DIR / instance_id / short
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_file = out_dir / "patch.diff"
    report_file = out_dir / "report.json"

    if not patch_file.exists():
        patch_txt = fetch_text(f"{S3_BASE}/{run_dir}/logs/{instance_id}/patch.diff")
        if patch_txt is not None:
            patch_file.write_text(patch_txt, encoding="utf-8")
    else:
        patch_txt = patch_file.read_text(encoding="utf-8")

    if not report_file.exists():
        rep_txt = fetch_text(f"{S3_BASE}/{run_dir}/logs/{instance_id}/report.json")
        if rep_txt is not None:
            report_file.write_text(rep_txt, encoding="utf-8")
    else:
        rep_txt = report_file.read_text(encoding="utf-8")

    resolved = None
    if rep_txt:
        try:
            rep = json.loads(rep_txt)
            inner = rep.get(instance_id, rep)
            if isinstance(inner, dict) and "resolved" in inner:
                resolved = bool(inner["resolved"])
        except Exception:
            pass

    has_patch = bool(patch_txt and patch_txt.strip())
    return {
        "instance_id": instance_id,
        "model": short,
        "tier": tier,
        "run_dir": run_dir,
        "has_patch": has_patch,
        "patch_len": len(patch_txt or ""),
        "orig_resolved": resolved,
    }


def main() -> None:
    mvp_meta = json.loads((DATA_DIR / "mvp10_candidates.json").read_text(encoding="utf-8"))
    tasks = [t["instance_id"] for t in mvp_meta["selected_mvp10"]]

    jobs = [(short, tier, run_dir, tid) for tid in tasks for (short, tier, run_dir) in PANEL_MODELS]
    results: List[Dict[str, Any]] = []
    print(f"Fetching {len(jobs)} (task x model) public patches & reports from S3...")
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_one, *j) for j in jobs]
        for f in cf.as_completed(futs):
            results.append(f.result())

    by_task: Dict[str, List[Dict[str, Any]]] = {tid: [] for tid in tasks}
    for r in results:
        by_task[r["instance_id"]].append(r)

    summary_path = DATA_DIR / "mvp10_orig_matrix.json"
    summary_path.write_text(json.dumps({"panel": PANEL_MODELS, "by_task": by_task}, indent=2), encoding="utf-8")

    print(f"\n{'Instance ID':<38} {'Patches':>7} {'OrigPass':>8} {'OrigFail':>8}  Pass-by-Tier (S/M/W)")
    print("-" * 82)
    for tid in tasks:
        rows = by_task[tid]
        n_patch = sum(1 for r in rows if r["has_patch"])
        n_pass = sum(1 for r in rows if r["orig_resolved"] is True)
        n_fail = sum(1 for r in rows if r["orig_resolved"] is False)
        s_pass = sum(1 for r in rows if r["tier"] == "strong" and r["orig_resolved"] is True)
        m_pass = sum(1 for r in rows if r["tier"] == "mid" and r["orig_resolved"] is True)
        w_pass = sum(1 for r in rows if r["tier"] == "weak" and r["orig_resolved"] is True)
        print(f"{tid:<38} {n_patch:>4}/12 {n_pass:>5}/12 {n_fail:>5}/12   {s_pass}/4  {m_pass}/4  {w_pass}/4")
    print(f"\nSaved matrix to {summary_path}")


if __name__ == "__main__":
    main()
