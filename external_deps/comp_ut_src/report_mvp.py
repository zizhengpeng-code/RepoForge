#!/usr/bin/env python3
"""Aggregate MVP-10 results and generate a human audit sheet for OrigPass-caught patches."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    summaries: List[Dict[str, Any]] = []
    for p in sorted(RUNS_DIR.glob("*/audit_summary.json")):
        summaries.append(json.loads(p.read_text(encoding="utf-8")))

    if not summaries:
        print("No audit_summary.json files found yet under runs/.")
        return

    lines = [
        "# Phase 1 MVP Results: Orig-UT vs Matched-Count Naive-LLM-UT vs Minimal Comp-UT",
        "",
        "| Instance ID | Yield (N/C) | Matched K | OrigPass | Caught (Naive) | Caught (Comp) | Jaccard (Naive -> Comp) | UniqSig (N -> C) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    tot_orig_pass = 0
    tot_caught_naive = 0
    tot_caught_comp = 0
    jacc_n: List[float] = []
    jacc_c: List[float] = []
    audit_lines = [
        "# Human Audit Sheet: Patches Passing Orig-UT but Caught by Naive-UT / Comp-UT",
        "",
        "For each case below, verify whether the caught patch is a **TRUE_SHORTCUT (incomplete/buggy)** or **FALSE_NEGATIVE (over-constrained test)**.",
        "",
    ]

    for s in summaries:
        tid = s["instance_id"]
        yn, yc, k = s["yield_naive"], s["yield_comp"], s["matched_k"]
        if s.get("status") != "OK":
            lines.append(f"| `{tid}` | {yn}/{yc} | 0 | - | - | - | - | - |")
            continue
        nm, cm = s["naive_metrics"], s["comp_metrics"]
        op = nm["orig_pass_count"]
        cn = nm["caught_orig_pass_count"]
        cc = cm["caught_orig_pass_count"]
        tot_orig_pass += op
        tot_caught_naive += cn
        tot_caught_comp += cc
        jacc_n.append(nm["mean_pairwise_jaccard"])
        jacc_c.append(cm["mean_pairwise_jaccard"])
        lines.append(
            f"| `{tid}` | {yn}/{yc} | {k} | {op}/12 | {cn}/{op} | **{cc}/{op}** | "
            f"{nm['mean_pairwise_jaccard']:.3f} -> **{cm['mean_pairwise_jaccard']:.3f}** | "
            f"{nm['unique_sig_ratio']:.2f} -> **{cm['unique_sig_ratio']:.2f}** |"
        )

        # Build human audit details
        eval_file = RUNS_DIR / tid / "submissions_eval.json"
        eval_data = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.exists() else {}
        if cn > 0 or cc > 0:
            audit_lines.append(f"## `{tid}` (Matched K={k})")
            for label, details, suite_key in [
                ("Naive-LLM-UT", nm["caught_orig_pass_details"], "naive_matched"),
                ("Comp-UT", cm["caught_orig_pass_details"], "comp_matched"),
            ]:
                if not details:
                    continue
                audit_lines.append(f"### Caught by {label} ({len(details)}/{op} OrigPass models)")
                for d in details:
                    m = d["model"]
                    tail = eval_data.get(m, {}).get(suite_key, {}).get("tail", "")
                    audit_lines.append(
                        f"- **`{m}` ({d['tier']})**: passed `{d['passed']}/{d['total']}`, "
                        f"failed={d['failed_tests']}"
                    )
                    if tail:
                        snippet = tail.strip().splitlines()[-8:]
                        audit_lines.append("  ```text\n  " + "\n  ".join(snippet) + "\n  ```")
            audit_lines.append("")

    if jacc_n:
        lines.append(
            f"| **TOTAL / MEAN ({len(jacc_n)} tasks)** | - | - | {tot_orig_pass} | "
            f"{tot_caught_naive}/{tot_orig_pass} | **{tot_caught_comp}/{tot_orig_pass}** | "
            f"{sum(jacc_n)/len(jacc_n):.3f} -> **{sum(jacc_c)/len(jacc_c):.3f}** | - |"
        )

    rep_path = RESULTS_DIR / "mvp_report.md"
    audit_path = RESULTS_DIR / "human_audit_cases.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {rep_path} and {audit_path}")


if __name__ == "__main__":
    main()
