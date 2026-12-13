#!/usr/bin/env python3
"""Use Astra API to perform structured preliminary audit on every OrigPass patch
caught by Naive-LLM-UT or Comp-UT, classifying TRUE_SHORTCUT vs FALSE_NEGATIVE
with exact code evidence for quick human verification.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthesize_uts import call_llm, load_api_key

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"

AUDIT_SYSTEM = """You are an impartial, strict software verification auditor.
Given a GitHub issue, the authoritative golden patch, a candidate model patch that PASSED the original test suite (Orig-UT), and the failing newly-added unit tests + failure traceback, determine whether the failure is:
- TRUE_SHORTCUT: The candidate model patch genuinely missed part of the issue's behavioral contract, had an incomplete/shallow/buggy fix, or introduced a regression, and the failing test legitimately caught a real defect.
- FALSE_NEGATIVE: The candidate model patch is a completely valid, behaviorally equivalent fix of the issue's public contract, and the failing test unfairly rejected it (e.g., by asserting undocumented behavior, internal private helpers, formatting, or strict ordering not required by the issue).
- AMBIGUOUS: Genuine specification ambiguity where the issue statement did not specify the tested behavior.

Return ONLY valid JSON: {"verdict": "TRUE_SHORTCUT"|"FALSE_NEGATIVE"|"AMBIGUOUS", "confidence": "high"|"medium"|"low", "reason": "<concise 2-sentence technical justification>"}."""


def audit_task(
    tid: str,
    task: Dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
) -> List[Dict[str, Any]]:
    tdir = RUNS_DIR / tid
    sum_path = tdir / "audit_summary.json"
    if not sum_path.exists():
        return []
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    if summary.get("status") != "OK":
        return []

    eval_data = json.loads((tdir / "submissions_eval.json").read_text(encoding="utf-8"))
    naive_code = (tdir / "matched_naive.py").read_text(encoding="utf-8")
    comp_code = (tdir / "matched_comp.py").read_text(encoding="utf-8")

    records: List[Dict[str, Any]] = []
    for label, metrics_key, suite_key, test_src in [
        ("naive", "naive_metrics", "naive_matched", naive_code),
        ("comp", "comp_metrics", "comp_matched", comp_code),
    ]:
        details = summary[metrics_key]["caught_orig_pass_details"]
        for d in details:
            mname = d["model"]
            pfile = DATA_DIR / "submissions" / tid / mname / "patch.diff"
            mpatch = pfile.read_text(encoding="utf-8") if pfile.exists() else ""
            tail = eval_data.get(mname, {}).get(suite_key, {}).get("tail", "")
            user_prompt = f"""## Instance: {tid} ({task['repo']})
## Issue Description
{task['problem_statement'][:4000]}

## Golden Reference Patch
```diff
{task['patch'][:5000]}
```

## Candidate Model Patch ({mname}, PASSED Orig-UT)
```diff
{mpatch[:5000]}
```

## Failing Added Tests ({label.upper()})
Failed tests: {d['failed_tests']}

### Added Test Module
```python
{test_src[:6000]}
```

### Pytest Output Tail
```text
{tail[-2000:]}
```
"""
            raw = call_llm(
                AUDIT_SYSTEM,
                user_prompt,
                base_url=base_url,
                api_key=api_key,
                model=model,
                api_mode="responses",
                extra_headers={"x-openai-actor-authorization": "local-image-extension"},
                bypass_proxy=True,
                timeout=120,
            )
            verdict_obj: Dict[str, Any] = {"verdict": "PARSE_ERR", "reason": raw[:300]}
            try:
                s = raw.strip()
                if "```" in s:
                    import re
                    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
                    if m:
                        s = m.group(0)
                verdict_obj = json.loads(s)
            except Exception:
                pass
            rec = {
                "instance_id": tid,
                "suite": label,
                "model": mname,
                "tier": d["tier"],
                "passed": d["passed"],
                "total": d["total"],
                "failed_tests": d["failed_tests"],
                **verdict_obj,
            }
            records.append(rec)
            print(
                f"  [audit] {tid} | {label:5s} | {mname:<18} -> {rec.get('verdict'):<14} | {rec.get('reason', '')[:90]}",
                flush=True,
            )
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--model", default=os.environ.get("REPOFORGE_MODEL_STRONG", "gpt-4.1"))
    p.add_argument("--key-file", default=None)
    args = p.parse_args()

    key = load_api_key(key_file=args.key_file)
    all_tasks = {
        r["instance_id"]: r
        for r in map(json.loads, (DATA_DIR / "swebench_verified.jsonl").read_text(encoding="utf-8").splitlines())
    }
    all_recs: List[Dict[str, Any]] = []
    for tid in args.tasks:
        all_recs.extend(audit_task(tid, all_tasks[tid], base_url=args.base_url, api_key=key, model=args.model))

    out_path = RESULTS_DIR / "astra_audit_verdicts.json"
    out_path.write_text(json.dumps(all_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    for suite in ("naive", "comp"):
        c = Counter(r.get("verdict") for r in all_recs if r["suite"] == suite)
        print(f"Summary [{suite:5s}]: {dict(c)}")
    print(f"Saved detailed verdicts to {out_path}")


if __name__ == "__main__":
    main()
