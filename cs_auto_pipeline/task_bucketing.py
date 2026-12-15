"""Tiered Task Bucketing & Archival Router (`task_bucketing.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from config import utc_now, write_json
from rules_registry import STAGE2_HARD_FLOOR, is_finite_number

VALID_BUCKET_MODES = ("strict_reject", "tiered_archive")
ALL_BUCKETS = ("code_sense_hard_verified", "code_sense_hard", "code_sense_medium", "rlvr_train", "easy_or_single_trap")


def _s2(status: str, bucket: str | None, s3: bool, rlvr: bool, reason: str | None, missed: list[str]) -> dict[str, Any]:
    return {
        "status": status,
        "bucket": bucket,
        "stage3_eligible": s3,
        "rlvr_eligible": rlvr,
        "reject_reason": reason,
        "missed_hard_gates": missed,
    }


def classify_stage2_bucket(
    *, golden_ok: bool, nop_ok: bool, n_func_uts: int, files_caught: list[str], min_files_caught: int,
    distinct_trap_sigs: int | None, trap_gate_passed: bool, hunk_gate_passed: bool, surface_ok: bool,
    cluster_ok: bool = True, lazy_gate_passed: bool = True, bucket_mode: str = "tiered_archive",
    strict_reject_reason: str | None = None,
) -> dict[str, Any]:
    """Classify a calibrated Stage 2 task into a quality bucket or REJECT (Hard Floor non-bypassable)."""
    if bucket_mode not in VALID_BUCKET_MODES:
        raise ValueError(f"Unknown bucket_mode={bucket_mode!r}; expected one of {VALID_BUCKET_MODES}")
    min_func = int(STAGE2_HARD_FLOOR.get("min_func_uts", 4))
    if not golden_ok:
        return _s2("REJECT", None, False, False, "stage2_golden_3x_failed_or_nondeterministic", ["golden_3x"])
    if not nop_ok or n_func_uts < min_func:
        return _s2("REJECT", None, False, False, strict_reject_reason or f"stage2_nop_3x_mismatch(func={n_func_uts})", ["nop_3x"])

    missed = [lbl for failed, lbl in (
        (not trap_gate_passed, "trap_diversity_gate"),
        (len(files_caught) < int(min_files_caught), f"files_caught({len(files_caught)}<{min_files_caught})"),
        (not cluster_ok, "cluster_independence"), (not surface_ok, "surface_partial_caught"),
        (not hunk_gate_passed, "hunk_coverage_gate"), (not lazy_gate_passed, "surface_lazy_gate"),
    ) if failed]
    if not missed:
        return _s2("FROZEN_PASS", "code_sense_hard", True, True, None, [])
    if bucket_mode == "strict_reject":
        return _s2("REJECT", None, False, False, strict_reject_reason or ("stage2_hard_gate_failed:" + ",".join(missed)), missed)
    sigs, n_files = int(distinct_trap_sigs or 0), len(files_caught)
    if n_files >= 2 and sigs >= 2 and cluster_ok:
        return _s2("FROZEN_BUCKETED", "code_sense_medium", True, True, None, missed)
    if hunk_gate_passed and n_files >= 1:
        return _s2("FROZEN_BUCKETED", "rlvr_train", False, True, None, missed)
    return _s2("FROZEN_BUCKETED", "easy_or_single_trap", False, bool(n_files >= 1), None, missed)


def classify_stage3_bucket(
    stage2_bucket: str | None, decision: dict[str, Any], *, medium_min_gap: float = 0.05,
    bucket_mode: str = "tiered_archive", qwen_max_pass_rate: float | None = None, profile: Any = None,
) -> dict[str, Any]:
    """Refine a task's final bucket after Stage 3 screening while keeping behavioral-rejected tasks non-eligible."""
    status, reason = str(decision.get("status") or ""), str(decision.get("reason") or "")
    qwen, astra = decision.get("qwen") or {}, decision.get("astra") or {}

    if status == "INFRA_ERROR" or qwen.get("infra_error") or astra.get("infra_error"):
        return {"final_bucket": None, "rlvr_eligible": False, "note": "infra_error"}
    if qwen.get("integrity_violations") or astra.get("integrity_violations"):
        return {"final_bucket": None, "rlvr_eligible": False, "note": "integrity_violation"}
    if reason.startswith("behavioral_penalty_filter") or (status == "REJECT" and decision.get("rlvr_eligible") is False):
        return {"final_bucket": None, "rlvr_eligible": False, "note": reason or "behavioral_penalty_filter"}
    if status in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL"):
        is_hard = stage2_bucket == "code_sense_hard"
        return {
            "final_bucket": "code_sense_hard_verified" if is_hard else "code_sense_medium",
            "rlvr_eligible": True,
            "note": "verified_sweet_spot" if is_hard else "verified_medium",
        }
    if status == "SKIPPED_STAGE3":
        return {"final_bucket": stage2_bucket or "rlvr_train", "rlvr_eligible": True, "note": "stage3_skipped_by_profile"}
    if bucket_mode == "strict_reject":
        return {"final_bucket": None, "rlvr_eligible": False, "note": reason or "rejected"}

    q_max = float(qwen_max_pass_rate) if qwen_max_pass_rate is not None else float((getattr(
        profile,
        "params",
        None,
    ) or {}).get("qwen_max_pass_rate", 0.80))
    gap, q_rate = decision.get("astra_minus_qwen_gap"), qwen.get("ut_pass_rate")
    if is_finite_number(gap) and float(gap) >= medium_min_gap:
        return {"final_bucket": "code_sense_medium", "rlvr_eligible": True, "note": f"mid_gap({float(gap)*100:+.1f}%)"}
    if is_finite_number(q_rate) and float(q_rate) >= q_max:
        return {"final_bucket": "easy_or_single_trap", "rlvr_eligible": True, "note": f"easy_for_cheap_model({float(q_rate)*100:.1f}%)"}
    if stage2_bucket in ("code_sense_hard", "code_sense_medium", "rlvr_train"):
        return {"final_bucket": "rlvr_train", "rlvr_eligible": True, "note": f"archived_from_{stage2_bucket}"}
    return {"final_bucket": "easy_or_single_trap", "rlvr_eligible": True, "note": "archived_deterministic_task"}


def write_bucket_index(run_dir: Path, entries: list[dict[str, Any]], *, stage: str) -> Path:
    """Write `run_dir/bucket_index.json` and per-bucket index manifests under `run_dir/buckets/<bucket>/`."""
    run_dir = Path(run_dir)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    source_counts: dict[str, int] = {}
    for item in entries:
        b = item.get("final_bucket") or item.get("bucket")
        if not b or str(b) not in ALL_BUCKETS:
            continue
        by_bucket.setdefault(str(b), []).append(item)
        src = str(item.get("issue_source") or "github_independent_issue")
        source_counts[src] = source_counts.get(src, 0) + 1
    counts, now = {b: len(items) for b, items in sorted(by_bucket.items())}, utc_now()
    index_path = run_dir / "bucket_index.json"
    write_json(
        index_path,
        {
            "stage": stage,
            "generated_at": now,
            "total_archived": sum(counts.values()),
            "bucket_counts": counts,
            "issue_source_counts": source_counts,
            "buckets": by_bucket,
        },
    )
    for bname, items in by_bucket.items():
        write_json(
            run_dir / "buckets" / bname / "index.json",
            {"bucket": bname, "stage": stage, "generated_at": now, "count": len(items), "tasks": items},
        )
    return index_path
