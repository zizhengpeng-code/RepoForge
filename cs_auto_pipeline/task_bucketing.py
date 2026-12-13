"""Tiered Task Bucketing & Archival Router (P1-3).

Replaces all-or-nothing discard with a two-layer contract:
  1. Hard Floor (MUST PASS or REJECT): anti-leak lint + valid reproducer + 3x deterministic
     zero-FNR calibration (`golden_1/2/3` 100% pass, `nop_1/2/3` identical functional failures).
  2. Bucket Routing (for all Hard-Floor survivors):
       - `code_sense_hard`: full sweet-spot multi-module heterogeneous traps (Stage 2 + Stage 3 verified)
       - `code_sense_medium`: 2+ files / 2+ independent trap signatures or mid-band model gap
       - `rlvr_train`: 3x zero-FNR deterministic tasks suitable for RLVR/DPO reward verification
       - `easy_or_single_trap`: deterministic clean tasks below hard differentiation threshold
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from config import utc_now, write_json

VALID_BUCKET_MODES = ("strict_reject", "tiered_archive")
ALL_BUCKETS = (
    "code_sense_hard_verified",
    "code_sense_hard",
    "code_sense_medium",
    "rlvr_train",
    "easy_or_single_trap",
)


def classify_stage2_bucket(
    *,
    golden_ok: bool,
    nop_ok: bool,
    n_func_uts: int,
    files_caught: list[str],
    min_files_caught: int,
    distinct_trap_sigs: int | None,
    trap_gate_passed: bool,
    hunk_gate_passed: bool,
    surface_ok: bool,
    cluster_ok: bool = True,
    lazy_gate_passed: bool = True,
    bucket_mode: str = "tiered_archive",
    strict_reject_reason: str | None = None,
) -> dict[str, Any]:
    """Classify a calibrated Stage 2 task into a quality bucket or REJECT.

    - Tasks failing the 3x zero-FNR Hard Floor are ALWAYS rejected regardless of `bucket_mode`.
    - Under `bucket_mode="strict_reject"`, preserves legacy all-or-nothing rejection.
    - Under `bucket_mode="tiered_archive"`, routes Hard-Floor survivors to the appropriate tier.
    """
    if bucket_mode not in VALID_BUCKET_MODES:
        raise ValueError(f"Unknown bucket_mode={bucket_mode!r}; expected one of {VALID_BUCKET_MODES}")

    # Hard Floor: 3x deterministic zero-FNR calibration is non-negotiable
    if not golden_ok:
        return {
            "status": "REJECT",
            "bucket": None,
            "stage3_eligible": False,
            "rlvr_eligible": False,
            "reject_reason": "stage2_golden_3x_failed_or_nondeterministic",
            "missed_hard_gates": ["golden_3x"],
        }
    if not nop_ok or n_func_uts < 4:
        return {
            "status": "REJECT",
            "bucket": None,
            "stage3_eligible": False,
            "rlvr_eligible": False,
            "reject_reason": strict_reject_reason or f"stage2_nop_3x_mismatch(func={n_func_uts})",
            "missed_hard_gates": ["nop_3x"],
        }

    missed: list[str] = []
    if not trap_gate_passed:
        missed.append("trap_diversity_gate")
    if len(files_caught) < int(min_files_caught):
        missed.append(f"files_caught({len(files_caught)}<{min_files_caught})")
    if not cluster_ok:
        missed.append("cluster_independence")
    if not surface_ok:
        missed.append("surface_partial_caught")
    if not hunk_gate_passed:
        missed.append("hunk_coverage_gate")
    if not lazy_gate_passed:
        missed.append("surface_lazy_gate")

    if not missed:
        return {
            "status": "FROZEN_PASS",
            "bucket": "code_sense_hard",
            "stage3_eligible": True,
            "rlvr_eligible": True,
            "reject_reason": None,
            "missed_hard_gates": [],
        }

    if bucket_mode == "strict_reject":
        return {
            "status": "REJECT",
            "bucket": None,
            "stage3_eligible": False,
            "rlvr_eligible": False,
            "reject_reason": strict_reject_reason or ("stage2_hard_gate_failed:" + ",".join(missed)),
            "missed_hard_gates": missed,
        }

    # Tiered archival: Hard Floor passed -> route to best-fitting reusable bucket
    sigs = int(distinct_trap_sigs or 0)
    n_files = len(files_caught)
    if n_files >= 2 and sigs >= 2 and cluster_ok:
        return {
            "status": "FROZEN_BUCKETED",
            "bucket": "code_sense_medium",
            "stage3_eligible": True,
            "rlvr_eligible": True,
            "reject_reason": None,
            "missed_hard_gates": missed,
        }
    if hunk_gate_passed and n_files >= 1:
        return {
            "status": "FROZEN_BUCKETED",
            "bucket": "rlvr_train",
            "stage3_eligible": False,
            "rlvr_eligible": True,
            "reject_reason": None,
            "missed_hard_gates": missed,
        }
    return {
        "status": "FROZEN_BUCKETED",
        "bucket": "easy_or_single_trap",
        "stage3_eligible": False,
        "rlvr_eligible": bool(n_files >= 1),
        "reject_reason": None,
        "missed_hard_gates": missed,
    }


def classify_stage3_bucket(
    stage2_bucket: str | None,
    decision: dict[str, Any],
    *,
    medium_min_gap: float = 0.05,
    bucket_mode: str = "tiered_archive",
) -> dict[str, Any]:
    """Refine a task's final bucket after Stage 3 model screening without discarding clean tasks."""
    status = str(decision.get("status") or "")
    qwen = decision.get("qwen") or {}
    astra = decision.get("astra") or {}

    if status == "INFRA_ERROR" or qwen.get("infra_error") or astra.get("infra_error"):
        return {"final_bucket": None, "rlvr_eligible": False, "note": "infra_error"}
    if qwen.get("integrity_violations") or astra.get("integrity_violations"):
        return {"final_bucket": None, "rlvr_eligible": False, "note": "integrity_violation"}

    if status in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL"):
        if stage2_bucket == "code_sense_hard":
            return {"final_bucket": "code_sense_hard_verified", "rlvr_eligible": True, "note": "verified_sweet_spot"}
        return {"final_bucket": "code_sense_medium", "rlvr_eligible": True, "note": "verified_medium"}

    if status == "SKIPPED_STAGE3":
        return {
            "final_bucket": stage2_bucket or "rlvr_train",
            "rlvr_eligible": True,
            "note": "stage3_skipped_by_profile",
        }

    if bucket_mode == "strict_reject":
        return {"final_bucket": None, "rlvr_eligible": False, "note": str(decision.get("reason") or "rejected")}

    # Tiered archival on Stage 3 non-sweet-spot tasks (still 3x zero-FNR deterministic!)
    gap = decision.get("astra_minus_qwen_gap")
    q_rate = qwen.get("ut_pass_rate")
    if isinstance(gap, (int, float)) and gap >= medium_min_gap:
        return {"final_bucket": "code_sense_medium", "rlvr_eligible": True, "note": f"mid_gap({gap*100:+.1f}%)"}
    if isinstance(q_rate, (int, float)) and q_rate >= 0.80:
        return {"final_bucket": "easy_or_single_trap", "rlvr_eligible": True, "note": f"easy_for_cheap_model({q_rate*100:.1f}%)"}
    if stage2_bucket in ("code_sense_hard", "code_sense_medium", "rlvr_train"):
        return {"final_bucket": "rlvr_train", "rlvr_eligible": True, "note": f"archived_from_{stage2_bucket}"}
    return {"final_bucket": "easy_or_single_trap", "rlvr_eligible": True, "note": "archived_deterministic_task"}


def write_bucket_index(run_dir: Path, entries: list[dict[str, Any]], *, stage: str) -> Path:
    """Write `run_dir/bucket_index.json` and per-bucket index manifests under `run_dir/buckets/<bucket>/`."""
    run_dir = Path(run_dir)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for item in entries:
        b = item.get("final_bucket") or item.get("bucket")
        if not b:
            continue
        by_bucket.setdefault(str(b), []).append(item)

    counts = {b: len(items) for b, items in sorted(by_bucket.items())}
    source_counts: dict[str, int] = {}
    for item in entries:
        b = item.get("final_bucket") or item.get("bucket")
        if not b:
            continue
        src = str(item.get("issue_source") or "github_independent_issue")
        source_counts[src] = source_counts.get(src, 0) + 1
    summary = {
        "stage": stage,
        "generated_at": utc_now(),
        "total_archived": sum(counts.values()),
        "bucket_counts": counts,
        "issue_source_counts": source_counts,
        "buckets": by_bucket,
    }
    index_path = run_dir / "bucket_index.json"
    write_json(index_path, summary)

    buckets_root = run_dir / "buckets"
    for bname, items in by_bucket.items():
        write_json(
            buckets_root / bname / "index.json",
            {
                "bucket": bname,
                "stage": stage,
                "generated_at": utc_now(),
                "count": len(items),
                "tasks": items,
            },
        )
    return index_path
