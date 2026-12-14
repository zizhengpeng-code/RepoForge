"""Lightweight cross-stage schema contracts for cs_auto_pipeline (Single Source of Truth).

Catches cross-stage field/type drift (e.g., `pythonpath_rel` str vs list, missing required keys,
invalid `issue_source` or `bucket` labels) loudly at stage boundaries instead of failing deep
inside a Docker run or downstream stage.
"""
from __future__ import annotations

from typing import Any

from docker_exec import normalize_pythonpath_rel

VALID_ISSUE_SOURCES = {
    "github_independent_issue",
    "commit_deidentified",
    "mixed_issue_and_commit_deidentified",
    "workspace_snapshot",
    "none",
}

VALID_BUCKETS = {
    "code_sense_hard_verified",
    "code_sense_hard",
    "code_sense_medium",
    "rlvr_train",
    "easy_or_single_trap",
}


class SchemaValidationError(ValueError):
    """Raised when a cross-stage artifact violates its required structural contract."""


def validate_task_manifest(manifest: dict[str, Any], *, strict_files: bool = False) -> dict[str, Any]:
    """Validate and normalize a frozen `version_manifest.json` dict at Stage 2/3/4 boundaries.
    Returns a normalized copy (always preserving extra metadata fields)."""
    if not isinstance(manifest, dict):
        raise SchemaValidationError(f"manifest must be a dict, got {type(manifest).__name__}")
    required_str = ("task_id", "runner_image")
    for k in required_str:
        v = manifest.get(k)
        if not isinstance(v, str) or not v.strip():
            raise SchemaValidationError(f"manifest missing required non-empty string field '{k}'")

    issue_src = manifest.get("issue_source", "github_independent_issue")
    if issue_src not in VALID_ISSUE_SOURCES:
        raise SchemaValidationError(
            f"manifest invalid issue_source={issue_src!r}; expected one of {sorted(VALID_ISSUE_SOURCES)}"
        )

    bucket = manifest.get("bucket")
    if bucket is not None and bucket not in VALID_BUCKETS:
        raise SchemaValidationError(
            f"manifest invalid bucket={bucket!r}; expected one of {sorted(VALID_BUCKETS)}"
        )

    pp_raw = manifest.get("pythonpath_rel", ".")
    if not isinstance(pp_raw, (str, list)):
        raise SchemaValidationError(
            f"manifest 'pythonpath_rel' must be str or list[str], got {type(pp_raw).__name__}"
        )
    if isinstance(pp_raw, list) and not all(isinstance(x, str) for x in pp_raw):
        raise SchemaValidationError("manifest 'pythonpath_rel' list elements must all be strings")

    prot = manifest.get("protected_rel", ["reproduce_issue.py", "tests", "test", "utest"])
    if not isinstance(prot, list) or not all(isinstance(x, str) for x in prot):
        raise SchemaValidationError("manifest 'protected_rel' must be a list of strings")

    if strict_files:
        fsha = manifest.get("files_sha256")
        if not isinstance(fsha, dict) or not fsha:
            raise SchemaValidationError("manifest missing non-empty 'files_sha256' integrity map")

    norm = dict(manifest)
    norm["issue_source"] = issue_src
    norm["pythonpath_rel"] = normalize_pythonpath_rel(pp_raw)
    norm["protected_rel"] = list(prot)
    return norm


def validate_stage1_candidate(cand: dict[str, Any]) -> dict[str, Any]:
    """Validate a Stage 1 -> Stage 2 candidate record."""
    if not isinstance(cand, dict):
        raise SchemaValidationError(f"candidate must be a dict, got {type(cand).__name__}")
    for k in ("candidate_id", "repo", "commit_sha", "base_sha", "golden_patch"):
        v = cand.get(k)
        if not isinstance(v, str) or not v.strip():
            raise SchemaValidationError(f"candidate missing required non-empty string field '{k}'")
    if not isinstance(cand.get("src_files"), list) or not cand["src_files"]:
        raise SchemaValidationError("candidate 'src_files' must be a non-empty list")
    return cand


def validate_stage2_report(report: dict[str, Any]) -> dict[str, Any]:
    """Validate `stage2_report.json` before Stage 3 / Stage 4 consumption."""
    if not isinstance(report, dict) or not isinstance(report.get("tasks"), list):
        raise SchemaValidationError("stage2_report must be a dict with a 'tasks' list")
    for idx, t in enumerate(report["tasks"]):
        if not isinstance(t, dict) or not isinstance(t.get("task_id"), str) or not isinstance(t.get("status"), str):
            raise SchemaValidationError(f"stage2_report.tasks[{idx}] missing 'task_id' or 'status'")
        b = t.get("bucket")
        if b is not None and b not in VALID_BUCKETS:
            raise SchemaValidationError(f"stage2_report.tasks[{idx}] has invalid bucket={b!r}")
    return report


def validate_trial_result(res: dict[str, Any]) -> dict[str, Any]:
    """Validate a Stage 3 `result.json` record before Stage 4 co-evolution ingestion."""
    if not isinstance(res, dict):
        raise SchemaValidationError(f"trial result must be a dict, got {type(res).__name__}")
    for k in ("model_id", "whole_task_score", "ut_pass_rate"):
        if k not in res:
            raise SchemaValidationError(f"trial result missing required field '{k}'")
    if not isinstance(res.get("failed_tests", []), list):
        raise SchemaValidationError("trial result 'failed_tests' must be a list")
    return res
