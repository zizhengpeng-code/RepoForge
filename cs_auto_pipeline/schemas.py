"""Lightweight cross-stage schema contracts for cs_auto_pipeline (Single Source of Truth)."""
from __future__ import annotations

from typing import Any

from docker_exec import normalize_pythonpath_rel
from rules_registry import (
    PROTECTED_PATH_PREFIXES,
    VALID_BUCKETS as _REG_BUCKETS,
    VALID_ISSUE_SOURCES as _REG_ISSUE_SOURCES,
)

VALID_ISSUE_SOURCES: set[str] = set(_REG_ISSUE_SOURCES)
VALID_BUCKETS: set[str] = set(_REG_BUCKETS)


class SchemaValidationError(ValueError):
    """Raised when a cross-stage artifact violates its required structural contract."""


def _req_strs(obj: Any, fields: tuple[str, ...], label: str) -> None:
    if not isinstance(obj, dict):
        raise SchemaValidationError(f"{label} must be a dict, got {type(obj).__name__}")
    for k in fields:
        if not isinstance(obj.get(k), str) or not obj[k].strip():
            raise SchemaValidationError(f"{label} missing required non-empty string field '{k}'")


def validate_task_manifest(manifest: dict[str, Any], *, strict_files: bool = False) -> dict[str, Any]:
    """Validate and normalize a frozen `version_manifest.json` dict at Stage 2/3/4 boundaries."""
    _req_strs(manifest, ("task_id", "runner_image"), "manifest")
    issue_src = manifest.get("issue_source", "github_independent_issue")
    if issue_src not in VALID_ISSUE_SOURCES:
        raise SchemaValidationError(f"manifest invalid issue_source={issue_src!r}; expected {sorted(VALID_ISSUE_SOURCES)}")
    bucket = manifest.get("bucket")
    if bucket is not None and bucket not in VALID_BUCKETS:
        raise SchemaValidationError(f"manifest invalid bucket={bucket!r}; expected {sorted(VALID_BUCKETS)}")
    pp_raw = manifest.get("pythonpath_rel", ".")
    if not isinstance(pp_raw, (str, list)) or (isinstance(pp_raw, list) and not all(isinstance(x, str) for x in pp_raw)):
        raise SchemaValidationError("manifest 'pythonpath_rel' must be str or list[str]")
    prot = manifest.get("protected_rel", list(PROTECTED_PATH_PREFIXES))
    if not isinstance(prot, list) or not all(isinstance(x, str) for x in prot):
        raise SchemaValidationError("manifest 'protected_rel' must be a list of strings")
    if strict_files and not (isinstance(manifest.get("files_sha256"), dict) and manifest["files_sha256"]):
        raise SchemaValidationError("manifest missing non-empty 'files_sha256' integrity map")
    return {**manifest, "issue_source": issue_src, "pythonpath_rel": normalize_pythonpath_rel(pp_raw), "protected_rel": list(prot)}


def validate_stage1_candidate(cand: dict[str, Any]) -> dict[str, Any]:
    """Validate a Stage 1 -> Stage 2 candidate record."""
    _req_strs(cand, ("candidate_id", "repo", "commit_sha", "base_sha", "golden_patch"), "candidate")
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
        if t.get("bucket") is not None and t["bucket"] not in VALID_BUCKETS:
            raise SchemaValidationError(f"stage2_report.tasks[{idx}] has invalid bucket={t['bucket']!r}")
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
