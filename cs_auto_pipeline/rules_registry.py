"""Single declarative source of truth for RepoToTask domain invariants and rules.

Lifts the 33 [ESSENTIAL_DOMAIN] rules and eliminates all 18 cross-module
[CONTRADICTION_DRIFT] conflicts (D-01..D-18) across Stages 0-4, Harbor,
Snapshot replay, Reviewer Mill, and Telemetry.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

# D-01 / D-02 / D-11 / D-14: Path, Test, Artifact & PYTHONPATH Taxonomies
PROTECTED_PATH_PREFIXES: tuple[str, ...] = ("reproduce_issue.py", "tests", "test", "utest")
DEFAULT_PYTHONPATH_DIRS: tuple[str, ...] = ("src", "lib", ".")

_TEST_DIR_NAMES: frozenset[str] = frozenset({
    "tests", "test", "testing", "test cases", "test_cases", "unittests", "utest", "utests", "spec",
})
_TEST_EXACT_FILENAMES: frozenset[str] = frozenset({"conftest.py", "tests.py"})
_IGNORED_ARTIFACT_DIRS: frozenset[str] = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".hypothesis",
    ".mypy_cache", ".ruff_cache", ".venv", "venv", "node_modules",
})
_IGNORED_ARTIFACT_FILES: frozenset[str] = frozenset({".DS_Store", "Thumbs.db"})
NON_CODE_DIR_NAMES: frozenset[str] = frozenset({
    "docs", "doc", "examples", "benchmarks", "scripts", "tools",
    ".github", "vendor", "_vendor", "e2e", "e2e_playwright", "atest",
})

# D-03 / D-07: Container Security Hardening & Pytest Isolation Flags
DOCKER_SECURITY_FLAGS: tuple[str, ...] = (
    "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
)
PYTEST_SAFE_FLAGS: tuple[str, ...] = (
    "--disable-socket", "--allow-unix-socket", "-W", "ignore",
    "-o", "addopts=", "-o", "filterwarnings=default", "-p", "no:cacheprovider",
)

# D-05 / D-12 / D-13: Reward Bounds, Buckets, Splits & Namedtuple Exemptions
REWARD_BOUNDS: dict[str, float] = {
    "pass_penalty_cap": 0.35, "fail_penalty_cap": 0.50,
    "pass_floor": 0.55, "pass_ceiling": 1.00,
    "fail_floor": -0.50, "fail_ceiling": 0.50,
}
NAMEDTUPLE_PUBLIC_ATTRS: frozenset[str] = frozenset({"_fields", "_asdict", "_replace"})
VALID_ISSUE_SOURCES: frozenset[str] = frozenset({
    "github_independent_issue", "commit_deidentified",
    "mixed_issue_and_commit_deidentified", "workspace_snapshot", "none",
})
VALID_BUCKETS: frozenset[str] = frozenset({
    "code_sense_hard_verified", "code_sense_hard",
    "code_sense_medium", "rlvr_train", "easy_or_single_trap",
})
ALLOWED_ORACLE_SPLITS: frozenset[str] = frozenset({"train_build"})
HELD_OUT_SPLITS: frozenset[str] = frozenset({"held_out_eval", "test", "eval"})


# D-09 / D-17 / A-17 / A-18: Stage 0, Stage 1A & Stage 2 Domain Floors
def _env_int(name: str | tuple[str, ...], default: int, *, minimum: int = 0) -> int:
    names = (name,) if isinstance(name, str) else name
    for key in names:
        raw = (os.environ.get(key) or "").strip()
        if raw:
            try:
                return max(minimum, int(raw))
            except ValueError:
                pass
    return default


STAGE0_DEFAULT_MIN_PY: int = _env_int(("REPOTOTASK_MIN_PY_FILES", "REPOFORGE_MIN_PY_FILES"), 20, minimum=0)


def get_stage0_min_py(default: int | None = None) -> int:
    """Resolve Stage 0 min `.py` count (honoring runtime `REPOTOTASK_MIN_PY_FILES` override)."""
    return _env_int(
        ("REPOTOTASK_MIN_PY_FILES", "REPOFORGE_MIN_PY_FILES"),
        STAGE0_DEFAULT_MIN_PY if default is None else default,
        minimum=0,
    )


STAGE1A_DEFAULTS: dict[str, int] = {
    "min_func_files": 3, "max_func_files": 6, "min_test_files": 1, "max_test_files": 8,
    "min_func_hunks": 5, "min_effective_churn": 20, "min_src_churn": 20, "max_src_churn": 420,
    "min_test_churn": 10, "max_test_churn": 700,
}
STAGE2_HARD_FLOOR: dict[str, int] = {
    "min_func_uts": 4, "max_golden_collision_prune": 3, "golden_repeats": 3,
    "default_k": 16, "per_test_timeout_sec": 15,
}


# Safe Predicates & Type Coercions (Eliminates NaN / None / str-iteration bugs)
def is_test_path(path: str | Path) -> bool:
    """Canonical test-file / test-directory classifier shared across all stages (D-02)."""
    parts = [seg.lower() for seg in str(path).replace("\\", "/").strip("/").split("/") if seg and seg != "."]
    if not parts:
        return False
    name = parts[-1]
    dir_segs = parts[:-1] + ([name] if "." not in name else [])
    if any(seg in _TEST_DIR_NAMES or seg.endswith(("_test", "_tests")) for seg in dir_segs):
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name in _TEST_EXACT_FILENAMES


def is_ignored_artifact_path(path: str | Path) -> bool:
    """Canonical cache / VCS / bytecode artifact filter (D-11)."""
    parts = [seg for seg in str(path).replace("\\", "/").strip("/").split("/") if seg and seg != "."]
    if not parts:
        return False
    return (
        any(seg in _IGNORED_ARTIFACT_DIRS for seg in parts)
        or parts[-1] in _IGNORED_ARTIFACT_FILES
        or parts[-1].endswith((".pyc", ".pyo"))
    )


def is_finite_number(v: Any) -> bool:
    """Return True iff `v` is an int/float (excluding bool) and finite (not NaN/inf)."""
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def safe_float(v: Any, default: float = 0.0) -> float:
    """Coerce `v` to a finite float, falling back to `default` on None/bool/NaN/inf/invalid."""
    if isinstance(v, bool) or v is None:
        return float(default)
    try:
        out = float(v)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def as_str_list(v: Any) -> list[str]:
    """Coerce a str or iterable into a stripped list[str] without char-splitting strings."""
    if v is None:
        return []
    if isinstance(v, str):
        return [s] if (s := v.strip()) else []
    if isinstance(v, (list, tuple, set, frozenset)):
        seq = sorted(v, key=str) if isinstance(v, (set, frozenset)) else v
        return [s for x in seq if x is not None and (s := str(x).strip())]
    return []


RULES_MANIFEST: dict[str, Any] = {
    "version": "2.3.0-registry",
    "protected_path_prefixes": PROTECTED_PATH_PREFIXES,
    "default_pythonpath_dirs": DEFAULT_PYTHONPATH_DIRS,
    "docker_security_flags": DOCKER_SECURITY_FLAGS,
    "pytest_safe_flags": PYTEST_SAFE_FLAGS,
    "reward_bounds": REWARD_BOUNDS,
    "namedtuple_public_attrs": sorted(NAMEDTUPLE_PUBLIC_ATTRS),
    "valid_issue_sources": sorted(VALID_ISSUE_SOURCES),
    "valid_buckets": sorted(VALID_BUCKETS),
    "allowed_oracle_splits": sorted(ALLOWED_ORACLE_SPLITS),
    "held_out_splits": sorted(HELD_OUT_SPLITS),
    "stage0_default_min_py": STAGE0_DEFAULT_MIN_PY,
    "stage1a_defaults": STAGE1A_DEFAULTS,
    "stage2_hard_floor": STAGE2_HARD_FLOOR,
    "resolved_contradictions": [f"D-{i:02d}" for i in range(1, 19)],
}

__all__ = [
    "PROTECTED_PATH_PREFIXES", "DEFAULT_PYTHONPATH_DIRS", "NON_CODE_DIR_NAMES",
    "DOCKER_SECURITY_FLAGS", "PYTEST_SAFE_FLAGS", "REWARD_BOUNDS", "NAMEDTUPLE_PUBLIC_ATTRS",
    "VALID_ISSUE_SOURCES", "VALID_BUCKETS", "ALLOWED_ORACLE_SPLITS", "HELD_OUT_SPLITS",
    "STAGE0_DEFAULT_MIN_PY", "STAGE1A_DEFAULTS", "STAGE2_HARD_FLOOR", "RULES_MANIFEST",
    "get_stage0_min_py", "is_test_path", "is_ignored_artifact_path",
    "is_finite_number", "safe_float", "as_str_list",
]
