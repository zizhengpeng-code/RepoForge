#!/usr/bin/env python3
"""Recipe 4: Use RepoToTask's `BranchCov-Reset` as a standalone zero-mutant test selector.

Run offline with zero dependencies:
    python examples/04_branchcov_selector.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cs_auto_pipeline"))

from branch_cov_panel import build_branchcov_matrices_from_arcs, select_branchcov_reset
from experience_plugins import load_profile


def main() -> None:
    # 1. Raw (file, from_line, to_line) branch arcs captured by `coverage.py --branch`
    func_arcs = {
        "test_single_01": [["pkg/core.py", 10, 11], ["pkg/core.py", 11, 12]],
        "test_single_02": [["pkg/core.py", 10, 11], ["pkg/core.py", 2, 3]],
        "test_pair_01":   [["pkg/core.py", 10, 11], ["pkg/core.py", 11, 15], ["pkg/core.py", 20, 21]],
        "test_pair_02":   [["pkg/core.py", 11, 12], ["pkg/core.py", 20, 22]],
        "test_pair_03":   [["pkg/core.py", 11, 15], ["pkg/core.py", 20, 21]],
        "test_pair_04":   [["pkg/core.py", 10, 11], ["pkg/core.py", 20, 22]],
    }
    reg_arcs = {
        "test_reg_01": [["pkg/core.py", 60, 61]],
        "test_reg_02": [["pkg/core.py", 60, 62]],
    }

    # 2. Build dual-channel matrix (`bcov_diff:*` gets 3x weight on modified lines/functions)
    mat, cols, meta = build_branchcov_matrices_from_arcs(
        func_tests=list(func_arcs.keys()),
        reg_tests=list(reg_arcs.keys()),
        func_arcs_by_test=func_arcs,
        reg_arcs_by_test=reg_arcs,
        mod_lines={"pkg/core.py": [11, 12, 20, 21]},
        unchanged_func_lines={"pkg/core.py": [60, 61, 62]},
        modified_func_spans={"pkg/core.py": [["parse", 10, 18], ["validate", 19, 25]]},
    )

    audit = {
        **{t: {"group": "pair" if "pair" in t else "single"} for t in func_arcs},
        **{t: {"group": "reg"} for t in reg_arcs},
    }

    # 3. Select K=6 tests with saturation reset (never stops early when branches saturate!)
    prof = load_profile("general_tiered", param_overrides={"k": 6, "alpha": 0.2, "min_pair": 2})
    chosen, trace = select_branchcov_reset(
        prof,
        mat["func"],
        mat["reg"],
        cols["func"],
        audit,
        reg_cols=cols["reg"],
        col_trap_groups=meta["col_trap_groups"],
    )

    print("Selected K tests:", chosen)
    print("Selection summary:", json.dumps({
        "k_actual": trace["k_actual"],
        "diff_arc_weight": trace["diff_arc_weight"],
        "diff_cols_covered": trace["diff_cols_covered"],
        "diff_cols_coverable": trace["diff_cols_coverable"],
        "reset_rounds": trace["reset_rounds"],
        "distinct_trap_sigs": trace["distinct_trap_sigs"],
    }, indent=2))


if __name__ == "__main__":
    main()
