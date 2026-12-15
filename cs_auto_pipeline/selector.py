"""Shared bitmask + CELF test-selection engine (two-phase orthogonal & BranchCov-Reset; fixes I4a & I4b)."""
from __future__ import annotations
import heapq
from typing import Any

def _col_priority(name: str) -> tuple[int, str]:
    if name.startswith("rollout_fail:"):
        return (0, name)
    if name.startswith("bcov_diff:"):
        return (1, name)
    if name.startswith(("func_hunk_", "func_cluster_")):
        return (3, name)
    return (4, name) if name.startswith(("bcov:", "reg_bcov:")) else (2, name)

def _alloc_reg_budget(k: int, alpha: float, n_valid_regs: int, has_func: bool) -> int:
    if k <= 0 or alpha <= 0 or n_valid_regs <= 0:
        return 0
    cap = k - 1 if (has_func and alpha < 1.0) else k
    return 0 if cap <= 0 else min(n_valid_regs, cap, max(1, int(round(alpha * k))))

def _pack_masks(rows: dict[str, list[int]], m: int) -> tuple[list[str], list[int]]:
    names, masks = [], []
    for t in sorted(rows.keys()):
        if m and (mk := int("".join("1" if rows[t][i] else "0" for i in range(m - 1, -1, -1)), 2)):
            names.append(t)
            masks.append(mk)
    return names, masks

def _iter_bits(x: int):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb

def _update_neighbor_jacc(
    bm: int,
    bp: int,
    alive: list[bool],
    masks: list[int],
    pops: list[int],
    col_to_idxs: list[list[int]],
    max_jacc: list[float],
) -> None:
    seen: set[int] = set()
    for ci in _iter_bits(bm):
        seen.update(col_to_idxs[ci])
    for ti in seen:
        if alive[ti]:
            inter = (masks[ti] & bm).bit_count()
            max_jacc[ti] = max(max_jacc[ti], inter / (pops[ti] + bp - inter))


def deduplicate_behavior_columns(rows: dict[str, list[int]], columns: list[str]) -> tuple[dict[str, list[int]], list[str], dict[str, Any]]:
    """Collapse behaviorally identical columns & drop all-zero columns (100% permutation-invariant)."""
    if not rows or not columns:
        return {t: [] for t in rows}, [], {
            "raw_columns": len(columns),
            "dead_zero_columns": len(columns),
            "dedup_columns": 0,
            "merged_groups": [],
        }
    test_order = sorted(rows.keys())
    m = min(len(columns), *(len(rows[t]) for t in test_order))
    vec_to_cols: dict[tuple[int, ...], list[tuple[int, str]]] = {}
    dead_zero = 0
    for j, col_vals in enumerate(zip(*(rows[t][:m] for t in test_order))):
        if not any(col_vals):
            dead_zero += 1
        else:
            vec_to_cols.setdefault(col_vals, []).append((j, columns[j]))
    kept = []
    for col_vals, members in vec_to_cols.items():
        members.sort(key=lambda item: _col_priority(item[1]))
        kept.append((_col_priority(members[0][1]), members[0][0], members[0][1], [n for _, n in members], sum(col_vals)))
    kept.sort(key=lambda item: item[0])
    kept_idx, dedup_cols = [it[1] for it in kept], [it[2] for it in kept]
    merged = [{"canonical": it[2], "members": it[3], "kill_count": it[4]} for it in kept if len(it[3]) > 1]
    return {t: [rows[t][j] for j in kept_idx] for t in rows}, dedup_cols, {
        "raw_columns": m,
        "dead_zero_columns": dead_zero,
        "dedup_columns": len(dedup_cols),
        "merged_groups": merged,
    }


def select_reg(rows: dict[str, list[int]], budget: int) -> list[str]:
    """Fast int-bitmask incremental-Jaccard greedy selector for regression channel."""
    if not rows or budget <= 0:
        return []
    names, masks = _pack_masks(rows, min(len(r) for r in rows.values()))
    if not names:
        return []
    pops, alive, seen, max_ov, cov, out = [mk.bit_count() for mk in masks], [True] * len(names), set(), [0.0] * len(names), 0, []
    while len(out) < budget and (pool := [i for i in range(len(names)) if alive[i] and masks[i] not in seen]):
        inv = ~cov
        bi = max(pool, key=lambda i: ((masks[i] & inv).bit_count(), -max_ov[i], -pops[i]))
        out.append(names[bi])
        alive[bi] = False
        bm, bp = masks[bi], pops[bi]
        seen.add(bm)
        cov |= bm
        for i in pool:
            if alive[i] and masks[i] not in seen and (inter := (masks[i] & bm).bit_count()):
                max_ov[i] = max(max_ov[i], inter / (pops[i] + bp - inter))
    return out


def _default_gate(profile: Any, trap_sig_counts: dict[Any, int], n_func: int, *, respect_hard: bool = True) -> dict[str, Any]:
    dist = sorted(trap_sig_counts.values(), reverse=True)
    max_cnt, ratio = (dist[0] if dist else 0), round((dist[0] if dist else 0) / max(1, n_func), 4)
    params = getattr(profile, "params", {}) or {}
    hard = respect_hard and bool(getattr(profile, "has_plugin", lambda _: False)("trap_diversity_gate"))
    ok = (not hard) or (len(trap_sig_counts) >= int(params.get("min_distinct_trap_sigs", 3)) and ratio <= float(params.get("max_trap_sig_ratio", 0.50)))
    return {
        "hard_gate": hard,
        "distinct_trap_sigs": len(trap_sig_counts),
        "max_trap_sig_count": max_cnt,
        "max_trap_sig_ratio": ratio,
        "distribution": dist,
        "passed": ok,
        "reason": "OK" if ok else f"trap_diversity_gate_failed(sigs={len(trap_sig_counts)},ratio={ratio})",
    }


def _prepare_channels(rows_func: dict[str, list[int]], rows_reg: dict[str, list[int]], func_cols: list[str], reg_cols: list[str] | None):
    raw_rc = list(reg_cols) if reg_cols is not None else [f"reg_{i}" for i in range(len(next(iter(rows_reg.values()), [])))]
    return (*deduplicate_behavior_columns(rows_reg, raw_rc), *deduplicate_behavior_columns(rows_func, func_cols))


def select_two_phase_bitmask(
    profile: Any,
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    audit: dict[str, dict],
    *,
    select_ast_reg_fn=None,
    reg_cols: list[str] | None = None,
    col_trap_groups: dict[str, str] | None = None,
    eval_gate_fn=None,
) -> tuple[list[str], dict[str, Any]]:
    """Two-phase bitmask + CELF orthogonal selector (`cs_k16_per_trap_cap`), strictly enforcing `|S| <= k`."""
    del col_trap_groups
    params, plugin = (getattr(profile, "params", {}) or {}), getattr(profile, "selector_plugin", "cs_k16_per_trap_cap")
    k, alpha, min_pair, per_trap_cap, strict_cap = max(0, int(params.get("k", 16))), float(params.get("alpha", 0.15)), int(params.get("min_pair", 3)), int(params.get("per_trap_cap", 3)), bool(params.get("strict_per_trap_cap", True))
    gate_fn = eval_gate_fn or _default_gate
    d_reg_r, d_reg_c, reg_stats, d_fn_r, d_fn_c, fn_stats = _prepare_channels(rows_func, rows_reg, func_cols, reg_cols)
    m = len(d_fn_c)
    remaining, masks = _pack_masks(d_fn_r, m)
    reg_ranked = list((select_ast_reg_fn or select_reg)(d_reg_r, k)) if (d_reg_c and k > 0) else []
    reg_ranked.extend(r for r in sorted(rows_reg.keys()) if r not in set(reg_ranked))
    reg_sel = reg_ranked[: _alloc_reg_budget(k, alpha, len(reg_ranked), bool(remaining))]
    if not remaining:
        return reg_sel, {
            "selector": plugin,
            "k_requested": k,
            "k_actual": len(reg_sel),
            "n_reg": len(reg_sel),
            "n_func": 0,
            "alpha": alpha,
            "phase1_core_count": 0,
            "distinct_trap_sigs": 0,
            "max_trap_sig_count": 0,
            "max_trap_sig_ratio": 1.0,
            "trap_sig_distribution": [],
            "trap_diversity_gate": gate_fn(profile, {}, 0),
            "func_dedup_stats": fn_stats,
            "reg_dedup_stats": reg_stats,
        }
    k_func = min(len(remaining), max(0, k - len(reg_sel)))
    pri_mask = sum(1 << i for i, c in enumerate(d_fn_c) if c.startswith(("func_hunk_", "func_cluster_"))) or ((1 << m) - 1)
    file_mask = sum(1 << i for i, c in enumerate(d_fn_c) if "revert_file_" in c)
    all_cov, n_rem, pops = 0, len(remaining), [mk.bit_count() for mk in masks]
    coups = [((mk & file_mask).bit_count() / file_mask.bit_count() if file_mask else 0.0) for mk in masks]
    is_pair, col_w = [(audit.get(t, {}).get("group") == "pair") for t in remaining], [2.0 if (pri_mask >> i) & 1 else 1.0 for i in range(m)]
    col_to_idxs: list[list[int]] = [[] for _ in range(m)]
    wg = [0.0] * n_rem
    for ti, mk in enumerate(masks):
        all_cov |= mk
        ws = 0.0
        for ci in _iter_bits(mk):
            col_to_idxs[ci].append(ti)
            ws += col_w[ci]
        wg[ti] = ws
    cover, cov_mask, sel_func, steps, alive, alive_ids = [0] * m, 0, [], [], [True] * n_rem, list(range(n_rem))
    trap_counts: dict[int, int] = {}
    max_jacc, cur_pairs, stopped_by_cap = [0.0] * n_rem, 0, False

    def _pick(bi: int, phase: str, new_cnt: int) -> None:
        nonlocal cov_mask, cur_pairs, alive_ids
        nm, bm, bp = remaining[bi], masks[bi], pops[bi]
        sel_func.append(nm)
        alive[bi] = False
        alive_ids = [i for i in alive_ids if i != bi]
        cur_pairs += int(is_pair[bi])
        cov_mask |= bm
        trap_counts[bm] = trap_counts.get(bm, 0) + 1
        steps.append({"test": nm, "phase": phase, "group": audit.get(nm, {}).get("group", "func"), "new_cols": new_cnt})
        for ci in _iter_bits(bm):
            c0 = cover[ci]
            cover[ci] = c0 + 1
            d = col_w[ci] * (1.0 / (2 + c0) - 1.0 / (1 + c0))
            for ti in col_to_idxs[ci]:
                wg[ti] += d
        _update_neighbor_jacc(bm, bp, alive, masks, pops, col_to_idxs, max_jacc)

    heap = [(-1, -(masks[ti] & pri_mask).bit_count(), -pops[ti], -(wg[ti] - 0.4 * coups[ti]), ti, 0) for ti in alive_ids]
    heapq.heapify(heap)
    step_no = 0
    while len(sel_func) < k_func and cov_mask != all_cov and heap:
        step_no += 1
        inv = ~cov_mask
        best_ti, best_na = -1, 0
        while heap:
            _, _, neg_na, _, ti, ver = heapq.heappop(heap)
            if not alive[ti]:
                continue
            if ver == step_no:
                best_ti, best_na = ti, -neg_na
                break
            if (na := masks[ti] & inv):
                heapq.heappush(
                    heap,
                    (-1, -(na & pri_mask).bit_count(), -na.bit_count(), -(wg[ti] - 1.5 * max_jacc[ti] - 0.4 * coups[ti]), ti, step_no),
                )
        if best_ti < 0:
            break
        _pick(best_ti, "greedy_core", best_na)
    phase1_core, inv_m = len(sel_func), 1.0 / max(1, m)
    while len(sel_func) < k_func and alive_ids:
        eligible = [ti for ti in alive_ids if trap_counts.get(masks[ti], 0) < per_trap_cap] if (strict_cap and per_trap_cap > 0) else alive_ids
        if not eligible:
            stopped_by_cap = True
            break
        active = ([ti for ti in eligible if is_pair[ti]] if cur_pairs < min_pair else []) or eligible
        active = [ti for ti in active if trap_counts.get(masks[ti], 0) == 0] or ([ti for ti in active if trap_counts.get(masks[ti], 0) < per_trap_cap] if (not strict_cap and per_trap_cap > 0) else []) or active
        best_ti = max(
            active,
            key=lambda ti: (
                wg[ti] + 1.5 / (1 + min((cover[ci] for ci in _iter_bits(masks[ti])), default=0)) - 1.5 * max_jacc[ti] - 0.5 * (pops[ti] * inv_m) - (2.0 * max(0, trap_counts.get(masks[ti], 0) - per_trap_cap + 1) if per_trap_cap > 0 else 0.0) - (1.2 * coups[ti] if coups[ti] >= 0.75 else 0.0),
                is_pair[ti],
            ),
        )
        _pick(best_ti, "orthogonal_fill_capped", 0)
    chosen = reg_sel + sel_func
    gate = gate_fn(profile, trap_counts, len(sel_func))
    return chosen, {
        "selector": plugin, "k_requested": k, "k_actual": len(chosen), "alpha": alpha, "per_trap_cap": per_trap_cap, "strict_per_trap_cap": strict_cap, "stopped_by_per_trap_cap": stopped_by_cap,
        "distinct_trap_sigs": gate["distinct_trap_sigs"], "max_trap_sig_count": gate["max_trap_sig_count"], "max_trap_sig_ratio": gate["max_trap_sig_ratio"], "trap_sig_distribution": gate["distribution"],
        "trap_diversity_gate": gate, "n_reg": len(reg_sel), "n_func": len(sel_func), "reg_active_columns": reg_stats["dedup_columns"], "phase1_core_count": phase1_core,
        "covered_cols": cov_mask.bit_count(), "coverable_cols": all_cov.bit_count(), "priority_hunk_covered": (cov_mask & pri_mask).bit_count(),
        "priority_hunk_coverable": (all_cov & pri_mask).bit_count(), "priority_hunk_total": pri_mask.bit_count(), "func_dedup_stats": fn_stats, "reg_dedup_stats": reg_stats,
        "dedup_func_columns": d_fn_c, "dedup_reg_columns": d_reg_c, "coverage": cover, "steps": [{"test": t, "phase": "reg_channel", "group": "reg"} for t in reg_sel] + steps,
    }


def greedy_reset_select(
    rows_dedup: dict[str, list[int]],
    cols_dedup: list[str],
    budget: int,
    *,
    audit: dict[str, dict] | None = None,
    min_pair: int = 0,
    per_trap_cap: int = 0,
    col_trap_groups: dict[str, str] | None = None,
    diff_arc_weight: float = 3.0,
) -> tuple[list[str], dict[str, Any]]:
    """Bitmask + CELF greedy-with-reset selector over deduplicated branch-arc & hybrid rollout columns."""
    m = len(cols_dedup)
    remaining, masks = _pack_masks(rows_dedup, m) if (rows_dedup and budget > 0 and m > 0) else ([], [])
    if not remaining:
        return [], {
            "selected_count": 0,
            "reset_rounds": 0,
            "phase1_core_count": 0,
            "covered_cols": 0,
            "coverable_cols": 0,
            "diff_cols_covered": 0,
            "diff_cols_coverable": 0,
            "coverage_counts": [0] * m,
            "trap_sig_counts": {},
            "steps": [],
        }
    n, k_eff, dw = len(remaining), min(len(remaining), budget), float(diff_arc_weight)
    r_mask, d_mask = sum(1 << i for i, c in enumerate(cols_dedup) if c.startswith("rollout_fail:")), sum(1 << i for i, c in enumerate(cols_dedup) if c.startswith("bcov_diff:"))
    o_mask, f_mask, col_w = ((1 << m) - 1) ^ (r_mask | d_mask), d_mask | r_mask, [4.0 if (r_mask >> i) & 1 else (dw if (d_mask >> i) & 1 else 1.0) for i in range(m)]
    grp_map, col_gb, gid_map = col_trap_groups or {}, [0] * m, {}
    if grp_map:
        for i, c in enumerate(cols_dedup):
            if (key := grp_map.get(c) or (c if (r_mask >> i) & 1 else None)) is not None:
                col_gb[i] = 1 << gid_map.setdefault(key, len(gid_map))
    trap_sigs, all_cov, col_to_idxs = [], 0, [[] for _ in range(m)]
    for ti, mk in enumerate(masks):
        all_cov |= mk
        gm = 0
        for ci in _iter_bits(mk):
            col_to_idxs[ci].append(ti)
            gm |= col_gb[ci]
        trap_sigs.append((1, gm) if gm else (0, ((mk & f_mask) or mk) if d_mask else mk))
    pops, is_pair = [mk.bit_count() for mk in masks], [bool(audit and audit.get(t, {}).get("group") == "pair") for t in remaining]
    alive, selected, steps = [True] * n, [], []
    cov_round = ever_cov = reset_rounds = phase1_core = cur_pairs = step_no = 0
    cover_counts, inv_w, max_jacc, trap_counts, heap, heap_mode, did_reset_pending = [0] * m, list(col_w), [0.0] * n, {}, None, None, False

    def _eval(ti: int, inv_cov: int, round0: bool, need_p: int) -> tuple:
        nm = masks[ti] & inv_cov
        nr, nd, no = (nm & r_mask).bit_count(), (nm & d_mask).bit_count(), (nm & o_mask).bit_count()
        wn = 4.0 * nr + dw * nd + no
        ig = wn if round0 else sum(inv_w[ci] for ci in _iter_bits(nm))
        cp = 1.5 * max(0, trap_counts.get(trap_sigs[ti], 0) - per_trap_cap + 1) if (per_trap_cap > 0 and reset_rounds > 0) else 0.0
        return (
            -(1 if nr else 0),
            -nr,
            -(1 if nd else 0),
            -round(wn, 4),
            -round(ig - 0.5 * max_jacc[ti] - cp, 6),
            -(1 if (need_p > 0 and is_pair[ti]) else 0),
            -pops[ti],
            ti,
        )

    while len(selected) < k_eff:
        step_no += 1
        need_p = max(0, min_pair - cur_pairs)
        force_p = need_p > 0 and (k_eff - len(selected)) <= need_p
        inv_cov, round0, did_reset, did_reset_pending = ~cov_round, (reset_rounds == 0), did_reset_pending, False
        if force_p or reset_rounds > 0 or heap is None or heap_mode != (reset_rounds, force_p, need_p > 0):
            if not (alive_ids := [i for i in range(n) if alive[i]]):
                break
            active = ([i for i in alive_ids if is_pair[i]] or alive_ids) if force_p else alive_ids
            if not any(masks[i] & inv_cov for i in active):
                if reset_rounds == 0 and phase1_core == 0:
                    phase1_core = len(selected)
                cov_round, inv_cov, reset_rounds, round0, did_reset = 0, ~0, reset_rounds + 1, False, True
            if reset_rounds > 0 and per_trap_cap > 0:
                active = [i for i in active if trap_counts.get(trap_sigs[i], 0) < per_trap_cap] or active
            heap = [(*_eval(ti, inv_cov, round0, need_p), step_no) for ti in active]
            heapq.heapify(heap)
            heap_mode = (reset_rounds, force_p, need_p > 0)
        best_ti = -1
        while heap:
            item = heapq.heappop(heap)
            ti, ver = item[7], item[8]
            if not alive[ti]:
                continue
            if ver == step_no:
                best_ti = ti
                break
            heapq.heappush(heap, (*_eval(ti, inv_cov, round0, need_p), step_no))
        if best_ti < 0:
            break
        if (new_mask := masks[best_ti] & inv_cov) == 0:
            if reset_rounds == 0 and phase1_core == 0:
                phase1_core = len(selected)
            cov_round, reset_rounds, heap, did_reset_pending = 0, reset_rounds + 1, None, True
            continue
        nm, bm, bp = remaining[best_ti], masks[best_ti], pops[best_ti]
        selected.append(nm)
        alive[best_ti] = False
        cur_pairs += int(is_pair[best_ti])
        cov_round |= bm
        ever_cov |= bm
        trap_counts[trap_sigs[best_ti]] = trap_counts.get(trap_sigs[best_ti], 0) + 1
        steps.append({
            "test": nm,
            "phase": f"branchcov_reset_r{reset_rounds}" if reset_rounds > 0 else "branchcov_core",
            "group": (audit or {}).get(nm, {}).get("group", "func"),
            "new_cols": new_mask.bit_count(),
            "new_diff_cols": (new_mask & d_mask).bit_count(),
            "reset_triggered": did_reset,
        })
        for ci in _iter_bits(bm):
            cover_counts[ci] += 1
            inv_w[ci] = col_w[ci] / (1.0 + cover_counts[ci])
        _update_neighbor_jacc(bm, bp, alive, masks, pops, col_to_idxs, max_jacc)
    return selected, {
        "selected_count": len(selected),
        "reset_rounds": reset_rounds,
        "phase1_core_count": phase1_core or len(selected),
        "covered_cols": ever_cov.bit_count(),
        "coverable_cols": all_cov.bit_count(),
        "diff_cols_covered": (ever_cov & d_mask).bit_count(),
        "diff_cols_coverable": (all_cov & d_mask).bit_count(),
        "coverage_counts": cover_counts,
        "trap_sig_counts": trap_counts,
        "steps": steps,
    }


def select_branch_cov_reset_bitmask(
    profile: Any,
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    audit: dict[str, dict],
    *,
    reg_cols: list[str] | None = None,
    eval_gate_fn=None,
    col_trap_groups: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Slot-3 `BranchCov-Reset` selector over bitmask+CELF engine, strictly enforcing `|S| <= k` & `I4b`."""
    params = getattr(profile, "params", {}) or {}
    k, alpha, min_pair, per_trap_cap, dw = max(0, int(params.get("k", 16))), float(params.get("alpha", 0.15)), int(params.get("min_pair", 3)), int(params.get("per_trap_cap", 3)), float(params.get("branchcov_diff_arc_weight", 3.0))
    d_reg_r, d_reg_c, reg_stats, d_fn_r, d_fn_c, fn_stats = _prepare_channels(rows_func, rows_reg, func_cols, reg_cols)
    rows_nz_cnt, valid_regs = sum(1 for r in d_fn_r.values() if any(r)), sorted(rows_reg.keys())
    n_reg = _alloc_reg_budget(k, alpha, len(valid_regs), rows_nz_cnt > 0)
    reg_sel, reg_meta = greedy_reset_select(d_reg_r, d_reg_c, n_reg, audit=audit, min_pair=0)
    reg_sel.extend([r for r in valid_regs if r not in set(reg_sel)][: max(0, n_reg - len(reg_sel))])
    sel_func, fn_meta = greedy_reset_select(
        d_fn_r,
        d_fn_c,
        min(rows_nz_cnt, max(0, k - len(reg_sel))),
        audit=audit,
        min_pair=min_pair,
        per_trap_cap=per_trap_cap,
        col_trap_groups=col_trap_groups,
        diff_arc_weight=dw,
    )
    chosen = reg_sel + sel_func
    gate = eval_gate_fn(profile, fn_meta["trap_sig_counts"], len(sel_func)) if eval_gate_fn else _default_gate(
        profile,
        fn_meta["trap_sig_counts"],
        len(sel_func),
        respect_hard=False,
    )
    return chosen, {
        "selector": getattr(profile, "selector_plugin", "branchcov_reset_k16"), "panel_mode": "branch_cov", "k_requested": k, "k_actual": len(chosen), "alpha": alpha, "diff_arc_weight": dw,
        "diff_cols_covered": fn_meta["diff_cols_covered"], "diff_cols_coverable": fn_meta["diff_cols_coverable"], "reset_rounds": fn_meta["reset_rounds"], "reg_reset_rounds": reg_meta["reset_rounds"],
        "distinct_trap_sigs": gate["distinct_trap_sigs"], "max_trap_sig_count": gate["max_trap_sig_count"], "max_trap_sig_ratio": gate["max_trap_sig_ratio"], "trap_sig_distribution": gate["distribution"],
        "trap_diversity_gate": gate, "n_reg": len(reg_sel), "n_func": len(sel_func), "reg_active_columns": reg_stats["dedup_columns"], "phase1_core_count": fn_meta["phase1_core_count"],
        "covered_cols": fn_meta["covered_cols"], "coverable_cols": fn_meta["coverable_cols"], "func_dedup_stats": fn_stats, "reg_dedup_stats": reg_stats,
        "dedup_func_columns": d_fn_c, "dedup_reg_columns": d_reg_c, "coverage": fn_meta["coverage_counts"], "steps": [{"test": t, "phase": "reg_branchcov", "group": "reg"} for t in reg_sel] + fn_meta["steps"],
    }
