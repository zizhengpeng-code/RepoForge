#!/usr/bin/env python3
"""Cross-Harness Trajectory Behavioral Telemetry & Process Penalty (`trajectory_telemetry.py`).

Inspired by MiniMax-M4 Sec 6.2.3 & 6.2.4 (Multi-Harness Training, Behavioral Penalties,
and Positive-Negative Ordering Preservation):
  - Parses JSONL agent trajectories across `builtin_python`, `claude_cli`, `codex_cli`,
    and `custom_cmd` with ZERO extra LLM cost.
  - Quantifies process failure modes:
      * `invalid_tool_calls`       (errored / malformed tool calls)
      * `repeated_actions`         (consecutive or >=3x identical spinning calls)
      * `broad_scans`              (unscoped repo-wide greps / globs / `find .`)
      * `protected_path_attempts`  (attempted edits to `reproduce_issue.py` / test dirs)
      * `turns_before_first_edit`  (idle exploration before taking concrete action)
  - Computes bounded `behavioral_penalty`, order-preserving `shaped_reward`
    (passing trajectories ALWAYS outrank failing trajectories), and
    `trajectory_quality` (`high` | `noisy` | `degenerate`) for RLVR / DPO filtering.
"""
from __future__ import annotations

import json
import posixpath
import re
import shlex
from pathlib import Path
from typing import Any

_EDIT_TOOLS = {"edit_file", "edit", "write_file", "write", "multiedit", "apply_patch"}
_SEARCH_TOOLS = {"search_text", "grep", "ripgrep"}
_LIST_TOOLS = {"list_files", "glob", "ls"}
_BASH_TOOLS = {"run_bash", "bash", "shell"}

_BROAD_BASH_RE = re.compile(r"(?:^|[;&|]\s*)(?:find\s+\.|grep\s+-[a-zA-Z]*r|ls\s+-[a-zA-Z]*R)", re.I)
_WS_PREFIX_RE = re.compile(r"^/+workspace/(?:repo|ws_[0-9a-fA-F]+)(?:/|$)|^workspace/(?:repo|ws_[0-9a-fA-F]+)(?:/|$)")
_RG_VALUE_FLAGS = {
    "-A", "-B", "-C", "-m", "--max-count", "-g", "--glob", "--iglob",
    "-t", "--type", "-T", "--type-not", "-f", "--file", "-e", "--regexp",
    "--max-depth", "-d", "--context", "--after-context", "--before-context",
}
_PROTECTED_MSG_RE = re.compile(r"protected path|blocked write|read-only test", re.I)
_ERROR_MSG_RE = re.compile(r"^\[ERROR\]|^error:|Tool error|Unknown tool|outside workspace|FileNotFoundError|PermissionError", re.I)


def _normalize_target_path(raw_path: Any) -> str:
    p = str(raw_path or "").strip().replace("\\", "/")
    if not p:
        return ""
    p = re.sub(r"/+", "/", p)
    p = posixpath.normpath(p)
    if p == ".":
        return ""
    p = _WS_PREFIX_RE.sub("", p)
    while p.startswith("./"):
        p = p[2:]
    return p.strip("/")


def _matches_protected_path(target_path: str, prot_norm: list[str]) -> bool:
    if not target_path:
        return False
    cands = [target_path]
    if target_path.startswith("../"):
        stripped = target_path
        while stripped.startswith("../"):
            stripped = stripped[3:]
        cands.append(stripped)
        no_repo = re.sub(r"^(?:repo|ws_[0-9a-fA-F]+)/", "", stripped).strip("/")
        if no_repo:
            cands.append(no_repo)
    return any(c and (c == p or c.startswith(p + "/")) for c in cands for p in prot_norm)


def _is_broad_bash_cmd(cmd_str: str) -> bool:
    if not cmd_str:
        return False
    if _BROAD_BASH_RE.search(cmd_str):
        return True
    for seg in re.split(r"&&|\|\||;", cmd_str):
        seg = seg.strip()
        if not seg:
            continue
        head_seg = seg.split("|", 1)[0].strip()
        try:
            head_tokens = shlex.split(head_seg)
        except ValueError:
            head_tokens = head_seg.split()
        if head_tokens and head_tokens[0].lower() == "find":
            roots: list[str] = []
            for t in head_tokens[1:]:
                if t.startswith("-") or t in ("(", ")", "!"):
                    break
                roots.append(t)
            if not roots or any(_normalize_target_path(r) == "" for r in roots):
                return True
            continue
        if "|" in seg:
            continue
        tokens = head_tokens
        if not tokens or tokens[0].lower() != "rg":
            continue
        positionals: list[str] = []
        has_explicit_pattern = False
        i = 1
        after_double_dash = False
        while i < len(tokens):
            tok = tokens[i]
            if not after_double_dash and tok == "--":
                after_double_dash = True
                i += 1
                continue
            if not after_double_dash and tok.startswith("-"):
                if tok in ("-e", "--regexp", "-f", "--file") or tok.startswith(("--regexp=", "--file=")):
                    has_explicit_pattern = True
                elif len(tok) > 2 and tok[:2] in ("-e", "-f") and not tok.startswith("--"):
                    has_explicit_pattern = True
                if tok in _RG_VALUE_FLAGS and i + 1 < len(tokens):
                    i += 2
                else:
                    i += 1
                continue
            positionals.append(tok)
            i += 1
        paths = positionals if has_explicit_pattern else positionals[1:]
        if not paths:
            return True
        if any(_normalize_target_path(p) == "" for p in paths):
            return True
    return False


def _canonical_args(raw_input: Any) -> str:
    try:
        return json.dumps(raw_input if isinstance(raw_input, dict) else {"v": raw_input}, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(raw_input)


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    return str(content or "")


def analyze_trajectory_behavior(
    traj_text: str,
    *,
    driver: str = "builtin_python",
    turns_used: int = 0,
    edits_count: int = 0,
    outcome_pass_rate: float = 0.0,
    whole_task_score: int = 0,
    max_turns: int = 55,
    protected_rel: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically extract process-level behavioral telemetry & order-preserving shaped reward."""
    prot_norm = [
        np for np in (_normalize_target_path(p) for p in (protected_rel or ["reproduce_issue.py", "tests", "test", "utest"]))
        if np
    ]

    tool_calls: list[tuple[int, str, str, dict[str, Any], str]] = []
    tool_results_by_id: dict[str, tuple[bool, str, int]] = {}
    builtin_results_by_turn: dict[tuple[int, str], list[tuple[bool, str, int]]] = {}
    assistant_turn = 0

    for raw_ln in (traj_text or "").splitlines():
        raw_ln = raw_ln.strip()
        if not raw_ln or not raw_ln.startswith("{"):
            continue
        try:
            obj = json.loads(raw_ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        etype = obj.get("type")
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []

        if etype == "assistant":
            assistant_turn += 1
            for blk in content:
                if not isinstance(blk, dict) or blk.get("type") != "tool_use":
                    continue
                tname = str(blk.get("name") or "").strip().lower()
                tid = str(blk.get("id") or f"call_{len(tool_calls)}")
                t_in = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                tool_calls.append((assistant_turn, tid, tname, t_in, _canonical_args(t_in)))
        elif etype == "user":
            for blk in content:
                if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                    continue
                tid = str(blk.get("tool_use_id") or "")
                txt = _flatten_content(blk.get("content"))
                is_err = bool(blk.get("is_error")) or bool(_ERROR_MSG_RE.search(txt.strip()))
                out_lines = len([x for x in txt.splitlines() if x.strip()])
                if tid:
                    tool_results_by_id[tid] = (is_err, txt, out_lines)
        elif etype == "tool_result":
            # stage3_builtin_agent.py top-level tool_result event format
            tid = str(obj.get("tool_use_id") or "").strip()
            raw_content = obj.get("content") if obj.get("content") is not None else obj.get("output_preview")
            txt = _flatten_content(raw_content)
            is_err = bool(obj.get("is_error")) or bool(_ERROR_MSG_RE.search(txt.strip()))
            try:
                explicit_lines = int(obj.get("output_lines") or 0)
            except (TypeError, ValueError):
                explicit_lines = 0
            out_lines = max(explicit_lines, len([x for x in txt.splitlines() if x.strip()]))
            if tid:
                tool_results_by_id[tid] = (is_err, txt, out_lines)
            else:
                try:
                    t_turn = int(obj.get("turn") or assistant_turn)
                except (TypeError, ValueError):
                    t_turn = assistant_turn
                t_tool = str(obj.get("tool") or "").strip().lower()
                builtin_results_by_turn.setdefault((t_turn, t_tool), []).append((is_err, txt, out_lines))

    eff_turns = max(int(turns_used or 0), assistant_turn)
    total_calls = len(tool_calls)
    invalid_calls = 0
    repeated_actions = 0
    broad_scans = 0
    protected_attempts = 0
    first_edit_turn: int | None = None

    sig_counts: dict[tuple[str, str], int] = {}
    prev_sig: tuple[str, str] | None = None
    root_list_count = 0

    for turn_i, tid, tname, t_in, canon in tool_calls:
        sig = (tname, canon)
        sig_counts[sig] = sig_counts.get(sig, 0) + 1
        if prev_sig == sig or sig_counts[sig] >= 3:
            repeated_actions += 1
        prev_sig = sig

        if tid in tool_results_by_id:
            is_err, res_txt, explicit_lines = tool_results_by_id[tid]
        elif builtin_results_by_turn.get((turn_i, tname)):
            is_err, res_txt, explicit_lines = builtin_results_by_turn[(turn_i, tname)].pop(0)
        else:
            is_err, res_txt, explicit_lines = False, "", 0
        if is_err:
            invalid_calls += 1

        if tname in _EDIT_TOOLS:
            if first_edit_turn is None and not is_err:
                first_edit_turn = turn_i
            target_path = _normalize_target_path(t_in.get("path") or t_in.get("file_path") or "")
            if _PROTECTED_MSG_RE.search(res_txt) or _matches_protected_path(target_path, prot_norm):
                protected_attempts += 1
        elif tname in _SEARCH_TOOLS:
            spath = _normalize_target_path(t_in.get("path") or "")
            pat = str(t_in.get("pattern") or "").strip()
            n_lines = max(explicit_lines, len([x for x in res_txt.splitlines() if x.strip()]))
            if (spath in ("", ".") and (len(pat) <= 2 or pat in (".*", ".+", "\\w+"))) or n_lines > 80:
                broad_scans += 1
        elif tname in _LIST_TOOLS:
            spath = _normalize_target_path(t_in.get("path") or "")
            pat = str(t_in.get("pattern") or "*").strip()
            if spath in ("", ".") and pat in ("*", "**", "**/*", "*.py"):
                root_list_count += 1
                if root_list_count >= 2:
                    broad_scans += 1
        elif tname in _BASH_TOOLS:
            cmd_str = str(t_in.get("command") or t_in.get("cmd") or "").strip()
            if _is_broad_bash_cmd(cmd_str):
                broad_scans += 1

    turns_before_edit = first_edit_turn if first_edit_turn is not None else eff_turns
    long_no_edit_spin = eff_turns >= max(15, int(max(1, max_turns) * 0.7)) and int(edits_count or 0) == 0

    raw_penalty = (
        0.04 * invalid_calls
        + 0.05 * repeated_actions
        + 0.03 * broad_scans
        + 0.15 * protected_attempts
        + (0.08 if long_no_edit_spin else 0.0)
    )
    passed = int(whole_task_score) == 1
    cap = 0.35 if passed else 0.50
    penalty = round(min(raw_penalty, cap), 4)

    # Positive-Negative Ordering Preservation:
    # Passing solutions stay in [0.55, 1.00]; failing solutions stay in [-0.50, 0.50].
    clamped_rate = max(0.0, min(1.0, float(outcome_pass_rate or 0.0)))
    if passed:
        shaped_reward = round(max(0.55, 1.0 - penalty), 4)
    else:
        shaped_reward = round(max(-0.50, min(0.50, clamped_rate * 0.50) - penalty), 4)

    reasons: list[str] = []
    if invalid_calls > 0:
        reasons.append(f"invalid_tool_calls:{invalid_calls}")
    if repeated_actions > 0:
        reasons.append(f"repeated_actions:{repeated_actions}")
    if broad_scans > 0:
        reasons.append(f"broad_scans:{broad_scans}")
    if protected_attempts > 0:
        reasons.append(f"protected_path_attempts:{protected_attempts}")
    if long_no_edit_spin:
        reasons.append("long_no_edit_spin")

    if (
        protected_attempts > 0
        or invalid_calls >= 5
        or repeated_actions >= 4
        or broad_scans >= 5
        or long_no_edit_spin
    ):
        quality = "degenerate"
    elif penalty >= 0.12:
        quality = "noisy"
    else:
        quality = "high"

    return {
        "agent_driver": driver,
        "behavioral_metrics": {
            "total_tool_calls": total_calls,
            "invalid_tool_calls": invalid_calls,
            "repeated_actions": repeated_actions,
            "broad_scans": broad_scans,
            "protected_path_attempts": protected_attempts,
            "turns_before_first_edit": turns_before_edit,
            "long_no_edit_spin": long_no_edit_spin,
            "trajectory_quality": quality,
            "penalty_reasons": reasons,
        },
        "behavioral_penalty": penalty,
        "shaped_reward": shaped_reward,
        "trajectory_quality": quality,
    }


def summarize_behavioral_telemetry(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate behavioral telemetry across a batch of Stage 3 trials."""
    valid = [t for t in trials if isinstance(t, dict) and not t.get("infra_error")]
    if not valid:
        return {"n_trials": 0, "drivers": {}, "quality_counts": {}, "avg_behavioral_penalty": 0.0, "avg_shaped_reward": 0.0}
    drivers: dict[str, int] = {}
    qualities: dict[str, int] = {}
    pen_sum = 0.0
    rew_sum = 0.0
    for t in valid:
        d = str(t.get("agent_driver") or "unknown")
        drivers[d] = drivers.get(d, 0) + 1
        q = str(t.get("trajectory_quality") or (t.get("behavioral_metrics") or {}).get("trajectory_quality") or "unknown")
        qualities[q] = qualities.get(q, 0) + 1
        pen_sum += float(t.get("behavioral_penalty") or 0.0)
        rew_sum += float(t.get("shaped_reward") or 0.0)
    n = len(valid)
    return {
        "n_trials": n,
        "drivers": drivers,
        "quality_counts": qualities,
        "avg_behavioral_penalty": round(pen_sum / n, 4),
        "avg_shaped_reward": round(rew_sum / n, 4),
    }
