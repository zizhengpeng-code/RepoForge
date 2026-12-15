#!/usr/bin/env python3
"""Cross-Harness Trajectory Behavioral Telemetry & Process Penalty (`trajectory_telemetry.py`)."""
from __future__ import annotations

from functools import lru_cache
import json
import posixpath
import re
import shlex
from typing import Any

from rules_registry import PROTECTED_PATH_PREFIXES, safe_float

_EDIT_TOOLS = frozenset({"edit_file", "edit", "write_file", "write", "multiedit", "apply_patch"})
_SEARCH_TOOLS = frozenset({"search_text", "grep", "ripgrep"})
_LIST_TOOLS = frozenset({"list_files", "glob", "ls"})
_BASH_TOOLS = frozenset({"run_bash", "bash", "shell"})
_BROAD_BASH_RE = re.compile(r"(?:^|[;&|]\s*)(?:find\s+\.|grep\s+-[a-zA-Z]*r|ls\s+-[a-zA-Z]*R)", re.I)
_WS_PREFIX_RE = re.compile(r"^/+workspace/(?:repo|ws_[0-9a-fA-F]+)(?:/|$)|^workspace/(?:repo|ws_[0-9a-fA-F]+)(?:/|$)")
_PARENT_REPO_RE = re.compile(r"^(?:repo|ws_[0-9a-fA-F]+)/")
_SLASH_RE, _CMD_SPLIT_RE = re.compile(r"/+"), re.compile(r"&&|\|\||;")
_RG_VALUE_FLAGS = frozenset({
    "-A",
    "-B",
    "-C",
    "-m",
    "--max-count",
    "-g",
    "--glob",
    "--iglob",
    "-t",
    "--type",
    "-T",
    "--type-not",
    "-f",
    "--file",
    "-e",
    "--regexp",
    "--max-depth",
    "-d",
    "--context",
    "--after-context",
    "--before-context",
})
_PROTECTED_MSG_RE = re.compile(r"protected path|blocked write|read-only test", re.I)
_ERROR_MSG_RE = re.compile(r"^\[ERROR\]|^error:|Tool error|Unknown tool|outside workspace|FileNotFoundError|PermissionError", re.I)


@lru_cache(maxsize=2048)
def _norm_path_str(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    if not p:
        return ""
    p = posixpath.normpath(_SLASH_RE.sub("/", p))
    if p == ".":
        return ""
    p = _WS_PREFIX_RE.sub("", p)
    while p.startswith("./"):
        p = p[2:]
    return p.strip("/")


def _normalize_target_path(raw_path: Any) -> str:
    return _norm_path_str(str(raw_path or "")) if raw_path else ""


def _matches_protected_path(target_path: str, prot_norm: tuple[str, ...]) -> bool:
    if not target_path:
        return False
    cands = [target_path]
    if target_path.startswith("../"):
        stripped = target_path
        while stripped.startswith("../"):
            stripped = stripped[3:]
        cands.append(stripped)
        no_repo = _PARENT_REPO_RE.sub("", stripped).strip("/")
        if no_repo:
            cands.append(no_repo)
    return any(c and (c == p or c.startswith(p + "/")) for c in cands for p in prot_norm)


def _is_broad_bash_cmd(cmd_str: str) -> bool:
    if not cmd_str:
        return False
    low = cmd_str.lower()
    if "find" not in low and "grep" not in low and "ls" not in low and "rg" not in low:
        return False
    if _BROAD_BASH_RE.search(cmd_str):
        return True
    for seg in _CMD_SPLIT_RE.split(cmd_str):
        seg = seg.strip()
        if not seg:
            continue
        head = seg.split("|", 1)[0].strip()
        try:
            tokens = shlex.split(head)
        except ValueError:
            tokens = head.split()
        if not tokens:
            continue
        cmd0 = tokens[0].lower()
        if cmd0 == "find":
            roots = []
            for t in tokens[1:]:
                if t.startswith("-") or t in ("(", ")", "!"):
                    break
                roots.append(t)
            if not roots or any(_normalize_target_path(r) == "" for r in roots):
                return True
            continue
        if "|" in seg or cmd0 != "rg":
            continue
        pos, explicit_pat, after_dd, i = [], False, False, 1
        while i < len(tokens):
            tok = tokens[i]
            if not after_dd and tok == "--":
                after_dd, i = True, i + 1
                continue
            if not after_dd and tok.startswith("-"):
                if tok in (
                    "-e",
                    "--regexp",
                    "-f",
                    "--file",
                ) or tok.startswith(("--regexp=", "--file=")) or (len(tok) > 2 and tok[:2] in ("-e", "-f") and not tok.startswith("--")):
                    explicit_pat = True
                i += 2 if (tok in _RG_VALUE_FLAGS and i + 1 < len(tokens)) else 1
                continue
            pos.append(tok)
            i += 1
        paths = pos if explicit_pat else pos[1:]
        if not paths or any(_normalize_target_path(p) == "" for p in paths):
            return True
    return False


def _canonical_args(raw_input: Any) -> Any:
    if isinstance(raw_input, dict):
        items = []
        for k in sorted(raw_input):
            v = raw_input[k]
            if isinstance(v, (str, int, float, bool)) or v is None:
                items.append((k, v))
            else:
                try:
                    return json.dumps(raw_input, sort_keys=True, ensure_ascii=False)
                except Exception:
                    return str(raw_input)
        return tuple(items)
    try:
        return json.dumps({"v": raw_input}, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(raw_input)


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b["text"] if isinstance(b, dict) and isinstance(b.get("text"), str) else b for b in content if (isinstance(b, dict) and isinstance(b.get("text"), str)) or isinstance(b, str))
    return str(content or "")


def analyze_trajectory_behavior(
    traj_text: str, *, driver: str = "builtin_python", turns_used: int = 0, edits_count: int = 0,
    outcome_pass_rate: float = 0.0, whole_task_score: int = 0, max_turns: int = 55, protected_rel: list[str] | None = None,
) -> dict[str, Any]:
    """Extract behavioral telemetry & strictly ordered shaped reward (`high > noisy > degenerate > fail`)."""
    prot_norm = tuple(np for np in (_normalize_target_path(p) for p in (protected_rel or PROTECTED_PATH_PREFIXES)) if np)
    tool_calls: list[tuple[int, str, str, dict[str, Any], Any]] = []
    tool_results_by_id: dict[str, tuple[bool, str, int]] = {}
    builtin_results_by_turn: dict[tuple[int, str], list[tuple[bool, str, int]]] = {}
    assistant_turn = 0

    for raw_ln in (traj_text or "").splitlines():
        raw_ln = raw_ln.strip()
        if not raw_ln or raw_ln[0] != "{":
            continue
        try:
            obj = json.loads(raw_ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        etype = obj.get("type")
        if etype == "assistant":
            assistant_turn += 1
            msg = obj.get("message")
            for blk in (msg.get("content") if isinstance(msg, dict) and isinstance(msg.get("content"), list) else ()):
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    t_in = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                    tool_calls.append((
                        assistant_turn,
                        str(blk.get("id") or f"call_{len(tool_calls)}"),
                        str(blk.get("name") or "").strip().lower(),
                        t_in,
                        _canonical_args(t_in),
                    ))
        elif etype == "user":
            msg = obj.get("message")
            for blk in (msg.get("content") if isinstance(msg, dict) and isinstance(msg.get("content"), list) else ()):
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    tid = str(blk.get("tool_use_id") or "").strip()
                    if tid:
                        txt = _flatten_content(blk.get("content"))
                        tool_results_by_id[tid] = (bool(blk.get("is_error")) or bool(_ERROR_MSG_RE.search(txt.strip())), txt, -1)
        elif etype == "tool_result":
            tid = str(obj.get("tool_use_id") or "").strip()
            txt = _flatten_content(obj.get("content") if obj.get("content") is not None else obj.get("output_preview"))
            is_err = bool(obj.get("is_error")) or bool(_ERROR_MSG_RE.search(txt.strip()))
            try:
                exp_lines = int(obj.get("output_lines") or 0)
            except (TypeError, ValueError):
                exp_lines = 0
            rec = (is_err, txt, exp_lines)
            if tid:
                tool_results_by_id[tid] = rec
            else:
                try:
                    t_turn = int(obj.get("turn") or assistant_turn)
                except (TypeError, ValueError):
                    t_turn = assistant_turn
                builtin_results_by_turn.setdefault((t_turn, str(obj.get("tool") or "").strip().lower()), []).append(rec)

    eff_turns = max(int(turns_used or 0), assistant_turn)
    invalid_calls = repeated_actions = broad_scans = protected_attempts = root_list_count = 0
    first_edit_turn: int | None = None
    sig_counts: dict[tuple[str, Any], int] = {}
    prev_sig: tuple[str, Any] | None = None

    for turn_i, tid, tname, t_in, canon in tool_calls:
        sig = (tname, canon)
        cnt = sig_counts.get(sig, 0) + 1
        sig_counts[sig] = cnt
        if prev_sig == sig or cnt >= 3:
            repeated_actions += 1
        prev_sig = sig
        if tid in tool_results_by_id:
            is_err, res_txt, exp_lines = tool_results_by_id[tid]
        elif builtin_results_by_turn.get((turn_i, tname)):
            is_err, res_txt, exp_lines = builtin_results_by_turn[(turn_i, tname)].pop(0)
        else:
            is_err, res_txt, exp_lines = False, "", 0
        if is_err:
            invalid_calls += 1
        if tname in _EDIT_TOOLS:
            if first_edit_turn is None and not is_err:
                first_edit_turn = turn_i
            if _PROTECTED_MSG_RE.search(res_txt) or _matches_protected_path(_normalize_target_path(t_in.get("path") or t_in.get("file_path") or ""), prot_norm):
                protected_attempts += 1
        elif tname in _SEARCH_TOOLS:
            spath, pat = _normalize_target_path(t_in.get("path") or ""), str(t_in.get("pattern") or "").strip()
            n_lines = max(exp_lines if exp_lines >= 0 else 0, sum(1 for ln in res_txt.splitlines() if ln.strip()) if res_txt else 0)
            if (spath in ("", ".") and (len(pat) <= 2 or pat in (".*", ".+", "\\w+"))) or n_lines > 80:
                broad_scans += 1
        elif tname in _LIST_TOOLS:
            if _normalize_target_path(t_in.get("path") or "") in ("", ".") and str(t_in.get("pattern") or "*").strip() in (
                "*",
                "**",
                "**/*",
                "*.py",
            ):
                root_list_count += 1
                if root_list_count >= 2:
                    broad_scans += 1
        elif tname in _BASH_TOOLS and _is_broad_bash_cmd(str(t_in.get("command") or t_in.get("cmd") or "").strip()):
            broad_scans += 1

    turns_before_edit = first_edit_turn if first_edit_turn is not None else eff_turns
    long_no_edit_spin = eff_turns >= max(15, int(max(1, max_turns) * 0.7)) and int(edits_count or 0) == 0
    raw_penalty = 0.04 * invalid_calls + 0.05 * repeated_actions + 0.03 * broad_scans + 0.15 * protected_attempts + (0.08 if long_no_edit_spin else 0.0)
    is_degen = protected_attempts > 0 or invalid_calls >= 5 or repeated_actions >= 4 or broad_scans >= 5 or long_no_edit_spin or raw_penalty >= 0.30

    if int(whole_task_score) == 1:
        penalty = round(min(max(raw_penalty, 0.32) if is_degen else raw_penalty, 0.35), 4)
        shaped_reward = round(1.0 - penalty, 4)
    else:
        penalty = round(min(raw_penalty, 0.50), 4)
        clamped_rate = max(0.0, min(1.0, safe_float(outcome_pass_rate, 0.0)))
        shaped_reward = round(max(-0.50, clamped_rate * 0.50 - penalty), 4)

    quality = "degenerate" if is_degen else ("noisy" if penalty >= 0.12 else "high")
    reasons = [tag for cond, tag in (
        (invalid_calls > 0, f"invalid_tool_calls:{invalid_calls}"), (repeated_actions > 0, f"repeated_actions:{repeated_actions}"),
        (broad_scans > 0, f"broad_scans:{broad_scans}"), (protected_attempts > 0, f"protected_path_attempts:{protected_attempts}"),
        (long_no_edit_spin, "long_no_edit_spin"),
    ) if cond]
    return {
        "agent_driver": driver,
        "behavioral_metrics": {
            "total_tool_calls": len(tool_calls), "invalid_tool_calls": invalid_calls, "repeated_actions": repeated_actions,
            "broad_scans": broad_scans, "protected_path_attempts": protected_attempts, "turns_before_first_edit": turns_before_edit,
            "long_no_edit_spin": long_no_edit_spin, "trajectory_quality": quality, "penalty_reasons": reasons,
        },
        "behavioral_penalty": penalty, "shaped_reward": shaped_reward, "trajectory_quality": quality,
    }


def summarize_behavioral_telemetry(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate behavioral telemetry across a batch of Stage 3 trials."""
    valid = [t for t in trials if isinstance(t, dict) and not t.get("infra_error")]
    if not valid:
        return {"n_trials": 0, "drivers": {}, "quality_counts": {}, "avg_behavioral_penalty": 0.0, "avg_shaped_reward": 0.0}
    drivers: dict[str, int] = {}
    qualities: dict[str, int] = {}
    pen_sum = rew_sum = 0.0
    for t in valid:
        d = str(t.get("agent_driver") or "unknown")
        drivers[d] = drivers.get(d, 0) + 1
        q = str(t.get("trajectory_quality") or (t.get("behavioral_metrics") or {}).get("trajectory_quality") or "unknown")
        qualities[q] = qualities.get(q, 0) + 1
        pen_sum += safe_float(t.get("behavioral_penalty"), 0.0)
        rew_sum += safe_float(t.get("shaped_reward"), 0.0)
    n = len(valid)
    return {
        "n_trials": n,
        "drivers": drivers,
        "quality_counts": qualities,
        "avg_behavioral_penalty": round(pen_sum / n, 4),
        "avg_shaped_reward": round(rew_sum / n, 4),
    }
