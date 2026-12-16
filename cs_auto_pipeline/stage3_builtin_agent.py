#!/usr/bin/env python3
"""Zero-dependency stdlib Python coding agent for isolated Stage 3 evaluation containers."""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORKSPACE_ROOT = Path.cwd().resolve()
MAX_TOOL_OUT_CHARS, MAX_CONTEXT_CHARS = 8000, 160000
DEFAULT_PROTECTED_PATHS = ("reproduce_issue.py", "tests", "test", "utest")
PROTECTED_PATHS: tuple[str, ...] = DEFAULT_PROTECTED_PATHS
_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".hypothesis", ".venv", "node_modules"})
_BINARY_EXTS = frozenset({".pyc", ".so", ".dll", ".png", ".jpg", ".gif", ".zip", ".tar", ".gz"})


def _tool_spec(name: str, desc: str, props: dict, req: tuple[str, ...] = ()) -> dict:
    return {
        "name": name,
        "description": desc,
        "input_schema": {"type": "object", "properties": props, **({"required": list(req)} if req else {})},
    }


TOOLS = [
    _tool_spec(
        "run_bash",
        "Run a shell command inside the repository workspace (/workspace/repo). Returns exit code and stdout/stderr.",
        {
            "command": {"type": "string", "description": "Shell command to execute."},
            "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 60, max 120)."},
        },
        ("command",),
    ),
    _tool_spec(
        "read_file",
        "Read a line range from a file inside the repository workspace with 1-based line numbers.",
        {
            "path": {"type": "string", "description": "Relative path from workspace root."},
            "start_line": {"type": "integer", "description": "1-based inclusive start line (default 1)."},
            "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 199)."},
        },
        ("path",),
    ),
    _tool_spec(
        "edit_file",
        "Replace an exact text block in a repository file. Provide enough surrounding context so old_text matches uniquely.",
        {
            "path": {"type": "string", "description": "Relative path from workspace root."},
            "old_text": {"type": "string", "description": "Exact existing text to replace."},
            "new_text": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
        },
        ("path", "old_text", "new_text"),
    ),
    _tool_spec(
        "write_file",
        "Create or overwrite a text file inside the repository workspace.",
        {
            "path": {"type": "string", "description": "Relative path from workspace root."},
            "content": {"type": "string", "description": "Full file contents."},
        },
        ("path", "content"),
    ),
    _tool_spec(
        "search_text",
        "Regex search across files in the repository workspace. Returns matching file:line:text entries.",
        {
            "pattern": {"type": "string", "description": "Regular expression pattern to search."},
            "path": {"type": "string", "description": "Optional relative directory or file path (default '.')."},
            "max_results": {"type": "integer", "description": "Maximum matching lines to return (default 40)."},
        },
        ("pattern",),
    ),
    _tool_spec(
        "list_files",
        "List files in the repository workspace matching an optional glob pattern (e.g. '*.py' or '*migration*').",
        {
            "path": {"type": "string", "description": "Relative directory path (default '.')."},
            "pattern": {"type": "string", "description": "Optional filename/path glob pattern (default '*')."},
            "max_results": {"type": "integer", "description": "Maximum file paths to return (default 80)."},
        },
    ),
]

SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent working inside /workspace/repo in an offline container. "
    "Follow the user's bug report carefully: if `reproduce_issue.py` exists, run it first; otherwise reproduce the failure yourself, "
    "inspect the relevant implementation files, apply clean minimal fixes across all affected sites and symmetric callers, "
    "and verify your fix with targeted checks. "
    "NEVER modify `reproduce_issue.py` (if present) or existing test directories (`tests/`, `test/`, `utest/`). "
    "When done and verified, stop calling tools and give a concise summary of the root cause and changes."
)


def _safe_resolve(rel_path: str) -> Path:
    ws_root = WORKSPACE_ROOT.resolve()
    p = (ws_root / rel_path).resolve()
    try:
        p.relative_to(ws_root)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace root: {rel_path}") from exc
    return p


def _is_protected_path(resolved_path: Path, protected: tuple[str, ...] | list[str] | None = None) -> str | None:
    try:
        rel = resolved_path.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved_path)
    for prot in (PROTECTED_PATHS if protected is None else protected):
        if (p_norm := str(prot or "").strip().strip("/")) and (rel == p_norm or rel.startswith(p_norm + "/")):
            return rel
    return None


def _truncate(text: str, limit: int = MAX_TOOL_OUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 40
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _compact_messages_if_needed(messages: list[dict], *, max_chars: int = MAX_CONTEXT_CHARS, keep_recent: int = 12) -> int:
    if len(json.dumps(messages, ensure_ascii=False)) <= max_chars or len(messages) <= keep_recent + 1:
        return 0
    compacted = 0
    for msg in messages[1 : max(1, len(messages) - keep_recent)]:
        if isinstance(content := msg.get("content"), list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_result" and isinstance(c := blk.get("content"), str) and len(c) > 600:
                    blk["content"] = c[:320] + f"\n... [compacted {len(c) - 480} chars from earlier turn] ...\n" + c[-160:]
                    compacted += 1
    return compacted


def _apply_prompt_cache_markers(system_text: str, tools: list[dict], messages: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    sys_blocks = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]
    cached_tools = [dict(t) for t in tools]
    if cached_tools:
        cached_tools[-1] = {**cached_tools[-1], "cache_control": {"type": "ephemeral"}}
    cached_msgs = json.loads(json.dumps(messages, ensure_ascii=False))
    for m in reversed(cached_msgs):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(c, list) and c and isinstance(c[-1], dict):
                c[-1]["cache_control"] = {"type": "ephemeral"}
            break
    return sys_blocks, cached_tools, cached_msgs


def _iter_ws_files(target: Path, ws_root: Path):
    for fp in ([target] if target.is_file() else (sorted(target.rglob("*")) if target.is_dir() else [])):
        if not fp.is_file() or any(part in _SKIP_DIRS for part in fp.parts):
            continue
        try:
            if not (fp_res := fp.resolve()).is_relative_to(ws_root):
                continue
        except OSError:
            continue
        yield fp, fp_res, fp.relative_to(ws_root).as_posix()


def _exec_tool(name: str, args: dict) -> tuple[str, bool]:
    try:
        if name == "run_bash":
            if not (cmd := str(args.get("command") or "")).strip():
                return "error: empty command", True
            t_sec = max(5, min(int(args.get("timeout_sec") or 60), 120))
            try:
                proc = subprocess.run(["/bin/bash", "-lc", cmd], cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, timeout=t_sec)
                out = (proc.stdout or "") + (("\n[STDERR]\n" + proc.stderr) if proc.stderr else "")
                return f"exit_code={proc.returncode}\n{_truncate(out.strip())}", False
            except subprocess.TimeoutExpired as exc:
                o = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                e = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return f"exit_code=124 (TIMEOUT after {t_sec}s)\n{_truncate((o + (chr(10) + '[STDERR]' + chr(10) + e if e else '')).strip())}", True

        if name == "read_file":
            p = _safe_resolve(str(args.get("path") or ""))
            if not p.is_file():
                return f"error: file not found: {args.get('path')}", True
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(lines), int(args.get("end_line") or (start + 199)), start + 260)
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            return _truncate(f"File: {args.get('path')} (lines {start}-{end} of {len(lines)})\n{body}", 14000), False

        if name == "edit_file":
            p = _safe_resolve(str(args.get("path") or ""))
            if prot := _is_protected_path(p):
                return f"error: modifying protected path '{prot}' is forbidden; edit repository implementation files instead", True
            if not p.is_file():
                return f"error: file not found: {args.get('path')}", True
            old_t, new_t, rep_all = str(args.get("old_text") or ""), str(args.get("new_text") or ""), bool(args.get("replace_all", False))
            if not old_t:
                return "error: old_text must be non-empty", True
            src = p.read_text(encoding="utf-8", errors="replace")
            if (cnt := src.count(old_t)) == 0:
                return f"error: old_text not found in {args.get('path')}", True
            if cnt > 1 and not rep_all:
                return f"error: old_text matched {cnt} times in {args.get('path')}; include more context or set replace_all=true", True
            p.write_text(src.replace(old_t, new_t) if rep_all else src.replace(old_t, new_t, 1), encoding="utf-8")
            return f"ok: replaced {cnt if rep_all else 1} occurrence(s) in {args.get('path')}", False

        if name == "write_file":
            p = _safe_resolve(str(args.get("path") or ""))
            if prot := _is_protected_path(p):
                return f"error: modifying protected path '{prot}' is forbidden; edit repository implementation files instead", True
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content") or "")
            p.write_text(content, encoding="utf-8")
            return f"ok: wrote {len(content)} chars to {args.get('path')}", False

        if name == "list_files":
            ws_root, target = WORKSPACE_ROOT.resolve(), _safe_resolve(str(args.get("path") or "."))
            pat, max_res, hits = str(args.get("pattern") or "*").strip() or "*", max(1, min(int(args.get("max_results") or 80), 200)), []
            for fp, _, rel in _iter_ws_files(target, ws_root):
                if target.is_file() or fnmatch.fnmatch(fp.name, pat) or fnmatch.fnmatch(rel, pat):
                    hits.append(rel)
                    if len(hits) >= max_res:
                        return "\n".join(hits) + f"\n... [capped at {max_res} files]", False
            return ("\n".join(hits) if hits else "(no matching files)"), False

        if name == "search_text":
            if not (pat := str(args.get("pattern") or "")):
                return "error: empty pattern", True
            rx, ws_root, target = re.compile(pat), WORKSPACE_ROOT.resolve(), _safe_resolve(str(args.get("path") or "."))
            max_res, hits = max(1, min(int(args.get("max_results") or 40), 100)), []
            for fp, fp_res, rel in _iter_ws_files(target, ws_root):
                if fp.suffix.lower() in _BINARY_EXTS:
                    continue
                try:
                    if fp_res.stat().st_size > 1_000_000:
                        continue
                    text = fp_res.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for lineno, ln in enumerate(text.splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{rel}:{lineno}: {ln.strip()[:220]}")
                        if len(hits) >= max_res:
                            return "\n".join(hits) + f"\n... [capped at {max_res} hits]", False
            return ("\n".join(hits) if hits else "(no matches)"), False

        return f"error: unknown tool {name}", True
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}", True


def _agent_request_timeout_sec() -> int:
    raw = os.environ.get("REPOTOTASK_AGENT_REQUEST_TIMEOUT") or os.environ.get("CS_AGENT_REQUEST_TIMEOUT") or "450"
    try:
        return max(60, int(raw))
    except ValueError:
        return 450


def _is_temp_repro_path(rel_path: str) -> bool:
    norm = str(rel_path or "").strip().replace("\\", "/")
    if not norm or norm.startswith("/tmp/"):
        return True
    base = Path(norm).name.lower()
    if "/" not in norm.lstrip("./"):
        if re.match(r"^(repro|tmp|temp|debug|scratch|check)[_\-a-z0-9]*\.py$", base):
            return True
    return False


def _is_readonly_search_bash(cmd: str) -> bool:
    """Detect read-only repo search/inspection bash commands used to bypass search_text/list_files lock."""
    s = str(cmd or "").strip()
    if not s:
        return False
    # Allow test/repro execution or file-mutating bash commands.
    if re.search(r"(^|[\s;|&])(pytest|python3?|pip|tox|nox|git\s+(apply|checkout|restore)|patch|tee|mv|cp|rm)\b", s):
        return False
    if re.search(r"(>>?|sed\s+-i|perl\s+-pi)", s):
        return False
    return bool(
        re.search(
            r"(^|[\s;|&])(grep|egrep|fgrep|rg|ag|fd|find|sed|cat|head|tail|ls|tree|awk|nl|wc|git\s+(grep|log|show|diff|status))\b",
            s,
        )
    )


def _post_messages(base_url: str, api_key: str, payload: dict) -> dict:
    url, body = base_url.rstrip("/") + "/v1/messages", json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Accept": "application/json",
        "Connection": "close",
    }
    req_timeout = _agent_request_timeout_sec()
    opener, last_err = urllib.request.build_opener(urllib.request.ProxyHandler({})), None
    for attempt in range(3):
        try:
            with opener.open(urllib.request.Request(url, data=body, headers=hdrs, method="POST"), timeout=req_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')[:400]}"
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError(last_err) from exc
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"proxy request failed after retries: {last_err}")


def _workspace_has_edits() -> bool:
    try:
        proc = subprocess.run(
            ["git", "diff", "--name-only"],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return any(ln.strip() and not _is_temp_repro_path(ln.strip()) for ln in proc.stdout.splitlines())
        return False
    except Exception:
        return False


def run_agent(
    model_id: str,
    max_turns: int,
    instruction: str,
    *,
    experience_text: str = "",
    enable_cache: bool = True,
    timeout_sec: int = 900,
    explore_ratio: float = 2.0 / 3.0,
) -> int:
    base_url, api_key = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip(), (os.environ.get("ANTHROPIC_API_KEY") or "local-proxy-only").strip()
    if not base_url:
        print("ANTHROPIC_BASE_URL is required", file=sys.stderr)
        return 2
    eff_system = SYSTEM_PROMPT + ("\n\n" + experience_text.strip() if experience_text.strip() else "")
    messages, totals, turns, last_stop = [{"role": "user", "content": instruction}], {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }, 0, ""

    # Runtime two-phase anti-0-edit fence (default 2/3 explore + 1/3 mandatory answer phase, e.g. 40m/20m on 60m)
    # plus lightweight StuckDetector (OpenHands / SWE-agent pattern).
    t_start = time.monotonic()
    eff_ratio = min(0.90, max(0.20, float(explore_ratio)))
    soft_turn = max(4, int(round(max_turns * 0.40)))
    hard_turn = max(6, int(round(max_turns * eff_ratio)))
    soft_sec = max(30.0, float(timeout_sec) * 0.42) if timeout_sec > 0 else float("inf")
    hard_sec = max(60.0, float(timeout_sec) * eff_ratio) if timeout_sec > 0 else float("inf")
    has_edited = False
    last_nudge_turn = 0
    empty_guard_used = 0
    recent_sigs: list[str] = []
    consec_errors = 0
    agent_error: str | None = None

    for turn in range(1, max_turns + 1):
        _compact_messages_if_needed(messages)
        sys_p, tools_p, msg_p = _apply_prompt_cache_markers(eff_system, TOOLS, messages) if enable_cache else (eff_system, TOOLS, messages)
        try:
            resp = _post_messages(
                base_url,
                api_key,
                {"model": model_id, "max_tokens": 8192, "system": sys_p, "tools": tools_p, "messages": msg_p, "stream": False},
            )
        except Exception as exc:
            agent_error = str(exc)
            print(json.dumps({"type": "error", "turn": turn, "error": agent_error}, ensure_ascii=False), flush=True)
            print(f"[AGENT ERROR] turn={turn}: {agent_error}", file=sys.stderr, flush=True)
            break
        turns, u = turn, resp.get("usage") or {}
        for k in totals:
            totals[k] += int(u.get(k) or 0)
        last_stop, blocks = str(resp.get("stop_reason") or "end_turn"), resp.get("content") or []
        print(json.dumps({"type": "assistant", "message": resp}, ensure_ascii=False), flush=True)
        messages.append({"role": "assistant", "content": blocks})
        tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        elapsed = time.monotonic() - t_start
        if not tool_uses or last_stop != "tool_use":
            rem_sec = (float(timeout_sec) - elapsed) if timeout_sec > 0 else float("inf")
            if (
                not has_edited
                and empty_guard_used < 1
                and (max_turns - turn) >= 2
                and rem_sec >= max(45.0, float(timeout_sec) * 0.15)
                and not _workspace_has_edits()
            ):
                empty_guard_used += 1
                messages.append({
                    "role": "user",
                    "content": (
                        "[Empty Patch Guard] No repository files have been modified yet. "
                        "Do not finish with an empty patch: apply your best concrete fix to the implementation files "
                        "using edit_file and verify your fix with targeted checks."
                    ),
                })
                continue
            break
        tool_results = []
        hard_blocked = False
        for tu in tool_uses:
            tname, tid = str(tu.get("name") or ""), tu.get("id") or ""
            tinp = tu.get("input") if isinstance(tu.get("input"), dict) else {}
            is_locked_search = tname in ("search_text", "list_files") or (
                tname == "run_bash" and _is_readonly_search_bash(str(tinp.get("command") or ""))
            )
            if not has_edited and is_locked_search and (turn >= hard_turn or elapsed >= hard_sec):
                rem_min = max(0.0, (float(timeout_sec) - elapsed) / 60.0) if timeout_sec > 0 else 0.0
                out_txt = (
                    f"[Answer Phase Locked] Exploration phase ended (turn {turn}/{max_turns}, "
                    f"{elapsed / 60.0:.1f}m elapsed, ~{rem_min:.0f}m left for answering) with 0 code edits. "
                    "Further search_text/list_files and read-only bash search commands (grep/sed/cat/find) are blocked "
                    "until you apply a concrete fix to repository source files with edit_file or write_file, "
                    "then verify your fix with targeted checks."
                )
                is_err = True
                hard_blocked = True
            else:
                out_txt, is_err = _exec_tool(tname, tinp)
                if not is_err and tname in ("edit_file", "write_file") and not _is_temp_repro_path(str(tinp.get("path") or "")):
                    has_edited = True
            sig = f"{tname}:{json.dumps(tinp, sort_keys=True, ensure_ascii=False)[:160]}"
            recent_sigs.append(sig)
            if len(recent_sigs) > 6:
                recent_sigs = recent_sigs[-6:]
            consec_errors = (consec_errors + 1) if is_err else 0
            tool_results.append({"type": "tool_result", "tool_use_id": tid, "content": out_txt, "is_error": is_err})
            print(
                json.dumps(
                    {
                        "type": "tool_result",
                        "turn": turn,
                        "tool_use_id": tid,
                        "tool": tname,
                        "is_error": is_err,
                        "output_lines": sum(1 for ln in out_txt.splitlines() if ln.strip()),
                        "output_preview": out_txt[:240],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if tool_results:
            notices: list[str] = []
            if not has_edited and not hard_blocked and (turn >= soft_turn or elapsed >= soft_sec) and (last_nudge_turn == 0 or (turn - last_nudge_turn) >= 3):
                pct = int(min(100, round(100.0 * elapsed / max(1.0, float(timeout_sec))))) if timeout_sec > 0 else 0
                notices.append(
                    f"[Budget Notice] Turn {turn}/{max_turns} ({pct}% time elapsed) with 0 code edits yet. "
                    "Stop broad scanning, pick your best hypothesis, and apply a concrete fix via edit_file now."
                )
                last_nudge_turn = turn
            tail4 = recent_sigs[-4:]
            if not hard_blocked and (consec_errors >= 3 or (tail4 and tail4.count(tail4[-1]) >= 3)):
                notices.append(
                    "[StuckDetector] Repeated identical tool calls or consecutive errors detected. "
                    "Change approach instead of repeating the same command."
                )
            if notices:
                tool_results[-1]["content"] = (str(tool_results[-1]["content"]).rstrip() + "\n\n" + "\n".join(notices)).strip()
        messages.append({"role": "user", "content": tool_results})

    if turns >= max_turns and last_stop == "tool_use":
        last_stop = "max_turns"
    result_rec = {"type": "result", "num_turns": turns, "stop_reason": last_stop or "end_turn", "usage": totals}
    if agent_error:
        result_rec["agent_error"] = agent_error
    print(json.dumps(result_rec, ensure_ascii=False), flush=True)
    if agent_error:
        return 2
    return 0 if turns > 0 else 1


def main():
    global PROTECTED_PATHS
    ap = argparse.ArgumentParser()
    for f, kw in [
        ("--model", {"required": True}),
        ("--max-turns", {"type": int, "default": 40}),
        ("--instruction", {"required": True}),
        ("--protected-paths", {"default": ",".join(DEFAULT_PROTECTED_PATHS)}),
        ("--experience-file", {"default": ""}),
        ("--timeout-sec", {"type": int, "default": 900}),
        ("--explore-ratio", {"type": float, "default": 2.0 / 3.0}),
        ("--disable-cache", {"action": "store_true"}),
    ]:
        ap.add_argument(f, **kw)
    a = ap.parse_args()
    if a.protected_paths:
        PROTECTED_PATHS = tuple(p.strip() for p in a.protected_paths.split(",") if p.strip())
    exp_text = Path(a.experience_file).read_text(encoding="utf-8", errors="ignore") if (a.experience_file and Path(a.experience_file).is_file()) else ""
    sys.exit(run_agent(a.model, a.max_turns, a.instruction, experience_text=exp_text, enable_cache=not a.disable_cache, timeout_sec=a.timeout_sec, explore_ratio=a.explore_ratio))


if __name__ == "__main__":
    main()
