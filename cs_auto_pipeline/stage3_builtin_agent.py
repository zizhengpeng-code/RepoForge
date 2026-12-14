#!/usr/bin/env python3
"""Zero-dependency stdlib Python coding agent for isolated Stage 3 evaluation containers.

Talks Anthropic `/v1/messages` strictly to the local isolated dual-protocol proxy
(`ANTHROPIC_BASE_URL=http://host.docker.internal:<port>/<short>`) and emits Claude-Code-compatible
`stream-json` JSONL events (`assistant` + `result`) so Stage 3 turn/token parsing works identically
without requiring Node.js or external CLI binaries inside minimal Python runner images.
"""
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
MAX_TOOL_OUT_CHARS = 8000
MAX_CONTEXT_CHARS = 160000
DEFAULT_PROTECTED_PATHS = ("reproduce_issue.py", "tests", "test", "utest")
PROTECTED_PATHS: tuple[str, ...] = DEFAULT_PROTECTED_PATHS

TOOLS = [
    {
        "name": "run_bash",
        "description": "Run a shell command inside the repository workspace (/workspace/repo). Returns exit code and stdout/stderr.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 60, max 120)."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a line range from a file inside the repository workspace with 1-based line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path from workspace root."},
                "start_line": {"type": "integer", "description": "1-based inclusive start line (default 1)."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (default start_line + 199)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact text block in a repository file. Provide enough surrounding context so old_text matches uniquely.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path from workspace root."},
                "old_text": {"type": "string", "description": "Exact existing text to replace."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file inside the repository workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path from workspace root."},
                "content": {"type": "string", "description": "Full file contents."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "search_text",
        "description": "Regex search across files in the repository workspace. Returns matching file:line:text entries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression pattern to search."},
                "path": {"type": "string", "description": "Optional relative directory or file path (default '.')."},
                "max_results": {"type": "integer", "description": "Maximum matching lines to return (default 40)."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "list_files",
        "description": "List files in the repository workspace matching an optional glob pattern (e.g. '*.py' or '*migration*').",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory path (default '.')."},
                "pattern": {"type": "string", "description": "Optional filename/path glob pattern (default '*')."},
                "max_results": {"type": "integer", "description": "Maximum file paths to return (default 80)."},
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent working inside /workspace/repo in an offline container. "
    "Follow the user's bug report carefully: first run `python reproduce_issue.py` via run_bash to observe the failure, "
    "inspect the relevant implementation files, apply clean minimal fixes across all affected sites and symmetric callers, "
    "and verify `python reproduce_issue.py` plus targeted checks pass. "
    "NEVER modify `reproduce_issue.py` or existing test directories (`tests/`, `test/`, `utest/`). "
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
    """Block accidental edits to `reproduce_issue.py` or existing test suites before touching disk."""
    try:
        rel = resolved_path.relative_to(WORKSPACE_ROOT).as_posix()
    except ValueError:
        return str(resolved_path)
    prot_list = protected if protected is not None else PROTECTED_PATHS
    for prot in prot_list:
        p_norm = str(prot or "").strip().strip("/")
        if not p_norm:
            continue
        if rel == p_norm or rel.startswith(p_norm + "/"):
            return rel
    return None


def _truncate(text: str, limit: int = MAX_TOOL_OUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 40
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _compact_messages_if_needed(
    messages: list[dict],
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
    keep_recent: int = 12,
) -> int:
    """Sliding-window compaction for long 55-turn rollouts: shrinks bulky tool outputs in older
    turns while preserving the initial instruction and the most recent turns verbatim."""
    total_chars = len(json.dumps(messages, ensure_ascii=False))
    if total_chars <= max_chars or len(messages) <= keep_recent + 1:
        return 0
    compacted = 0
    cutoff = max(1, len(messages) - keep_recent)
    for idx in range(1, cutoff):
        msg = messages[idx]
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                c = blk.get("content")
                if isinstance(c, str) and len(c) > 600:
                    blk["content"] = c[:320] + f"\n... [compacted {len(c) - 480} chars from earlier turn] ...\n" + c[-160:]
                    compacted += 1
    return compacted


def _apply_prompt_cache_markers(system_text: str, tools: list[dict], messages: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Attach Anthropic ephemeral prompt-cache checkpoints cleanly (harmlessly flattened by non-Anthropic proxies)."""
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


def _exec_tool(name: str, args: dict) -> tuple[str, bool]:
    try:
        if name == "run_bash":
            cmd = str(args.get("command") or "")
            if not cmd.strip():
                return "error: empty command", True
            t_sec = max(5, min(int(args.get("timeout_sec") or 60), 120))
            try:
                proc = subprocess.run(
                    ["/bin/bash", "-lc", cmd],
                    cwd=str(WORKSPACE_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=t_sec,
                )
                out = (proc.stdout or "") + (("\n[STDERR]\n" + proc.stderr) if proc.stderr else "")
                res = f"exit_code={proc.returncode}\n{_truncate(out.strip())}"
                return res, False
            except subprocess.TimeoutExpired as exc:
                out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                combined = out_s + (("\n[STDERR]\n" + err_s) if err_s else "")
                return f"exit_code=124 (TIMEOUT after {t_sec}s)\n{_truncate(combined.strip())}", True

        if name == "read_file":
            p = _safe_resolve(str(args.get("path") or ""))
            if not p.is_file():
                return f"error: file not found: {args.get('path')}", True
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(lines), int(args.get("end_line") or (start + 199)))
            if end - start > 260:
                end = start + 260
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            return _truncate(f"File: {args.get('path')} (lines {start}-{end} of {len(lines)})\n{body}", 14000), False

        if name == "edit_file":
            p = _safe_resolve(str(args.get("path") or ""))
            prot = _is_protected_path(p)
            if prot:
                return f"error: modifying protected path '{prot}' is forbidden; edit repository implementation files instead", True
            if not p.is_file():
                return f"error: file not found: {args.get('path')}", True
            old_text = str(args.get("old_text") or "")
            new_text = str(args.get("new_text") or "")
            replace_all = bool(args.get("replace_all", False))
            if not old_text:
                return "error: old_text must be non-empty", True
            src = p.read_text(encoding="utf-8", errors="replace")
            cnt = src.count(old_text)
            if cnt == 0:
                return f"error: old_text not found in {args.get('path')}", True
            if cnt > 1 and not replace_all:
                return f"error: old_text matched {cnt} times in {args.get('path')}; include more context or set replace_all=true", True
            updated = src.replace(old_text, new_text) if replace_all else src.replace(old_text, new_text, 1)
            p.write_text(updated, encoding="utf-8")
            return f"ok: replaced {cnt if replace_all else 1} occurrence(s) in {args.get('path')}", False

        if name == "write_file":
            p = _safe_resolve(str(args.get("path") or ""))
            prot = _is_protected_path(p)
            if prot:
                return f"error: modifying protected path '{prot}' is forbidden; edit repository implementation files instead", True
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content") or "")
            p.write_text(content, encoding="utf-8")
            return f"ok: wrote {len(content)} chars to {args.get('path')}", False

        if name == "list_files":
            ws_root = WORKSPACE_ROOT.resolve()
            target = _safe_resolve(str(args.get("path") or "."))
            pattern = str(args.get("pattern") or "*").strip() or "*"
            max_res = max(1, min(int(args.get("max_results") or 80), 200))
            skip_dirs = {".git", "__pycache__", ".pytest_cache", ".hypothesis", ".venv", "node_modules"}
            hits: list[str] = []
            if target.is_file():
                hits.append(target.relative_to(ws_root).as_posix())
            elif target.is_dir():
                for fp in sorted(target.rglob("*")):
                    if not fp.is_file():
                        continue
                    if any(part in skip_dirs for part in fp.parts):
                        continue
                    try:
                        if not fp.resolve().is_relative_to(ws_root):
                            continue
                    except OSError:
                        continue
                    rel = fp.relative_to(ws_root).as_posix()
                    if fnmatch.fnmatch(fp.name, pattern) or fnmatch.fnmatch(rel, pattern):
                        hits.append(rel)
                        if len(hits) >= max_res:
                            return "\n".join(hits) + f"\n... [capped at {max_res} files]", False
            return ("\n".join(hits) if hits else "(no matching files)"), False

        if name == "search_text":
            pattern = str(args.get("pattern") or "")
            if not pattern:
                return "error: empty pattern", True
            rx = re.compile(pattern)
            ws_root = WORKSPACE_ROOT.resolve()
            target = _safe_resolve(str(args.get("path") or "."))
            max_res = max(1, min(int(args.get("max_results") or 40), 100))
            skip_dirs = {".git", "__pycache__", ".pytest_cache", ".hypothesis", ".venv", "node_modules"}
            hits: list[str] = []
            files = [target] if target.is_file() else sorted(target.rglob("*"))
            for fp in files:
                if not fp.is_file():
                    continue
                if any(part in skip_dirs for part in fp.parts):
                    continue
                try:
                    fp_res = fp.resolve()
                    if not fp_res.is_relative_to(ws_root):
                        continue
                except OSError:
                    continue
                if fp.suffix.lower() in (".pyc", ".so", ".dll", ".png", ".jpg", ".gif", ".zip", ".tar", ".gz"):
                    continue
                try:
                    if fp_res.stat().st_size > 1_000_000:
                        continue
                    text = fp_res.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                rel = fp.relative_to(ws_root).as_posix()
                for lineno, ln in enumerate(text.splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{rel}:{lineno}: {ln.strip()[:220]}")
                        if len(hits) >= max_res:
                            return "\n".join(hits) + f"\n... [capped at {max_res} hits]", False
            return ("\n".join(hits) if hits else "(no matches)"), False

        return f"error: unknown tool {name}", True
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}", True


def _post_messages(base_url: str, api_key: str, payload: dict) -> dict:
    url = base_url.rstrip("/") + "/v1/messages"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Accept": "application/json",
        "Connection": "close",
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with opener.open(req, timeout=240) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:400]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code >= 500 or exc.code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(last_err) from exc
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"proxy request failed after retries: {last_err}")


def run_agent(
    model_id: str,
    max_turns: int,
    instruction: str,
    *,
    experience_text: str = "",
    enable_cache: bool = True,
) -> int:
    base_url = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip()
    api_key = (os.environ.get("ANTHROPIC_API_KEY") or "local-proxy-only").strip()
    if not base_url:
        print("ANTHROPIC_BASE_URL is required", file=sys.stderr)
        return 2

    eff_system = SYSTEM_PROMPT
    if experience_text.strip():
        eff_system = SYSTEM_PROMPT + "\n\n" + experience_text.strip()

    messages: list[dict] = [{"role": "user", "content": instruction}]
    total_in = 0
    total_out = 0
    total_cache_read = 0
    total_cache_create = 0
    turns = 0
    last_stop = ""

    for turn in range(1, max_turns + 1):
        _compact_messages_if_needed(messages)
        if enable_cache:
            sys_payload, tools_payload, msg_payload = _apply_prompt_cache_markers(eff_system, TOOLS, messages)
        else:
            sys_payload, tools_payload, msg_payload = eff_system, TOOLS, messages
        payload = {
            "model": model_id,
            "max_tokens": 8192,
            "system": sys_payload,
            "tools": tools_payload,
            "messages": msg_payload,
            "stream": False,
        }
        try:
            resp = _post_messages(base_url, api_key, payload)
        except Exception as exc:
            print(json.dumps({"type": "error", "turn": turn, "error": str(exc)}, ensure_ascii=False), flush=True)
            print(f"[AGENT ERROR] turn={turn}: {exc}", file=sys.stderr, flush=True)
            break

        turns = turn
        usage = resp.get("usage") or {}
        total_in += int(usage.get("input_tokens") or 0)
        total_out += int(usage.get("output_tokens") or 0)
        total_cache_read += int(usage.get("cache_read_input_tokens") or 0)
        total_cache_create += int(usage.get("cache_creation_input_tokens") or 0)
        last_stop = str(resp.get("stop_reason") or "end_turn")
        blocks = resp.get("content") or []

        print(json.dumps({"type": "assistant", "message": resp}, ensure_ascii=False), flush=True)
        messages.append({"role": "assistant", "content": blocks})

        tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not tool_uses or last_stop != "tool_use":
            break

        tool_results = []
        for tu in tool_uses:
            tname = str(tu.get("name") or "")
            targs = tu.get("input") if isinstance(tu.get("input"), dict) else {}
            out_txt, is_err = _exec_tool(tname, targs)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tu.get("id") or "",
                "content": out_txt,
                "is_error": is_err,
            })
            print(
                json.dumps(
                    {
                        "type": "tool_result",
                        "turn": turn,
                        "tool_use_id": tu.get("id") or "",
                        "tool": tname,
                        "is_error": is_err,
                        "output_lines": len([ln for ln in out_txt.splitlines() if ln.strip()]),
                        "output_preview": out_txt[:240],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        messages.append({"role": "user", "content": tool_results})

    if turns >= max_turns and last_stop == "tool_use":
        last_stop = "max_turns"

    print(
        json.dumps(
            {
                "type": "result",
                "num_turns": turns,
                "stop_reason": last_stop or "end_turn",
                "usage": {
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "cache_read_input_tokens": total_cache_read,
                    "cache_creation_input_tokens": total_cache_create,
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if turns > 0 else 1


def main():
    global PROTECTED_PATHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--protected-paths", default=",".join(DEFAULT_PROTECTED_PATHS))
    ap.add_argument("--experience-file", default="")
    ap.add_argument("--disable-cache", action="store_true")
    a = ap.parse_args()
    if a.protected_paths:
        PROTECTED_PATHS = tuple(p.strip() for p in a.protected_paths.split(",") if p.strip())
    exp_text = ""
    if a.experience_file and Path(a.experience_file).is_file():
        exp_text = Path(a.experience_file).read_text(encoding="utf-8", errors="ignore")
    sys.exit(run_agent(a.model, a.max_turns, a.instruction, experience_text=exp_text, enable_cache=not a.disable_cache))


if __name__ == "__main__":
    main()
