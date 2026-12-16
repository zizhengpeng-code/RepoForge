#!/usr/bin/env python3
"""Lean isolated-container dual-protocol LLM proxy, diff/JUnit utilities, and network relay."""
from __future__ import annotations

import secrets
import datetime
import difflib
import gzip
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

def _env(*names: str, default: str = "") -> str:
    return next((v for n in names if (v := (os.environ.get(n) or "").strip())), default)
def _default_auth_files() -> tuple[Path, ...]:
    try:
        return (
            Path.home() / ".config" / "repototask" / "auth.json",
            Path.home() / ".config" / "repoforge" / "auth.json",
        )
    except RuntimeError:
        return ()

RUNNER_IMAGE = _env("REPOTOTASK_BASE_IMAGE", "REPOFORGE_BASE_IMAGE", "CS_BASE_RUNNER_IMAGE", default="repototask-base:v1")
DOCKER_PLATFORM = _env("REPOTOTASK_DOCKER_PLATFORM", "REPOFORGE_DOCKER_PLATFORM", "CS_DOCKER_PLATFORM", default="linux/amd64")
CONTAINER_PYTHON_BIN = _env("REPOTOTASK_CONTAINER_PYTHON", "REPOFORGE_CONTAINER_PYTHON", "CS_CONTAINER_PYTHON_BIN", default="/opt/eval/bin/python3")
LLM_BASE_URL = _env("REPOTOTASK_LLM_BASE_URL", "REPOFORGE_LLM_BASE_URL", "CS_LLM_BASE_URL", "OPENAI_BASE_URL", "SUB2API_BASE_URL", default="https://api.openai.com/v1")
LLM_API_MODE = _env("REPOTOTASK_LLM_API_MODE", "REPOFORGE_LLM_API_MODE", "CS_LLM_API_MODE", default="chat").lower()
CHEAP_BASE_URL = _env("REPOTOTASK_CHEAP_BASE_URL", "REPOFORGE_CHEAP_BASE_URL", "CS_CHEAP_BASE_URL", default="")
CHEAP_API_MODE = _env("REPOTOTASK_CHEAP_API_MODE", "REPOFORGE_CHEAP_API_MODE", "CS_CHEAP_API_MODE", default="").lower()
CHEAP_API_KEY = _env(
    "REPOTOTASK_CHEAP_API_KEY",
    "REPOFORGE_CHEAP_API_KEY",
    "CS_CHEAP_API_KEY",
    "SUB2API_QWEN_KEY",
    "CS_FLASH_API_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "CS_LLM_API_KEY",
    "OPENAI_API_KEY",
)
DEFAULT_STRONG_MODEL = _env("REPOTOTASK_MODEL_STRONG", "REPOFORGE_MODEL_STRONG", "CS_MODEL_STRONG", default="gpt-4.1")
DEFAULT_CHEAP_MODEL = _env("REPOTOTASK_MODEL_CHEAP", "REPOFORGE_MODEL_CHEAP", "CS_MODEL_CHEAP", default="gpt-4.1-mini")
SUB2API_BASE, SUB2API_QWEN_KEY = LLM_BASE_URL, CHEAP_API_KEY
SUB2API_CLAUDE_KEY = _env("REPOTOTASK_ANTHROPIC_API_KEY", "REPOFORGE_ANTHROPIC_API_KEY", "SUB2API_CLAUDE_KEY")
SUB2API_KIMI_KEY = _env("REPOTOTASK_KIMI_API_KEY", "REPOFORGE_KIMI_API_KEY", "SUB2API_KIMI_KEY")
_STRONG_ENVS = (
    "REPOTOTASK_STRONG_API_KEY",
    "REPOFORGE_STRONG_API_KEY",
    "CS_STRONG_API_KEY",
    "SUB2API_ASTRA_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "CS_LLM_API_KEY",
    "OPENAI_API_KEY",
)

def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def load_strong_api_key() -> str:
    if val := _env(*_STRONG_ENVS):
        return val
    for path in [Path(kf).expanduser() for kf in [_env("CS_STRONG_KEY_FILE")] if kf] + list(_default_auth_files()):
        if not path.is_file():
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        if txt.lstrip().startswith("{"):
            try:
                if isinstance(obj := json.loads(txt), dict) and (hit := next(
                    (obj[f].strip() for f in (
                        "api_key",
                        "apiKey",
                        "OPENAI_API_KEY",
                        "REPOTOTASK_API_KEY",
                        "REPOFORGE_API_KEY",
                        "key",
                        "token",
                    ) if isinstance(obj.get(f), str) and obj[f].strip()),
                    "",
                )):
                    return hit
            except json.JSONDecodeError:
                pass
        if m := re.search(r"(?<![A-Za-z0-9_-])(sk-[A-Za-z0-9_-]{12,})", txt):
            return m.group(1)
    raise RuntimeError("Could not load API key from env (OPENAI_API_KEY / REPOTOTASK_API_KEY / CS_LLM_API_KEY)")
load_sub2api_astra_key = load_strong_api_key
def scrub_secrets(text: str, secrets_list) -> str:
    for s in secrets_list:
        if s:
            text = text.replace(s, "<REDACTED_KEY>")
    return re.sub(r"sk-[A-Za-z0-9_-]{20,}", "<REDACTED_KEY>", text)
def _flatten_text_blocks(val: Any) -> str:
    if isinstance(val, str):
        return val
    return "\n".join(p for b in val if (p := b if isinstance(b, str) else (b.get("text", "") if isinstance(b, dict) and b.get("type") in (
        "text",
        "input_text",
        "output_text",
    ) else ""))) if isinstance(val, list) else ""
def _tool_result_text(blk: dict) -> str:
    out = _flatten_text_blocks(blk.get("content"))
    return (f"[ERROR] {out}" if blk.get("is_error") and not out.startswith("[ERROR]") else out) or "(empty output)"
def _map_tool_choice(tc: Any, *, chat_mode: bool) -> Any:
    if not isinstance(tc, dict):
        return None
    tt = tc.get("type")
    if tt in ("auto", "none"):
        return tt
    if tt == "any":
        return "required"
    return ({"type": "function", "function": {"name": tc["name"]}} if chat_mode else {"type": "function", "name": tc["name"]}) if (tt == "tool" and tc.get("name")) else None
def _convert_tools(req_json: dict, *, chat_mode: bool) -> list[dict]:
    return [({"type": "function", "function": sp} if chat_mode else {"type": "function", **sp}) for t in (req_json.get("tools") or []) if isinstance(t, dict) and "input_schema" in t and t.get("name") and (sp := {
        "name": t["name"],
        "description": t.get("description") or "",
        "parameters": t["input_schema"],
    })]
def _parse_tool_args(raw: Any) -> dict[str, Any]:
    try:
        p = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
        return p if isinstance(p, dict) else {"value": p}
    except Exception:
        return {}

def anthropic_to_responses_payload(req_json: dict, model_override: str = DEFAULT_STRONG_MODEL) -> dict:
    items: list[dict] = []
    for m in req_json.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            continue
        tkey = "input_text" if role == "user" else "output_text"
        if isinstance(content, str) and content:
            items.append({"role": role, "content": [{"type": tkey, "text": content}]})
        elif isinstance(content, list):
            tparts: list[dict] = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text" and b.get("text"):
                    tparts.append({"type": tkey, "text": b["text"]})
                elif role == "user" and bt == "tool_result":
                    items.append({"type": "function_call_output", "call_id": b.get("tool_use_id", ""), "output": _tool_result_text(b)})
                elif role == "assistant" and bt == "tool_use":
                    if tparts:
                        items.append({"role": "assistant", "content": tparts})
                        tparts = []
                    items.append({
                        "type": "function_call",
                        "call_id": b.get("id", ""),
                        "name": b.get("name", ""),
                        "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                    })
            if tparts:
                items.append({"role": role, "content": tparts})
    eff_reasoning = (os.environ.get("REPOFORGE_REASONING_EFFORT") or os.environ.get("CS_REASONING_EFFORT") or "medium").strip()
    p: dict[str, Any] = {
        "model": model_override,
        "input": items,
        "reasoning": {"effort": eff_reasoning},
        "max_output_tokens": min(int(req_json.get("max_tokens") or 16384), 32768),
        "stream": True,
    }
    if instr := _flatten_text_blocks(req_json.get("system")):
        p["instructions"] = instr
    if tools := _convert_tools(req_json, chat_mode=False):
        p["tools"] = tools
    if (tc := _map_tool_choice(req_json.get("tool_choice"), chat_mode=False)) is not None:
        p["tool_choice"] = tc
    return p

def anthropic_to_chat_payload(req_json: dict, model_override: str) -> dict:
    msgs: list[dict] = [{"role": "system", "content": s}] if (s := _flatten_text_blocks(req_json.get("system"))) else []
    for m in req_json.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if role == "user":
            if isinstance(content, str):
                msgs.append({"role": "user", "content": content})
            elif isinstance(content, list):
                utxts: list[str] = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        if utxts:
                            msgs.append({"role": "user", "content": "\n".join(utxts)})
                            utxts = []
                        msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id") or "", "content": _tool_result_text(b)})
                    elif b.get("type") == "text" and b.get("text"):
                        utxts.append(b["text"])
                if utxts:
                    msgs.append({"role": "user", "content": "\n".join(utxts)})
        elif role == "assistant":
            if isinstance(content, str):
                msgs.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                atxts = [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
                tcs = [{
                    "id": b.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": b.get("name") or "", "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)},
                } for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                msgs.append({
                    "role": "assistant",
                    "content": "\n".join(atxts) if atxts else (None if tcs else ""),
                    **({"tool_calls": tcs} if tcs else {}),
                })
    p: dict[str, Any] = {
        "model": model_override,
        "messages": msgs,
        "max_tokens": min(int(req_json.get("max_tokens") or 8192), 32768),
        "stream": False,
    }
    if tools := _convert_tools(req_json, chat_mode=True):
        p["tools"] = tools
    if (tc := _map_tool_choice(req_json.get("tool_choice"), chat_mode=True)) is not None:
        p["tool_choice"] = tc
    return p

def _build_anth(rid: str | None, req_model: str, blocks: list[dict], stop: str, u: dict, det_key: str) -> dict:
    det = u.get(det_key) if isinstance(u.get(det_key), dict) else {}
    return {
        "id": rid or f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "content": blocks or [{"type": "text", "text": ""}],
        "model": req_model,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": int(u.get("input_tokens", u.get("prompt_tokens", 0)) or 0), "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens") or 0), "cache_read_input_tokens": int(det.get("cached_tokens") or u.get("cache_read_input_tokens") or 0), "output_tokens": int(u.get("output_tokens", u.get("completion_tokens", 0)) or 0)},
    }

def responses_to_anthropic(resp_json: dict, req_model: str) -> dict:
    blocks, has_tool = [], False
    for it in resp_json.get("output") or []:
        if not isinstance(it, dict):
            continue
        if it.get("type") == "message":
            blocks.extend({"type": "text", "text": p["text"]} for p in (it.get("content") or []) if isinstance(p, dict) and p.get("type") in ("output_text", "text") and p.get("text"))
        elif it.get("type") == "function_call":
            has_tool = True
            blocks.append({
                "type": "tool_use",
                "id": it.get("call_id") or it.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                "name": it.get("name", ""),
                "input": _parse_tool_args(it.get("arguments")),
            })
    return _build_anth(
        resp_json.get("id"),
        req_model,
        blocks,
        "tool_use" if has_tool else "end_turn",
        resp_json.get("usage") or {},
        "input_tokens_details",
    )

def chat_to_anthropic(resp_json: dict, req_model: str) -> dict:
    ch = next((c for c in (resp_json.get("choices") or []) if isinstance(c, dict)), {})
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    blocks = [{"type": "text", "text": msg["content"]}] if isinstance(msg.get("content"), str) and msg["content"] else []
    tcs = [tc for tc in (msg.get("tool_calls") or []) if isinstance(tc, dict)]
    blocks.extend({
        "type": "tool_use",
        "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
        "name": (fn := tc.get("function") if isinstance(tc.get("function"), dict) else {}).get("name") or "",
        "input": _parse_tool_args(fn.get("arguments")),
    } for tc in tcs)
    return _build_anth(
        resp_json.get("id"),
        req_model,
        blocks,
        "tool_use" if tcs else ("max_tokens" if str(ch.get("finish_reason") or "") == "length" else "end_turn"),
        resp_json.get("usage") or {},
        "prompt_tokens_details",
    )

def render_anthropic_sse(anth_msg: dict) -> bytes:
    u = anth_msg.get("usage") or {}
    evs = [(
        "message_start",
        {
            "type": "message_start",
            "message": {**anth_msg, "content": [], "stop_reason": None, "usage": {"input_tokens": int(u.get("input_tokens") or 0), "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}},
        },
    )]
    for idx, blk in enumerate(anth_msg.get("content") or [{"type": "text", "text": ""}]):
        if blk.get("type") == "text":
            evs += [("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})] + ([(
                "content_block_delta",
                {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk["text"]}},
            )] if blk.get("text") else []) + [("content_block_stop", {"type": "content_block_stop", "index": idx})]
        elif blk.get("type") == "tool_use":
            evs += [
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {"type": "tool_use", "id": blk["id"], "name": blk["name"], "input": {}},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(blk.get("input") or {}, ensure_ascii=False)},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": idx}),
            ]
    evs += [
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": anth_msg.get("stop_reason") or "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": int(u.get("output_tokens") or 0)},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {e}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n" for e, d in evs).encode("utf-8")

class QuietThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads, allow_reuse_address = True, True
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)

def _read_responses_upstream(resp) -> dict:
    if "text/event-stream" not in (resp.headers.get("Content-Type") or "").lower():
        return json.loads(resp.read().decode("utf-8", errors="replace"))
    final_obj, buf = None, []
    for rl in resp:
        ln = rl.decode("utf-8", errors="ignore").strip()
        if ln.startswith("data:"):
            if (ds := ln[5:].lstrip()) == "[DONE]":
                break
            try:
                ev = json.loads(ds)
            except Exception:
                continue
            if isinstance(ev, dict) and ev.get("type") in ("response.completed", "response.incomplete") and isinstance(ev.get("response"), dict):
                final_obj = ev["response"]
                break
        elif ln:
            buf.append(ln)
    if isinstance(obj := final_obj or (json.loads("\n".join(buf)) if buf and buf[0].startswith("{") else None), dict):
        return obj
    raise RuntimeError("Empty /responses payload")

def start_dual_proxy(
    keys: dict,
    *,
    api_mode: str | None = None,
    base_url: str | None = None,
    cheap_api_mode: str | None = None,
    cheap_base_url: str | None = None,
    bypass_proxy: bool | None = None,
    cheap_bypass_proxy: bool | None = None,
):
    token = secrets.token_urlsafe(32)
    all_secrets = [*keys.values(), token]
    eff_mode = (api_mode or _env("REPOTOTASK_LLM_API_MODE", "REPOFORGE_LLM_API_MODE", "CS_LLM_API_MODE") or LLM_API_MODE or "chat").lower()
    eff_base = (base_url or _env(
        "REPOTOTASK_LLM_BASE_URL",
        "REPOFORGE_LLM_BASE_URL",
        "CS_LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "SUB2API_BASE_URL",
    ) or SUB2API_BASE or LLM_BASE_URL).rstrip("/")
    eff_cheap_mode = (
        cheap_api_mode
        or _env("REPOTOTASK_CHEAP_API_MODE", "REPOFORGE_CHEAP_API_MODE", "CS_CHEAP_API_MODE")
        or CHEAP_API_MODE
        or eff_mode
    ).lower()
    eff_cheap_base = (
        cheap_base_url
        or _env("REPOTOTASK_CHEAP_BASE_URL", "REPOFORGE_CHEAP_BASE_URL", "CS_CHEAP_BASE_URL")
        or CHEAP_BASE_URL
        or eff_base
    ).rstrip("/")
    eff_bypass = bypass_proxy if bypass_proxy is not None else (_env(
        "REPOTOTASK_LLM_BYPASS_PROXY",
        "REPOFORGE_LLM_BYPASS_PROXY",
        "CS_LLM_BYPASS_PROXY",
        default="0",
    ).lower() in ("1", "true", "yes"))
    raw_cb = _env("REPOTOTASK_CHEAP_BYPASS_PROXY", "REPOFORGE_CHEAP_BYPASS_PROXY", "CS_CHEAP_BYPASS_PROXY").lower()
    if cheap_bypass_proxy is not None:
        eff_cheap_bypass = bool(cheap_bypass_proxy)
    elif raw_cb in ("1", "true", "yes", "on"):
        eff_cheap_bypass = True
    elif raw_cb in ("0", "false", "no", "off"):
        eff_cheap_bypass = False
    else:
        eff_cheap_bypass = eff_bypass
    class DualProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args):
            pass
        def _send(self, code: int, ctype: str, raw: bytes, extra: dict[str, str] | None = None):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                for hk, hv in (extra or {}).items():
                    self.send_header(hk, hv)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        def _json(self, code: int, obj: dict):
            self._send(code, "application/json", json.dumps(obj, ensure_ascii=False).encode("utf-8"))
        def _err(self, code: int, etype: str, msg: str):
            self._json(code, {"type": "error", "error": {"type": etype, "message": msg}})
        def _read_body(self) -> bytes:
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                chunks = []
                while ln := self.rfile.readline():
                    if not (sz := ln.split(b";", 1)[0].strip()):
                        continue
                    if (n := int(sz, 16)) == 0:
                        break
                    chunks.append(self.rfile.read(n))
                    self.rfile.read(2)
                raw = b"".join(chunks)
            else:
                raw = self.rfile.read(n) if (n := int(self.headers.get("Content-Length") or "0")) > 0 else b"{}"
            return gzip.decompress(raw) if ("gzip" in (self.headers.get("Content-Encoding") or "").lower() and raw) else raw
        def _post(self, url: str, body: bytes, hdrs: dict, tries: int = 4, *, bypass: bool | None = None):
            use_bypass = eff_bypass if bypass is None else bypass
            raw_to = os.environ.get("REPOTOTASK_PROXY_UPSTREAM_TIMEOUT") or os.environ.get("CS_PROXY_UPSTREAM_TIMEOUT") or "420"
            try:
                upstream_timeout = max(60, int(raw_to))
            except ValueError:
                upstream_timeout = 420
            op, last_err = (urllib.request.build_opener(urllib.request.ProxyHandler({})) if use_bypass else urllib.request.build_opener()), None
            for i in range(tries):
                try:
                    return op.open(urllib.request.Request(url, data=body, headers=hdrs, method="POST"), timeout=upstream_timeout), None
                except urllib.error.HTTPError as e:
                    last_err = (e.code, scrub_secrets(e.read().decode("utf-8", errors="ignore"), all_secrets))
                    if e.code < 500 and e.code != 429:
                        return None, last_err
                except Exception as exc:
                    last_err = (502, scrub_secrets(f"{type(exc).__name__}: {exc}", all_secrets))
                time.sleep(min(2 * (i + 1), 6))
            return None, last_err or (502, "Unknown upstream failure")
        def do_POST(self):
            # 仅转发持有本次运行临时凭证的请求，供应商密钥只保留在宿主机。
            supplied = self.headers.get("x-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not secrets.compare_digest(supplied.encode("utf-8"), token.encode("ascii")):
                return self._err(401, "authentication_error", "Invalid proxy credential")
            parts = [p for p in self.path.partition("?")[0].split("/") if p]
            if not parts or parts[0] not in keys:
                return self._err(404, "not_found_error", f"Unknown route {self.path}")
            short, sub = parts[0], "/" + "/".join(parts[1:])
            if sub.endswith("/count_tokens"):
                return self._json(200, {"input_tokens": 0})
            if not sub.endswith("/messages"):
                return self._err(404, "not_found_error", f"Unsupported sub_path {sub}")
            try:
                req_json = json.loads(self._read_body().decode("utf-8"))
            except Exception as exc:
                return self._err(400, "invalid_request_error", str(exc))
            want_stream, req_model, api_key = bool(req_json.get("stream")), req_json.get("model") or short, keys[short]
            tmodel = _env("REPOTOTASK_MODEL_STRONG", "REPOFORGE_MODEL_STRONG", "CS_MODEL_STRONG", default="gpt-4.1") if short == "astra" else _env(
                "REPOTOTASK_MODEL_CHEAP",
                "REPOFORGE_MODEL_CHEAP",
                "CS_MODEL_CHEAP",
                "CS_MODEL_QWEN",
                default="gpt-4.1-mini",
            )
            route_base = eff_base if short == "astra" else eff_cheap_base
            route_mode = eff_mode if short == "astra" else eff_cheap_mode
            route_bypass = eff_bypass if short == "astra" else eff_cheap_bypass
            hdrs = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Connection": "close"}
            if route_mode == "chat":
                url, body, tries = f"{route_base}/chat/completions", json.dumps(anthropic_to_chat_payload(req_json, model_override=tmodel), ensure_ascii=False).encode("utf-8"), 4
                hdrs["Accept"] = "application/json"
            else:
                url, body, tries = f"{route_base}/responses", json.dumps(anthropic_to_responses_payload(req_json, model_override=tmodel), ensure_ascii=False).encode("utf-8"), 6
                hdrs.update({"User-Agent": "codex-cli", "Accept": "text/event-stream, application/json", "Accept-Encoding": "identity"})
            resp, err = self._post(url, body, hdrs, tries=tries, bypass=route_bypass)
            if err:
                return self._err(err[0] if 400 <= err[0] < 600 else 502, "api_error", f"HTTP {err[0]}: {err[1][:500]}")
            try:
                with resp:
                    anth = chat_to_anthropic(json.loads(resp.read().decode("utf-8", errors="replace")), req_model) if route_mode == "chat" else responses_to_anthropic(_read_responses_upstream(resp), req_model)
            except Exception as exc:
                return self._err(502, "api_error", scrub_secrets(str(exc), all_secrets)[:400])
            if want_stream:
                self._send(200, "text/event-stream; charset=utf-8", render_anthropic_sse(anth), {"Cache-Control": "no-cache"})
            else:
                self._json(200, anth)
    host = _env("REPOTOTASK_PROXY_BIND_HOST", "REPOFORGE_PROXY_BIND_HOST", default="127.0.0.1")
    srv = QuietThreadingHTTPServer((host, 0), DualProxyHandler)
    srv.session_token = token
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]

def _make_unified_diff_python(base_dir: Path, cand_dir: Path) -> tuple[str, list[str]]:
    skip = {".pytest_cache", "__pycache__", ".hypothesis", ".git"}
    def _walk(root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for cur, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in skip)
            for fn in sorted(files):
                if fn != ".DS_Store" and not fn.endswith(".pyc"):
                    out[(Path(cur) / fn).relative_to(root).as_posix()] = Path(cur) / fn
        return out
    b_map, c_map, chunks, changed = _walk(Path(base_dir)), _walk(Path(cand_dir)), [], []
    for rel in sorted(set(b_map) | set(c_map)):
        bp, cp = b_map.get(rel), c_map.get(rel)
        bb, cb = (bp.read_bytes() if bp else b""), (cp.read_bytes() if cp else b"")
        if bp and cp and bb == cb:
            continue
        changed.append(rel)
        if dl := list(difflib.unified_diff(
            bb.decode("utf-8", errors="replace").splitlines(True) if bp else [],
            cb.decode("utf-8", errors="replace").splitlines(True) if cp else [],
            fromfile=f"a/{rel}" if bp else "/dev/null",
            tofile=f"b/{rel}" if cp else "/dev/null",
        )):
            chunks.append(f"diff --git a/{rel} b/{rel}\n" + "".join(ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n" for ln in dl))
    return "".join(c if c.endswith("\n") else c + "\n" for c in chunks), sorted(set(changed))
make_unified_diff = _make_unified_diff_python
def parse_junit_xml(xml_path: Path) -> dict:
    if not xml_path.is_file():
        return {"passed": 0, "total": 0, "failed_tests": ["XML_MISSING"]}
    try:
        tcs = list(ET.parse(xml_path).getroot().iter("testcase"))
    except (ET.ParseError, OSError):
        return {"passed": 0, "total": 0, "failed_tests": ["junit_xml_parse_error"]}
    failed = [tc.attrib.get("name", "") for tc in tcs if any(tc.find(t) is not None for t in ("failure", "error", "skipped"))]
    return {"passed": len(tcs) - len(failed), "total": len(tcs), "failed_tests": failed}
def parse_stream_turns(traj_text: str) -> tuple[int, str]:
    mids, unid, res_turns, last_stop = set(), 0, 0, ""
    for ln in traj_text.splitlines():
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "assistant":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            if isinstance(mid := msg.get("id"), str) and mid:
                mids.add(mid)
            else:
                unid += 1
            last_stop = msg.get("stop_reason") or last_stop
        elif obj.get("type") == "result":
            if type(cnt := obj.get("num_turns")) is int and cnt > 0:
                res_turns = cnt
            last_stop = obj.get("stop_reason") or last_stop
    return res_turns or (len(mids) + unid), last_stop

class IsolatedProxyNetwork:
    """Docker `--internal` network + hardened TCP relay exposing only the local LLM proxy port."""
    def __init__(self, proxy_port: int, *, relay_image: str | None = None, python_bin: str | None = None, platform: str | None = None):
        self.proxy_port, self.relay_image, self.python_bin, self.platform = proxy_port, relay_image or RUNNER_IMAGE, python_bin or CONTAINER_PYTHON_BIN, platform or DOCKER_PLATFORM
        tag = f"{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.net_name, self.relay_name, self.relay_ip = f"repoforge-iso-{tag}", f"repoforge-relay-{tag}", ""
    def __enter__(self):
        subprocess.run(["docker", "network", "create", "--internal", self.net_name], check=True, stdout=subprocess.DEVNULL)
        relay_code = f"import socket,threading\ndef pipe(a,b):\n try:\n  while (d:=a.recv(65536)): b.sendall(d)\n except Exception: pass\n finally:\n  try: b.shutdown(socket.SHUT_WR)\n  except Exception: pass\ns=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('0.0.0.0',{self.proxy_port})); s.listen(256)\nwhile True:\n c,_=s.accept()\n try:\n  u=socket.create_connection(('host.docker.internal',{self.proxy_port}),timeout=15); u.settimeout(None); c.settimeout(None)\n  def run(c=c,u=u):\n   t1=threading.Thread(target=pipe,args=(c,u),daemon=True); t2=threading.Thread(target=pipe,args=(u,c),daemon=True); t1.start(); t2.start(); t1.join(); t2.join(); c.close(); u.close()\n  threading.Thread(target=run,daemon=True).start()\n except Exception:\n  try: c.close()\n  except Exception: pass\n"
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self.relay_name,
                "--platform",
                self.platform,
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--add-host=host.docker.internal:host-gateway",
                "--entrypoint",
                self.python_bin,
                self.relay_image,
                "-c",
                relay_code,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(["docker", "network", "connect", self.net_name, self.relay_name], check=True, stdout=subprocess.DEVNULL)
        self.relay_ip = subprocess.check_output(
            ["docker", "inspect", self.relay_name, "--format", f'{{{{(index .NetworkSettings.Networks "{self.net_name}").IPAddress}}}}'],
            text=True,
        ).strip()
        if not self.relay_ip:
            raise RuntimeError(f"Failed to determine relay IP on internal network {self.net_name}")
        time.sleep(0.5)
        return self
    def __exit__(self, exc_type, exc, tb):
        subprocess.run(["docker", "rm", "-f", self.relay_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "network", "rm", self.net_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
