#!/usr/bin/env python3
"""Freeze task manifest and run isolated container trials via OpenAI-compatible LLM proxy."""
import argparse
import concurrent.futures as cf
import datetime
import difflib
import gzip
import hashlib
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

TASK_DIR = Path(os.environ.get("CS_HARNESS_TASK_DIR", str(Path(__file__).resolve().parent)))
BASE_REPO = TASK_DIR / "environment/workspace/repo"
INSTRUCTION_PATH = TASK_DIR / "instruction.md"
RUNS_DIR = Path(os.environ.get("CS_HARNESS_RUNS_DIR", str(TASK_DIR / "runs")))
RUNNER_IMAGE = os.environ.get("REPOFORGE_BASE_IMAGE", os.environ.get("CS_BASE_RUNNER_IMAGE", "repoforge-base:v1"))
DOCKER_PLATFORM = os.environ.get("REPOFORGE_DOCKER_PLATFORM", os.environ.get("CS_DOCKER_PLATFORM", "linux/amd64"))
CONTAINER_PYTHON_BIN = os.environ.get("REPOFORGE_CONTAINER_PYTHON", os.environ.get("CS_CONTAINER_PYTHON_BIN", "/opt/eval/bin/python3"))

LLM_BASE_URL = os.environ.get(
    "REPOFORGE_LLM_BASE_URL",
    os.environ.get("CS_LLM_BASE_URL", os.environ.get("OPENAI_BASE_URL", os.environ.get("SUB2API_BASE_URL", "https://api.openai.com/v1"))),
)
LLM_API_MODE = os.environ.get("REPOFORGE_LLM_API_MODE", os.environ.get("CS_LLM_API_MODE", "chat")).strip().lower()
CHEAP_API_KEY = os.environ.get(
    "REPOFORGE_CHEAP_API_KEY",
    os.environ.get("SUB2API_QWEN_KEY", os.environ.get("CS_FLASH_API_KEY", os.environ.get("REPOFORGE_API_KEY", os.environ.get("OPENAI_API_KEY", "")))),
)
CLAUDE_API_KEY = os.environ.get("REPOFORGE_ANTHROPIC_API_KEY", os.environ.get("SUB2API_CLAUDE_KEY", ""))
KIMI_API_KEY = os.environ.get("REPOFORGE_KIMI_API_KEY", os.environ.get("SUB2API_KIMI_KEY", ""))
DEFAULT_STRONG_MODEL = os.environ.get("REPOFORGE_MODEL_STRONG", os.environ.get("CS_MODEL_STRONG", "gpt-4.1"))
DEFAULT_CHEAP_MODEL = os.environ.get("REPOFORGE_MODEL_CHEAP", os.environ.get("CS_MODEL_CHEAP", "gpt-4.1-mini"))

# Backwards-compatible aliases for legacy callers/tests
SUB2API_BASE = LLM_BASE_URL
SUB2API_QWEN_KEY = CHEAP_API_KEY
SUB2API_CLAUDE_KEY = CLAUDE_API_KEY
SUB2API_KIMI_KEY = KIMI_API_KEY


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_strong_api_key() -> str:
    for env_key in ("REPOFORGE_STRONG_API_KEY", "REPOFORGE_API_KEY", "OPENAI_API_KEY", "SUB2API_ASTRA_KEY", "CS_STRONG_API_KEY", "CS_LLM_API_KEY"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            return val
    candidates = []
    kf = (os.environ.get("CS_STRONG_KEY_FILE") or "").strip()
    if kf:
        candidates.append(Path(kf).expanduser())
    candidates.append(Path.home() / ".config" / "repoforge" / "auth.json")
    for auth_path in candidates:
        if auth_path.is_file():
            txt = auth_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"(sk-[A-Za-z0-9_-]+)", txt)
            if m:
                return m.group(1)
    raise RuntimeError("Could not load API key from env (OPENAI_API_KEY / REPOFORGE_API_KEY / CS_LLM_API_KEY)")


# Backwards-compatible alias
load_sub2api_astra_key = load_strong_api_key


def scrub_secrets(text: str, secrets_list) -> str:
    for s in secrets_list:
        if s:
            text = text.replace(s, "<REDACTED_KEY>")
    return re.sub(r"sk-[A-Za-z0-9_-]{20,}", "<REDACTED_KEY>", text)


def write_version_manifest(version: str = "1.0.1"):
    img_digest = subprocess.check_output(
        ["docker", "image", "inspect", RUNNER_IMAGE, "--format", "{{.Id}}"], text=True
    ).strip()
    manifest = {
        "task_id": "CS-DASK-001",
        "version": version,
        "frozen_at": utc_now(),
        "previous_version_archive": "CS-DASK-001-runs/v1.0.0-archive/version_manifest.json",
        "change_reason": "Removed internal private method names from instruction.md and minimized reproduce_hamilton.py; added 3 deep DAG traps in hamilton/graph.py and hamilton/execution/graph_functions.py.",
        "impact_scope": "All v1.0.0 rollouts invalidated; requires fresh rollout on v1.0.1.",
        "source_repository": "https://github.com/apache/hamilton",
        "baseline_commit": "38ad70a320a35874f4e9d3ad97ee8b08c8c824be",
        "runner_image": RUNNER_IMAGE,
        "runner_image_digest": img_digest,
        "files_sha256": {
            "instruction.md": sha256_file(TASK_DIR / "instruction.md"),
            "task.toml": sha256_file(TASK_DIR / "task.toml"),
            "environment/workspace/repo/reproduce_hamilton.py": sha256_file(BASE_REPO / "reproduce_hamilton.py"),
            "solution/golden.patch": sha256_file(TASK_DIR / "solution/golden.patch"),
            "solution/variant_comp.patch": sha256_file(TASK_DIR / "solution/variant_comp.patch"),
            "tests/test_hamilton_pipeline.py": sha256_file(TASK_DIR / "tests/test_hamilton_pipeline.py"),
            "tests/test.sh": sha256_file(TASK_DIR / "tests/test.sh"),
        },
        "calibration_summary": {
            "baseline_nop": {"passed": 5, "total": 25, "reward": 0},
            "golden": {"passed": 25, "total": 25, "reward": 1},
            "variant_comp": {"passed": 25, "total": 25, "reward": 1},
            "partial_defective": {"passed": 21, "total": 25, "reward": 0},
            "memo_only_guessed": {"passed": 4, "total": 25, "reward": 0},
        },
    }
    out = TASK_DIR / "version_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote frozen manifest:", out)
    return manifest


def _flatten_text_blocks(val) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for blk in val:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and blk.get("type") in ("text", "input_text", "output_text"):
                parts.append(blk.get("text", ""))
        return "\n".join(p for p in parts if p)
    return ""


def anthropic_to_responses_payload(req_json: dict, model_override: str = DEFAULT_STRONG_MODEL) -> dict:
    instructions = _flatten_text_blocks(req_json.get("system"))
    resp_tools = []
    for t in req_json.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if "input_schema" in t and t.get("name"):
            resp_tools.append({
                "type": "function",
                "name": t["name"],
                "description": t.get("description") or "",
                "parameters": t["input_schema"],
            })

    input_items = []
    for m in req_json.get("messages") or []:
        role = m.get("role")
        content = m.get("content")
        if role == "user":
            if isinstance(content, str):
                if content:
                    input_items.append({"role": "user", "content": [{"type": "input_text", "text": content}]})
            elif isinstance(content, list):
                text_parts = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_result":
                        out_txt = _flatten_text_blocks(blk.get("content"))
                        if blk.get("is_error") and not out_txt.startswith("[ERROR]"):
                            out_txt = f"[ERROR] {out_txt}"
                        input_items.append({
                            "type": "function_call_output",
                            "call_id": blk.get("tool_use_id", ""),
                            "output": out_txt if out_txt else "(empty output)",
                        })
                    elif btype == "text":
                        if blk.get("text"):
                            text_parts.append({"type": "input_text", "text": blk["text"]})
                if text_parts:
                    input_items.append({"role": "user", "content": text_parts})
        elif role == "assistant":
            if isinstance(content, str):
                if content:
                    input_items.append({"role": "assistant", "content": [{"type": "output_text", "text": content}]})
            elif isinstance(content, list):
                text_parts = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text" and blk.get("text"):
                        text_parts.append({"type": "output_text", "text": blk["text"]})
                    elif btype == "tool_use":
                        if text_parts:
                            input_items.append({"role": "assistant", "content": text_parts})
                            text_parts = []
                        input_items.append({
                            "type": "function_call",
                            "call_id": blk.get("id", ""),
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        })
                if text_parts:
                    input_items.append({"role": "assistant", "content": text_parts})

    max_tok = min(int(req_json.get("max_tokens") or 16384), 32768)
    payload = {
        "model": model_override,
        "input": input_items,
        "reasoning": {"effort": "medium"},
        "max_output_tokens": max_tok,
        "stream": True,
    }
    if instructions:
        payload["instructions"] = instructions
    if resp_tools:
        payload["tools"] = resp_tools
    tc = req_json.get("tool_choice")
    if isinstance(tc, dict):
        ttype = tc.get("type")
        if ttype == "auto":
            payload["tool_choice"] = "auto"
        elif ttype == "any":
            payload["tool_choice"] = "required"
        elif ttype == "none":
            payload["tool_choice"] = "none"
        elif ttype == "tool" and tc.get("name"):
            payload["tool_choice"] = {"type": "function", "name": tc["name"]}
    return payload


def responses_to_anthropic(resp_json: dict, req_model: str) -> dict:
    blocks = []
    has_tool = False
    for item in resp_json.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    txt = part.get("text") or ""
                    if txt:
                        blocks.append({"type": "text", "text": txt})
        elif itype == "function_call":
            has_tool = True
            raw_args = item.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except Exception:
                parsed_args = {}
            blocks.append({
                "type": "tool_use",
                "id": item.get("call_id") or item.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                "name": item.get("name", ""),
                "input": parsed_args,
            })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    u = resp_json.get("usage") or {}
    in_tok = int(u.get("input_tokens") or 0)
    out_tok = int(u.get("output_tokens") or 0)
    in_details = u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {}
    cache_read = int(in_details.get("cached_tokens") or u.get("cache_read_input_tokens") or 0)
    cache_create = int(u.get("cache_creation_input_tokens") or 0)
    return {
        "id": resp_json.get("id") or f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "content": blocks,
        "model": req_model,
        "stop_reason": "tool_use" if has_tool else "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "cache_creation_input_tokens": cache_create,
            "cache_read_input_tokens": cache_read,
            "output_tokens": out_tok,
        },
    }


def anthropic_to_chat_payload(req_json: dict, model_override: str) -> dict:
    """Translate Anthropic `/v1/messages` request into standard OpenAI `/v1/chat/completions` payload."""
    messages: list[dict] = []
    sys_txt = _flatten_text_blocks(req_json.get("system"))
    if sys_txt:
        messages.append({"role": "system", "content": sys_txt})

    for m in req_json.get("messages") or []:
        role = m.get("role")
        content = m.get("content")
        if role == "user":
            if isinstance(content, str):
                messages.append({"role": "user", "content": content})
            elif isinstance(content, list):
                user_texts: list[str] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_result":
                        if user_texts:
                            messages.append({"role": "user", "content": "\n".join(user_texts)})
                            user_texts = []
                        out_txt = _flatten_text_blocks(blk.get("content"))
                        if blk.get("is_error") and not out_txt.startswith("[ERROR]"):
                            out_txt = f"[ERROR] {out_txt}"
                        messages.append({
                            "role": "tool",
                            "tool_call_id": blk.get("tool_use_id") or "",
                            "content": out_txt if out_txt else "(empty output)",
                        })
                    elif btype == "text" and blk.get("text"):
                        user_texts.append(blk["text"])
                if user_texts:
                    messages.append({"role": "user", "content": "\n".join(user_texts)})
        elif role == "assistant":
            if isinstance(content, str):
                messages.append({"role": "assistant", "content": content})
            elif isinstance(content, list):
                asst_texts: list[str] = []
                tool_calls: list[dict] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "text" and blk.get("text"):
                        asst_texts.append(blk["text"])
                    elif btype == "tool_use":
                        tool_calls.append({
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:16]}",
                            "type": "function",
                            "function": {
                                "name": blk.get("name") or "",
                                "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                            },
                        })
                msg_obj: dict = {"role": "assistant", "content": "\n".join(asst_texts) if asst_texts else None}
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                elif msg_obj["content"] is None:
                    msg_obj["content"] = ""
                messages.append(msg_obj)

    chat_tools: list[dict] = []
    for t in req_json.get("tools") or []:
        if isinstance(t, dict) and "input_schema" in t and t.get("name"):
            chat_tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description") or "",
                    "parameters": t["input_schema"],
                },
            })

    payload: dict = {
        "model": model_override,
        "messages": messages,
        "max_tokens": min(int(req_json.get("max_tokens") or 8192), 32768),
        "stream": False,
    }
    if chat_tools:
        payload["tools"] = chat_tools
    tc = req_json.get("tool_choice")
    if isinstance(tc, dict):
        ttype = tc.get("type")
        if ttype == "auto":
            payload["tool_choice"] = "auto"
        elif ttype == "any":
            payload["tool_choice"] = "required"
        elif ttype == "none":
            payload["tool_choice"] = "none"
        elif ttype == "tool" and tc.get("name"):
            payload["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    return payload


def chat_to_anthropic(resp_json: dict, req_model: str) -> dict:
    """Translate standard OpenAI `/v1/chat/completions` JSON response into Anthropic `/v1/messages` format."""
    choices = resp_json.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    blocks: list[dict] = []
    txt = msg.get("content")
    if isinstance(txt, str) and txt:
        blocks.append({"type": "text", "text": txt})
    has_tool = False
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        has_tool = True
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
            if not isinstance(parsed_args, dict):
                parsed_args = {"value": parsed_args}
        except Exception:
            parsed_args = {}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
            "name": fn.get("name") or "",
            "input": parsed_args,
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    u = resp_json.get("usage") or {}
    in_tok = int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0)
    out_tok = int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0)
    p_details = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    cache_read = int(p_details.get("cached_tokens") or u.get("cache_read_input_tokens") or 0)
    finish = str(choice.get("finish_reason") or "")
    stop_reason = "tool_use" if has_tool else ("max_tokens" if finish == "length" else "end_turn")
    return {
        "id": resp_json.get("id") or f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "content": blocks,
        "model": req_model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens") or 0),
            "cache_read_input_tokens": cache_read,
            "output_tokens": out_tok,
        },
    }


def render_anthropic_sse(anth_msg: dict) -> bytes:
    events = []
    usage = anth_msg.get("usage") or {}
    start_msg = {
        "id": anth_msg.get("id") or f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": anth_msg.get("model") or "",
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        },
    }
    events.append(("message_start", {"type": "message_start", "message": start_msg}))

    blocks = anth_msg.get("content") or [{"type": "text", "text": ""}]
    for idx, blk in enumerate(blocks):
        btype = blk.get("type")
        if btype == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}}))
            if blk.get("text"):
                events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk["text"]}}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif btype == "tool_use":
            events.append((
                "content_block_start",
                {"type": "content_block_start", "index": idx, "content_block": {"type": "tool_use", "id": blk["id"], "name": blk["name"], "input": {}}},
            ))
            partial = json.dumps(blk.get("input") or {}, ensure_ascii=False)
            events.append((
                "content_block_delta",
                {"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": partial}},
            ))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))

    events.append((
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": anth_msg.get("stop_reason") or "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": int(usage.get("output_tokens") or 0)},
        },
    ))
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for ev, data in events).encode("utf-8")


class QuietThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def start_dual_proxy(keys: dict, *, api_mode: str | None = None, base_url: str | None = None, bypass_proxy: bool | None = None):
    all_secrets = list(keys.values())
    eff_api_mode = (api_mode or os.environ.get("REPOFORGE_LLM_API_MODE") or os.environ.get("CS_LLM_API_MODE") or LLM_API_MODE or "chat").strip().lower()
    eff_base_url = (
        base_url
        or os.environ.get("REPOFORGE_LLM_BASE_URL")
        or os.environ.get("CS_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("SUB2API_BASE_URL")
        or SUB2API_BASE
        or LLM_BASE_URL
    ).rstrip("/")
    eff_bypass = (
        bypass_proxy
        if bypass_proxy is not None
        else (os.environ.get("REPOFORGE_LLM_BYPASS_PROXY", os.environ.get("CS_LLM_BYPASS_PROXY", "0")).strip().lower() in ("1", "true", "yes", "on"))
    )

    def _make_opener():
        return urllib.request.build_opener(urllib.request.ProxyHandler({})) if eff_bypass else urllib.request.build_opener()

    class DualProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _safe_write(self, data: bytes):
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self._safe_write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_anthropic_response(self, anth_msg: dict, want_stream: bool):
            if not want_stream:
                self._send_json(200, anth_msg)
                return
            sse = render_anthropic_sse(anth_msg)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(sse)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self._safe_write(sse)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = []
                while True:
                    line = self.rfile.readline()
                    if not line:
                        break
                    size_str = line.split(b";", 1)[0].strip()
                    if not size_str:
                        continue
                    chunk_size = int(size_str, 16)
                    if chunk_size == 0:
                        # consume trailing headers / CRLF
                        while True:
                            trailer = self.rfile.readline()
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    chunks.append(self.rfile.read(chunk_size))
                    self.rfile.read(2)  # trailing CRLF after chunk data
                raw = b"".join(chunks)
            else:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if n > 0 else b"{}"
            ce = (self.headers.get("Content-Encoding") or "").lower()
            if "gzip" in ce and raw:
                raw = gzip.decompress(raw)
            return raw

        def _post_with_retry(self, url: str, body: bytes, headers: dict, timeout: int = 180):
            direct_opener = _make_opener()
            last_err = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                    resp = direct_opener.open(req, timeout=timeout)
                    return resp, None
                except urllib.error.HTTPError as e:
                    err_body = scrub_secrets(e.read().decode("utf-8", errors="ignore"), all_secrets)
                    last_err = (e.code, err_body)
                    print(f"[PROXY WARN] POST {url} attempt={attempt+1} HTTP {e.code}: {err_body[:160]}", flush=True)
                    if e.code >= 500 or e.code == 429:
                        time.sleep(2 * (attempt + 1))
                        continue
                    return None, last_err
                except Exception as exc:
                    err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", all_secrets)
                    last_err = (502, err_msg)
                    print(f"[PROXY WARN] POST {url} attempt={attempt+1} {err_msg[:160]}", flush=True)
                    time.sleep(2 * (attempt + 1))
            return None, last_err or (502, "Unknown upstream failure")

        def do_POST(self):
            raw_path, _, query = self.path.partition("?")
            parts = [p for p in raw_path.split("/") if p]
            if not parts or parts[0] not in keys:
                self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": f"Unknown route {raw_path}"}})
                return

            short = parts[0]
            sub_path = "/" + "/".join(parts[1:])
            if sub_path.endswith("/count_tokens"):
                self._send_json(200, {"input_tokens": 0})
                return
            if not sub_path.endswith("/messages"):
                self._send_json(404, {"type": "error", "error": {"type": "not_found_error", "message": f"Unsupported sub_path {sub_path}"}})
                return

            try:
                raw_body = self._read_request_body()
                req_json = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                print(f"[PROXY ERR] Failed reading/parsing request body (TE={self.headers.get('Transfer-Encoding')} CL={self.headers.get('Content-Length')} CE={self.headers.get('Content-Encoding')}): {exc}", flush=True)
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
                return

            want_stream = bool(req_json.get("stream"))
            req_model = req_json.get("model") or short
            api_key = keys[short]

            if short in ("astra", "qwen_sub"):
                target_model = (
                    (os.environ.get("REPOFORGE_MODEL_STRONG") or os.environ.get("CS_MODEL_STRONG") or "gpt-4.1")
                    if short == "astra"
                    else (os.environ.get("REPOFORGE_MODEL_CHEAP") or os.environ.get("CS_MODEL_CHEAP") or os.environ.get("CS_MODEL_QWEN") or "gpt-4.1-mini")
                )
                resp_base = eff_base_url
                if eff_api_mode == "chat":
                    chat_payload = anthropic_to_chat_payload(req_json, model_override=target_model)
                    chat_bytes = json.dumps(chat_payload, ensure_ascii=False).encode("utf-8")
                    chat_headers = {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "Connection": "close",
                    }
                    resp, err = self._post_with_retry(f"{resp_base}/chat/completions", chat_bytes, chat_headers, timeout=180)
                    if err is not None:
                        code, msg = err
                        self._send_json(code if 400 <= code < 600 else 502, {"type": "error", "error": {"type": "api_error", "message": f"HTTP {code}: {msg[:500]}"}})
                        return
                    try:
                        with resp:
                            chat_json = json.loads(resp.read().decode("utf-8", errors="replace"))
                    except Exception as exc:
                        err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", all_secrets)
                        self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": f"Invalid upstream JSON: {err_msg[:300]}"}})
                        return
                    self._send_anthropic_response(chat_to_anthropic(chat_json, req_model), want_stream)
                    return

                # Route to /v1/responses endpoint using SSE streaming
                # so upstream proxies never drop idle non-streaming connections during long reasoning turns.
                resp_payload = anthropic_to_responses_payload(req_json, model_override=target_model)
                req_bytes = json.dumps(resp_payload, ensure_ascii=False).encode("utf-8")
                req_headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "codex-cli",
                    "x-openai-actor-authorization": "local-image-extension",
                    "Accept": "text/event-stream, application/json",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                }
                resp_json = None
                last_err = None
                direct_opener = _make_opener()
                for attempt in range(8):
                    try:
                        req = urllib.request.Request(f"{resp_base}/responses", data=req_bytes, headers=req_headers, method="POST")
                        with direct_opener.open(req, timeout=180) as resp:
                            ctype = (resp.headers.get("Content-Type") or "").lower()
                            if "text/event-stream" in ctype or resp_payload.get("stream"):
                                final_obj = None
                                raw_buf = []
                                for raw_line in resp:
                                    line = raw_line.decode("utf-8", errors="ignore").strip()
                                    if not line:
                                        continue
                                    if line.startswith("data: "):
                                        ds = line[6:].strip()
                                        if ds == "[DONE]":
                                            break
                                        try:
                                            ev = json.loads(ds)
                                        except Exception:
                                            continue
                                        if isinstance(ev, dict):
                                            if ev.get("type") in ("response.completed", "response.incomplete") and isinstance(ev.get("response"), dict):
                                                final_obj = ev["response"]
                                                break
                                            if ev.get("type") == "response.failed":
                                                raise RuntimeError(f"response.failed: {str(ev)[:240]}")
                                    else:
                                        raw_buf.append(line)
                                if final_obj is None and raw_buf:
                                    # Fallback if server returned plain JSON despite stream=True
                                    joined = "\n".join(raw_buf)
                                    if joined.startswith("{"):
                                        final_obj = json.loads(joined)
                                if final_obj is None:
                                    raise RuntimeError("SSE stream ended without response.completed")
                                resp_json = final_obj
                            else:
                                resp_json = json.loads(resp.read().decode("utf-8"))
                        break
                    except urllib.error.HTTPError as e:
                        err_body = scrub_secrets(e.read().decode("utf-8", errors="ignore"), all_secrets)
                        last_err = (e.code, err_body)
                        print(f"[PROXY WARN ASTRA] attempt={attempt+1} HTTP {e.code}: {err_body[:180]}", flush=True)
                        if e.code >= 500 or e.code == 429:
                            time.sleep(2 * (attempt + 1))
                            continue
                        break
                    except Exception as exc:
                        err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", all_secrets)
                        last_err = (502, err_msg)
                        print(f"[PROXY WARN ASTRA] attempt={attempt+1} {err_msg[:180]}", flush=True)
                        time.sleep(min(1.5 * (attempt + 1), 6))
                if resp_json is None:
                    code, msg = last_err or (502, "Unknown Astra failure")
                    self._send_json(code if 400 <= code < 600 else 502, {"type": "error", "error": {"type": "api_error", "message": f"HTTP {code}: {msg[:500]}"}})
                    return
                self._send_anthropic_response(responses_to_anthropic(resp_json, req_model), want_stream)
                return

            # Route anthropic-native models to upstream /v1/messages
            fwd = dict(req_json)
            for drop_k in ("context_management",):
                fwd.pop(drop_k, None)
            model_map = {
                "kimi_sub": os.environ.get("REPOFORGE_MODEL_KIMI", req_model),
                "opus": os.environ.get("REPOFORGE_MODEL_ANTHROPIC", req_model),
            }
            fwd["model"] = model_map.get(short, req_model)
            fwd["max_tokens"] = min(int(fwd.get("max_tokens") or 8192), 16384)
            fwd_body = json.dumps(fwd, ensure_ascii=False).encode("utf-8")
            target_url = f"{eff_base_url}/messages"
            fwd_headers = {
                "x-api-key": api_key,
                "Authorization": f"Bearer {api_key}",
                "anthropic-version": self.headers.get("anthropic-version") or "2023-06-01",
                "content-type": "application/json",
                "accept": "text/event-stream" if want_stream else "application/json",
                "accept-encoding": "identity",
                "connection": "close",
            }
            if self.headers.get("anthropic-beta"):
                fwd_headers["anthropic-beta"] = self.headers["anthropic-beta"]
            resp, err = self._post_with_retry(
                target_url,
                fwd_body,
                fwd_headers,
            )
            if err is not None:
                code, msg = err
                self._send_json(code if 400 <= code < 600 else 502, {"type": "error", "error": {"type": "api_error", "message": f"HTTP {code}: {msg[:500]}"}})
                return
            with resp:
                ctype = resp.headers.get("Content-Type") or ("text/event-stream; charset=utf-8" if want_stream else "application/json")
                if want_stream:
                    try:
                        self.send_response(resp.status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        saw_stop = False
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            if b"message_stop" in line:
                                saw_stop = True
                            if line in (b"\n", b"\r\n"):
                                self.wfile.flush()
                                if saw_stop:
                                    break
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    try:
                        anth_msg = json.loads(resp.read().decode("utf-8", errors="replace"))
                    except Exception as exc:
                        err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", all_secrets)
                        self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": f"Invalid upstream JSON: {err_msg[:300]}"}})
                        return
                    self._send_anthropic_response(anth_msg, False)

    srv = QuietThreadingHTTPServer(("0.0.0.0", 0), DualProxyHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def smoke_test(keys: dict) -> int:
    srv, port = start_dual_proxy(keys)
    all_secrets = list(keys.values())
    targets = [
        ("astra", DEFAULT_STRONG_MODEL),
        ("qwen_sub", DEFAULT_CHEAP_MODEL),
    ]
    failed = 0
    try:
        for short, mid in targets:
            with tempfile.TemporaryDirectory(prefix=f"smoke_ham_{short}_") as td:
                os.chmod(td, 0o777)
                hello = Path(td) / "hello.py"
                hello.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
                os.chmod(hello, 0o666)
                cmd = [
                    "docker", "run", "--rm", "--platform", "linux/amd64",
                    "--add-host=host.docker.internal:host-gateway",
                    "-v", f"{td}:/workspace/repo:rw",
                    "-w", "/workspace/repo",
                    "-e", f"ANTHROPIC_BASE_URL=http://host.docker.internal:{port}/{short}",
                    "-e", "ANTHROPIC_API_KEY=local-proxy-only",
                    "-e", "PYTHONDONTWRITEBYTECODE=1",
                    "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
                    "-e", "DISABLE_TELEMETRY=1",
                    RUNNER_IMAGE,
                    "claude", "--bare", "-p",
                    "--model", mid,
                    "--tools", "Read,Edit,Bash",
                    "--output-format", "stream-json",
                    "--verbose",
                    "--max-turns", "6",
                    "--dangerously-skip-permissions",
                    "Fix add(a, b) in hello.py so it returns a + b.",
                ]
                t0 = time.time()
                proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
                dt = time.time() - t0
                after = hello.read_text(encoding="utf-8").strip()
                ok = ("return a + b" in after)
                print(f"[SMOKE {short} ({mid})] rc={proc.returncode} ok={ok} in {dt:.1f}s | hello={after!r}", flush=True)
                if not ok:
                    failed += 1
                    print("  stderr:", scrub_secrets(proc.stderr or "", all_secrets)[:400])
                    print("  stdout_tail:", scrub_secrets(proc.stdout or "", all_secrets)[-400:])
    finally:
        srv.shutdown()
    return 0 if failed == 0 else 1


def _make_unified_diff_python(base_dir: Path, cand_dir: Path) -> tuple[str, list[str]]:
    """Cross-platform pure-Python unified diff fallback (works on Windows/macOS/Linux without /usr/bin/diff)."""
    skip_dirs = {".pytest_cache", "__pycache__", ".hypothesis", ".git"}
    skip_files = {".DS_Store"}

    def _walk(root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for cur, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
            for fn in sorted(files):
                if fn in skip_files or fn.endswith(".pyc"):
                    continue
                fp = Path(cur) / fn
                rel = fp.relative_to(root).as_posix()
                out[rel] = fp
        return out

    b_map = _walk(base_dir)
    c_map = _walk(cand_dir)
    all_rels = sorted(set(b_map) | set(c_map))
    chunks: list[str] = []
    changed: list[str] = []
    for rel in all_rels:
        bp = b_map.get(rel)
        cp = c_map.get(rel)
        b_bytes = bp.read_bytes() if bp else b""
        c_bytes = cp.read_bytes() if cp else b""
        if b_bytes == c_bytes:
            continue
        changed.append(rel)
        b_lines = b_bytes.decode("utf-8", errors="replace").splitlines(keepends=True) if bp else []
        c_lines = c_bytes.decode("utf-8", errors="replace").splitlines(keepends=True) if cp else []
        diff_lines = list(
            difflib.unified_diff(
                b_lines,
                c_lines,
                fromfile=f"a/{rel}" if bp else "/dev/null",
                tofile=f"b/{rel}" if cp else "/dev/null",
            )
        )
        if diff_lines:
            formatted = "".join(
                ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n"
                for ln in diff_lines
            )
            chunks.append(f"diff --git a/{rel} b/{rel}\n" + formatted)
    diff_text = "".join(c if c.endswith("\n") else c + "\n" for c in chunks)
    return diff_text, sorted(set(changed))


def make_unified_diff(base_dir: Path, cand_dir: Path) -> tuple[str, list[str]]:
    diff_bin = shutil.which("diff")
    if not diff_bin:
        return _make_unified_diff_python(Path(base_dir), Path(cand_dir))
    base_p = Path(base_dir)
    cand_p = Path(cand_dir)
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    proc = subprocess.run(
        [diff_bin, "-ruN", "-x", ".git", "-x", ".pytest_cache", "-x", "__pycache__", "-x", "*.pyc", "-x", ".DS_Store", "-x", ".hypothesis", str(base_p), str(cand_p)],
        env=env,
        capture_output=True,
        text=True,
    )
    b_native = str(base_p).rstrip("/\\")
    c_native = str(cand_p).rstrip("/\\")
    b_posix = base_p.as_posix().rstrip("/")
    c_posix = cand_p.as_posix().rstrip("/")
    b_prefixes = tuple(dict.fromkeys([b_posix + "/", b_native + "/", b_native + "\\"]))
    c_prefixes = tuple(dict.fromkeys([c_posix + "/", c_native + "/", c_native + "\\"]))

    def _replace_prefix(s: str, prefixes: tuple[str, ...], repl: str) -> str:
        for pref in prefixes:
            if pref in s:
                s = s.replace(pref, repl)
        return s

    lines = []
    changed = []
    for line in proc.stdout.splitlines():
        if line.startswith("diff -ruN "):
            line = _replace_prefix(_replace_prefix(line, b_prefixes, "a/"), c_prefixes, "b/")
        elif line.startswith("--- "):
            line = _replace_prefix(line, b_prefixes, "a/")
            p = line[4:].split("\t", 1)[0].replace("\\", "/")
            if p.startswith("a/"):
                changed.append(p[2:])
        elif line.startswith("+++ "):
            line = _replace_prefix(line, c_prefixes, "b/")
            p = line[4:].split("\t", 1)[0].replace("\\", "/")
            if p.startswith("b/"):
                changed.append(p[2:])
        lines.append(line)
    diff_text = "\n".join(lines) + ("\n" if lines else "")
    return diff_text, sorted(set(changed))


def parse_junit_xml(xml_path: Path) -> dict:
    if not xml_path.is_file():
        return {"passed": 0, "total": 0, "failed_tests": ["XML_MISSING"]}
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError):
        return {"passed": 0, "total": 0, "failed_tests": ["junit_xml_parse_error"]}
    passed = 0
    total = 0
    failed_tests = []
    for tc in root.iter("testcase"):
        total += 1
        name = tc.attrib.get("name", "")
        if tc.find("failure") is not None or tc.find("error") is not None or tc.find("skipped") is not None:
            failed_tests.append(name)
        else:
            passed += 1
    return {"passed": passed, "total": total, "failed_tests": failed_tests}


def parse_stream_turns(traj_text: str) -> tuple[int, str]:
    message_ids = set()
    unidentified = 0
    result_turns = 0
    last_stop = ""
    for line in traj_text.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "assistant":
            msg = obj.get("message")
            msg = msg if isinstance(msg, dict) else {}
            message_id = msg.get("id")
            if isinstance(message_id, str) and message_id:
                message_ids.add(message_id)
            else:
                unidentified += 1
            if msg.get("stop_reason"):
                last_stop = msg["stop_reason"]
        elif obj.get("type") == "result":
            count = obj.get("num_turns")
            if type(count) is int and count > 0:
                result_turns = count
            if obj.get("stop_reason"):
                last_stop = obj["stop_reason"]
    return result_turns or (len(message_ids) + unidentified), last_stop


class IsolatedProxyNetwork:
    """Create a Docker --internal network with a single-port TCP relay to host.docker.internal:<port>.

    Evaluation containers attached to this network have zero public internet access (no default route,
    no external DNS) and can ONLY reach the local dual-protocol LLM proxy on host.docker.internal:<port>.
    """

    def __init__(self, proxy_port: int, *, relay_image: str | None = None, python_bin: str | None = None, platform: str | None = None):
        self.proxy_port = proxy_port
        self.relay_image = relay_image or RUNNER_IMAGE
        self.python_bin = python_bin or CONTAINER_PYTHON_BIN
        self.platform = platform or DOCKER_PLATFORM
        tag = f"{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.net_name = f"cs-dask-001-iso-{tag}"
        self.relay_name = f"cs-dask-001-relay-{tag}"
        self.relay_ip = ""

    def __enter__(self):
        subprocess.run(["docker", "network", "create", "--internal", self.net_name], check=True, stdout=subprocess.DEVNULL)
        relay_code = f"""
import socket, threading
def pipe(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d:
                break
            b.sendall(d)
    except Exception:
        pass
    finally:
        try:
            b.shutdown(socket.SHUT_WR)
        except Exception:
            pass
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", {self.proxy_port}))
s.listen(256)
while True:
    c, _ = s.accept()
    try:
        u = socket.create_connection(("host.docker.internal", {self.proxy_port}), timeout=15)
        u.settimeout(None)
        c.settimeout(None)
        def run_pair(c=c, u=u):
            t1 = threading.Thread(target=pipe, args=(c, u), daemon=True)
            t2 = threading.Thread(target=pipe, args=(u, c), daemon=True)
            t1.start(); t2.start()
            t1.join(); t2.join()
            try: c.close()
            except Exception: pass
            try: u.close()
            except Exception: pass
        threading.Thread(target=run_pair, daemon=True).start()
    except Exception:
        try: c.close()
        except Exception: pass
"""
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", self.relay_name,
                "--platform", self.platform,
                "--add-host=host.docker.internal:host-gateway",
                "--entrypoint", self.python_bin,
                self.relay_image, "-c", relay_code,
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
        print(f"[NET] Isolated internal network={self.net_name} relay={self.relay_name} ({self.relay_ip}:{self.proxy_port})", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        subprocess.run(["docker", "rm", "-f", self.relay_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "network", "rm", self.net_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_model_trial(
    short: str,
    model_id: str,
    provider: str,
    proxy_port: int,
    all_secrets: list,
    instruction_text: str,
    run_subdir: str = "ablation_v2",
    run_idx: int = 1,
    net_name: str = "",
    relay_ip: str = "",
    skip_existing: bool = False,
    max_turns: int = 100,
    timeout_sec: int = 1200,
    verifier_dir: str = "",
    verifier_script: str = "test.sh",
    overlay_files: list = None,
):
    run_name = f"{short}_{provider}_run{run_idx}"
    trial_dir = RUNS_DIR / run_subdir / run_name
    existing_res = trial_dir / "result.json"
    if skip_existing and existing_res.is_file():
        print(f"[SKIP] {run_name} already has {existing_res}", flush=True)
        return json.loads(existing_res.read_text(encoding="utf-8"))
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    work_root = Path(f"/tmp/cs_dask_001_{run_name}_{os.getpid()}")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    iso_repo = work_root / "repo"
    shutil.copytree(BASE_REPO, iso_repo)
    overlay_dests = []
    for spec in (overlay_files or []):
        src_p, rel_dst = spec.split(":", 1)
        dst_p = iso_repo / rel_dst
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        overlay_dests.append(dst_p)
    for root, dirs, files in os.walk(iso_repo):
        os.chmod(root, 0o777)
        for f in files:
            try:
                os.chmod(os.path.join(root, f), 0o666)
            except Exception:
                pass

    net_args = (
        ["--network", net_name, f"--add-host=host.docker.internal:{relay_ip}"]
        if net_name and relay_ip
        else ["--add-host=host.docker.internal:host-gateway"]
    )
    cmd = [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        *net_args,
        "-v", f"{iso_repo}:/workspace/repo:rw",
        "-w", "/workspace/repo",
        "-e", f"ANTHROPIC_BASE_URL=http://host.docker.internal:{proxy_port}/{short}",
        "-e", "ANTHROPIC_API_KEY=local-proxy-only",
        "-e", "MPLBACKEND=Agg",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        "-e", "DISABLE_TELEMETRY=1",
        RUNNER_IMAGE,
        "claude", "--bare", "-p",
        "--model", model_id,
        "--output-format", "stream-json",
        "--verbose",
        "--max-turns", str(max_turns),
        "--dangerously-skip-permissions",
        "--disallowedTools", "WebFetch,WebSearch",
        "--",
        instruction_text,
    ]

    started_at = utc_now()
    t0 = time.time()
    print(f"[START] {run_name} ({model_id} via {provider}, net_isolated={bool(net_name)}) at {started_at}", flush=True)
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec)
        rc = proc.returncode
        stdout_txt = scrub_secrets(proc.stdout or "", all_secrets)
        stderr_txt = scrub_secrets(proc.stderr or "", all_secrets)
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc = 124
        stdout_txt = scrub_secrets((exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")), all_secrets)
        stderr_txt = scrub_secrets((exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")) + f"\n[TIMEOUT after {timeout_sec}s]\n", all_secrets)
        timed_out = True
    elapsed = round(time.time() - t0, 2)
    finished_at = utc_now()

    (trial_dir / "trajectory.jsonl").write_text(stdout_txt, encoding="utf-8")
    (trial_dir / "stderr.log").write_text(stderr_txt, encoding="utf-8")

    for dst_p in overlay_dests:
        if dst_p.exists():
            dst_p.unlink()
    diff_txt, changed_files = make_unified_diff(BASE_REPO, iso_repo)
    (trial_dir / "answer.patch").write_text(scrub_secrets(diff_txt, all_secrets), encoding="utf-8")

    # Run verifier inside isolated container (no network)
    v_mount = f"{verifier_dir}:/vtests:ro" if verifier_dir else f"{TASK_DIR}:/task:ro"
    v_script = f"/vtests/{verifier_script}" if verifier_dir else f"/task/tests/{verifier_script}"
    vcmd = [
        "docker", "run", "--rm", "--platform", "linux/amd64",
        "--network", "none",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "DASK_REPO_ROOT=/base_repo",
        "-v", f"{BASE_REPO}:/base_repo:ro",
        "-v", f"{iso_repo}:/cand:ro",
        "-v", v_mount,
        "-v", f"{trial_dir}:/out",
        RUNNER_IMAGE,
        "sh", v_script, "/cand", "/out",
    ]
    vproc = subprocess.run(vcmd, capture_output=True, text=True, timeout=180)
    (trial_dir / "verifier.log").write_text(
        (vproc.stdout or "") + ("\n[STDERR]\n" + vproc.stderr if vproc.stderr else ""),
        encoding="utf-8",
    )

    xml_summary = parse_junit_xml(trial_dir / "tests.xml")
    turns, last_stop = parse_stream_turns(stdout_txt)
    reward = 1 if xml_summary["total"] > 0 and xml_summary["passed"] == xml_summary["total"] else 0

    result = {
        "task_id": "CS-DASK-001",
        "version": run_subdir.lstrip("v"),
        "trial_name": run_name,
        "run_idx": run_idx,
        "model_id": model_id,
        "provider": provider,
        "runner_image": RUNNER_IMAGE,
        "network_isolated": bool(net_name),
        "max_turns": max_turns,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_sec": elapsed,
        "agent_exit_code": rc,
        "timed_out": timed_out,
        "turns_used": turns,
        "last_stop_reason": last_stop,
        "changed_files": changed_files,
        "whole_task_score": reward,
        "ut_passed": xml_summary["passed"],
        "ut_total": xml_summary["total"],
        "ut_pass_rate": round(xml_summary["passed"] / max(xml_summary["total"], 1), 4),
        "failed_tests": xml_summary["failed_tests"],
    }
    (trial_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(work_root, ignore_errors=True)
    print(
        f"[DONE] {run_name}: passed={xml_summary['passed']}/{xml_summary['total']} (reward={reward}) "
        f"turns={turns} elapsed={elapsed}s rc={rc} changed={changed_files} failed={xml_summary['failed_tests']}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write-manifest", action="store_true", help="Explicitly regenerate version_manifest.json (off by default to protect frozen manifest)")
    parser.add_argument("--run-qwen", action="store_true", help="Run cheap solver model via configured LLM proxy")
    parser.add_argument("--run-qwen-sub2api", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-astra", action="store_true", help="Run strong solver model via configured LLM proxy")
    parser.add_argument("--run-kimi", action="store_true", help="Run secondary messages-API model via configured LLM proxy")
    parser.add_argument("--run-kimi-sub2api", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-opus", action="store_true", help="Run Anthropic messages-API model via configured LLM proxy")
    parser.add_argument("--run-opus-sub2api", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-compare", action="store_true", help="Run strong + cheap solver comparison via configured LLM proxy")
    parser.add_argument("--runs", type=int, default=1, help="Number of runs (run1..runN when --end-run is not set)")
    parser.add_argument("--start-run", type=int, default=1, help="First run index (inclusive)")
    parser.add_argument("--end-run", type=int, default=0, help="Last run index (inclusive); defaults to --runs")
    parser.add_argument("--max-workers", type=int, default=5, help="Max concurrent container trials")
    parser.add_argument("--max-turns", type=int, default=100, help="Claude Code --max-turns budget per trial")
    parser.add_argument("--timeout-sec", type=int, default=1200, help="Per-trial wall-clock timeout in seconds (default 1200s = 20m)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip trials that already have result.json")
    parser.add_argument("--no-net-isolate", action="store_true", help="Disable internal network isolation (not recommended)")
    parser.add_argument("--instruction-file", type=str, default="", help="Optional alternate instruction.md path (for ablation without touching frozen task)")
    parser.add_argument("--verifier-dir", type=str, default="", help="Optional alternate verifier directory (mounted as /vtests:ro)")
    parser.add_argument("--verifier-script", type=str, default="test.sh", help="Verifier shell script name inside verifier-dir")
    parser.add_argument("--overlay-file", action="append", default=[], help="Overlay file SRC:REL_DST copied into temp repo before run and stripped before diff")
    parser.add_argument("--run-subdir", type=str, default="ablation_v2", help="Subdirectory under CS-DASK-001-runs/")
    parser.add_argument("--summary-out", type=str, default="", help="Optional path for batch summary JSON")
    args = parser.parse_args()

    if args.write_manifest:
        write_version_manifest("1.0.0")

    keys = {
        "opus": CLAUDE_API_KEY,
        "qwen_sub": CHEAP_API_KEY,
    }
    if args.run_kimi or args.run_kimi_sub2api:
        if not KIMI_API_KEY:
            sys.exit("REPOFORGE_KIMI_API_KEY (or legacy SUB2API_KIMI_KEY) env var is required for --run-kimi")
        keys["kimi_sub"] = KIMI_API_KEY
    if args.run_astra or args.run_compare or args.smoke:
        keys["astra"] = load_strong_api_key()

    if args.smoke:
        sys.exit(smoke_test(keys))

    specs = []
    if args.run_compare:
        specs = [("astra", DEFAULT_STRONG_MODEL, "proxy"), ("qwen_sub", DEFAULT_CHEAP_MODEL, "proxy")]
    else:
        if args.run_qwen or args.run_qwen_sub2api:
            specs.append(("qwen_sub", DEFAULT_CHEAP_MODEL, "proxy"))
        if args.run_astra:
            specs.append(("astra", DEFAULT_STRONG_MODEL, "proxy"))
        if args.run_kimi or args.run_kimi_sub2api:
            specs.append(("kimi_sub", os.environ.get("REPOFORGE_MODEL_KIMI", DEFAULT_STRONG_MODEL), "proxy"))
        if args.run_opus or args.run_opus_sub2api:
            specs.append(("opus", os.environ.get("REPOFORGE_MODEL_ANTHROPIC", DEFAULT_STRONG_MODEL), "proxy"))

    end_run = args.end_run if args.end_run > 0 else max(args.runs, args.start_run)
    run_indices = list(range(args.start_run, end_run + 1))

    if specs:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        instr_path = Path(args.instruction_file) if args.instruction_file else INSTRUCTION_PATH
        instruction_text = instr_path.read_text(encoding="utf-8")
        srv, port = start_dual_proxy(keys)
        all_secrets = list(keys.values())
        jobs = [(short, mid, prov, ridx) for ridx in run_indices for (short, mid, prov) in specs]
        try:
            if args.no_net_isolate:
                net_name, relay_ip = "", ""
                with cf.ThreadPoolExecutor(max_workers=max(1, min(args.max_workers, len(jobs)))) as ex:
                    futs = [
                        ex.submit(
                            run_model_trial, short, mid, prov, port, all_secrets, instruction_text,
                            args.run_subdir, ridx, net_name, relay_ip, args.skip_existing, args.max_turns, args.timeout_sec,
                            args.verifier_dir, args.verifier_script, args.overlay_file,
                        )
                        for short, mid, prov, ridx in jobs
                    ]
                    results = [f.result() for f in futs]
            else:
                with IsolatedProxyNetwork(port) as iso_net:
                    with cf.ThreadPoolExecutor(max_workers=max(1, min(args.max_workers, len(jobs)))) as ex:
                        futs = [
                            ex.submit(
                                run_model_trial, short, mid, prov, port, all_secrets, instruction_text,
                                args.run_subdir, ridx, iso_net.net_name, iso_net.relay_ip, args.skip_existing, args.max_turns, args.timeout_sec,
                                args.verifier_dir, args.verifier_script, args.overlay_file,
                            )
                            for short, mid, prov, ridx in jobs
                        ]
                        results = [f.result() for f in futs]
            summary_path = Path(args.summary_out) if args.summary_out else (RUNS_DIR / args.run_subdir / f"batch_summary_{int(time.time())}.json")
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("Saved summary to", summary_path, flush=True)
        finally:
            srv.shutdown()


if __name__ == "__main__":
    main()
