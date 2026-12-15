"""Unified, zero-dependency LLM client & role-routing helper for cs_auto_pipeline.

Supports OpenAI-compatible `/chat/completions` and `/responses` (SSE or JSON) across
any provider or gateway.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from config import (
    CHEAP_API_MODE,
    CHEAP_BASE_URL,
    FLASH_API_MODE,
    FLASH_THINKING_BUDGET,
    LLM_API_MODE,
    LLM_BASE_URL,
    LLM_BYPASS_PROXY,
    LLM_REASONING_EFFORT,
    MODEL_ASTRA,
    MODEL_FLASH,
    MODEL_QWEN,
    RUNTIME_CONFIG,
)

_JSON_KEY_FIELDS = (
    "api_key",
    "apiKey",
    "OPENAI_API_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "key",
    "token",
    "access_token",
    "auth_token",
    "secret",
)
_FLASH_ROLES = frozenset({"verifier_reg", "precheck", "domain_stems", "lazy_probe"})
_STRONG_ROLES = frozenset({"packager", "verifier_func", "reviewer", "solver_strong"})
_STRONG_KEY_ENVS = (
    "REPOTOTASK_STRONG_API_KEY",
    "REPOFORGE_STRONG_API_KEY",
    "CS_STRONG_API_KEY",
    "SUB2API_ASTRA_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "CS_LLM_API_KEY",
    "OPENAI_API_KEY",
)
_CHEAP_KEY_ENVS = (
    "REPOTOTASK_CHEAP_API_KEY",
    "REPOFORGE_CHEAP_API_KEY",
    "CS_CHEAP_API_KEY",
    "SUB2API_QWEN_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "CS_LLM_API_KEY",
    "OPENAI_API_KEY",
)
_FLASH_KEY_ENVS = (
    "REPOTOTASK_FLASH_API_KEY",
    "REPOFORGE_FLASH_API_KEY",
    "CS_FLASH_API_KEY",
    "SUB2API_QWEN_KEY",
    "REPOTOTASK_API_KEY",
    "REPOFORGE_API_KEY",
    "CS_LLM_API_KEY",
    "OPENAI_API_KEY",
)


def _default_auth_files() -> tuple[Path, ...]:
    try:
        return (
            Path.home() / ".config" / "repototask" / "auth.json",
            Path.home() / ".config" / "repoforge" / "auth.json",
        )
    except RuntimeError:
        return ()


def _extract_json_secret(parsed: dict[str, Any]) -> str:
    for obj, fields in [(parsed, _JSON_KEY_FIELDS), *((v, _JSON_KEY_FIELDS[:-1]) for v in parsed.values() if isinstance(v, dict))]:
        for field in fields:
            if isinstance(val := obj.get(field), str) and val.strip():
                return val.strip()
    return ""


def load_secret_key(
    *,
    env_vars: tuple[str, ...] = ("REPOTOTASK_API_KEY", "REPOFORGE_API_KEY", "CS_LLM_API_KEY", "OPENAI_API_KEY"),
    key_file_env: str = "CS_LLM_KEY_FILE",
    default_key_files: tuple[Path, ...] = (),
) -> str:
    """Resolve an API key from environment variables or a local key file (never logged)."""
    for var in env_vars:
        if val := (os.environ.get(var) or "").strip():
            return val
    candidates = [Path(f).expanduser() for f in [(os.environ.get(key_file_env) or "").strip()] if f] + list(default_key_files)
    for path in candidates:
        try:
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            stripped = txt.strip()
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        if found := _extract_json_secret(parsed):
                            return found
                        continue
                except json.JSONDecodeError:
                    pass
            if m := re.search(r"(sk-[A-Za-z0-9_-]{12,})", txt):
                return m.group(1)
            for ln in txt.splitlines():
                if (s := ln.strip()) and not s.startswith("#") and s not in ("{", "}", "[", "]"):
                    return s
        except OSError:
            continue
    return ""


def resolve_role_endpoint(
    role: str,
    *,
    api_key: str | None = None,
    model_override: str | None = None,
    base_url_override: str | None = None,
    api_mode_override: str | None = None,
) -> dict[str, Any]:
    """Return effective endpoint config for a logical pipeline role."""
    role_models = RUNTIME_CONFIG.get("role_models") if isinstance(RUNTIME_CONFIG.get("role_models"), dict) else {}
    env_model = (
        os.environ.get(f"REPOTOTASK_MODEL_{role.upper()}")
        or os.environ.get(f"REPOFORGE_MODEL_{role.upper()}")
        or os.environ.get(f"CS_MODEL_{role.upper()}")
        or ""
    ).strip()
    defaults = {
        "packager": MODEL_ASTRA, "verifier_func": MODEL_ASTRA, "reviewer": MODEL_ASTRA, "solver_strong": MODEL_ASTRA,
        "solver_cheap": MODEL_QWEN, "verifier_reg": MODEL_FLASH, "precheck": MODEL_FLASH, "domain_stems": MODEL_FLASH, "lazy_probe": MODEL_FLASH,
    }
    model = (model_override or "").strip() or env_model or str(role_models.get(role) or "").strip() or defaults.get(role, MODEL_FLASH)
    is_flash = role in _FLASH_ROLES or (role not in _STRONG_ROLES and role != "solver_cheap" and model == MODEL_FLASH)
    key = (api_key or "").strip()
    if not key:
        if role == "solver_cheap":
            key = load_secret_key(env_vars=_CHEAP_KEY_ENVS, key_file_env="CS_CHEAP_KEY_FILE")
        elif is_flash:
            key = load_secret_key(env_vars=_FLASH_KEY_ENVS, key_file_env="CS_FLASH_KEY_FILE")
        else:
            key = load_secret_key(env_vars=_STRONG_KEY_ENVS, key_file_env="CS_STRONG_KEY_FILE", default_key_files=_default_auth_files())
    cheap_base = (
        os.environ.get("REPOTOTASK_CHEAP_BASE_URL")
        or os.environ.get("REPOFORGE_CHEAP_BASE_URL")
        or os.environ.get("CS_CHEAP_BASE_URL")
        or CHEAP_BASE_URL
        or ""
    ).strip()
    cheap_mode = (
        os.environ.get("REPOTOTASK_CHEAP_API_MODE")
        or os.environ.get("REPOFORGE_CHEAP_API_MODE")
        or os.environ.get("CS_CHEAP_API_MODE")
        or CHEAP_API_MODE
        or ""
    ).strip().lower()
    eff_base = (base_url_override or "").strip() or (cheap_base if role == "solver_cheap" and cheap_base else LLM_BASE_URL)
    eff_mode = (api_mode_override or "").strip() or (
        cheap_mode if role == "solver_cheap" and cheap_mode else (FLASH_API_MODE if is_flash else LLM_API_MODE)
    )
    return {
        "role": role, "model": model, "api_key": key,
        "base_url": eff_base,
        "api_mode": eff_mode,
        "bypass_proxy": LLM_BYPASS_PROXY,
        "thinking_budget": FLASH_THINKING_BUDGET if is_flash else None,
        "reasoning_effort": LLM_REASONING_EFFORT,
    }


def _flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for blk in content:
        if isinstance(blk, str):
            parts.append(blk)
        elif isinstance(blk, dict):
            btype = str(blk.get("type") or "")
            if btype in ("", "text", "output_text") and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
            elif not btype and isinstance(blk.get("content"), str):
                parts.append(blk["content"])
    return "".join(parts)


def _extract_usage(raw_u: Any) -> dict[str, int]:
    if not isinstance(raw_u, dict):
        return {"input_tokens": 0, "output_tokens": 0}
    return {
        "input_tokens": int(raw_u.get("input_tokens") or raw_u.get("prompt_tokens") or 0),
        "output_tokens": int(raw_u.get("output_tokens") or raw_u.get("completion_tokens") or 0),
    }


def _extract_responses_json_text(resp_obj: dict[str, Any]) -> str:
    if isinstance(resp_obj.get("output_text"), str) and resp_obj["output_text"].strip():
        return resp_obj["output_text"]
    parts: list[str] = []
    for item in resp_obj.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            parts.extend(c["text"] for c in (item.get("content") or []) if isinstance(c, dict) and c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str))
        elif item.get("type") in ("output_text", "text") and isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "".join(parts)


def _parse_sse_lines(
    raw_lines,
    *,
    api_mode: str,
    deadline: float | None = None,
) -> tuple[str, dict[str, int]]:
    deltas, final_text, usage = [], "", {"input_tokens": 0, "output_tokens": 0}
    for raw in raw_lines:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"SSE stream exceeded wall-clock timeout from /{api_mode}")
        line = (raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)).strip()
        if not line.startswith("data:") or not (ds := line[5:].lstrip()):
            continue
        if ds == "[DONE]":
            break
        try:
            ev = json.loads(ds)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type", "")
        if etype == "response.output_text.delta":
            deltas.append(str(ev.get("delta") or ""))
        elif etype in ("response.completed", "response.done"):
            resp_obj = ev.get("response") if isinstance(ev.get("response"), dict) else ev
            usage = _extract_usage(resp_obj.get("usage"))
            final_text = _extract_responses_json_text(resp_obj) or final_text
        elif isinstance(ev.get("choices"), list) and ev["choices"]:
            c0 = ev["choices"][0] if isinstance(ev["choices"][0], dict) else {}
            if isinstance(c0.get("delta"), dict) and (chunk := _flatten_message_content(c0["delta"].get("content"))):
                deltas.append(chunk)
            elif isinstance(c0.get("message"), dict):
                final_text = _flatten_message_content(c0["message"].get("content")) or final_text
            if isinstance(ev.get("usage"), dict):
                usage = _extract_usage(ev["usage"])
        elif isinstance(ev.get("usage"), dict):
            usage = _extract_usage(ev["usage"])
    if not (text := (final_text or "".join(deltas)).strip()):
        raise RuntimeError(f"Empty SSE response from /{api_mode}")
    return text, usage


def call_llm_unified(
    system_prompt: str, user_prompt: str, *, base_url: str, api_key: str, model: str,
    api_mode: str = "chat", thinking_budget: int | None = None, temperature: float = 0.2,
    max_tokens: int = 8192, timeout: int = 180, bypass_proxy: bool = LLM_BYPASS_PROXY,
    retries: int = 2, extra_headers: dict[str, str] | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, int], float]:
    """Call an OpenAI-compatible `/chat/completions` or `/responses` endpoint."""
    if not api_key:
        raise RuntimeError(f"Missing API key for model={model} base_url={base_url}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if bypass_proxy else urllib.request.build_opener()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", **(extra_headers or {})}
    t0, last_err = time.time(), None
    eff_reasoning = (
        reasoning_effort
        if reasoning_effort is not None
        else (
            os.environ.get("REPOTOTASK_REASONING_EFFORT")
            or os.environ.get("REPOFORGE_REASONING_EFFORT")
            or os.environ.get("CS_REASONING_EFFORT")
            or LLM_REASONING_EFFORT
        )
    ).strip()

    if api_mode == "responses":
        url = f"{base_url.rstrip('/')}/responses"
        payload: dict[str, Any] = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user_prompt}]}],
            "stream": True,
        }
        if eff_reasoning:
            payload["reasoning"] = {"effort": eff_reasoning}
        for hk, hv in (
            ("Accept", "text/event-stream, application/json"),
            ("Accept-Encoding", "identity"),
            ("User-Agent", "codex-cli"),
            ("Connection", "close"),
        ):
            headers.setdefault(hk, hv)
    else:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if thinking_budget is not None and thinking_budget > 0:
            payload.update({"enable_thinking": True, "thinking_budget": int(thinking_budget)})

    req_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sse_wall_timeout = max(float(timeout) * 3.0, 480.0)
    for attempt in range(max(1, retries)):
        try:
            deadline = time.monotonic() + sse_wall_timeout
            with opener.open(urllib.request.Request(url, data=req_bytes, headers=headers, method="POST"), timeout=timeout) as resp:
                if "text/event-stream" in (resp.headers.get("Content-Type") or "").lower():
                    text, usage = _parse_sse_lines(resp, api_mode=api_mode, deadline=deadline)
                    return text, usage, round(time.time() - t0, 2)
                raw_body = resp.read().decode("utf-8", errors="replace")
                if raw_body.lstrip().startswith("data:"):
                    text, usage = _parse_sse_lines(raw_body.splitlines(), api_mode=api_mode, deadline=deadline)
                    return text, usage, round(time.time() - t0, 2)
                data = json.loads(raw_body)
                if isinstance(data, dict) and isinstance(data.get("choices"), list) and data["choices"]:
                    c0 = data["choices"][0] if isinstance(data["choices"][0], dict) else {}
                    msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
                    return _flatten_message_content(msg.get("content")).strip(), _extract_usage(data.get("usage")), round(time.time() - t0, 2)
                if isinstance(data, dict):
                    resp_obj = data.get("response") if isinstance(data.get("response"), dict) else data
                    if not (content := _extract_responses_json_text(resp_obj).strip()):
                        raise RuntimeError(f"Empty JSON response from /{api_mode}")
                    return content, _extract_usage(resp_obj.get("usage") or data.get("usage")), round(time.time() - t0, 2)
                raise RuntimeError(f"Unexpected JSON response payload from /{api_mode}")
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max(1, retries):
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed (model={model}, mode={api_mode}): {last_err}")
