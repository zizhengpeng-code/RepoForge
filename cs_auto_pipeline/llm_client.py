"""Unified, zero-dependency LLM client & role-routing helper for cs_auto_pipeline.

Supports OpenAI-compatible `/chat/completions` and `/responses` (SSE or JSON) across
any provider or internal gateway, without scattering raw HTTP code across modules.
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
    FLASH_THINKING_BUDGET,
    LLM_API_MODE,
    LLM_BASE_URL,
    LLM_BYPASS_PROXY,
    MODEL_ASTRA,
    MODEL_FLASH,
    MODEL_QWEN,
    RUNTIME_CONFIG,
)


def load_secret_key(
    *,
    env_vars: tuple[str, ...] = ("REPOFORGE_API_KEY", "CS_LLM_API_KEY", "OPENAI_API_KEY"),
    key_file_env: str = "CS_LLM_KEY_FILE",
    default_key_files: tuple[Path, ...] = (),
) -> str:
    """Resolve an API key from environment variables or a local key file (never logged)."""
    for var in env_vars:
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    candidates: list[Path] = []
    f_env = (os.environ.get(key_file_env) or "").strip()
    if f_env:
        candidates.append(Path(f_env).expanduser())
    candidates.extend(default_key_files)
    for path in candidates:
        try:
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"(sk-[A-Za-z0-9_-]{12,})", txt)
            if m:
                return m.group(1)
            for ln in txt.splitlines():
                s = ln.strip()
                if s and not s.startswith("#"):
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
    """Return effective endpoint config for a logical pipeline role:
    `packager` | `verifier_func` | `verifier_reg` | `precheck` | `domain_stems` | `lazy_probe`."""
    role_models = RUNTIME_CONFIG.get("role_models") if isinstance(RUNTIME_CONFIG.get("role_models"), dict) else {}
    env_model = (os.environ.get(f"REPOFORGE_MODEL_{role.upper()}") or os.environ.get(f"CS_MODEL_{role.upper()}") or "").strip()

    default_by_role = {
        "packager": MODEL_ASTRA,
        "verifier_func": MODEL_ASTRA,
        "verifier_reg": MODEL_FLASH,
        "precheck": MODEL_FLASH,
        "domain_stems": MODEL_FLASH,
        "lazy_probe": MODEL_FLASH,
        "reviewer": MODEL_ASTRA,
        "solver_cheap": MODEL_QWEN,
        "solver_strong": MODEL_ASTRA,
    }
    model = (
        (model_override or "").strip()
        or env_model
        or str(role_models.get(role) or "").strip()
        or default_by_role.get(role, MODEL_FLASH)
    )
    is_flash = role in ("verifier_reg", "precheck", "domain_stems", "lazy_probe") or model == MODEL_FLASH
    api_mode = (api_mode_override or "").strip() or ("chat" if is_flash else LLM_API_MODE)
    base_url = (base_url_override or "").strip() or LLM_BASE_URL
    key = (api_key or "").strip()
    if not key:
        if is_flash:
            key = load_secret_key(
                env_vars=("REPOFORGE_FLASH_API_KEY", "CS_FLASH_API_KEY", "SUB2API_QWEN_KEY", "REPOFORGE_API_KEY", "CS_LLM_API_KEY", "OPENAI_API_KEY"),
                key_file_env="CS_FLASH_KEY_FILE",
            )
        else:
            key = load_secret_key(
                env_vars=("REPOFORGE_STRONG_API_KEY", "CS_STRONG_API_KEY", "SUB2API_ASTRA_KEY", "REPOFORGE_API_KEY", "CS_LLM_API_KEY", "OPENAI_API_KEY"),
                key_file_env="CS_STRONG_KEY_FILE",
                default_key_files=(Path.home() / ".config" / "repoforge" / "auth.json",),
            )
    return {
        "role": role,
        "model": model,
        "base_url": base_url,
        "api_mode": api_mode,
        "api_key": key,
        "bypass_proxy": LLM_BYPASS_PROXY,
        "thinking_budget": FLASH_THINKING_BUDGET if is_flash else None,
    }


def call_llm_unified(
    system_prompt: str,
    user_prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_mode: str = "chat",
    thinking_budget: int | None = None,
    temperature: float = 0.2,
    max_tokens: int = 8192,
    timeout: int = 180,
    bypass_proxy: bool = LLM_BYPASS_PROXY,
    retries: int = 2,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, int], float]:
    """Call an OpenAI-compatible `/chat/completions` or `/responses` endpoint.
    Returns `(content_text, usage_dict, elapsed_sec)`."""
    if not api_key:
        raise RuntimeError(f"Missing API key for model={model} base_url={base_url}")

    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if bypass_proxy
        else urllib.request.build_opener()
    )
    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    t0 = time.time()
    last_err: Exception | None = None

    if api_mode == "responses":
        url = f"{base_url.rstrip('/')}/responses"
        payload: dict[str, Any] = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user_prompt}]}],
            "stream": True,
        }
        headers.setdefault("Accept", "text/event-stream, application/json")
        headers.setdefault("Accept-Encoding", "identity")
        headers.setdefault("User-Agent", "codex-cli")
        headers.setdefault("Connection", "close")
    else:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if thinking_budget is not None and thinking_budget > 0:
            payload["enable_thinking"] = True
            payload["thinking_budget"] = int(thinking_budget)

    req_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, data=req_bytes, headers=headers, method="POST")
            with opener.open(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if api_mode == "responses" or "text/event-stream" in ctype:
                    deltas: list[str] = []
                    final_text = ""
                    usage = {"input_tokens": 0, "output_tokens": 0}
                    for raw in resp:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data: "):
                            continue
                        ds = line[6:].strip()
                        if ds == "[DONE]":
                            break
                        try:
                            ev = json.loads(ds)
                        except Exception:
                            continue
                        etype = ev.get("type", "")
                        if etype == "response.output_text.delta":
                            deltas.append(ev.get("delta", ""))
                        elif etype in ("response.completed", "response.done"):
                            resp_obj = ev.get("response") or ev
                            u = resp_obj.get("usage") or {}
                            usage = {
                                "input_tokens": int(u.get("input_tokens", u.get("prompt_tokens", 0)) or 0),
                                "output_tokens": int(u.get("output_tokens", u.get("completion_tokens", 0)) or 0),
                            }
                            for item in resp_obj.get("output", []) or []:
                                if item.get("type") == "message":
                                    for c in item.get("content", []) or []:
                                        if c.get("type") in ("output_text", "text"):
                                            final_text += c.get("text", "")
                    text = (final_text or "".join(deltas)).strip()
                    if not text:
                        raise RuntimeError("Empty SSE response from /responses")
                    return text, usage, round(time.time() - t0, 2)

                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                content = (data["choices"][0]["message"].get("content") or "").strip()
                raw_u = data.get("usage") or {}
                usage = {
                    "input_tokens": int(raw_u.get("prompt_tokens", raw_u.get("input_tokens", 0)) or 0),
                    "output_tokens": int(raw_u.get("completion_tokens", raw_u.get("output_tokens", 0)) or 0),
                }
                return content, usage, round(time.time() - t0, 2)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max(1, retries):
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"LLM call failed (model={model}, mode={api_mode}): {last_err}")
