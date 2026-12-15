# LLM Provider Configuration Guide

RepoToTask works with **any OpenAI-compatible (`/v1/chat/completions` or `/v1/responses`) API** and uses a single `OPENAI_API_KEY` across all 4 stages by default.

Generate a `.env` file with:

```bash
repototask init --provider openai      # or: openrouter | deepseek | qwen | ollama | custom
repototask doctor
```

---

## Provider Presets

### OpenAI
```dotenv
OPENAI_API_KEY=sk-...
REPOTOTASK_LLM_BASE_URL=https://api.openai.com/v1
REPOTOTASK_LLM_API_MODE=chat
REPOTOTASK_MODEL_STRONG=gpt-4.1
REPOTOTASK_MODEL_CHEAP=gpt-4.1-mini
REPOTOTASK_MODEL_FLASH=gpt-4.1-nano
```

### OpenRouter (Claude / GPT / Gemini / DeepSeek via one key)
```dotenv
OPENAI_API_KEY=sk-or-...
REPOTOTASK_LLM_BASE_URL=https://openrouter.ai/api/v1
REPOTOTASK_LLM_API_MODE=chat
REPOTOTASK_MODEL_STRONG=anthropic/claude-sonnet-4
REPOTOTASK_MODEL_CHEAP=openai/gpt-4.1-mini
REPOTOTASK_MODEL_FLASH=google/gemini-2.5-flash
```

### DeepSeek
```dotenv
OPENAI_API_KEY=sk-...
REPOTOTASK_LLM_BASE_URL=https://api.deepseek.com/v1
REPOTOTASK_LLM_API_MODE=chat
REPOTOTASK_MODEL_STRONG=deepseek-reasoner
REPOTOTASK_MODEL_CHEAP=deepseek-chat
REPOTOTASK_MODEL_FLASH=deepseek-chat
```

### Qwen / DashScope
```dotenv
OPENAI_API_KEY=sk-...
REPOTOTASK_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
REPOTOTASK_LLM_API_MODE=chat
REPOTOTASK_MODEL_STRONG=qwen3-coder-plus
REPOTOTASK_MODEL_CHEAP=qwen-plus
REPOTOTASK_MODEL_FLASH=qwen-turbo
```

### Local vLLM / Ollama
```dotenv
OPENAI_API_KEY=local
REPOTOTASK_LLM_BASE_URL=http://localhost:11434/v1
REPOTOTASK_LLM_API_MODE=chat
REPOTOTASK_MODEL_STRONG=qwen2.5-coder:32b
REPOTOTASK_MODEL_CHEAP=qwen2.5-coder:14b
REPOTOTASK_MODEL_FLASH=qwen2.5-coder:7b
```

---

## Per-Role Cost Control & Runtime Overrides (Optional)

You can split keys or override models for individual logical roles via environment variables or `runtime.json`:

- **Unified key alias**: `REPOTOTASK_API_KEY` can be used in place of `OPENAI_API_KEY` if you want a RepoToTask-specific key isolated from other tools.
- **Explicit runtime config path**: Set `REPOTOTASK_CONFIG=/path/to/runtime.json` to load a custom `runtime.json` from any directory.
- **Per-tier API keys**: `REPOTOTASK_STRONG_API_KEY`, `REPOTOTASK_CHEAP_API_KEY`, `REPOTOTASK_FLASH_API_KEY`.
- **Cross-gateway strong/cheap mix (Stage 3)**: Set `REPOTOTASK_CHEAP_BASE_URL` and `REPOTOTASK_CHEAP_API_MODE` (`chat` | `responses`) alongside `REPOTOTASK_CHEAP_API_KEY` (and optional `REPOTOTASK_CHEAP_BYPASS_PROXY=true|false`) to run a strong model on one gateway (e.g. OpenAI `/responses`) and a cheap model on a different provider (e.g. DeepSeek, DashScope, or local Ollama `/chat/completions`). When unset, both fall back to `REPOTOTASK_LLM_BASE_URL` and `REPOTOTASK_LLM_API_MODE`.
- **Per-role model overrides**: `REPOTOTASK_MODEL_PACKAGER`, `REPOTOTASK_MODEL_VERIFIER_FUNC`, `REPOTOTASK_MODEL_VERIFIER_REG`, `REPOTOTASK_MODEL_PRECHECK`, `REPOTOTASK_MODEL_DOMAIN_STEMS`, `REPOTOTASK_MODEL_LAZY_PROBE`, `REPOTOTASK_MODEL_REVIEWER`.
- **Protocol & proxy**: For gateways using the OpenAI `/v1/responses` protocol instead of `/v1/chat/completions`, set `REPOTOTASK_LLM_API_MODE=responses`. Behind a corporate proxy, keep `REPOTOTASK_LLM_BYPASS_PROXY=false` (default); for direct LAN gateways, set `REPOTOTASK_LLM_BYPASS_PROXY=true`.
- **Docker platform (Apple Silicon)**: Defaults to `REPOTOTASK_DOCKER_PLATFORM=linux/amd64`. On `arm64` hosts, either build with `docker build --platform linux/amd64 -t repototask-base:v1 .` or set `REPOTOTASK_DOCKER_PLATFORM=linux/arm64` alongside a native `arm64` build.
- **CLI boolean toggles**: `repototask mine` supports `--no-allow-reused-repos`, and `repototask evolve` supports `--no-auto-augment` / `--no-regrade` to override default-on behavior.
