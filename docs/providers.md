# LLM Provider Configuration Guide

RepoForge works with **any OpenAI-compatible (`/v1/chat/completions` or `/v1/responses`) API** and uses a single `OPENAI_API_KEY` across all 4 stages by default.

Generate a `.env` file with:

```bash
repoforge init --provider openai      # or: openrouter | deepseek | qwen | ollama | custom
repoforge doctor
```

---

## Provider Presets

### OpenAI
```dotenv
OPENAI_API_KEY=sk-...
REPOFORGE_LLM_BASE_URL=https://api.openai.com/v1
REPOFORGE_LLM_API_MODE=chat
REPOFORGE_MODEL_STRONG=gpt-4.1
REPOFORGE_MODEL_CHEAP=gpt-4.1-mini
REPOFORGE_MODEL_FLASH=gpt-4.1-nano
```

### OpenRouter (Claude / GPT / Gemini / DeepSeek via one key)
```dotenv
OPENAI_API_KEY=sk-or-...
REPOFORGE_LLM_BASE_URL=https://openrouter.ai/api/v1
REPOFORGE_LLM_API_MODE=chat
REPOFORGE_MODEL_STRONG=anthropic/claude-sonnet-4
REPOFORGE_MODEL_CHEAP=openai/gpt-4.1-mini
REPOFORGE_MODEL_FLASH=google/gemini-2.5-flash
```

### DeepSeek
```dotenv
OPENAI_API_KEY=sk-...
REPOFORGE_LLM_BASE_URL=https://api.deepseek.com/v1
REPOFORGE_LLM_API_MODE=chat
REPOFORGE_MODEL_STRONG=deepseek-reasoner
REPOFORGE_MODEL_CHEAP=deepseek-chat
REPOFORGE_MODEL_FLASH=deepseek-chat
```

### Qwen / DashScope
```dotenv
OPENAI_API_KEY=sk-...
REPOFORGE_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
REPOFORGE_LLM_API_MODE=chat
REPOFORGE_MODEL_STRONG=qwen3-coder-plus
REPOFORGE_MODEL_CHEAP=qwen-plus
REPOFORGE_MODEL_FLASH=qwen-turbo
```

### Local vLLM / Ollama
```dotenv
OPENAI_API_KEY=local
REPOFORGE_LLM_BASE_URL=http://localhost:11434/v1
REPOFORGE_LLM_API_MODE=chat
REPOFORGE_MODEL_STRONG=qwen2.5-coder:32b
REPOFORGE_MODEL_CHEAP=qwen2.5-coder:14b
REPOFORGE_MODEL_FLASH=qwen2.5-coder:7b
```

---

## Per-Role Cost Control & Runtime Overrides (Optional)

You can split keys or override models for individual logical roles via environment variables or `runtime.json`:

- **Unified key alias**: `REPOFORGE_API_KEY` can be used in place of `OPENAI_API_KEY` if you want a RepoForge-specific key isolated from other tools.
- **Explicit runtime config path**: Set `REPOFORGE_CONFIG=/path/to/runtime.json` to load a custom `runtime.json` from any directory.
- **Per-tier API keys**: `REPOFORGE_STRONG_API_KEY`, `REPOFORGE_CHEAP_API_KEY`, `REPOFORGE_FLASH_API_KEY`.
- **Per-role model overrides**: `REPOFORGE_MODEL_PACKAGER`, `REPOFORGE_MODEL_VERIFIER_FUNC`, `REPOFORGE_MODEL_VERIFIER_REG`, `REPOFORGE_MODEL_PRECHECK`, `REPOFORGE_MODEL_DOMAIN_STEMS`, `REPOFORGE_MODEL_LAZY_PROBE`, `REPOFORGE_MODEL_REVIEWER`.
- **Protocol & proxy**: For gateways using the OpenAI `/v1/responses` protocol instead of `/v1/chat/completions`, set `REPOFORGE_LLM_API_MODE=responses`. Behind a corporate proxy, keep `REPOFORGE_LLM_BYPASS_PROXY=false` (default); for direct LAN gateways, set `REPOFORGE_LLM_BYPASS_PROXY=true`.
- **Docker platform (Apple Silicon)**: Defaults to `REPOFORGE_DOCKER_PLATFORM=linux/amd64`. On `arm64` hosts, either build with `docker build --platform linux/amd64 -t repoforge-base:v1 .` or set `REPOFORGE_DOCKER_PLATFORM=linux/arm64` alongside a native `arm64` build.
- **CLI boolean toggles**: `repoforge mine` supports `--no-allow-reused-repos`, and `repoforge evolve` supports `--no-auto-augment` / `--no-regrade` to override default-on behavior.
