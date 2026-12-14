"""Configuration & shared helpers for the Generalized Code Sense / Benchmark Auto-Pipeline.

Portability guarantees (P0 upgrade):
  - Zero machine-specific hardcoded paths (`/Users/mac/...` removed).
  - Resolves `COMP_UT_SRC`, `HARNESS_PATH`, Docker images, LLM endpoints/models, and
    host Wheelhouse/uv cache paths via: Environment Variables > runtime.json > bundled relative paths.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = PIPELINE_ROOT.parent


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a `.env` value: unwrap matching quotes (with `\\"` escapes in double quotes)
    or strip unquoted trailing `# comment`."""
    v = raw_val.strip()
    if not v:
        return ""
    if v[0] == '"':
        chars: list[str] = []
        i = 1
        while i < len(v):
            ch = v[i]
            if ch == "\\" and i + 1 < len(v):
                nxt = v[i + 1]
                if nxt == '"':
                    chars.append('"')
                elif nxt == "\\":
                    chars.append("\\")
                elif nxt == "n":
                    chars.append("\n")
                elif nxt == "t":
                    chars.append("\t")
                else:
                    chars.append("\\")
                    chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                return "".join(chars)
            chars.append(ch)
            i += 1
        return "".join(chars).strip()
    if v[0] == "'":
        end_idx = v.find("'", 1)
        if end_idx != -1:
            return v[1:end_idx]
        return v[1:].strip()
    if v.startswith("#"):
        return ""
    return re.sub(r"\s+#.*$", "", v).strip()


def _load_dotenv_file(env_path: Path, target_env: dict[str, str] | os._Environ[str] | None = None) -> None:
    """Load a single `.env` file into `target_env` (defaults to `os.environ`) without overriding non-empty keys."""
    if not env_path.is_file():
        return
    dest = os.environ if target_env is None else target_env
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            line = re.sub(r"^export\s+", "", line)
            k, _, raw_v = line.partition("=")
            k = k.strip()
            v = _parse_dotenv_value(raw_v)
            if k and not dest.get(k):
                dest[k] = v
    except OSError:
        return


def _load_dotenv_if_present() -> None:
    """Zero-dependency `.env` loader (never overrides already-set non-empty process env vars).
    Precedence: `REPOFORGE_CALLER_CWD/.env` (or `Path.cwd()/.env` when not `PIPELINE_ROOT`),
    then `BUNDLE_ROOT/.env`, then `PIPELINE_ROOT/.env`."""
    candidates: list[Path] = []
    caller_cwd = (os.environ.get("REPOFORGE_CALLER_CWD") or "").strip()
    if caller_cwd:
        candidates.append(Path(caller_cwd).expanduser() / ".env")
    else:
        cwd_env = Path.cwd() / ".env"
        try:
            cwd_is_pipeline = cwd_env.resolve() == (PIPELINE_ROOT / ".env").resolve()
        except OSError:
            cwd_is_pipeline = False
        if not cwd_is_pipeline:
            candidates.append(cwd_env)
    candidates.extend([BUNDLE_ROOT / ".env", PIPELINE_ROOT / ".env"])
    seen: set[str] = set()
    for env_path in candidates:
        try:
            key = str(env_path.resolve())
        except OSError:
            key = str(env_path)
        if key in seen:
            continue
        seen.add(key)
        _load_dotenv_file(env_path)


_load_dotenv_if_present()


def _load_runtime_json() -> dict[str, Any]:
    candidates: list[Path] = []
    for ek in ("REPOFORGE_CONFIG", "CS_RUNTIME_CONFIG"):
        env_cfg = (os.environ.get(ek) or "").strip()
        if env_cfg:
            candidates.append(Path(env_cfg).expanduser())
    caller_cwd = (os.environ.get("REPOFORGE_CALLER_CWD") or "").strip()
    if caller_cwd:
        candidates.append(Path(caller_cwd).expanduser() / "runtime.json")
    else:
        cwd_rt = Path.cwd() / "runtime.json"
        try:
            cwd_is_pipeline = cwd_rt.resolve() == (PIPELINE_ROOT / "runtime.json").resolve()
        except OSError:
            cwd_is_pipeline = False
        if not cwd_is_pipeline:
            candidates.append(cwd_rt)
    candidates.extend([BUNDLE_ROOT / "runtime.json", PIPELINE_ROOT / "runtime.json"])
    for p in candidates:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            print(f"[WARN] Failed to parse runtime config {p}: {exc}", file=sys.stderr)
            continue
    return {}


RUNTIME_CONFIG: dict[str, Any] = _load_runtime_json()


def _first_env(env_key: str | tuple[str, ...]) -> str:
    keys = (env_key,) if isinstance(env_key, str) else env_key
    for k in keys:
        val = (os.environ.get(k) or "").strip()
        if val:
            return val
    return ""


def _cfg_str(env_key: str | tuple[str, ...], json_key: str, default: str) -> str:
    val = _first_env(env_key)
    if val:
        return val
    jval = RUNTIME_CONFIG.get(json_key)
    if isinstance(jval, str) and jval.strip():
        return jval.strip()
    return default


def _cfg_int(env_key: str | tuple[str, ...], json_key: str, default: int) -> int:
    val = _first_env(env_key)
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    jval = RUNTIME_CONFIG.get(json_key)
    if isinstance(jval, (int, float)):
        return int(jval)
    return default


def _cfg_bool(env_key: str | tuple[str, ...], json_key: str, default: bool) -> bool:
    val = _first_env(env_key).lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    jval = RUNTIME_CONFIG.get(json_key)
    if isinstance(jval, bool):
        return jval
    return default


def resolve_comp_ut_src() -> Path:
    env_p = (os.environ.get("CS_COMP_UT_SRC") or "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    j_p = RUNTIME_CONFIG.get("comp_ut_src")
    if isinstance(j_p, str) and j_p.strip():
        p = Path(j_p).expanduser()
        return p if p.is_absolute() else (PIPELINE_ROOT / p).resolve()
    for cand in (
        BUNDLE_ROOT / "external_deps" / "comp_ut_src",
        PIPELINE_ROOT / "external_deps" / "comp_ut_src",
    ):
        if cand.is_dir():
            return cand.resolve()
    return (BUNDLE_ROOT / "external_deps" / "comp_ut_src").resolve()


def resolve_harness_path() -> Path:
    env_p = (os.environ.get("CS_HARNESS_PATH") or "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    j_p = RUNTIME_CONFIG.get("harness_path")
    if isinstance(j_p, str) and j_p.strip():
        p = Path(j_p).expanduser()
        return p if p.is_absolute() else (PIPELINE_ROOT / p).resolve()
    for cand in (
        BUNDLE_ROOT / "external_deps" / "run_eval_hardened.py",
        PIPELINE_ROOT / "external_deps" / "run_eval_hardened.py",
    ):
        if cand.is_file():
            return cand.resolve()
    return (BUNDLE_ROOT / "external_deps" / "run_eval_hardened.py").resolve()


COMP_UT_SRC = resolve_comp_ut_src()
HARNESS_PATH = resolve_harness_path()

BASE_RUNNER_IMAGE = _cfg_str(("REPOFORGE_BASE_IMAGE", "CS_BASE_RUNNER_IMAGE"), "base_runner_image", "repoforge-base:v1")
DOCKER_PLATFORM = _cfg_str(("REPOFORGE_DOCKER_PLATFORM", "CS_DOCKER_PLATFORM"), "docker_platform", "linux/amd64")
CONTAINER_PYTHON_BIN = _cfg_str(("REPOFORGE_CONTAINER_PYTHON", "CS_CONTAINER_PYTHON_BIN"), "container_python_bin", "/opt/eval/bin/python3")

# Optional host-mounted wheelhouse / uv cache for zero-pollution fast installs
WHEELHOUSE_DIR = _cfg_str(("REPOFORGE_WHEELHOUSE_DIR", "CS_WHEELHOUSE_DIR"), "wheelhouse_dir", "")
UV_CACHE_DIR = _cfg_str(("REPOFORGE_UV_CACHE_DIR", "CS_UV_CACHE_DIR"), "uv_cache_dir", "")
BASE_ENV_PROFILE = _cfg_str(("REPOFORGE_BASE_ENV_PROFILE", "CS_BASE_ENV_PROFILE"), "base_env_profile", "minimal")

# LLM endpoint & role models (fully configurable via .env, env vars, or runtime.json)
SUB2API_BASE_URL = _cfg_str(
    ("REPOFORGE_LLM_BASE_URL", "CS_LLM_BASE_URL", "OPENAI_BASE_URL", "SUB2API_BASE_URL"),
    "llm_base_url",
    _cfg_str("SUB2API_BASE_URL", "sub2api_base_url", "https://api.openai.com/v1"),
)
LLM_BASE_URL = SUB2API_BASE_URL
LLM_API_MODE = _cfg_str(("REPOFORGE_LLM_API_MODE", "CS_LLM_API_MODE"), "llm_api_mode", "chat")
LLM_BYPASS_PROXY = _cfg_bool(("REPOFORGE_LLM_BYPASS_PROXY", "CS_LLM_BYPASS_PROXY"), "llm_bypass_proxy", False)

MODEL_QWEN = _cfg_str(("REPOFORGE_MODEL_CHEAP", "CS_MODEL_CHEAP"), "model_cheap", "gpt-4.1-mini")
MODEL_ASTRA = _cfg_str(("REPOFORGE_MODEL_STRONG", "CS_MODEL_STRONG"), "model_strong", "gpt-4.1")
MODEL_FLASH = _cfg_str(("REPOFORGE_MODEL_FLASH", "CS_MODEL_FLASH"), "model_flash", "gpt-4.1-nano")
FLASH_API_MODE = _cfg_str(("REPOFORGE_FLASH_API_MODE", "CS_FLASH_API_MODE"), "flash_api_mode", "chat")
FLASH_THINKING_BUDGET = _cfg_int(("REPOFORGE_FLASH_THINKING_BUDGET", "CS_FLASH_THINKING_BUDGET"), "flash_thinking_budget", 0)

AGENT_DRIVER = _cfg_str(("REPOFORGE_AGENT_DRIVER", "CS_AGENT_DRIVER"), "agent_driver", "auto")

PER_TEST_TIMEOUT_SEC = _cfg_int("CS_PER_TEST_TIMEOUT_SEC", "per_test_timeout_sec", 15)
REG_QUOTA_ALPHA = 0.15
DEFAULT_BLIND_UT_K = 16
DEFAULT_MAX_TURNS = _cfg_int("CS_DEFAULT_MAX_TURNS", "default_max_turns", 55)
DEFAULT_TRIAL_TIMEOUT = _cfg_int("CS_DEFAULT_TRIAL_TIMEOUT", "default_trial_timeout", 900)
MAX_REPO_IMAGE_DEP_RETRIES = _cfg_int("CS_MAX_REPO_IMAGE_DEP_RETRIES", "max_repo_image_dep_retries", 1)
DEFAULT_GITHUB_TOKEN_FILE = Path.home() / ".config" / "cs_auto_pipeline" / "github_token"

# Default excluded repos for Code Sense benchmark (overrideable per profile / runtime.json)
SWEBENCH_12 = {
    "astropy/astropy",
    "django/django",
    "pallets/flask",
    "matplotlib/matplotlib",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "psf/requests",
    "scikit-learn/scikit-learn",
    "mwaskom/seaborn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
    "pydata/xarray",
}

HISTORICAL_EXCLUDED_NAMES = {
    "astropy", "django", "flask", "matplotlib", "pylint", "pytest",
    "requests", "scikit-learn", "seaborn", "sphinx", "sympy", "xarray",
    "dask", "featuretools", "networkx", "hamilton", "cpython",
    "sklearn-pandas", "sqlalchemy", "sqlfluff", "pydantic", "scrapy",
    "mypy", "sqlglot", "snakemake", "ibis", "textual", "conan",
    "twisted", "jinja2", "babel", "python-dateutil", "celery", "fonttools",
}

# Default untouched pure-Python candidate batch (overrideable via --repos)
DEFAULT_CANDIDATE_REPOS = [
    "optuna/optuna",
    "strawberry-graphql/strawberry",
    "litestar-org/litestar",
    "python-poetry/poetry",
    "mesonbuild/meson",
    "ipython/ipython",
    "pypa/pip",
]


def load_runtime_config() -> dict[str, Any]:
    """Return effective runtime configuration snapshot (never contains secret key values)."""
    return {
        "comp_ut_src": str(resolve_comp_ut_src()),
        "harness_path": str(resolve_harness_path()),
        "base_runner_image": BASE_RUNNER_IMAGE,
        "docker_platform": DOCKER_PLATFORM,
        "container_python_bin": CONTAINER_PYTHON_BIN,
        "wheelhouse_dir": WHEELHOUSE_DIR,
        "uv_cache_dir": UV_CACHE_DIR,
        "base_env_profile": BASE_ENV_PROFILE,
        "llm_base_url": LLM_BASE_URL,
        "llm_api_mode": LLM_API_MODE,
        "llm_bypass_proxy": LLM_BYPASS_PROXY,
        "model_cheap": MODEL_QWEN,
        "model_strong": MODEL_ASTRA,
        "model_flash": MODEL_FLASH,
        "flash_thinking_budget": FLASH_THINKING_BUDGET,
        "agent_driver": AGENT_DRIVER,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_slug(repo_slug: str) -> str:
    return repo_slug.lower().replace("/", "__").replace("-", "_").replace(":", "_")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_comp_ut_on_path() -> None:
    p = str(resolve_comp_ut_src())
    if p not in sys.path:
        sys.path.insert(0, p)


def format_container_pythonpath(pp_spec: str | list[str] | tuple[str, ...] | None, repo_mount: str = "/workspace/repo") -> str:
    """Normalize `pythonpath_rel` (string or list from RepoExecutionSpec) into a POSIX `PYTHONPATH`."""
    mount = repo_mount.rstrip("/")
    items = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    out: list[str] = []
    for raw in items:
        rel = str(raw or "").strip().strip("/")
        entry = mount if rel in ("", ".") else f"{mount}/{rel}"
        if entry not in out:
            out.append(entry)
    if mount not in out:
        out.append(mount)
    return ":".join(out)


def load_harness():
    hpath = resolve_harness_path()
    spec = importlib.util.spec_from_file_location("cs_harness", hpath)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load harness module from {hpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Single Source of Truth: sync resolved runtime.json/env settings into loaded harness
    mod.RUNNER_IMAGE = BASE_RUNNER_IMAGE
    mod.LLM_BASE_URL = SUB2API_BASE_URL
    mod.SUB2API_BASE = SUB2API_BASE_URL
    mod.LLM_API_MODE = LLM_API_MODE
    mod.DOCKER_PLATFORM = DOCKER_PLATFORM
    mod.CONTAINER_PYTHON_BIN = CONTAINER_PYTHON_BIN
    return mod
