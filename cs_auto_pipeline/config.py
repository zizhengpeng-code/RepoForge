"""Configuration & shared helpers for RepoToTask (`cs_auto_pipeline`).

Resolution precedence: Environment Variables > runtime.json > bundled relative paths.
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
    """Parse a `.env` value: unwrap matching quotes (handling escapes in double quotes) or strip trailing `# comment`."""
    v = raw_val.strip()
    if not v:
        return ""
    if v[0] == '"':
        chars: list[str] = []
        i = 1
        esc_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
        while i < len(v):
            if v[i] == "\\" and i + 1 < len(v):
                nxt = v[i + 1]
                chars.append(esc_map[nxt] if nxt in esc_map else "\\" + nxt)
                i += 2
                continue
            if v[i] == '"':
                return "".join(chars)
            chars.append(v[i])
            i += 1
        return "".join(chars).strip()
    if v[0] == "'":
        end_idx = v.find("'", 1)
        return v[1:end_idx] if end_idx != -1 else v[1:].strip()
    return "" if v.startswith("#") else re.sub(r"\s+#.*$", "", v).strip()


def _load_dotenv_file(env_path: Path, target_env: dict[str, str] | os._Environ[str] | None = None) -> None:
    """Load one `.env` file into `target_env` (defaults to `os.environ`) without overriding non-empty keys."""
    if not env_path.is_file():
        return
    dest = os.environ if target_env is None else target_env
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, raw_v = re.sub(r"^export\s+", "", line).partition("=")
            k = k.strip()
            if k and not dest.get(k):
                dest[k] = _parse_dotenv_value(raw_v)
    except OSError:
        return


def _caller_candidates(filename: str) -> list[Path]:
    cands: list[Path] = []
    caller_cwd = (os.environ.get("REPOTOTASK_CALLER_CWD") or os.environ.get("REPOFORGE_CALLER_CWD") or "").strip()
    if caller_cwd:
        cands.append(Path(caller_cwd).expanduser() / filename)
    else:
        cwd_p = Path.cwd() / filename
        try:
            is_pipe = cwd_p.resolve() == (PIPELINE_ROOT / filename).resolve()
        except OSError:
            is_pipe = False
        if not is_pipe:
            cands.append(cwd_p)
    cands.extend([BUNDLE_ROOT / filename, PIPELINE_ROOT / filename])
    out, seen = [], set()
    for p in cands:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _load_dotenv_if_present() -> None:
    for env_path in _caller_candidates(".env"):
        _load_dotenv_file(env_path)


_load_dotenv_if_present()


def _load_runtime_json() -> dict[str, Any]:
    cands = [Path(v).expanduser() for ek in ("REPOTOTASK_CONFIG", "REPOFORGE_CONFIG", "CS_RUNTIME_CONFIG") if (v := (os.environ.get(ek) or "").strip())]
    cands.extend(_caller_candidates("runtime.json"))
    for p in cands:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            print(f"[WARN] Failed to parse runtime config {p}: {exc}", file=sys.stderr)
    return {}


RUNTIME_CONFIG: dict[str, Any] = _load_runtime_json()


def _first_env(env_key: str | tuple[str, ...]) -> str:
    keys = (env_key,) if isinstance(env_key, str) else env_key
    for k in keys:
        if val := (os.environ.get(k) or "").strip():
            return val
    return ""


def _cfg_str(env_key: str | tuple[str, ...], json_key: str, default: str) -> str:
    if val := _first_env(env_key):
        return val
    jval = RUNTIME_CONFIG.get(json_key)
    return jval.strip() if isinstance(jval, str) and jval.strip() else default


def _cfg_int(env_key: str | tuple[str, ...], json_key: str, default: int) -> int:
    if val := _first_env(env_key):
        try:
            return int(val)
        except ValueError:
            pass
    jval = RUNTIME_CONFIG.get(json_key)
    return int(jval) if isinstance(jval, (int, float)) else default


def _cfg_bool(env_key: str | tuple[str, ...], json_key: str, default: bool) -> bool:
    val = _first_env(env_key).lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    jval = RUNTIME_CONFIG.get(json_key)
    return jval if isinstance(jval, bool) else default


def _resolve_cfg_path(env_key: str, json_key: str) -> Path | None:
    if env_p := (os.environ.get(env_key) or "").strip():
        return Path(env_p).expanduser().resolve()
    j_p = RUNTIME_CONFIG.get(json_key)
    if isinstance(j_p, str) and j_p.strip():
        p = Path(j_p).expanduser()
        return p if p.is_absolute() else (PIPELINE_ROOT / p).resolve()
    return None


def resolve_comp_ut_src() -> Path:
    return _resolve_cfg_path("CS_COMP_UT_SRC", "comp_ut_src") or PIPELINE_ROOT


def resolve_harness_path() -> Path:
    if configured := _resolve_cfg_path("CS_HARNESS_PATH", "harness_path"):
        return configured
    for cand in (PIPELINE_ROOT / "proxy_harness.py", BUNDLE_ROOT / "external_deps" / "run_eval_hardened.py"):
        if cand.is_file():
            return cand.resolve()
    return (PIPELINE_ROOT / "proxy_harness.py").resolve()


COMP_UT_SRC = resolve_comp_ut_src()
HARNESS_PATH = resolve_harness_path()

BASE_RUNNER_IMAGE = _cfg_str(("REPOTOTASK_BASE_IMAGE", "REPOFORGE_BASE_IMAGE", "CS_BASE_RUNNER_IMAGE"), "base_runner_image", "repototask-base:v1")
DOCKER_PLATFORM = _cfg_str(("REPOTOTASK_DOCKER_PLATFORM", "REPOFORGE_DOCKER_PLATFORM", "CS_DOCKER_PLATFORM"), "docker_platform", "linux/amd64")
CONTAINER_PYTHON_BIN = _cfg_str(("REPOTOTASK_CONTAINER_PYTHON", "REPOFORGE_CONTAINER_PYTHON", "CS_CONTAINER_PYTHON_BIN"), "container_python_bin", "/opt/eval/bin/python3")
WHEELHOUSE_DIR = _cfg_str(("REPOTOTASK_WHEELHOUSE_DIR", "REPOFORGE_WHEELHOUSE_DIR", "CS_WHEELHOUSE_DIR"), "wheelhouse_dir", "")
UV_CACHE_DIR = _cfg_str(("REPOTOTASK_UV_CACHE_DIR", "REPOFORGE_UV_CACHE_DIR", "CS_UV_CACHE_DIR"), "uv_cache_dir", "")
BASE_ENV_PROFILE = _cfg_str(("REPOTOTASK_BASE_ENV_PROFILE", "REPOFORGE_BASE_ENV_PROFILE", "CS_BASE_ENV_PROFILE"), "base_env_profile", "minimal")

SUB2API_BASE_URL = _cfg_str(
    ("REPOTOTASK_LLM_BASE_URL", "REPOFORGE_LLM_BASE_URL", "CS_LLM_BASE_URL", "OPENAI_BASE_URL", "SUB2API_BASE_URL"),
    "llm_base_url",
    _cfg_str("SUB2API_BASE_URL", "sub2api_base_url", "https://api.openai.com/v1"),
)
LLM_BASE_URL = SUB2API_BASE_URL
LLM_API_MODE = _cfg_str(("REPOTOTASK_LLM_API_MODE", "REPOFORGE_LLM_API_MODE", "CS_LLM_API_MODE"), "llm_api_mode", "chat")
CHEAP_BASE_URL = _cfg_str(("REPOTOTASK_CHEAP_BASE_URL", "REPOFORGE_CHEAP_BASE_URL", "CS_CHEAP_BASE_URL"), "cheap_base_url", "")
CHEAP_API_MODE = _cfg_str(("REPOTOTASK_CHEAP_API_MODE", "REPOFORGE_CHEAP_API_MODE", "CS_CHEAP_API_MODE"), "cheap_api_mode", "").lower()
LLM_REASONING_EFFORT = _cfg_str(("REPOTOTASK_REASONING_EFFORT", "REPOFORGE_REASONING_EFFORT", "CS_REASONING_EFFORT"), "reasoning_effort", "")
LLM_BYPASS_PROXY = _cfg_bool(("REPOTOTASK_LLM_BYPASS_PROXY", "REPOFORGE_LLM_BYPASS_PROXY", "CS_LLM_BYPASS_PROXY"), "llm_bypass_proxy", False)

MODEL_QWEN = _cfg_str(("REPOTOTASK_MODEL_CHEAP", "REPOFORGE_MODEL_CHEAP", "CS_MODEL_CHEAP"), "model_cheap", "gpt-4.1-mini")
MODEL_ASTRA = _cfg_str(("REPOTOTASK_MODEL_STRONG", "REPOFORGE_MODEL_STRONG", "CS_MODEL_STRONG"), "model_strong", "gpt-4.1")
MODEL_FLASH = _cfg_str(("REPOTOTASK_MODEL_FLASH", "REPOFORGE_MODEL_FLASH", "CS_MODEL_FLASH"), "model_flash", "gpt-4.1-nano")
FLASH_API_MODE = _cfg_str(("REPOTOTASK_FLASH_API_MODE", "REPOFORGE_FLASH_API_MODE", "CS_FLASH_API_MODE"), "flash_api_mode", "chat")
FLASH_THINKING_BUDGET = _cfg_int(("REPOTOTASK_FLASH_THINKING_BUDGET", "REPOFORGE_FLASH_THINKING_BUDGET", "CS_FLASH_THINKING_BUDGET"), "flash_thinking_budget", 0)
AGENT_DRIVER = _cfg_str(("REPOTOTASK_AGENT_DRIVER", "REPOFORGE_AGENT_DRIVER", "CS_AGENT_DRIVER"), "agent_driver", "auto")


def normalize_prompt_lang(lang: str | None = None) -> str:
    """Normalize prompt/checklist language into `'en'` or `'zh'` (defaults to `'en'`)."""
    raw = (
        (lang or "").strip()
        or _first_env(("REPOTOTASK_PROMPT_LANG", "REPOFORGE_PROMPT_LANG", "CS_PROMPT_LANG"))
        or str(RUNTIME_CONFIG.get("prompt_lang") or "")
    ).strip().lower()
    return "zh" if raw.startswith("zh") else "en"


PROMPT_LANGUAGE = normalize_prompt_lang()

PER_TEST_TIMEOUT_SEC = _cfg_int("CS_PER_TEST_TIMEOUT_SEC", "per_test_timeout_sec", 15)
REG_QUOTA_ALPHA = 0.15
DEFAULT_BLIND_UT_K = 16
DEFAULT_MAX_TURNS = _cfg_int("CS_DEFAULT_MAX_TURNS", "default_max_turns", 55)
DEFAULT_TRIAL_TIMEOUT = _cfg_int("CS_DEFAULT_TRIAL_TIMEOUT", "default_trial_timeout", 900)
def _safe_home() -> Path:
    try:
        return Path.home()
    except RuntimeError:
        return Path(".")


MAX_REPO_IMAGE_DEP_RETRIES = _cfg_int("CS_MAX_REPO_IMAGE_DEP_RETRIES", "max_repo_image_dep_retries", 1)
DEFAULT_GITHUB_TOKEN_FILE = _safe_home() / ".config" / "cs_auto_pipeline" / "github_token"

SWEBENCH_12 = {
    "astropy/astropy", "django/django", "pallets/flask", "matplotlib/matplotlib",
    "pylint-dev/pylint", "pytest-dev/pytest", "psf/requests", "scikit-learn/scikit-learn",
    "mwaskom/seaborn", "sphinx-doc/sphinx", "sympy/sympy", "pydata/xarray",
}
HISTORICAL_EXCLUDED_NAMES = {
    "astropy", "django", "flask", "matplotlib", "pylint", "pytest", "requests", "scikit-learn",
    "seaborn", "sphinx", "sympy", "xarray", "dask", "featuretools", "networkx", "hamilton",
    "cpython", "sklearn-pandas", "sqlalchemy", "sqlfluff", "pydantic", "scrapy", "mypy",
    "sqlglot", "snakemake", "ibis", "textual", "conan", "twisted", "jinja2", "babel",
    "python-dateutil", "celery", "fonttools",
}
DEFAULT_CANDIDATE_REPOS = [
    "optuna/optuna", "strawberry-graphql/strawberry", "litestar-org/litestar",
    "python-poetry/poetry", "mesonbuild/meson", "ipython/ipython", "pypa/pip",
]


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
    """Keep `PIPELINE_ROOT` on `sys.path` and alias legacy `comp_ut_src` names to `_ut_helpers`."""
    p = str(PIPELINE_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
    if (PIPELINE_ROOT / "_ut_helpers.py").is_file():
        import _ut_helpers
        for legacy in ("structured_ast_ut", "structured_comp_ut", "synthesize_uts"):
            sys.modules.setdefault(legacy, _ut_helpers)


def format_container_pythonpath(pp_spec: str | list[str] | tuple[str, ...] | None, repo_mount: str = "/workspace/repo") -> str:
    """Normalize `pythonpath_rel` into a POSIX `PYTHONPATH`."""
    mount = repo_mount.rstrip("/")
    items = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    out = [mount if (rel := str(raw or "").strip().strip("/")) in ("", ".") else f"{mount}/{rel}" for raw in items]
    return ":".join(dict.fromkeys([*out, mount]))


def load_harness():
    hpath = resolve_harness_path()
    if hpath.name == "run_eval_hardened.py" and (PIPELINE_ROOT / "proxy_harness.py").is_file():
        hpath = (PIPELINE_ROOT / "proxy_harness.py").resolve()
    spec = importlib.util.spec_from_file_location("cs_harness", hpath)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load harness module from {hpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUNNER_IMAGE = BASE_RUNNER_IMAGE
    mod.LLM_BASE_URL = SUB2API_BASE_URL
    mod.SUB2API_BASE = SUB2API_BASE_URL
    mod.LLM_API_MODE = LLM_API_MODE
    mod.CHEAP_BASE_URL = CHEAP_BASE_URL
    mod.CHEAP_API_MODE = CHEAP_API_MODE
    mod.DOCKER_PLATFORM = DOCKER_PLATFORM
    mod.CONTAINER_PYTHON_BIN = CONTAINER_PYTHON_BIN
    return mod
