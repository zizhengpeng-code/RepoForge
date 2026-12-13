"""Zero-pollution repository environment & dependency builder for cs_auto_pipeline (P1-1).

Key improvements over legacy 30-pkg whitelist + 21-pkg global injection:
  1. Full declared dependency parsing across PEP 621, PEP 735, Poetry, Hatch, PDM,
     setup.cfg, and requirements*-test/dev.txt (works on Python 3.9-3.13 without tomli).
  2. Heavy/external-service BLACKLIST instead of narrow 30-pkg whitelist so legitimate
     lightweight repo deps (e.g. cryptography, pytest-cov, orjson, duckdb) are never dropped.
  3. Zero-plugin-pollution base profiles (`minimal` installs ONLY pytest + pytest-socket;
     never forces conflicting pytest11 plugins like pytest-lazy-fixtures/pytest-emoji globally).
  4. Host Wheelhouse / uv cache external acceleration so clean per-repo installs stay fast
     without polluting global site-packages.
  5. Deterministic `(repo, dep_manifest_hash, base_env_profile)` cache key + automatic
     `RepoExecutionSpec` detection (`pythonpath_rel`, `testpaths`).
"""
from __future__ import annotations

import configparser
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any

_BUILDKIT_AVAILABLE_CACHE: bool | None = None


def docker_buildkit_available() -> bool:
    """Auto-detect whether `docker buildx` is installed and usable on this host."""
    global _BUILDKIT_AVAILABLE_CACHE
    env_override = (os.environ.get("DOCKER_BUILDKIT") or "").strip().lower()
    if env_override in ("0", "false", "no"):
        return False
    if _BUILDKIT_AVAILABLE_CACHE is None:
        try:
            p = subprocess.run(["docker", "buildx", "version"], capture_output=True, text=True, timeout=5)
            _BUILDKIT_AVAILABLE_CACHE = (p.returncode == 0)
        except Exception:
            _BUILDKIT_AVAILABLE_CACHE = False
    return _BUILDKIT_AVAILABLE_CACHE


def docker_build_proxy_args() -> list[str]:
    """Forward host HTTP(S) proxy into `docker build` (adding `--network=host` for loopback proxies)."""
    http_p = (os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or "").strip()
    https_p = (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "").strip()
    args: list[str] = []
    if http_p:
        args += ["--build-arg", f"http_proxy={http_p}", "--build-arg", f"HTTP_PROXY={http_p}"]
    if https_p:
        args += ["--build-arg", f"https_proxy={https_p}", "--build-arg", f"HTTPS_PROXY={https_p}"]
    if any(tok in (http_p + " " + https_p) for tok in ("127.0.0.1", "localhost")):
        args += ["--network=host"]
    return args

# Base env profiles: default `minimal` has ZERO conflicting pytest11 plugins or opinionated libs.
BASE_ENV_PROFILES: dict[str, list[str]] = {
    "minimal": [
        "pytest",
        "pytest-socket",
        "coverage",
    ],
    "web_async": [
        "pytest",
        "pytest-socket",
        "coverage",
        "anyio",
        "httpx",
        "starlette",
        "aiosqlite",
    ],
    "scientific": [
        "pytest",
        "pytest-socket",
        "coverage",
        "numpy",
        "scipy",
    ],
    # Explicit rollback/A-B comparison escape hatch matching pre-upgrade 21-pkg global set
    "legacy_21": [
        "pytest-asyncio", "pytest-socket", "pytest-mock", "pytest-emoji",
        "pytest-lazy-fixtures", "trio", "httpx", "time-machine", "freezegun",
        "polyfactory", "redis", "valkey", "fakeredis", "aiosqlite", "fsspec",
        "starlette", "python-dotenv", "pydantic", "attrs", "msgspec", "scipy",
    ],
}

# Structural blacklist ONLY: offline-impossible GPU/ML stacks, external DB/services, JVM/browsers/cloud SDKs,
# and standard static lint/type/docs tooling. Developer toolboxes (`dev`/`lint`/`docs`/`all` groups) are excluded
# structurally at group selection time (`TEST_GROUP_NAMES`), eliminating whack-a-mole package blacklisting.
HEAVY_OR_NON_TEST_SKIP_RE = re.compile(
    r"(?i)^("
    # GPU / massive ML stacks
    r"torch|torchvision|torchaudio|tensorflow|tf-nightly|jax|jaxlib|cuda|nvidia-|triton|cupy|deepspeed|vllm|transformers|diffusers|"
    # External DB drivers & container/service fixtures
    r"psycopg|psycopg2|psycopg2-binary|asyncpg|pymysql|mysqlclient|mysql-connector|pymongo|motor|"
    r"cassandra-driver|neo4j|elasticsearch|opensearch-py|kafka-python|confluent-kafka|"
    r"clickhouse-driver|clickhouse-connect|testcontainers|pytest-docker|pytest-postgresql|"
    r"pytest-mysql|pytest-mongodb|pytest-elasticsearch|pytest-kafka|pytest-cassandra|pytest-redis|pytest-services|"
    # JVM bridges & browsers & heavy cloud/container SDKs
    r"pyspark|py4j|jpype|jpype1|jaydebeapi|pyjnius|jnius|scyjava|"
    r"playwright|selenium|webdriver-manager|grpcio|grpcio-tools|"
    r"moto|boto3|botocore|awscli|google-cloud-|azure-|kubernetes|docker|"
    # Standard static linters / typecheckers / type stubs / docs / packaging tools
    r"ruff|mypy|pyright|basedpyright|flake8|flake8-.*|black|isort|pylint|bandit|pre-commit|tox|nox|"
    r"types-.*|.*-stubs|sphinx|mkdocs|twine|build|pip|setuptools|wheel|"
    # Heavy GBDT/Bayesian stacks unless part of repo core
    r"catboost|lightgbm|xgboost|cmaes|botorch"
    r")(?:\b|$)"
)

# Strictly test-only dependency groups: NEVER pull `dev` / `lint` / `docs` / `all` toolboxes.
# If a repo omits a small runtime test helper outside `test*` groups, Stage 1B's 1-shot auto dep-patch catches it.
TEST_GROUP_NAMES = ("test", "tests", "testing", "unit")
REQUIREMENT_TEST_FILES = (
    "requirements-test.txt",
    "requirements_test.txt",
    "test-requirements.txt",
    "requirements/test.txt",
    "requirements/testing.txt",
    "requirements/tests.txt",
    "utest/requirements.txt",
    "tests/requirements.txt",
    "test/requirements.txt",
)


def _norm_pkg_name(spec: str) -> str:
    s = spec.split(";", 1)[0].strip()
    if not s or s.startswith(("-", "#", "git+", "http://", "https://", "file:")):
        return ""
    # Handle PEP 508 direct ref `pkg @ url`
    if "@" in s:
        s = s.split("@", 1)[0].strip()
    return re.split(r"[\s\[<>=!~]", s, maxsplit=1)[0].strip().lower().replace("_", "-")


def _clean_spec(spec: str) -> str:
    s = spec.split(";", 1)[0].strip()
    # Strip inline comments
    s = re.sub(r"\s+#.*$", "", s).strip()
    return s


def _load_toml_dict(raw_toml: str) -> dict[str, Any] | None:
    """Parse TOML using stdlib tomllib (3.11+) or tomli if installed; return None to trigger fallback."""
    for mod_name in ("tomllib", "tomli"):
        try:
            mod = __import__(mod_name)
            parsed = mod.loads(raw_toml)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _poetry_dep_to_spec(name: str, val: Any) -> str:
    """Convert a Poetry dependency entry (string or dict) into a pip-installable requirement spec."""
    if name.lower() == "python":
        return ""
    if isinstance(val, dict):
        if val.get("optional"):
            return ""
        if val.get("path") or val.get("git") or val.get("url"):
            return ""
        extras = val.get("extras")
        ext_s = f"[{','.join(extras)}]" if isinstance(extras, list) and extras else ""
        ver = str(val.get("version") or "").strip()
    else:
        ext_s = ""
        ver = str(val or "").strip()
    if not ver or ver == "*":
        return f"{name}{ext_s}"
    # Translate simple Poetry caret/tilde constraints to safe lower bounds for pip
    m_caret = re.match(r"^\^(\d+)(?:\.(\d+))?(?:\.(\d+))?", ver)
    if m_caret:
        maj = int(m_caret.group(1))
        min_v = m_caret.group(2) or "0"
        pat_v = m_caret.group(3) or "0"
        if maj > 0:
            return f"{name}{ext_s}>={maj}.{min_v}.{pat_v},<{maj + 1}.0.0"
        return f"{name}{ext_s}>={maj}.{min_v}.{pat_v}"
    m_tilde = re.match(r"^~(\d+)(?:\.(\d+))?(?:\.(\d+))?", ver)
    if m_tilde:
        return f"{name}{ext_s}>={ver[1:]}"
    if re.match(r"^[<>=!~]", ver):
        return f"{name}{ext_s}{ver}"
    if re.match(r"^\d", ver):
        return f"{name}{ext_s}=={ver}"
    return f"{name}{ext_s}"


def _bracket_depth_delta(line: str) -> int:
    """Count net `[` vs `]` depth OUTSIDE quoted strings so extras like `"black[jupyter]"`
    never prematurely close a multi-line TOML array."""
    delta = 0
    in_quote: str | None = None
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\" and in_quote == '"':
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#":
            break
        elif ch == "[":
            delta += 1
        elif ch == "]":
            delta -= 1
    return delta


def _parse_toml_fallback_deps(raw_toml: str) -> tuple[list[str], list[str], dict[str, Any]]:
    """Stdlib-only TOML fallback for Python <3.11 without tomli."""
    core_specs: list[str] = []
    test_specs: list[str] = []
    pytest_cfg: dict[str, Any] = {}

    sec = ""
    buf_key: str | None = None
    buf_lines: list[str] = []
    buf_depth = 0

    def _flush():
        nonlocal buf_key, buf_lines, buf_depth
        if not buf_key:
            return
        joined = " ".join(buf_lines)
        items = re.findall(r"""['"]([^'"]+)['"]""", joined)
        low_sec = sec.lower()
        low_key = buf_key.lower()
        if low_sec == "project" and low_key == "dependencies":
            core_specs.extend(items)
        elif (
            low_sec in ("dependency-groups", "project.optional-dependencies", "tool.pdm.dev-dependencies")
            and low_key in TEST_GROUP_NAMES
        ):
            test_specs.extend(items)
        elif low_sec.startswith("tool.hatch.envs.") and low_key == "dependencies":
            if "test" in low_sec:
                test_specs.extend(items)
        elif low_sec == "tool.pytest.ini_options" and low_key in ("testpaths", "pythonpath"):
            pytest_cfg[low_key] = items
        buf_key = None
        buf_lines = []
        buf_depth = 0

    for raw_ln in raw_toml.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if buf_key:
            buf_lines.append(ln)
            buf_depth += _bracket_depth_delta(ln)
            if buf_depth <= 0:
                _flush()
            continue
        ln_no_comment = raw_ln.split("#", 1)[0].strip()
        if not ln_no_comment:
            continue
        m_sec = re.match(r"^\[([^\]]+)\]$", ln_no_comment)
        if m_sec:
            _flush()
            sec = m_sec.group(1).strip().strip('"').strip("'")
            continue
        m_kv = re.match(r"^([A-Za-z0-9_.-]+)\s*=\s*(.+)$", ln_no_comment)
        if not m_kv:
            continue
        k_name, v_part = m_kv.group(1).strip(), m_kv.group(2).strip()
        if v_part.startswith("["):
            buf_key = k_name
            buf_lines = [v_part]
            buf_depth = _bracket_depth_delta(v_part)
            if buf_depth <= 0:
                _flush()
            continue
        low_sec = sec.lower()
        if low_sec == "tool.poetry.dependencies":
            if "optional = true" not in v_part.lower():
                spec = _poetry_dep_to_spec(k_name, v_part.strip().strip('"').strip("'"))
                if spec:
                    core_specs.append(spec)
        elif any(
            low_sec == f"tool.poetry.group.{g}.dependencies" for g in TEST_GROUP_NAMES
        ):
            if "optional = true" not in v_part.lower():
                if v_part.startswith("{"):
                    m_v = re.search(r"""version\s*=\s*['"]([^'"]+)['"]""", v_part)
                    spec = _poetry_dep_to_spec(k_name, m_v.group(1) if m_v else "*")
                else:
                    spec = _poetry_dep_to_spec(k_name, v_part.strip().strip('"').strip("'"))
                if spec:
                    test_specs.append(spec)
        elif low_sec == "tool.pytest.ini_options" and k_name.lower() in ("testpaths", "pythonpath"):
            pytest_cfg[k_name.lower()] = [v_part.strip().strip('"').strip("'")]
    _flush()
    return core_specs, test_specs, pytest_cfg


def _read_requirements_file(repo_path: Path, req_path: Path, depth: int = 0) -> list[str]:
    if depth > 2 or not req_path.is_file():
        return []
    out: list[str] = []
    for raw_ln in req_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw_ln.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith(("-r ", "--requirement ")):
            target = s.split(None, 1)[1].strip()
            nested = (req_path.parent / target).resolve()
            try:
                nested.relative_to(repo_path.resolve())
                out.extend(_read_requirements_file(repo_path, nested, depth + 1))
            except ValueError:
                pass
            continue
        if s.startswith(("-", "git+", "http://", "https://", "file:")):
            continue
        out.append(s)
    return out


def extract_repo_test_deps(repo_path: Path, *, max_deps: int = 60) -> list[str]:
    """Extract lightweight test-only dependencies declared by a repository across
    PEP 621, PEP 735, Poetry, Hatch, PDM, setup.cfg, and requirements*-test.txt.
    Structurally excludes `dev`/`lint`/`docs`/`all` groups so developer toolboxes never bloat images."""
    repo_path = Path(repo_path)
    raw_items: list[str] = []

    pyproj = repo_path / "pyproject.toml"
    if pyproj.is_file():
        raw_toml = pyproj.read_text(encoding="utf-8", errors="ignore")
        data = _load_toml_dict(raw_toml)
        if isinstance(data, dict):
            # PEP 735 dependency-groups & PEP 621 optional-dependencies
            for g in TEST_GROUP_NAMES:
                vals = data.get("dependency-groups", {}).get(g, [])
                if isinstance(vals, list):
                    raw_items.extend(v for v in vals if isinstance(v, str))
                ovals = data.get("project", {}).get("optional-dependencies", {}).get(g, [])
                if isinstance(ovals, list):
                    raw_items.extend(v for v in ovals if isinstance(v, str))
                # Poetry group dependencies
                p_grp = data.get("tool", {}).get("poetry", {}).get("group", {}).get(g, {}).get("dependencies", {})
                if isinstance(p_grp, dict):
                    for k, v in p_grp.items():
                        spec = _poetry_dep_to_spec(k, v)
                        if spec:
                            raw_items.append(spec)
                # PDM dev-dependencies
                pdm_g = data.get("tool", {}).get("pdm", {}).get("dev-dependencies", {}).get(g, [])
                if isinstance(pdm_g, list):
                    raw_items.extend(v for v in pdm_g if isinstance(v, str))
            # Hatch test envs ONLY (never `default`/`dev`/`lint`/`docs`)
            hatch_envs = data.get("tool", {}).get("hatch", {}).get("envs", {})
            if isinstance(hatch_envs, dict):
                for ename, ecfg in hatch_envs.items():
                    if isinstance(ecfg, dict) and "test" in ename.lower():
                        hdeps = ecfg.get("dependencies", [])
                        if isinstance(hdeps, list):
                            raw_items.extend(v for v in hdeps if isinstance(v, str))
        else:
            _, fb_tests, _ = _parse_toml_fallback_deps(raw_toml)
            raw_items.extend(fb_tests)

    # setup.cfg [options.extras_require]
    setup_cfg = repo_path / "setup.cfg"
    if setup_cfg.is_file():
        cp = configparser.ConfigParser()
        try:
            cp.read_string(setup_cfg.read_text(encoding="utf-8", errors="ignore"))
            if cp.has_section("options.extras_require"):
                for g in TEST_GROUP_NAMES:
                    if cp.has_option("options.extras_require", g):
                        for ln in cp.get("options.extras_require", g).splitlines():
                            s = ln.split("#", 1)[0].strip()
                            if s:
                                raw_items.append(s)
        except Exception:
            pass

    # requirements*-test/dev.txt
    for rel in REQUIREMENT_TEST_FILES:
        rp = repo_path / rel
        if rp.is_file():
            raw_items.extend(_read_requirements_file(repo_path, rp))

    # Exclude self-package name if declared in pyproject.toml
    self_pkg = ""
    if pyproj.is_file():
        m_self = re.search(r"""(?m)^\s*name\s*=\s*['"]([A-Za-z0-9_.-]+)['"]""", pyproj.read_text(encoding="utf-8", errors="ignore"))
        if m_self:
            self_pkg = m_self.group(1).lower().replace("_", "-")

    selected: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        spec = _clean_spec(item)
        pkg = _norm_pkg_name(spec)
        if not pkg or pkg in seen or pkg == self_pkg:
            continue
        if HEAVY_OR_NON_TEST_SKIP_RE.match(pkg):
            continue
        seen.add(pkg)
        selected.append(spec)
        if len(selected) >= max_deps:
            break
    return selected


def compute_dep_manifest_hash(
    repo_path: Path,
    *,
    base_env_profile: str = "minimal",
    extra_test_deps: list[str] | None = None,
) -> str:
    """Compute a deterministic 10-char cache hash from the repo's dependency manifests
    + chosen base_env_profile so identical dep manifests share the exact same Docker image."""
    repo_path = Path(repo_path)
    h = hashlib.sha256()
    h.update(f"profile:{base_env_profile}\n".encode("utf-8"))
    deps = extra_test_deps if extra_test_deps is not None else extract_repo_test_deps(repo_path)
    h.update(("test_deps:" + "|".join(sorted(deps)) + "\n").encode("utf-8"))
    for fname in ("pyproject.toml", "setup.cfg", "setup.py", "poetry.lock", "uv.lock"):
        fp = repo_path / fname
        if fp.is_file():
            # Hash relevant manifest content (capped at 64KB for huge lockfiles)
            h.update(f"file:{fname}\n".encode("utf-8"))
            h.update(fp.read_bytes()[:65536])
    return h.hexdigest()[:10]


def detect_repo_execution_spec(repo_path: Path) -> dict[str, Any]:
    """Automatically detect repository-specific Python import paths & testpaths
    (e.g., `utest/` for robotframework, `src/` layouts, pytest ini options)."""
    repo_path = Path(repo_path)
    pypaths: list[str] = []
    testpaths: list[str] = []

    def _add_unique(lst: list[str], val: str) -> None:
        v = val.strip().strip("/")
        if not v:
            v = "."
        if v not in lst:
            lst.append(v)

    pyproj = repo_path / "pyproject.toml"
    if pyproj.is_file():
        raw_toml = pyproj.read_text(encoding="utf-8", errors="ignore")
        data = _load_toml_dict(raw_toml)
        if isinstance(data, dict):
            ini = data.get("tool", {}).get("pytest", {}).get("ini_options", {}) or {}
            if isinstance(ini, dict):
                for key, target in (("pythonpath", pypaths), ("testpaths", testpaths)):
                    val = ini.get(key)
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, str):
                                _add_unique(target, item)
                    elif isinstance(val, str):
                        for item in val.split():
                            _add_unique(target, item)
        else:
            _, _, fb_cfg = _parse_toml_fallback_deps(raw_toml)
            for item in fb_cfg.get("pythonpath", []):
                _add_unique(pypaths, item)
            for item in fb_cfg.get("testpaths", []):
                _add_unique(testpaths, item)

    for ini_name in ("pytest.ini", "setup.cfg", "tox.ini"):
        ip = repo_path / ini_name
        if not ip.is_file():
            continue
        cp = configparser.ConfigParser()
        try:
            cp.read_string(ip.read_text(encoding="utf-8", errors="ignore"))
            for sec in ("pytest", "tool:pytest"):
                if not cp.has_section(sec):
                    continue
                for opt, target in (("pythonpath", pypaths), ("testpaths", testpaths)):
                    if cp.has_option(sec, opt):
                        for tok in re.split(r"[\s,]+", cp.get(sec, opt).strip()):
                            if tok:
                                _add_unique(target, tok)
        except Exception:
            continue

    # Standard source & test helper roots that actually exist on disk.
    # CRITICAL: NEVER add a Python package directory (containing `__init__.py`) onto PYTHONPATH,
    # or submodules like `pkg/types.py` / `pkg/platform.py` will shadow Python's stdlib!
    def _is_pkg_dir(rel: str) -> bool:
        return rel not in ("", ".") and (repo_path / rel / "__init__.py").is_file()

    pypaths = [p for p in pypaths if not _is_pkg_dir(p)]
    for candidate in ("src", "lib", ".", "utest", "tests", "test"):
        if candidate == "." or ((repo_path / candidate).is_dir() and not _is_pkg_dir(candidate)):
            _add_unique(pypaths, candidate)
    for tp in testpaths:
        if (repo_path / tp).is_dir() and not _is_pkg_dir(tp):
            _add_unique(pypaths, tp)

    return {
        "pythonpath_rel": pypaths,
        "testpaths": testpaths,
    }


def resolve_base_env_packages(base_env_profile: str = "minimal") -> list[str]:
    if base_env_profile not in BASE_ENV_PROFILES:
        raise ValueError(
            f"Unknown base_env_profile={base_env_profile!r}; expected one of {sorted(BASE_ENV_PROFILES)}"
        )
    return list(BASE_ENV_PROFILES[base_env_profile])


def render_repo_dockerfile(
    *,
    base_runner_image: str,
    python_bin: str = "/opt/eval/bin/python3",
    use_wheelhouse: bool = False,
    use_buildkit_cache: bool = False,
    use_uv_cache_context: bool = False,
) -> str:
    """Render a clean, zero-pollution Dockerfile for per-repo test environment building.

    - Uses `uv pip install` automatically when `uv` is present in the base image (10-30x faster),
      otherwise falls back cleanly to `<pip_bin> install`.
    - When `use_wheelhouse=True`, installs from the locally staged `/tmp/wheelhouse` first
      (`--find-links /tmp/wheelhouse`) to avoid re-downloading common packages while still
      installing ONLY this repository's declared dependencies.
    - When `use_buildkit_cache=True`, mounts a persistent pip/uv BuildKit cache volume (or binds
      an explicit host `CS_UV_CACHE_DIR` build context read-only when `use_uv_cache_context=True`).
    """
    pip_bin = str(Path(python_bin).with_name("pip"))
    if use_buildkit_cache and use_uv_cache_context:
        cache_mount = (
            "--mount=type=cache,target=/root/.cache/pip "
            "--mount=type=bind,from=uv_cache,source=.,target=/tmp/host_uv_cache,ro "
        )
        uv_env = 'UV_CACHE_DIR=/tmp/host_uv_cache UV_LINK_MODE=copy '
    elif use_buildkit_cache:
        cache_mount = "--mount=type=cache,target=/root/.cache/pip --mount=type=cache,target=/root/.cache/uv "
        uv_env = ""
    else:
        cache_mount = ""
        uv_env = ""
    wh_copy = "COPY wheelhouse /tmp/wheelhouse\n" if use_wheelhouse else ""
    wh_flag = "--find-links /tmp/wheelhouse " if use_wheelhouse else ""
    wh_clean = " /tmp/wheelhouse" if use_wheelhouse else ""

    install_helper = (
        f'if command -v uv >/dev/null 2>&1; then '
        f'{uv_env}uv pip install --python "{python_bin}" {wh_flag}"$@"; '
        f'else "{pip_bin}" install --no-cache-dir {wh_flag}"$@"; fi'
    )

    return f"""FROM {base_runner_image}
USER root
RUN {cache_mount}"{pip_bin}" install --no-cache-dir --upgrade pip wheel setuptools hatchling flit-core poetry-core pdm-backend 2>/dev/null || true
{wh_copy}COPY test_deps.txt /tmp/test_deps.txt
RUN {cache_mount}sh -c 'inst() {{ {install_helper}; }}; inst -r /tmp/test_deps.txt || (while read -r pkg; do [ -n "$pkg" ] && inst "$pkg" || true; done < /tmp/test_deps.txt)'
COPY repo /tmp/repo_deps
RUN {cache_mount}sh -c 'inst() {{ {install_helper}; }}; inst /tmp/repo_deps' \\
    && "{python_bin}" -c "import importlib.metadata as im, pathlib, re; p=pathlib.Path('/tmp/repo_deps/pyproject.toml'); m=re.search(r'(?m)^\\s*name\\s*=\\s*[\\x27\\x22]([A-Za-z0-9_.-]+)[\\x27\\x22]', p.read_text(encoding='utf-8', errors='ignore')) if p.exists() else None; name=m.group(1) if m else ''; dist=im.distribution(name) if name else None; [pathlib.Path(dist.locate_file(f)).unlink(missing_ok=True) for f in (dist.files or []) if not f.parts[0].endswith('.dist-info') and not str(f).startswith('..') and pathlib.Path(dist.locate_file(f)).is_file()]" 2>/dev/null || true \\
    && rm -rf /tmp/repo_deps /tmp/test_deps.txt{wh_clean}
USER runner
"""
