"""Zero-pollution repository environment & dependency builder for cs_auto_pipeline."""
from __future__ import annotations

import configparser
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

_BUILDKIT_AVAILABLE_CACHE: bool | None = None

BASE_ENV_PROFILES: dict[str, list[str]] = {
    "minimal": ["pytest", "pytest-socket", "coverage"],
    "web_async": ["pytest", "pytest-socket", "coverage", "anyio", "httpx", "starlette", "aiosqlite"],
    "scientific": ["pytest", "pytest-socket", "coverage", "numpy", "scipy"],
    "legacy_21": [
        "pytest-asyncio", "pytest-socket", "pytest-mock", "pytest-emoji", "pytest-lazy-fixtures",
        "trio", "httpx", "time-machine", "freezegun", "polyfactory", "redis", "valkey",
        "fakeredis", "aiosqlite", "fsspec", "starlette", "python-dotenv", "pydantic", "attrs", "msgspec", "scipy",
    ],
}

HEAVY_OR_NON_TEST_SKIP_RE = re.compile(
    r"(?i)^("
    r"torch|torchvision|torchaudio|tensorflow|tf-nightly|jax|jaxlib|cuda|nvidia-|triton|cupy|deepspeed|vllm|transformers|diffusers|"
    r"psycopg|psycopg2|psycopg2-binary|asyncpg|pymysql|mysqlclient|mysql-connector|pymongo|motor|"
    r"cassandra-driver|neo4j|elasticsearch|opensearch-py|kafka-python|confluent-kafka|"
    r"clickhouse-driver|clickhouse-connect|testcontainers|pytest-docker|pytest-postgresql|"
    r"pytest-mysql|pytest-mongodb|pytest-elasticsearch|pytest-kafka|pytest-cassandra|pytest-redis|pytest-services|"
    r"pyspark|py4j|jpype|jpype1|jaydebeapi|pyjnius|jnius|scyjava|playwright|selenium|webdriver-manager|grpcio|grpcio-tools|"
    r"moto|boto3|botocore|awscli|google-cloud-|azure-|kubernetes|docker|"
    r"ruff|mypy|pyright|basedpyright|flake8|flake8-.*|black|isort|pylint|bandit|pre-commit|tox|nox|"
    r"types-.*|.*-stubs|sphinx|mkdocs|twine|build|pip|setuptools|wheel|catboost|lightgbm|xgboost|cmaes|botorch"
    r")(?:\b|$)"
)

TEST_GROUP_NAMES = ("test", "tests", "testing", "unit")
REQUIREMENT_TEST_FILES = (
    "requirements-test.txt", "requirements_test.txt", "test-requirements.txt",
    "requirements/test.txt", "requirements/testing.txt", "requirements/tests.txt",
    "utest/requirements.txt", "tests/requirements.txt", "test/requirements.txt",
)


def docker_buildkit_available() -> bool:
    """Auto-detect whether `docker buildx` is installed and usable on this host."""
    global _BUILDKIT_AVAILABLE_CACHE
    if (os.environ.get("DOCKER_BUILDKIT") or "").strip().lower() in ("0", "false", "no"):
        return False
    if _BUILDKIT_AVAILABLE_CACHE is None:
        try:
            _BUILDKIT_AVAILABLE_CACHE = subprocess.run(
                ["docker", "buildx", "version"],
                capture_output=True,
                text=True,
                timeout=5,
            ).returncode == 0
        except Exception:
            _BUILDKIT_AVAILABLE_CACHE = False
    return _BUILDKIT_AVAILABLE_CACHE


_LOOPBACK_PROXY_HOST_RE = re.compile(
    r"(?i)^((?:[a-z][a-z0-9+.-]*://)?(?:[^/@\s]+@)?)(?:127\.0\.0\.1|localhost)(?=[:/]|$)"
)


def _rewrite_loopback_proxy(url: str, target_host: str) -> tuple[str, bool]:
    """Rewrite loopback proxy host to `target_host`, returning `(rewritten_url, changed)`."""
    if not url or not target_host:
        return url, False
    rewritten, count = _LOOPBACK_PROXY_HOST_RE.subn(rf"\g<1>{target_host}", url, count=1)
    return rewritten, count > 0


def docker_build_proxy_args(*, platform: str | None = None) -> list[str]:
    """Forward host HTTP(S) proxy into `docker build`, adapting loopback proxies per platform.

    On native Linux Docker, `--network=host` lets container builds reach `127.0.0.1` proxies.
    On macOS/Windows VM-backed Docker (Docker Desktop / OrbStack), container `--network=host`
    resolves to the Linux VM loopback rather than the host, so loopback proxies are rewritten
    to `host.docker.internal` (override via `REPOTOTASK_DOCKER_BUILD_PROXY_HOST`, or set it to
    `none`/`off` to skip rewriting).
    """
    http_p = (os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or "").strip()
    https_p = (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "").strip()
    eff_plat = (platform or sys.platform).strip().lower()
    raw_override = os.environ.get("REPOTOTASK_DOCKER_BUILD_PROXY_HOST")
    if raw_override is None:
        raw_override = os.environ.get("REPOFORGE_DOCKER_BUILD_PROXY_HOST")
    if raw_override is not None:
        override = raw_override.strip()
        vm_host = "" if override.lower() in ("", "none", "off", "false", "0") else override
    else:
        vm_host = "host.docker.internal" if eff_plat in ("darwin", "win32") else ""

    if vm_host:
        http_p, _ = _rewrite_loopback_proxy(http_p, vm_host)
        https_p, _ = _rewrite_loopback_proxy(https_p, vm_host)

    args: list[str] = []
    if http_p:
        args += ["--build-arg", f"http_proxy={http_p}", "--build-arg", f"HTTP_PROXY={http_p}"]
    if https_p:
        args += ["--build-arg", f"https_proxy={https_p}", "--build-arg", f"HTTPS_PROXY={https_p}"]
    if any(_LOOPBACK_PROXY_HOST_RE.match(p) for p in (http_p, https_p) if p):
        args += ["--network=host"]
    return args


def _norm_pkg_name(spec: str) -> str:
    s = spec.split(";", 1)[0].strip()
    if not s or s.startswith(("-", "#", "git+", "http://", "https://", "file:")):
        return ""
    s = s.split("@", 1)[0].strip() if "@" in s else s
    return re.split(r"[\s\[<>=!~]", s, maxsplit=1)[0].strip().lower().replace("_", "-")


def _load_toml_dict(raw_toml: str) -> dict[str, Any] | None:
    for mod_name in ("tomllib", "tomli"):
        try:
            if isinstance(parsed := __import__(mod_name).loads(raw_toml), dict):
                return parsed
        except Exception:
            continue
    return None


def _poetry_dep_to_spec(name: str, val: Any) -> str:
    if name.lower() == "python":
        return ""
    if isinstance(val, dict):
        if any(val.get(k) for k in ("optional", "path", "git", "url")):
            return ""
        extras = val.get("extras")
        ext_s, ver = (f"[{','.join(extras)}]" if isinstance(extras, list) and extras else ""), str(val.get("version") or "").strip()
    else:
        ext_s, ver = "", str(val or "").strip()
    if not ver or ver == "*":
        return f"{name}{ext_s}"
    if m := re.match(r"^\^(\d+)(?:\.(\d+))?(?:\.(\d+))?", ver):
        maj, mn, pt = int(m.group(1)), m.group(2) or "0", m.group(3) or "0"
        return f"{name}{ext_s}>={maj}.{mn}.{pt}" + (f",<{maj + 1}.0.0" if maj > 0 else "")
    if re.match(r"^~\d+", ver):
        return f"{name}{ext_s}>={ver[1:]}"
    if re.match(r"^[<>=!~]", ver):
        return f"{name}{ext_s}{ver}"
    return f"{name}{ext_s}=={ver}" if re.match(r"^\d", ver) else f"{name}{ext_s}"


def _bracket_depth_delta(line: str) -> int:
    delta, in_quote, escaped = 0, None, False
    for ch in line:
        if escaped:
            escaped = False
        elif in_quote is not None:
            escaped, in_quote = (True, in_quote) if (ch == "\\" and in_quote == '"') else (False, None if ch == in_quote else in_quote)
        elif ch in ('"', "'"):
            in_quote = ch
        elif ch == "#":
            break
        elif ch in "[]":
            delta += 1 if ch == "[" else -1
    return delta


def _parse_toml_fallback_deps(raw_toml: str) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Stdlib-only TOML fallback for Python <3.11 without tomli."""
    core_specs, test_specs, pytest_cfg = [], [], {}
    sec, buf_key, buf_lines, buf_depth = "", None, [], 0

    def _flush() -> None:
        nonlocal buf_key, buf_lines, buf_depth
        if not buf_key:
            return
        items = re.findall(r"""['"]([^'"]+)['"]""", " ".join(buf_lines))
        low_sec, low_key = sec.lower(), buf_key.lower()
        if low_sec == "project" and low_key == "dependencies":
            core_specs.extend(items)
        elif low_sec in ("dependency-groups", "project.optional-dependencies", "tool.pdm.dev-dependencies") and low_key in TEST_GROUP_NAMES:
            test_specs.extend(items)
        elif low_sec.startswith("tool.hatch.envs.") and low_key == "dependencies" and "test" in low_sec:
            test_specs.extend(items)
        elif low_sec == "tool.pytest.ini_options" and low_key in ("testpaths", "pythonpath"):
            pytest_cfg[low_key] = items
        buf_key, buf_lines, buf_depth = None, [], 0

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
        if not (clean := raw_ln.split("#", 1)[0].strip()):
            continue
        if m_sec := re.match(r"^\[([^\]]+)\]$", clean):
            _flush()
            sec = m_sec.group(1).strip().strip("\"'")
            continue
        if not (m_kv := re.match(r"^([A-Za-z0-9_.-]+)\s*=\s*(.+)$", clean)):
            continue
        k_name, v_part = m_kv.group(1).strip(), m_kv.group(2).strip()
        if v_part.startswith("["):
            buf_key, buf_lines, buf_depth = k_name, [v_part], _bracket_depth_delta(v_part)
            if buf_depth <= 0:
                _flush()
            continue
        low_sec = sec.lower()
        if low_sec == "tool.poetry.dependencies" and "optional = true" not in v_part.lower():
            if spec := _poetry_dep_to_spec(k_name, v_part.strip().strip("\"'")):
                core_specs.append(spec)
        elif any(low_sec == f"tool.poetry.group.{g}.dependencies" for g in TEST_GROUP_NAMES) and "optional = true" not in v_part.lower():
            m_v = re.search(r"""version\s*=\s*['"]([^'"]+)['"]""", v_part) if v_part.startswith("{") else None
            ver = (m_v.group(1) if m_v else "*") if v_part.startswith("{") else v_part.strip().strip("\"'")
            if spec := _poetry_dep_to_spec(k_name, ver):
                test_specs.append(spec)
        elif low_sec == "tool.pytest.ini_options" and k_name.lower() in ("testpaths", "pythonpath"):
            pytest_cfg[k_name.lower()] = [v_part.strip().strip("\"'")]
    _flush()
    return core_specs, test_specs, pytest_cfg


def parse_pyproject_metadata(raw_toml: str) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Extract `(core_dep_specs, test_dep_specs, pytest_ini_cfg)` from `pyproject.toml` text."""
    if not isinstance(data := _load_toml_dict(raw_toml), dict):
        return _parse_toml_fallback_deps(raw_toml)
    core_specs = [v for v in (data.get("project", {}).get("dependencies") or []) if isinstance(v, str)]
    test_specs, pytest_cfg = [], {}
    tool = data.get("tool") or {}
    poetry = tool.get("poetry") or {}
    if isinstance(p_deps := poetry.get("dependencies"), dict):
        core_specs.extend(s for k, v in p_deps.items() if (s := _poetry_dep_to_spec(k, v)))
    for g in TEST_GROUP_NAMES:
        for seq in (
            (data.get("dependency-groups") or {}).get(g),
            (data.get("project", {}).get("optional-dependencies") or {}).get(g),
            (tool.get("pdm", {}).get("dev-dependencies") or {}).get(g),
        ):
            if isinstance(seq, list):
                test_specs.extend(v for v in seq if isinstance(v, str))
        if isinstance(p_grp := (poetry.get("group") or {}).get(g, {}).get("dependencies"), dict):
            test_specs.extend(s for k, v in p_grp.items() if (s := _poetry_dep_to_spec(k, v)))
    for ename, ecfg in ((tool.get("hatch") or {}).get("envs") or {}).items():
        if isinstance(ecfg, dict) and "test" in ename.lower() and isinstance(ecfg.get("dependencies"), list):
            test_specs.extend(v for v in ecfg["dependencies"] if isinstance(v, str))
    if isinstance(ini := (tool.get("pytest") or {}).get("ini_options"), dict):
        for key in ("pythonpath", "testpaths"):
            val = ini.get(key)
            if isinstance(val, (list, str)):
                pytest_cfg[key] = [x for x in val if isinstance(x, str)] if isinstance(val, list) else val.split()
    return core_specs, test_specs, pytest_cfg


def _read_requirements_file(repo_path: Path, req_path: Path, depth: int = 0) -> list[str]:
    if depth > 2 or not req_path.is_file():
        return []
    out, repo_root = [], repo_path.resolve()
    for raw_ln in req_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not (s := raw_ln.split("#", 1)[0].strip()):
            continue
        if s.startswith(("-r ", "--requirement ")):
            nested = (req_path.parent / s.split(None, 1)[1].strip()).resolve()
            try:
                nested.relative_to(repo_root)
                out.extend(_read_requirements_file(repo_path, nested, depth + 1))
            except ValueError:
                pass
        elif not s.startswith(("-", "git+", "http://", "https://", "file:")):
            out.append(s)
    return out


def _read_ini_values(ini_path: Path, sections: tuple[str, ...], options: tuple[str, ...]) -> dict[str, list[str]]:
    res: dict[str, list[str]] = {o: [] for o in options}
    if not ini_path.is_file():
        return res
    cp = configparser.ConfigParser()
    try:
        cp.read_string(ini_path.read_text(encoding="utf-8", errors="ignore"))
        for sec in sections:
            if cp.has_section(sec):
                for opt in options:
                    if cp.has_option(sec, opt):
                        res[opt].append(cp.get(sec, opt))
    except Exception:
        pass
    return res


def extract_declared_dep_names(repo_path: Path) -> tuple[set[str], set[str]]:
    """Return normalized lowercase `(core_required_deps, test_deps)` for Stage 0 auditing."""
    repo_path, core_raw, test_raw = Path(repo_path), [], []
    if (pyproj := repo_path / "pyproject.toml").is_file():
        c, t, _ = parse_pyproject_metadata(pyproj.read_text(encoding="utf-8", errors="ignore"))
        core_raw.extend(c)
        test_raw.extend(t)
    for req_name in ("requirements-test.txt", "requirements_test.txt", "test-requirements.txt"):
        test_raw.extend(_read_requirements_file(repo_path, repo_path / req_name))
    return ({n for s in core_raw if (n := _norm_pkg_name(s))}, {n for s in test_raw if (n := _norm_pkg_name(s))})


def extract_repo_test_deps(repo_path: Path, *, max_deps: int = 60) -> list[str]:
    """Extract lightweight test-only dependencies declared across pyproject/setup.cfg/requirements."""
    repo_path, raw_items, self_pkg = Path(repo_path), [], ""
    if (pyproj := repo_path / "pyproject.toml").is_file():
        raw_toml = pyproj.read_text(encoding="utf-8", errors="ignore")
        raw_items.extend(parse_pyproject_metadata(raw_toml)[1])
        if m_self := re.search(r"""(?m)^\s*name\s*=\s*['"]([A-Za-z0-9_.-]+)['"]""", raw_toml):
            self_pkg = m_self.group(1).lower().replace("_", "-")
    for vals in _read_ini_values(repo_path / "setup.cfg", ("options.extras_require",), TEST_GROUP_NAMES).values():
        for block in vals:
            raw_items.extend(s for ln in block.splitlines() if (s := ln.split("#", 1)[0].strip()))
    for rel in REQUIREMENT_TEST_FILES:
        raw_items.extend(_read_requirements_file(repo_path, repo_path / rel))

    selected, seen = [], set()
    for item in raw_items:
        spec = re.sub(r"\s+#.*$", "", item.split(";", 1)[0].strip()).strip()
        pkg = _norm_pkg_name(spec)
        if not pkg or pkg in seen or pkg == self_pkg or HEAVY_OR_NON_TEST_SKIP_RE.match(pkg):
            continue
        seen.add(pkg)
        selected.append(spec)
        if len(selected) >= max_deps:
            break
    return selected


def compute_dep_manifest_hash(
    repo_path: Path, *, base_env_profile: str = "minimal", extra_test_deps: list[str] | None = None
) -> str:
    """Compute a deterministic 10-char cache hash from dependency manifests + base_env_profile."""
    repo_path, h = Path(repo_path), hashlib.sha256()
    deps = extra_test_deps if extra_test_deps is not None else extract_repo_test_deps(repo_path)
    h.update(f"profile:{base_env_profile}\ntest_deps:{'|'.join(sorted(deps))}\n".encode("utf-8"))
    for fname in ("pyproject.toml", "setup.cfg", "setup.py", "poetry.lock", "uv.lock"):
        if (fp := repo_path / fname).is_file():
            h.update(f"file:{fname}\n".encode("utf-8"))
            h.update(fp.read_bytes()[:65536])
    return h.hexdigest()[:10]


def detect_repo_execution_spec(repo_path: Path) -> dict[str, Any]:
    """Detect repository-specific Python import paths & testpaths without package shadowing."""
    repo_path, pypaths, testpaths = Path(repo_path), [], []

    def _add(lst: list[str], val: str) -> None:
        if (v := val.strip().strip("/") or ".") not in lst:
            lst.append(v)

    if (pyproj := repo_path / "pyproject.toml").is_file():
        cfg = parse_pyproject_metadata(pyproj.read_text(encoding="utf-8", errors="ignore"))[2]
        for k, dst in (("pythonpath", pypaths), ("testpaths", testpaths)):
            for item in cfg.get(k, []):
                _add(dst, item)
    for ini_name in ("pytest.ini", "setup.cfg", "tox.ini"):
        vals = _read_ini_values(repo_path / ini_name, ("pytest", "tool:pytest"), ("pythonpath", "testpaths"))
        for k, dst in (("pythonpath", pypaths), ("testpaths", testpaths)):
            for raw in vals[k]:
                for tok in re.split(r"[\s,]+", raw.strip()):
                    if tok:
                        _add(dst, tok)

    _is_pkg = lambda rel: rel not in ("", ".") and (repo_path / rel / "__init__.py").is_file()
    pypaths = [p for p in pypaths if not _is_pkg(p)]
    for cand in ("src", "lib", ".", "utest", "tests", "test", *testpaths):
        if cand == "." or ((repo_path / cand).is_dir() and not _is_pkg(cand)):
            _add(pypaths, cand)
    return {"pythonpath_rel": pypaths, "testpaths": testpaths}


def resolve_base_env_packages(base_env_profile: str = "minimal") -> list[str]:
    if base_env_profile not in BASE_ENV_PROFILES:
        raise ValueError(f"Unknown base_env_profile={base_env_profile!r}; expected {sorted(BASE_ENV_PROFILES)}")
    return list(BASE_ENV_PROFILES[base_env_profile])


def render_repo_dockerfile(
    *,
    base_runner_image: str,
    python_bin: str = "/opt/eval/bin/python3",
    use_wheelhouse: bool = False,
    use_buildkit_cache: bool = False,
    use_uv_cache_context: bool = False,
) -> str:
    """Render a zero-pollution Dockerfile for per-repo test environment building."""
    pip_bin = str(PurePosixPath(python_bin).with_name("pip"))
    if use_buildkit_cache and use_uv_cache_context:
        cm, uv_env = "--mount=type=cache,target=/root/.cache/pip --mount=type=bind,from=uv_cache,source=.,target=/tmp/host_uv_cache,ro ", "UV_CACHE_DIR=/tmp/host_uv_cache UV_LINK_MODE=copy "
    elif use_buildkit_cache:
        cm, uv_env = "--mount=type=cache,target=/root/.cache/pip --mount=type=cache,target=/root/.cache/uv ", ""
    else:
        cm, uv_env = "", ""
    wh_copy, wh_flag, wh_clean = (
        "COPY wheelhouse /tmp/wheelhouse\n",
        "--find-links /tmp/wheelhouse ",
        " /tmp/wheelhouse",
    ) if use_wheelhouse else ("", "", "")
    inst = f'if command -v uv >/dev/null 2>&1; then {uv_env}uv pip install --python "{python_bin}" {wh_flag}"$@"; else "{pip_bin}" install --no-cache-dir {wh_flag}"$@"; fi'
    return (
        f"FROM {base_runner_image}\nUSER root\n"
        f'RUN {cm}"{pip_bin}" install --no-cache-dir --upgrade pip wheel setuptools hatchling flit-core poetry-core pdm-backend 2>/dev/null || true\n'
        f"{wh_copy}COPY test_deps.txt /tmp/test_deps.txt\n"
        f"""RUN {cm}sh -c 'inst() {{ {inst}; }}; inst -r /tmp/test_deps.txt || (while read -r pkg; do [ -n "$pkg" ] && inst "$pkg" || true; done < /tmp/test_deps.txt)'\n"""
        f"COPY repo /tmp/repo_deps\n"
        f"""RUN {cm}sh -c 'inst() {{ {inst}; }}; inst /tmp/repo_deps' \\\n"""
        f"""    && "{python_bin}" -c "import importlib.metadata as im, pathlib, re; p=pathlib.Path('/tmp/repo_deps/pyproject.toml'); m=re.search(r'(?m)^\\s*name\\s*=\\s*[\\x27\\x22]([A-Za-z0-9_.-]+)[\\x27\\x22]', p.read_text(encoding='utf-8', errors='ignore')) if p.exists() else None; name=m.group(1) if m else ''; dist=im.distribution(name) if name else None; [pathlib.Path(dist.locate_file(f)).unlink(missing_ok=True) for f in (dist.files or []) if not f.parts[0].endswith('.dist-info') and not str(f).startswith('..') and pathlib.Path(dist.locate_file(f)).is_file()]" 2>/dev/null || true \\\n"""
        f"    && rm -rf /tmp/repo_deps /tmp/test_deps.txt{wh_clean}\nUSER runner\n"
    )
