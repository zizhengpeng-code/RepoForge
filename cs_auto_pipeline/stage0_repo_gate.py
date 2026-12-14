#!/usr/bin/env python3
"""Stage 0: Automated 4-Hard-Gate Repo Screening (Exclusion, Clone, License Audit, >.300 .py)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from config import (
    DEFAULT_CANDIDATE_REPOS,
    HISTORICAL_EXCLUDED_NAMES,
    SWEBENCH_12,
    safe_slug,
    utc_now,
    write_json,
)

PERMISSIVE_PATTERNS = [
    ("MIT", re.compile(r"\bMIT License\b|Permission is hereby granted, free of charge", re.I)),
    ("Apache-2.0", re.compile(r"Apache License\s*,?\s*Version 2\.0", re.I)),
    ("BSD-3-Clause", re.compile(r"Redistribution and use in source and binary forms.*Neither the name", re.I | re.S)),
    ("BSD-2-Clause", re.compile(r"Redistribution and use in source and binary forms", re.I)),
]

FORBIDDEN_LICENSE_FILE_PATTERNS = [
    ("GPL/LGPL/AGPL", re.compile(r"GNU (?:GENERAL|LESSER GENERAL|AFFERO GENERAL) PUBLIC LICENSE", re.I)),
    ("PSF-2.0", re.compile(r"PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2", re.I)),
    ("OFL-1.1", re.compile(r"SIL OPEN FONT LICENSE", re.I)),
    ("MPL-2.0", re.compile(r"Mozilla Public License Version 2\.0", re.I)),
]

JVM_BRIDGE_PKGS = {
    "pyspark", "py4j", "jpype", "jpype1", "jaydebeapi", "pyjnius", "jnius", "scyjava",
}

EXTERNAL_DB_TEST_PLUGINS = {
    "testcontainers", "pytest-docker", "pytest-postgresql", "pytest-mysql",
    "pytest-mongodb", "pytest-elasticsearch", "pytest-kafka", "pytest-cassandra",
    "pytest-redis", "pytest-services",
}

EXTERNAL_DB_CORE_DRIVERS = {
    "psycopg", "psycopg2", "psycopg2-binary", "asyncpg", "pymysql", "mysqlclient",
    "mysql-connector-python", "pymongo", "motor", "cassandra-driver", "neo4j",
    "elasticsearch", "opensearch-py", "kafka-python", "confluent-kafka",
    "clickhouse-driver", "clickhouse-connect",
}

LIVE_NET_CALL_RE = re.compile(
    r"(?:requests\.(?:get|post|head)|urllib\.request\.urlopen|httpx\.(?:get|post|Client))\s*\(\s*['\"]https?://(?!localhost|127\.0\.0\.1|0\.0\.0\.0|example\.com)",
    re.I,
)
LOCAL_MOCK_NET_RE = re.compile(
    r"\b(responses|respx|vcr|betamax|httpretty|pytest_httpserver|httpserver|aioresponses|monkeypatch|unittest\.mock|MagicMock|patch)\b",
    re.I,
)
IN_MEMORY_SQLITE_RE = re.compile(r"\b(sqlite|aiosqlite|:memory:|sqlite3)\b", re.I)


def _extract_declared_dep_names(repo_dir: Path) -> tuple[set[str], set[str]]:
    """Return (core_required_deps, test_deps) normalized to lowercase package names."""
    core_deps: set[str] = set()
    test_deps: set[str] = set()

    def _norm(spec: str) -> str:
        s = spec.split(";")[0].strip()
        return re.split(r"[\s\[<>=!~@]", s, maxsplit=1)[0].strip().lower()

    pyproj = repo_dir / "pyproject.toml"
    if pyproj.exists():
        raw_toml = pyproj.read_text(encoding="utf-8", errors="ignore")
        data = None
        for mod_name in ("tomllib", "tomli"):
            try:
                toml_mod = __import__(mod_name)
                data = toml_mod.loads(raw_toml)
                break
            except Exception:
                continue
        if isinstance(data, dict):
            for item in data.get("project", {}).get("dependencies", []) or []:
                if isinstance(item, str) and _norm(item):
                    core_deps.add(_norm(item))
            poetry_deps = data.get("tool", {}).get("poetry", {}).get("dependencies", {}) or {}
            if isinstance(poetry_deps, dict):
                for k, v in poetry_deps.items():
                    if k.lower() == "python":
                        continue
                    if isinstance(v, dict) and v.get("optional"):
                        continue
                    core_deps.add(k.lower())
            for grp in ("test", "tests", "testing"):
                for item in data.get("dependency-groups", {}).get(grp, []) or []:
                    if isinstance(item, str) and _norm(item):
                        test_deps.add(_norm(item))
                for item in data.get("project", {}).get("optional-dependencies", {}).get(grp, []) or []:
                    if isinstance(item, str) and _norm(item):
                        test_deps.add(_norm(item))
                p_grp = data.get("tool", {}).get("poetry", {}).get("group", {}).get(grp, {}).get("dependencies", {}) or {}
                if isinstance(p_grp, dict):
                    test_deps.update(k.lower() for k in p_grp)
        else:
            # Stdlib fallback for Python <3.11 without tomllib/tomli
            sec = ""
            buf_key = None
            buf_lines: list[str] = []

            def _unquoted(s: str) -> str:
                return re.sub(r"'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"", "", s)

            def _flush_buf():
                nonlocal buf_key, buf_lines
                if not buf_key:
                    return
                joined = " ".join(buf_lines)
                items = re.findall(r"""['"]([^'"]+)['"]""", joined)
                for it in items:
                    n = _norm(it)
                    if not n:
                        continue
                    if sec == "project" and buf_key == "dependencies":
                        core_deps.add(n)
                    elif sec in ("dependency-groups", "project.optional-dependencies") and buf_key in ("test", "tests", "testing"):
                        test_deps.add(n)
                buf_key = None
                buf_lines = []

            for raw_ln in raw_toml.splitlines():
                ln = raw_ln.split("#", 1)[0].strip()
                if not ln:
                    continue
                m_sec = re.match(r"^\[([^\]]+)\]$", ln)
                if m_sec and not buf_key:
                    _flush_buf()
                    sec = m_sec.group(1).strip().strip('"').strip("'")
                    continue
                if buf_key:
                    buf_lines.append(ln)
                    if "]" in _unquoted(ln):
                        _flush_buf()
                    continue
                m_kv = re.match(r"^([A-Za-z0-9_.-]+)\s*=\s*(.+)$", ln)
                if not m_kv:
                    continue
                k_name, v_part = m_kv.group(1).strip(), m_kv.group(2).strip()
                if v_part.startswith("["):
                    buf_key = k_name
                    buf_lines = [v_part]
                    if "]" in _unquoted(v_part):
                        _flush_buf()
                elif sec == "tool.poetry.dependencies" and k_name.lower() != "python" and "optional = true" not in v_part.lower():
                    core_deps.add(k_name.lower())
                elif sec in ("tool.poetry.group.test.dependencies", "tool.poetry.group.tests.dependencies", "tool.poetry.group.testing.dependencies"):
                    test_deps.add(k_name.lower())
            _flush_buf()

    for req_name in ("requirements-test.txt", "requirements_test.txt", "test-requirements.txt"):
        rp = repo_dir / req_name
        if rp.exists():
            for ln in rp.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.split("#", 1)[0].strip()
                if s and not s.startswith("-"):
                    n = _norm(s)
                    if n:
                        test_deps.add(n)

    return core_deps, test_deps


def audit_external_runtime_requirements(repo_dir: Path) -> tuple[bool, str | None, dict]:
    """Stage 0 static pre-filter rejecting repositories whose core runtime or test suite
    depends on external DB servers, Java/JVM runtime, or mandatory live-network endpoints."""
    core_deps, test_deps = _extract_declared_dep_names(repo_dir)
    info = {
        "jvm_hits": [],
        "external_db_hits": [],
        "live_network_hits": [],
    }

    # 1. Java / JVM runtime check
    jvm_dep_hits = sorted((core_deps | test_deps) & JVM_BRIDGE_PKGS)
    if jvm_dep_hits:
        info["jvm_hits"].extend(f"dep:{d}" for d in jvm_dep_hits)
    jvm_build_files = [fn for fn in ("pom.xml", "build.gradle", "build.gradle.kts") if (repo_dir / fn).exists()]
    jar_files = [
        str(p.relative_to(repo_dir))
        for p in repo_dir.rglob("*.jar")
        if ".git" not in p.parts and not any(seg in {"docs", "doc", "examples"} for seg in p.relative_to(repo_dir).parts)
    ][:3]
    if jvm_build_files:
        info["jvm_hits"].extend(f"build:{fn}" for fn in jvm_build_files)
    if jar_files:
        info["jvm_hits"].extend(f"jar:{jf}" for jf in jar_files)
    if info["jvm_hits"]:
        return False, f"external_runtime_java_jvm:{','.join(info['jvm_hits'][:3])}", info

    # Gather top-level test conftest files (bounded for speed)
    conftests = sorted(
        p
        for p in repo_dir.rglob("conftest.py")
        if ".git" not in p.parts and len(p.relative_to(repo_dir).parts) <= 3
    )[:6]
    conftest_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore")[:12000] for p in conftests)
    has_sqlite_fallback = bool(IN_MEMORY_SQLITE_RE.search(conftest_text) or ("aiosqlite" in (core_deps | test_deps)))

    # 2. External DB / service broker check
    hard_db_core = sorted(core_deps & EXTERNAL_DB_CORE_DRIVERS)
    if hard_db_core:
        info["external_db_hits"].extend(f"core_dep:{d}" for d in hard_db_core)
    hard_db_test_plugins = sorted(test_deps & EXTERNAL_DB_TEST_PLUGINS)
    if hard_db_test_plugins and not has_sqlite_fallback:
        info["external_db_hits"].extend(f"test_plugin:{d}" for d in hard_db_test_plugins)
    # Check conftest directly importing testcontainers / pytest_docker or unconditionally connecting to external DB
    if re.search(r"\b(?:from|import)\s+(?:testcontainers|pytest_docker|pytest_postgresql|pytest_mysql|pytest_mongodb)\b", conftest_text):
        info["external_db_hits"].append("conftest:external_db_container_fixture")
    if (
        re.search(r"\b(?:psycopg2?|asyncpg|pymysql|MySQLdb|pymongo|redis|elasticsearch|cassandra|neo4j)\.(?:connect|MongoClient|Redis|StrictRedis|Elasticsearch|GraphDatabase)\s*\(", conftest_text)
        and not has_sqlite_fallback
    ):
        info["external_db_hits"].append("conftest:live_db_client_connect")
    if info["external_db_hits"]:
        return False, f"external_runtime_db:{','.join(info['external_db_hits'][:3])}", info

    # 3. Mandatory live-network test check
    if conftest_text and LIVE_NET_CALL_RE.search(conftest_text) and not LOCAL_MOCK_NET_RE.search(conftest_text):
        info["live_network_hits"].append("conftest:unmocked_live_http_call")
    # Also check root pytest config forcing live network or requiring online credentials in conftest
    if re.search(r"os\.environ\[\s*['\"](?:OPENAI_API_KEY|ANTHROPIC_API_KEY|AWS_ACCESS_KEY_ID|GITHUB_TOKEN|STRIPE_API_KEY|LIVE_API_KEY)['\"]\s*\]", conftest_text):
        info["live_network_hits"].append("conftest:mandatory_live_api_key")
    if info["live_network_hits"]:
        return False, f"external_runtime_network:{','.join(info['live_network_hits'][:3])}", info

    return True, None, info


def is_test_py(rel: Path) -> bool:
    parts = {p.lower() for p in rel.parts}
    name = rel.name.lower()
    return (
        bool(parts & {"tests", "test", "testing", "test cases", "test_cases"})
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name in {"conftest.py", "tests.py"}
    )


def detect_root_license(repo_dir: Path) -> tuple[str | None, str | None]:
    candidates = []
    for p in sorted(repo_dir.iterdir()):
        if p.is_file() and re.match(r"^(?:LICENSE|COPYING)(?:\.[A-Za-z0-9_-]+)?$", p.name, re.I):
            candidates.append(p)
    for p in candidates:
        txt = p.read_text(encoding="utf-8", errors="ignore")[:12000]
        for label, pat in FORBIDDEN_LICENSE_FILE_PATTERNS:
            if pat.search(txt):
                return f"FORBIDDEN:{label}", p.name
        for label, pat in PERMISSIVE_PATTERNS:
            if pat.search(txt):
                return label, p.name
    # Fallback: pyproject.toml license classifier
    pyproj = repo_dir / "pyproject.toml"
    if pyproj.exists():
        txt = pyproj.read_text(encoding="utf-8", errors="ignore")
        for label, pat in [
            ("MIT", re.compile(r"License :: OSI Approved :: MIT License|license\s*=\s*['\"]MIT['\"]", re.I)),
            ("Apache-2.0", re.compile(r"Apache Software License|Apache-2\.0", re.I)),
            ("BSD", re.compile(r"BSD License|BSD-[23]-Clause", re.I)),
        ]:
            if pat.search(txt):
                return label, "pyproject.toml"
    return None, None


def scan_tree_for_forbidden_licenses(repo_dir: Path) -> list[dict]:
    hits = []
    for p in repo_dir.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        lname = p.name.lower()
        if not (
            re.search(r"(?:^|[_.-])(license|copying)(?:[_.-]|$)", lname)
            and p.suffix.lower() in {"", ".txt", ".md", ".rst", ".python", ".ofl", ".gpl"}
        ):
            continue
        # Skip documentation pages or test fixtures explaining licenses
        rel_str = str(p.relative_to(repo_dir))
        if any(seg in {"docs", "doc", "test", "tests", "test cases", "test_cases"} for seg in p.relative_to(repo_dir).parts):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:16000]
        for label, pat in FORBIDDEN_LICENSE_FILE_PATTERNS:
            if pat.search(txt):
                hits.append({"file": rel_str, "matched": label})
                break
    return hits


def github_clone_command(url, dest, depth):
    # Per-command and GitHub-only; automatically inherits HTTPS_PROXY if CS_GITHUB_PROXY is unset.
    proxy = os.environ.get('CS_GITHUB_PROXY')
    if proxy is None:
        proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''
    cmd = ['git', '-c', 'core.longpaths=true']
    if proxy:
        cmd += ['-c', 'http.https://github.com/.proxy=' + proxy]
    return cmd + ['clone', '--depth', str(depth), '--single-branch', '--no-tags', url, str(dest)]


def resolve_repo_clone_url(slug: str) -> str:
    """Resolve `owner/repo` to GitHub HTTPS URL, or pass through full URL / local git path."""
    s = slug.strip()
    if s.startswith(("https://", "http://", "ssh://", "git@", "file://")) or Path(s).exists():
        return s
    git_host = (os.environ.get("CS_GIT_HOST") or "https://github.com").rstrip("/")
    return f"{git_host}/{s}.git"


def screen_repo(
    slug: str,
    repos_root: Path,
    depth: int = 350,
    min_py: int = 300,
    *,
    excluded_repos: set[str] | None = None,
    excluded_names: set[str] | None = None,
    dedup_previous_runs: bool = True,
    require_base_smoke: bool | None = None,
) -> dict:
    t0 = time.time()
    rec = {
        "repo": slug,
        "started_at": utc_now(),
        "status": "REJECT",
        "reject_reason": None,
        "license": None,
        "license_file": None,
        "forbidden_license_hits": [],
        "total_py": 0,
        "core_py": 0,
        "head_sha": None,
        "local_path": None,
        "elapsed_sec": 0.0,
    }
    norm_slug = slug.replace("\\", "/").rstrip("/")
    name = norm_slug.split("/")[-1].removesuffix(".git").lower()
    ex_repos = SWEBENCH_12 if excluded_repos is None else {r.lower() for r in excluded_repos}
    ex_names = HISTORICAL_EXCLUDED_NAMES if excluded_names is None else {n.lower() for n in excluded_names}
    previous: set[str] = set()
    if dedup_previous_runs:
        for f in repos_root.parent.parent.glob("*/stage0_report.json"):
            if f.parent == repos_root.parent:
                continue
            try:
                rep_data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if not isinstance(rep_data, dict):
                continue
            for r in rep_data.get("repos") or []:
                if not isinstance(r, dict) or not r.get("repo"):
                    continue
                if (
                    r.get("head_sha")
                    or r.get("status") == "PASS"
                    or not str(r.get("reject_reason")).startswith(
                        ("git_clone_failed", "excluded_benchmark_or_historical_repo", "exception:TimeoutExpired")
                    )
                ) and r.get("status") != "RETRY":
                    previous.add(str(r["repo"]).lower())
    if slug.lower() in previous or norm_slug.lower() in previous or slug.lower() in ex_repos or name in ex_names:
        rec["reject_reason"] = "excluded_benchmark_or_historical_repo"
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    dest = repos_root / safe_slug(norm_slug)
    valid_clone = False
    if dest.exists() and (dest / ".git").exists():
        chk = subprocess.run(["git", "-C", str(dest), "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
        valid_clone = (chk.returncode == 0)
    if not valid_clone:
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = resolve_repo_clone_url(slug)
        clone_timeout = int(os.environ.get("CS_CLONE_TIMEOUT_SEC", "180"))
        proc = subprocess.run(
            github_clone_command(url, dest, depth),
            capture_output=True,
            text=True,
            timeout=clone_timeout,
        )
        if proc.returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            rec["status"] = "RETRY"
            rec["reject_reason"] = f"git_clone_failed: {proc.stderr.strip()[-200:]}"
            rec["elapsed_sec"] = round(time.time() - t0, 2)
            return rec

    head_sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    rec["head_sha"] = head_sha
    rec["local_path"] = str(dest)

    # Gate 1: License audit
    lic, lic_file = detect_root_license(dest)
    rec["license"] = lic
    rec["license_file"] = lic_file
    if lic_file == "pyproject.toml" or not lic or lic.startswith("FORBIDDEN:"):
        rec["reject_reason"] = f"license_rejected:{lic or 'unknown'}"
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    forb = scan_tree_for_forbidden_licenses(dest)
    rec["forbidden_license_hits"] = forb
    if forb:
        rec["reject_reason"] = f"sub_license_forbidden:{forb[0]['file']}({forb[0]['matched']})"
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    # Gate 2: Native .py file count > min_py
    total_py = 0
    core_py = 0
    for rel in subprocess.check_output(["git","-C",str(dest),"ls-files","-z","*.py"]).decode().split("\0"):
        if not rel: continue
        p=dest/rel
        if ".git" in p.parts:
            continue
        total_py += 1
        if not is_test_py(p.relative_to(dest)):
            core_py += 1
    rec["total_py"] = total_py
    rec["core_py"] = core_py
    if total_py <= min_py:
        rec["reject_reason"] = f"too_small_py_count:{total_py}<={min_py}"
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    # Gate 3: Basic Python package metadata present
    if not any((dest / fn).exists() for fn in ("pyproject.toml", "setup.py", "setup.cfg")):
        rec["reject_reason"] = "missing_python_packaging_metadata"
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    # Gate 3.5: Pre-filter repos requiring external DB services, Java/JVM runtime, or mandatory live-network tests
    ext_ok, ext_reason, ext_info = audit_external_runtime_requirements(dest)
    rec["external_runtime_audit"] = ext_info
    if not ext_ok:
        rec["reject_reason"] = ext_reason
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    # Discover core unit tests; under a clean zero-pollution `minimal` base image (which does not pre-install
    # arbitrary repo deps), defer pytest execution to Stage 1B after the repo's declared deps are installed.
    from config import BASE_ENV_PROFILE, BASE_RUNNER_IMAGE, CONTAINER_PYTHON_BIN, DOCKER_PLATFORM
    tests = sorted(
        (
            p.relative_to(dest).as_posix()
            for p in dest.rglob("*.py")
            if (p.name.startswith("test_") or p.name.endswith("_test.py"))
            and is_test_py(p.relative_to(dest))
            and not re.search("integration|network|security|vuln|exploit", p.relative_to(dest).as_posix(), re.I)
        ),
        key=lambda p: (not bool(re.search("unit|model|core|array|parser|format", p)), p),
    )[:3]
    if not tests: rec['reject_reason']='no_core_tests'; return rec
    if require_base_smoke is None:
        env_sm = (os.environ.get("CS_STAGE0_BASE_SMOKE") or "").strip().lower()
        if env_sm in ("1", "true", "yes"):
            run_smoke = True
        elif env_sm in ("0", "false", "no"):
            run_smoke = False
        else:
            run_smoke = (BASE_ENV_PROFILE != "minimal")
    else:
        run_smoke = bool(require_base_smoke)
    if run_smoke:
        cmd=['docker','run','--rm','--platform',DOCKER_PLATFORM,'--network','none','--cap-drop','ALL','--security-opt','no-new-privileges','-v',f'{dest.resolve()}:/repo:ro','-w','/repo','-e','PYTHONPATH=/repo/src:/repo:/repo/utest:/repo/tests','--entrypoint',CONTAINER_PYTHON_BIN,BASE_RUNNER_IMAGE,'-m','pytest','--disable-socket','-o','addopts=','-o','filterwarnings=default','-W','ignore','-p','no:cacheprovider','-q',*tests]
        start=time.monotonic(); pr=subprocess.run(cmd,timeout=60,capture_output=True,text=True); rec['core_probe']={'files':tests,'rc':pr.returncode,'seconds':round(time.monotonic()-start,2),'tail':(pr.stdout+pr.stderr)[-800:]}
        if pr.returncode or not re.search(r'\b[1-9]\d* passed',pr.stdout): rec['reject_reason']='offline_core_probe_failed';return rec
    else:
        rec['core_probe']={'files':tests,'deferred_to_stage1b':True,'reason':'clean_minimal_base_image'}
    rec["status"] = "PASS"
    rec["elapsed_sec"] = round(time.time() - t0, 2)
    return rec


def run_stage0(
    run_dir: Path,
    repos: list[str],
    depth: int = 250,
    min_py: int = 300,
    *,
    excluded_repos: set[str] | None = None,
    excluded_names: set[str] | None = None,
    dedup_previous_runs: bool = True,
    require_base_smoke: bool | None = None,
) -> dict:
    repos_root = run_dir / "repos"
    print(f"[STAGE0] Screening {len(repos)} repos in parallel (depth={depth})...", flush=True)

    def _one(slug: str) -> dict:
        try:
            r = screen_repo(
                slug,
                repos_root,
                depth=depth,
                min_py=min_py,
                excluded_repos=excluded_repos,
                excluded_names=excluded_names,
                dedup_previous_runs=dedup_previous_runs,
                require_base_smoke=require_base_smoke,
            )
        except Exception as exc:
            r = {"repo": slug, "status": "REJECT", "reject_reason": f"exception:{type(exc).__name__}:{exc}"}
        print(
            f"  [STAGE0] {slug} -> {r['status']} | lic={r.get('license')} | py={r.get('total_py')}/{r.get('core_py')} "
            f"| reason={r.get('reject_reason')} ({r.get('elapsed_sec', 0)}s)",
            flush=True,
        )
        return r

    with cf.ThreadPoolExecutor(max_workers=min(3, max(1, len(repos)))) as ex:
        results = list(ex.map(_one, repos))
    summary = {
        "stage": "stage0_repo_gate",
        "generated_at": utc_now(),
        "input_count": len(repos),
        "passed_count": sum(1 for r in results if r["status"] == "PASS"),
        "rejected_count": sum(1 for r in results if r["status"] == "REJECT"),
        "retry_count": sum(r["status"] == "RETRY" for r in results),
        "repos": results,
    }
    write_json(run_dir / "stage0_report.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repos", nargs="+", default=DEFAULT_CANDIDATE_REPOS)
    ap.add_argument("--depth", type=int, default=350)
    ap.add_argument("--min-py", type=int, default=300)
    ap.add_argument("--allow-reused-repos", action="store_true", help="Do not reject repos seen in previous runs/")
    a = ap.parse_args()
    run_stage0(Path(a.run_dir), a.repos, depth=a.depth, min_py=a.min_py, dedup_previous_runs=not a.allow_reused_repos)


if __name__ == "__main__":
    main()
