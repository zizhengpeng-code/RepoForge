#!/usr/bin/env python3
"""Stage 0: Automated 4-Hard-Gate Repo Screening (Exclusion, Clone, License Audit, Size & Runtime)."""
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

import config
from config import DEFAULT_CANDIDATE_REPOS, HISTORICAL_EXCLUDED_NAMES, SWEBENCH_12, safe_slug, utc_now, write_json
from env_deps import extract_declared_dep_names
from rules_registry import (
    DOCKER_SECURITY_FLAGS,
    NON_CODE_DIR_NAMES,
    PYTEST_SAFE_FLAGS,
    STAGE0_DEFAULT_MIN_PY,
    get_stage0_min_py,
    is_test_path,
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
_PYPROJECT_FORBIDDEN_LIC_RE = re.compile(
    r"GNU (?:General|Lesser General|Affero General) Public License|\b(?:A?L?GPL(?:v[23])?|MPL-2\.0)\b",
    re.I,
)
_PYPROJECT_PERMISSIVE_PATS = [
    ("MIT", re.compile(r"License :: OSI Approved :: MIT License|license\s*=\s*['\"]MIT['\"]", re.I)),
    ("Apache-2.0", re.compile(r"Apache Software License|Apache-2\.0", re.I)),
    ("BSD", re.compile(r"BSD License|BSD-[23]-Clause", re.I)),
]
JVM_BRIDGE_PKGS = {"pyspark", "py4j", "jpype", "jpype1", "jaydebeapi", "pyjnius", "jnius", "scyjava"}
EXTERNAL_DB_TEST_PLUGINS = {
    "testcontainers", "pytest-docker", "pytest-postgresql", "pytest-mysql", "pytest-mongodb",
    "pytest-elasticsearch", "pytest-kafka", "pytest-cassandra", "pytest-redis", "pytest-services",
}
EXTERNAL_DB_CORE_DRIVERS = {
    "psycopg", "psycopg2", "psycopg2-binary", "asyncpg", "pymysql", "mysqlclient", "mysql-connector-python",
    "pymongo", "motor", "cassandra-driver", "neo4j", "elasticsearch", "opensearch-py",
    "kafka-python", "confluent-kafka", "clickhouse-driver", "clickhouse-connect",
}
LIVE_NET_CALL_RE = re.compile(
    r"(?:requests\.(?:get|post|head)|urllib\.request\.urlopen|httpx\.(?:get|post|Client))\s*\(\s*['\"]https?://(?!localhost|127\.0\.0\.1|0\.0\.0\.0|example\.com)", re.I
)
LOCAL_MOCK_NET_RE = re.compile(
    r"\b(responses|respx|vcr|betamax|httpretty|pytest_httpserver|httpserver|aioresponses|monkeypatch|unittest\.mock|MagicMock|patch)\b", re.I
)
IN_MEMORY_SQLITE_RE = re.compile(r"\b(sqlite|aiosqlite|:memory:|sqlite3)\b", re.I)

_extract_declared_dep_names = extract_declared_dep_names
is_test_py = is_test_path


def audit_external_runtime_requirements(repo_dir: Path) -> tuple[bool, str | None, dict]:
    """Reject repos whose core runtime or tests require external DBs, JVM, or live network."""
    core_deps, test_deps = _extract_declared_dep_names(repo_dir)
    info: dict[str, list[str]] = {"jvm_hits": [], "external_db_hits": [], "live_network_hits": []}

    info["jvm_hits"] = (
        [f"dep:{d}" for d in sorted((core_deps | test_deps) & JVM_BRIDGE_PKGS)]
        + [f"build:{fn}" for fn in ("pom.xml", "build.gradle", "build.gradle.kts") if (repo_dir / fn).exists()]
        + [f"jar:{p.relative_to(repo_dir)}" for p in repo_dir.rglob("*.jar") if ".git" not in p.parts and not (set(p.relative_to(repo_dir).parts) & {
            "docs",
            "doc",
            "examples",
        })][:3]
    )
    if info["jvm_hits"]:
        return False, f"external_runtime_java_jvm:{','.join(info['jvm_hits'][:3])}", info

    conftests = sorted(p for p in repo_dir.rglob("conftest.py") if ".git" not in p.parts and len(p.relative_to(repo_dir).parts) <= 3)[:6]
    cf_txt = "\n".join(p.read_text(encoding="utf-8", errors="ignore")[:12000] for p in conftests)
    has_sqlite = bool(IN_MEMORY_SQLITE_RE.search(cf_txt) or "aiosqlite" in (core_deps | test_deps))

    db_hits = [f"core_dep:{d}" for d in sorted(core_deps & EXTERNAL_DB_CORE_DRIVERS)]
    if not has_sqlite:
        db_hits.extend(f"test_plugin:{d}" for d in sorted(test_deps & EXTERNAL_DB_TEST_PLUGINS))
    if re.search(r"\b(?:from|import)\s+(?:testcontainers|pytest_docker|pytest_postgresql|pytest_mysql|pytest_mongodb)\b", cf_txt):
        db_hits.append("conftest:external_db_container_fixture")
    if not has_sqlite and re.search(
        r"\b(?:psycopg2?|asyncpg|pymysql|MySQLdb|pymongo|redis|elasticsearch|cassandra|neo4j)\.(?:connect|MongoClient|Redis|StrictRedis|Elasticsearch|GraphDatabase)\s*\(",
        cf_txt,
    ):
        db_hits.append("conftest:live_db_client_connect")
    info["external_db_hits"] = db_hits
    if db_hits:
        return False, f"external_runtime_db:{','.join(db_hits[:3])}", info

    net_hits = []
    if cf_txt and LIVE_NET_CALL_RE.search(cf_txt) and not LOCAL_MOCK_NET_RE.search(cf_txt):
        net_hits.append("conftest:unmocked_live_http_call")
    if re.search(
        r"os\.environ\[\s*['\"](?:OPENAI_API_KEY|ANTHROPIC_API_KEY|AWS_ACCESS_KEY_ID|GITHUB_TOKEN|STRIPE_API_KEY|LIVE_API_KEY)['\"]\s*\]",
        cf_txt,
    ):
        net_hits.append("conftest:mandatory_live_api_key")
    info["live_network_hits"] = net_hits
    if net_hits:
        return False, f"external_runtime_network:{','.join(net_hits[:3])}", info
    return True, None, info


def detect_root_license(repo_dir: Path) -> tuple[str | None, str | None]:
    for p in sorted(repo_dir.iterdir()):
        if not (p.is_file() and re.match(r"^(?:LICENSE|COPYING)(?:\.[A-Za-z0-9_-]+)?$", p.name, re.I)):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:12000]
        for label, pat in FORBIDDEN_LICENSE_FILE_PATTERNS:
            if pat.search(txt):
                return f"FORBIDDEN:{label}", p.name
        for label, pat in PERMISSIVE_PATTERNS:
            if pat.search(txt):
                return label, p.name
    if (pyproj := repo_dir / "pyproject.toml").exists():
        txt = pyproj.read_text(encoding="utf-8", errors="ignore")
        if _PYPROJECT_FORBIDDEN_LIC_RE.search(txt):
            return "FORBIDDEN:pyproject_copyleft", "pyproject.toml"
        for label, pat in _PYPROJECT_PERMISSIVE_PATS:
            if pat.search(txt):
                return label, "pyproject.toml"
    return None, None


def scan_tree_for_forbidden_licenses(repo_dir: Path) -> list[dict]:
    hits = []
    for p in repo_dir.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        if not (re.search(r"(?:^|[_.-])(license|copying)(?:[_.-]|$)", p.name.lower()) and p.suffix.lower() in {
            "",
            ".txt",
            ".md",
            ".rst",
            ".python",
            ".ofl",
            ".gpl",
        }):
            continue
        rel = p.relative_to(repo_dir)
        if set(rel.parts) & {"docs", "doc", "test", "tests", "test cases", "test_cases"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")[:16000]
        for label, pat in FORBIDDEN_LICENSE_FILE_PATTERNS:
            if pat.search(txt):
                hits.append({"file": str(rel), "matched": label})
                break
    return hits


def github_clone_command(url: str, dest: Path, depth: int) -> list[str]:
    proxy = os.environ.get("CS_GITHUB_PROXY")
    if proxy is None:
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    cmd = ["git", "-c", "core.longpaths=true"] + (["-c", f"http.https://github.com/.proxy={proxy}"] if proxy else [])
    return cmd + ["clone", "--depth", str(depth), "--single-branch", "--no-tags", url, str(dest)]


def resolve_repo_clone_url(slug: str) -> str:
    """Resolve `owner/repo` to GitHub HTTPS URL, or pass through full URL / local git path."""
    s = slug.strip()
    if s.startswith(("https://", "http://", "ssh://", "git@", "file://")) or Path(s).exists():
        return s
    return f"{(os.environ.get('CS_GIT_HOST') or 'https://github.com').rstrip('/')}/{s}.git"


def _env_flag(*names: str) -> bool | None:
    for name in names:
        raw = (os.environ.get(name) or "").strip().lower()
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
    return None


def _resolve_exclusions(
    excluded_repos: set[str] | None,
    excluded_names: set[str] | None,
    *,
    exclude_benchmark_repos: bool | None = None,
) -> tuple[set[str], set[str]]:
    """Resolve Stage 0 repository exclusion sets (opt-in benchmark blacklist by default).

    By default, RepoToTask allows any Python repository without silently blacklisting
    SWE-bench or historical repositories. Benchmark contamination exclusions activate
    only when `exclude_benchmark_repos=True` (for example in `code_sense*` profiles or
    via `--exclude-benchmark-repos` / `REPOTOTASK_EXCLUDE_BENCHMARK_REPOS=1`), or when
    explicitly configured via `REPOTOTASK_EXCLUDED_REPOS` / `REPOTOTASK_EXCLUDED_NAMES`
    or `runtime.json`.
    """
    allow_hist = _env_flag("REPOTOTASK_ALLOW_HISTORICAL_REPOS", "REPOFORGE_ALLOW_HISTORICAL_REPOS") is True
    eff_exclude_bench = (
        bool(exclude_benchmark_repos)
        if exclude_benchmark_repos is not None
        else (_env_flag("REPOTOTASK_EXCLUDE_BENCHMARK_REPOS", "REPOFORGE_EXCLUDE_BENCHMARK_REPOS") is True)
    )
    if allow_hist:
        def_r, def_n = set(), set()
    else:
        rt = getattr(config, "RUNTIME_CONFIG", {}) or {}
        if isinstance(rt.get("excluded_repos"), list):
            def_r = {str(r).lower() for r in rt["excluded_repos"]}
        else:
            def_r = set(SWEBENCH_12) if eff_exclude_bench else set()
        if isinstance(rt.get("excluded_names"), list):
            def_n = {str(n).lower() for n in rt["excluded_names"]}
        else:
            def_n = set(HISTORICAL_EXCLUDED_NAMES) if eff_exclude_bench else set()
    env_excl_r = os.environ.get("REPOTOTASK_EXCLUDED_REPOS")
    if env_excl_r is None:
        env_excl_r = os.environ.get("REPOFORGE_EXCLUDED_REPOS")
    if env_excl_r is not None and excluded_repos is None:
        def_r = {x.strip().lower() for x in env_excl_r.split(",") if x.strip()}
    env_excl_n = os.environ.get("REPOTOTASK_EXCLUDED_NAMES")
    if env_excl_n is None:
        env_excl_n = os.environ.get("REPOFORGE_EXCLUDED_NAMES")
    if env_excl_n is not None and excluded_names is None:
        def_n = {x.strip().lower() for x in env_excl_n.split(",") if x.strip()}
    return (
        def_r if excluded_repos is None else {r.lower() for r in excluded_repos},
        def_n if excluded_names is None else {n.lower() for n in excluded_names},
    )


def _resolve_skip_license_audit(skip_license_audit: bool | None) -> bool:
    if skip_license_audit is not None:
        return bool(skip_license_audit)
    return _env_flag("REPOTOTASK_SKIP_LICENSE_AUDIT", "REPOFORGE_SKIP_LICENSE_AUDIT") is True


def _previous_run_repos(repos_root: Path) -> set[str]:
    prev: set[str] = set()
    runs_parent = repos_root.parent.parent
    try:
        children = list(runs_parent.iterdir()) if runs_parent.is_dir() else []
    except OSError:
        return prev
    for child in children:
        if child == repos_root.parent:
            continue
        f = child / "stage0_report.json"
        try:
            if not f.is_file():
                continue
            rep_data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        for r in (rep_data.get("repos") or []) if isinstance(rep_data, dict) else []:
            if isinstance(r, dict) and r.get("repo") and r.get("status") != "RETRY":
                if r.get("head_sha") or r.get("status") == "PASS" or not str(r.get("reject_reason")).startswith((
                    "git_clone_failed",
                    "excluded_benchmark_or_historical_repo",
                    "exception:TimeoutExpired",
                )):
                    prev.add(str(r["repo"]).lower())
    return prev


def _is_core_probe_test(rel: Path) -> bool:
    """Return True for non-example, non-integration test modules suitable for Stage 0 smoke probes."""
    dir_parts = {seg.lower() for seg in rel.parts[:-1]}
    if ".git" in dir_parts or (dir_parts & NON_CODE_DIR_NAMES):
        return False
    return (
        (rel.name.startswith("test_") or rel.name.endswith("_test.py"))
        and is_test_path(rel)
        and not re.search("integration|network|security|vuln|exploit", rel.as_posix(), re.I)
    )


def screen_repo(
    slug: str,
    repos_root: Path,
    depth: int = 350,
    min_py: int | None = None,
    *,
    excluded_repos: set[str] | None = None,
    excluded_names: set[str] | None = None,
    exclude_benchmark_repos: bool | None = None,
    skip_license_audit: bool | None = None,
    dedup_previous_runs: bool = True,
    require_base_smoke: bool | None = None,
) -> dict:
    t0, eff_min_py = time.time(), (get_stage0_min_py() if min_py is None else int(min_py))
    rec: dict = {
        "repo": slug,
        "started_at": utc_now(),
        "status": "REJECT",
        "reject_reason": None,
        "license": None,
        "license_file": None,
        "license_audit_skipped": False,
        "forbidden_license_hits": [],
        "total_py": 0,
        "core_py": 0,
        "head_sha": None,
        "local_path": None,
        "elapsed_sec": 0.0,
    }

    def _done(reason: str | None = None, status: str = "REJECT") -> dict:
        rec.update(status=status, reject_reason=reason, elapsed_sec=round(time.time() - t0, 2))
        return rec

    norm_slug = slug.replace("\\", "/").rstrip("/")
    name = norm_slug.split("/")[-1].removesuffix(".git").lower()
    ex_repos, ex_names = _resolve_exclusions(
        excluded_repos,
        excluded_names,
        exclude_benchmark_repos=exclude_benchmark_repos,
    )
    prev = _previous_run_repos(repos_root) if dedup_previous_runs else set()
    if slug.lower() in prev or norm_slug.lower() in prev or slug.lower() in ex_repos or name in ex_names:
        return _done("excluded_benchmark_or_historical_repo")

    dest = repos_root / safe_slug(norm_slug)
    valid = (dest / ".git").exists() and subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    ).returncode == 0
    if not valid:
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            github_clone_command(resolve_repo_clone_url(slug), dest, depth),
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("CS_CLONE_TIMEOUT_SEC", "180")),
        )
        if proc.returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            return _done(f"git_clone_failed: {proc.stderr.strip()[-200:]}", status="RETRY")

    rec["head_sha"] = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    rec["local_path"] = str(dest)

    # Gate 1: License audit (D-15: honors permissive pyproject.toml metadata; skippable for private repos)
    rec["license"], rec["license_file"] = detect_root_license(dest)
    if _resolve_skip_license_audit(skip_license_audit):
        rec["license_audit_skipped"] = True
        if not rec["license"]:
            rec["license"] = "skipped"
    else:
        if not rec["license"] or rec["license"].startswith("FORBIDDEN:"):
            return _done(f"license_rejected:{rec['license'] or 'unknown'}")
        rec["forbidden_license_hits"] = scan_tree_for_forbidden_licenses(dest)
        if rec["forbidden_license_hits"]:
            h0 = rec["forbidden_license_hits"][0]
            return _done(f"sub_license_forbidden:{h0['file']}({h0['matched']})")

    # Gate 2: Native .py count > eff_min_py (D-17: default 20, overrideable)
    py_rels = [r for r in subprocess.check_output([
        "git",
        "-C",
        str(dest),
        "ls-files",
        "-z",
        "*.py",
    ]).decode().split("\0") if r and ".git" not in Path(r).parts]
    rec["total_py"], rec["core_py"] = len(py_rels), sum(1 for r in py_rels if not is_test_path(r))
    if rec["total_py"] <= eff_min_py:
        return _done(f"too_small_py_count:{rec['total_py']}<={eff_min_py}")

    # Gate 3 + 3.5: Packaging metadata & external runtime audit
    if not any((dest / fn).exists() for fn in ("pyproject.toml", "setup.py", "setup.cfg")):
        return _done("missing_python_packaging_metadata")
    ext_ok, ext_reason, rec["external_runtime_audit"] = audit_external_runtime_requirements(dest)
    if not ext_ok:
        return _done(ext_reason)

    tests = sorted(
        (
            rel.as_posix()
            for p in dest.rglob("*.py")
            if _is_core_probe_test(rel := p.relative_to(dest))
        ),
        key=lambda p: (not bool(re.search("unit|model|core|array|parser|format", p)), p),
    )[:3]
    if not tests:
        return _done("no_core_tests")

    env_sm = (os.environ.get("CS_STAGE0_BASE_SMOKE") or "").strip().lower()
    run_smoke = bool(require_base_smoke) if require_base_smoke is not None else (env_sm in ("1", "true", "yes") if env_sm in (
        "1",
        "true",
        "yes",
        "0",
        "false",
        "no",
    ) else config.BASE_ENV_PROFILE != "minimal")
    if run_smoke:
        cmd = [
            "docker", "run", "--rm", "--platform", config.DOCKER_PLATFORM, *DOCKER_SECURITY_FLAGS,
            "-v", f"{dest.resolve()}:/repo:ro", "-w", "/repo",
            "-e", "PYTHONPATH=/repo/src:/repo/lib:/repo:/repo/utest:/repo/tests:/repo/test",
            "--entrypoint", config.CONTAINER_PYTHON_BIN, config.BASE_RUNNER_IMAGE,
            "-m", "pytest", *PYTEST_SAFE_FLAGS, "-q", *tests,
        ]
        s0 = time.monotonic()
        pr = subprocess.run(cmd, timeout=60, capture_output=True, text=True)
        rec["core_probe"] = {
            "files": tests,
            "rc": pr.returncode,
            "seconds": round(time.monotonic() - s0, 2),
            "tail": (pr.stdout + pr.stderr)[-800:],
        }
        if pr.returncode or not re.search(r"\b[1-9]\d* passed", pr.stdout):
            return _done("offline_core_probe_failed")
    else:
        rec["core_probe"] = {"files": tests, "deferred_to_stage1b": True, "reason": "clean_minimal_base_image"}
    return _done(None, status="PASS")


def run_stage0(
    run_dir: Path,
    repos: list[str],
    depth: int = 250,
    min_py: int | None = None,
    *,
    excluded_repos: set[str] | None = None,
    excluded_names: set[str] | None = None,
    exclude_benchmark_repos: bool | None = None,
    skip_license_audit: bool | None = None,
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
                exclude_benchmark_repos=exclude_benchmark_repos,
                skip_license_audit=skip_license_audit,
                dedup_previous_runs=dedup_previous_runs,
                require_base_smoke=require_base_smoke,
            )
        except Exception as exc:
            r = {"repo": slug, "status": "REJECT", "reject_reason": f"exception:{type(exc).__name__}:{exc}"}
        print(
            f"  [STAGE0] {slug} -> {r['status']} | lic={r.get('license')} | py={r.get('total_py')}/{r.get('core_py')} | reason={r.get('reject_reason')} ({r.get('elapsed_sec', 0)}s)",
            flush=True,
        )
        return r

    with cf.ThreadPoolExecutor(max_workers=min(3, max(1, len(repos)))) as ex:
        results = list(ex.map(_one, repos))
    summary = {
        "stage": "stage0_repo_gate", "generated_at": utc_now(), "input_count": len(repos),
        "passed_count": sum(r["status"] == "PASS" for r in results),
        "rejected_count": sum(r["status"] == "REJECT" for r in results),
        "retry_count": sum(r["status"] == "RETRY" for r in results),
        "repos": results,
    }
    write_json(run_dir / "stage0_report.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--repos", nargs="+", default=DEFAULT_CANDIDATE_REPOS)
    ap.add_argument("--depth", type=int, default=350)
    ap.add_argument("--min-py", type=int, default=STAGE0_DEFAULT_MIN_PY)
    ap.add_argument("--allow-reused-repos", action="store_true", help="Do not reject repos seen in previous runs/")
    ap.add_argument(
        "--exclude-benchmark-repos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exclude SWE-bench 12 and historical benchmark repositories (off by default)",
    )
    ap.add_argument(
        "--skip-license-audit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip permissive open-source license enforcement (useful for private repositories)",
    )
    a = ap.parse_args()
    run_stage0(
        Path(a.run_dir),
        a.repos,
        depth=a.depth,
        min_py=a.min_py,
        exclude_benchmark_repos=a.exclude_benchmark_repos,
        skip_license_audit=a.skip_license_audit,
        dedup_previous_runs=not a.allow_reused_repos,
    )


if __name__ == "__main__":
    main()
