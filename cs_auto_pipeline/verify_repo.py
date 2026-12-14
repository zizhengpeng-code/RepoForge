#!/usr/bin/env python3
"""One-command 5-second repository quality gate (`verify_repo.py`).

Run after ANY edit before shipping or committing:
  1. Bytecode compile check across all Python modules + external harness.
  2. AST static hygiene scanner:
       - Blocks bare `.read_text()` / `.write_text()` without explicit `encoding=` (Windows GBK safety).
       - Blocks unescaped `%` in `argparse` `help=` strings (`ValueError: incomplete format` safety).
       - Blocks hardcoded `docker run` list literals missing `--platform`.
       - Blocks leaked personal paths (`/Users/`, `C:\\Users\\`) or real `sk-...` / `ghp_...` / `AKIA...` / PEM keys across `.py` and tracked `.json`/`.md`/`.yaml`/`.yml`/`.toml`/`.sh`/`Dockerfile*`/`Makefile`/`.env.example` files.
  3. CLI `--help` smoke check across all 12 runnable entry points.
  4. Profile & runtime config JSON schema check.
  5. Full unit + cross-stage integration test suite.
"""
from __future__ import annotations

import ast
import json
import os
import py_compile
import re
import subprocess
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = PIPELINE_DIR.parent
HARNESS_PATH = BUNDLE_DIR / "external_deps" / "run_eval_hardened.py"

CLI_ENTRYPOINTS = [
    BUNDLE_DIR / "repoforge" / "cli.py",
    PIPELINE_DIR / "run_pipeline.py",
    PIPELINE_DIR / "stage0_repo_gate.py",
    PIPELINE_DIR / "stage1_mine_candidates.py",
    PIPELINE_DIR / "stage2_package_and_calibrate.py",
    PIPELINE_DIR / "stage3_screen_models.py",
    PIPELINE_DIR / "stage3_builtin_agent.py",
    PIPELINE_DIR / "coevolution_flywheel.py",
    PIPELINE_DIR / "harbor_export.py",
    PIPELINE_DIR / "snapshot_replay.py",
    PIPELINE_DIR / "reviewer_mill.py",
    HARNESS_PATH,
]

TEST_MODULES = [
    "test_strict_contract",
    "test_generalization_upgrade",
    "test_cross_stage_integration",
    "test_repoforge_cli",
    "test_v22_msynth_features",
    "test_v221_harbor_snapshot",
]

# Unescaped single `%` that is neither `%%` nor argparse `%(...)s` interpolation
_UNESCAPED_PCT_RE = re.compile(r"(?<!%)%(?!%|(?:\([^)]+\)[a-zA-Z]))")
_SECRET_OR_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+"
    r"|C:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[A-Za-z0-9._-]+"
    r"|(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}"
    r"|(?<![A-Za-z0-9_-])gh[po]_[A-Za-z0-9]{20,}"
    r"|(?<![A-Za-z0-9_-])AKIA[0-9A-Z]{16}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|10\.0\.2\.203|192\.243\.112\.186|\.openmausbot)"
)

_HYGIENE_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "build",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
}
_HYGIENE_TEXT_EXTS = {".json", ".md", ".yaml", ".yml", ".toml", ".sh"}
_HYGIENE_EXACT_NAMES = {".env.example", "Dockerfile", "Dockerfile.base", "Makefile"}
_KNOWN_FIXTURE_RUN_DIRS = {
    "abl1_memo_pyomo_20261209",
    "abl3_fullhunk_ut_pyomo_20261209",
    "cluster_b8c149_20261208",
    "crossrepo_v2_narwhals_20261209",
    "crossrepo_v2_tortoise_20261209",
    "sprint_20261210_pyomo_f95d11",
    "stage2_v2c769bc_tortoise_8adcf8_20261210",
    "stage2_v848ee2a_tortoise_8adcf8_20261210",
}
COMP_UT_SRC_DIR = BUNDLE_DIR / "external_deps" / "comp_ut_src"


def _is_hygiene_text_file(fp: Path) -> bool:
    name = fp.name
    if name in ("runtime.json", ".env") or name.startswith(".env.") and name != ".env.example":
        return False
    return fp.suffix.lower() in _HYGIENE_TEXT_EXTS or name in _HYGIENE_EXACT_NAMES or name.startswith("Dockerfile.")


def _iter_git_tracked_files() -> list[Path] | None:
    """Return tracked repo files via `git ls-files` when inside a Git checkout, else `None`."""
    if not (BUNDLE_DIR / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(BUNDLE_DIR), "ls-files", "-z"],
            capture_output=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        rels = [p for p in proc.stdout.decode("utf-8", errors="ignore").split("\0") if p]
        return [BUNDLE_DIR / rel for rel in rels if (BUNDLE_DIR / rel).is_file()]
    except Exception:
        return None


def _iter_hygiene_text_files() -> list[Path]:
    """Return non-Python config/doc/script/fixture files to scan for leaked paths/secrets.

    Inside a Git checkout, scans tracked files from `git ls-files` so gitignored/untracked
    runtime outputs (`./harbor_tasks/`, `runtime.json`, custom `runs/<id>/`, `.env`) never
    cause false positives. Outside Git (e.g., wheel installed in `site-packages/`), scans
    only RepoForge's own package directories — never walking `site-packages/`.
    """
    tracked = _iter_git_tracked_files()
    if tracked is not None:
        return sorted(fp for fp in tracked if _is_hygiene_text_file(fp))

    out: list[Path] = []
    runs_dir = PIPELINE_DIR / "runs"
    scan_roots = [
        d for d in (PIPELINE_DIR, BUNDLE_DIR / "repoforge", BUNDLE_DIR / "external_deps")
        if d.is_dir()
    ]
    for base in scan_roots:
        for root, dirs, filenames in os.walk(base):
            root_p = Path(root)
            kept_dirs: list[str] = []
            for d in sorted(dirs):
                if d in _HYGIENE_SKIP_DIRS or d.endswith((".egg-info", ".dist-info")):
                    continue
                if root_p == runs_dir and d not in _KNOWN_FIXTURE_RUN_DIRS:
                    continue
                kept_dirs.append(d)
            dirs[:] = kept_dirs
            for fn in sorted(filenames):
                fp = root_p / fn
                if _is_hygiene_text_file(fp):
                    out.append(fp)
    return sorted(out)


def _iter_source_py_files() -> list[Path]:
    files = sorted(PIPELINE_DIR.glob("*.py"))
    rf_dir = BUNDLE_DIR / "repoforge"
    if rf_dir.is_dir():
        files.extend(sorted(rf_dir.glob("*.py")))
    ex_dir = BUNDLE_DIR / "examples"
    if ex_dir.is_dir():
        files.extend(sorted(ex_dir.glob("*.py")))
    if HARNESS_PATH.is_file():
        files.append(HARNESS_PATH)
    tracked = _iter_git_tracked_files()
    if tracked is not None:
        for fp in sorted(tracked):
            if fp.suffix == ".py" and fp.parent == COMP_UT_SRC_DIR and fp not in files:
                files.append(fp)
    elif COMP_UT_SRC_DIR.is_dir():
        for fp in sorted(COMP_UT_SRC_DIR.glob("*.py")):
            if fp not in files:
                files.append(fp)
    return files


def gate_py_compile() -> tuple[bool, str]:
    files = _iter_source_py_files()
    errs: list[str] = []
    for fp in files:
        try:
            py_compile.compile(str(fp), doraise=True)
        except Exception as exc:
            errs.append(f"{fp.name}: {exc}")
    if errs:
        return False, "; ".join(errs)
    return True, f"compiled {len(files)} files"


def gate_ast_hygiene() -> tuple[bool, str]:
    violations: list[str] = []
    for fp in _iter_source_py_files():
        if fp.name == "verify_repo.py":
            continue
        raw = fp.read_text(encoding="utf-8")
        try:
            tree = ast.parse(raw, filename=str(fp))
        except SyntaxError as exc:
            violations.append(f"{fp.name}:{exc.lineno}: SyntaxError {exc.msg}")
            continue

        is_vendored = fp.parent == COMP_UT_SRC_DIR
        if not is_vendored:
            for node in ast.walk(tree):
                # 1. Require explicit encoding= on .read_text() / .write_text()
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("read_text", "write_text"):
                        kw_names = {kw.arg for kw in node.keywords if kw.arg}
                        if "encoding" not in kw_names:
                            violations.append(f"{fp.name}:{node.lineno}: .{node.func.attr}() missing encoding='utf-8'")

                    # 2. Catch unescaped `%` in argparse add_argument(..., help="...")
                    if node.func.attr == "add_argument":
                        for kw in node.keywords:
                            if kw.arg == "help" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                if _UNESCAPED_PCT_RE.search(kw.value.value):
                                    violations.append(
                                        f"{fp.name}:{node.lineno}: unescaped '%' in argparse help={kw.value.value!r}"
                                    )

                # 3. Catch hardcoded ["docker", "run", ...] lists missing "--platform" (skip docker_exec builder)
                if isinstance(node, ast.List) and fp.name != "docker_exec.py" and len(node.elts) >= 2:
                    e0, e1 = node.elts[0], node.elts[1]
                    if (
                        isinstance(e0, ast.Constant) and e0.value == "docker"
                        and isinstance(e1, ast.Constant) and e1.value == "run"
                    ):
                        str_lits = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                        if "--platform" not in str_lits:
                            violations.append(f"{fp.name}:{node.lineno}: hardcoded `docker run` list missing '--platform'")

        # 4. Catch personal paths or real API keys in code literals (allow explicit negative tests in test_*.py & comments)
        if not fp.name.startswith("test_"):
            for lineno, ln in enumerate(raw.splitlines(), 1):
                stripped = ln.strip()
                if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
                    continue
                if "Zero machine-specific" in ln or "removed" in ln or "sk-[A-Za-z0-9" in ln:
                    continue
                m = _SECRET_OR_PATH_RE.search(ln)
                if m:
                    violations.append(f"{fp.name}:{lineno}: suspicious personal path/secret literal `{m.group(0)}`")

    # 5. Also scan workspace config/doc/fixture files (.json/.md/.yaml/.yml/.toml/.env.example)
    text_files = _iter_hygiene_text_files()
    for fp in text_files:
        try:
            raw_txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = fp.relative_to(BUNDLE_DIR).as_posix()
        for lineno, ln in enumerate(raw_txt.splitlines(), 1):
            m = _SECRET_OR_PATH_RE.search(ln)
            if m:
                violations.append(f"{rel}:{lineno}: suspicious personal path/secret literal `{m.group(0)}`")

    if violations:
        return False, "\n  - ".join([f"{len(violations)} violation(s):"] + violations[:15])
    return True, f"0 encoding / argparse-% / docker-platform / secret violations (scanned {len(text_files)} non-py files)"


def gate_cli_help() -> tuple[bool, str]:
    failed: list[str] = []
    for script in CLI_ENTRYPOINTS:
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(PIPELINE_DIR),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            failed.append(f"{script.name} (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-180:]}")
    if failed:
        return False, "; ".join(failed)
    return True, f"all {len(CLI_ENTRYPOINTS)} CLIs responded cleanly to --help"


def gate_profiles_and_configs() -> tuple[bool, str]:
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    from experience_plugins import load_profile

    checked = 0
    for jf in sorted((PIPELINE_DIR / "profiles").glob("*.json")) + [PIPELINE_DIR / "runtime.example.json"]:
        json.loads(jf.read_text(encoding="utf-8"))
        checked += 1
    for pname in ("code_sense", "general_tiered", "data_factory_tiered"):
        load_profile(pname)
    return True, f"validated {checked} JSON configs & 3 built-in profiles"


def gate_unit_and_integration_tests() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", *TEST_MODULES, "-v"],
        cwd=str(PIPELINE_DIR),
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", out)
    summary = f"Ran {m.group(1)} tests in {m.group(2)}s" if m else f"rc={proc.returncode}"
    if proc.returncode != 0:
        tail = "\n".join(out.strip().splitlines()[-25:])
        return False, f"{summary}\n{tail}"
    return True, summary


def main() -> int:
    t0 = time.time()
    gates = [
        ("1. Bytecode Compile", gate_py_compile),
        ("2. AST Static Hygiene", gate_ast_hygiene),
        ("3. CLI --help Smoke", gate_cli_help),
        ("4. Profiles & Configs", gate_profiles_and_configs),
        ("5. Unit + Integration Suite", gate_unit_and_integration_tests),
    ]
    all_ok = True
    for label, fn in gates:
        gt0 = time.time()
        ok, detail = fn()
        dt = time.time() - gt0
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label:<28} ({dt:.2f}s) -> {detail}")
        if not ok:
            all_ok = False
    print(f"\n{'ALL GATES PASSED' if all_ok else 'VERIFICATION FAILED'} in {time.time() - t0:.2f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
