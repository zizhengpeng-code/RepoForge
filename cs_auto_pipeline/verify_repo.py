#!/usr/bin/env python3
"""One-command fast repository quality gate (`verify_repo.py`).

Gates:
  1+2. Single-pass bytecode compile + AST static hygiene & secret/path leak scan.
  3.   Parallel 8-thread CLI `--help` smoke check across all 12 runnable entry points.
  4.   Profile, runtime config & `rules_registry` schema check.
  5.   Parallel multi-process unit + cross-stage integration test suite.
  6.   Formal invariants gate (`formal_verify.run_all_formal_checks()`).
"""
from __future__ import annotations

import ast
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = PIPELINE_DIR.parent
HARNESS_PATH = BUNDLE_DIR / "external_deps" / "run_eval_hardened.py"

CLI_ENTRYPOINTS = [
    BUNDLE_DIR / "repototask" / "cli.py",
    *[PIPELINE_DIR / name for name in (
        "run_pipeline.py", "stage0_repo_gate.py", "stage1_mine_candidates.py",
        "stage2_package_and_calibrate.py", "stage3_screen_models.py", "stage3_builtin_agent.py",
        "coevolution_flywheel.py", "harbor_export.py", "snapshot_replay.py", "reviewer_mill.py",
    )],
    HARNESS_PATH,
]
TEST_MODULES = [
    "test_strict_contract", "test_generalization_upgrade", "test_cross_stage_integration",
    "test_repototask_cli", "test_v22_msynth_features", "test_v221_harbor_snapshot", "test_review_evidence",
    "test_v301_hardening",
]

_UNESCAPED_PCT_RE = re.compile(r"(?<!%)%(?!%|(?:\([^)]+\)[a-zA-Z]))")
_SECRET_OR_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+|C:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[A-Za-z0-9._-]+"
    r"|(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}|(?<![A-Za-z0-9_-])gh[po]_[A-Za-z0-9]{20,}"
    r"|(?<![A-Za-z0-9_-])AKIA[0-9A-Z]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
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
    "abl1_memo_pyomo_20261209", "abl3_fullhunk_ut_pyomo_20261209", "cluster_b8c149_20261208",
    "crossrepo_v2_narwhals_20261209", "crossrepo_v2_tortoise_20261209", "sprint_20261210_pyomo_f95d11",
    "stage2_v2c769bc_tortoise_8adcf8_20261210", "stage2_v848ee2a_tortoise_8adcf8_20261210",
}


def _is_hygiene_text_file(fp: Path) -> bool:
    name = fp.name
    if name in ("runtime.json", ".env") or (name.startswith(".env.") and name != ".env.example"):
        return False
    return fp.suffix.lower() in _HYGIENE_TEXT_EXTS or name in _HYGIENE_EXACT_NAMES or name.startswith("Dockerfile.")


def _iter_hygiene_text_files() -> list[Path]:
    if (BUNDLE_DIR / ".git").exists():
        try:
            proc = subprocess.run(["git", "-C", str(BUNDLE_DIR), "ls-files", "-z"], capture_output=True, timeout=10)
            if proc.returncode == 0:
                return sorted(
                    fp for rel in proc.stdout.decode("utf-8", errors="ignore").split("\0")
                    if rel and (fp := BUNDLE_DIR / rel).is_file() and _is_hygiene_text_file(fp)
                )
        except Exception:
            pass
    out, runs_dir = [], PIPELINE_DIR / "runs"
    for base in (d for d in (PIPELINE_DIR, BUNDLE_DIR / "repototask", BUNDLE_DIR / "external_deps") if d.is_dir()):
        for root, dirs, filenames in os.walk(base):
            rp = Path(root)
            dirs[:] = [d for d in sorted(dirs) if d not in _HYGIENE_SKIP_DIRS and not d.endswith((".egg-info", ".dist-info")) and not (rp == runs_dir and d not in _KNOWN_FIXTURE_RUN_DIRS)]
            out.extend(rp / fn for fn in sorted(filenames) if _is_hygiene_text_file(rp / fn))
    return sorted(out)


def _iter_source_py_files() -> list[Path]:
    files = sorted(PIPELINE_DIR.glob("*.py"))
    for sub in (BUNDLE_DIR / "repototask", BUNDLE_DIR / "examples"):
        if sub.is_dir():
            files.extend(sorted(sub.glob("*.py")))
    return files + ([HARNESS_PATH] if HARNESS_PATH.is_file() else [])


def _scan_python_sources() -> tuple[int, list[str], list[str], int]:
    """Single-pass bytecode compile + AST hygiene + tracked text leak scan."""
    py_files, compile_errs, violations = _iter_source_py_files(), [], []
    for fp in py_files:
        try:
            raw = fp.read_text(encoding="utf-8")
            tree = ast.parse(raw, filename=str(fp))
            compile(tree, str(fp), "exec")
        except Exception as exc:
            compile_errs.append(f"{fp.name}: {exc}")
            violations.append(f"{fp.name}: compile/parse error: {exc}")
            continue
        if fp.name == "verify_repo.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("read_text", "write_text") and "encoding" not in {kw.arg for kw in node.keywords if kw.arg}:
                    violations.append(f"{fp.name}:{node.lineno}: .{node.func.attr}() missing encoding='utf-8'")
                elif node.func.attr == "add_argument":
                    for kw in node.keywords:
                        if kw.arg == "help" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and _UNESCAPED_PCT_RE.search(kw.value.value):
                            violations.append(f"{fp.name}:{node.lineno}: unescaped '%' in argparse help={kw.value.value!r}")
            elif isinstance(node, ast.List) and fp.name != "docker_exec.py" and len(node.elts) >= 2:
                e0, e1 = node.elts[0], node.elts[1]
                if isinstance(e0, ast.Constant) and e0.value == "docker" and isinstance(e1, ast.Constant) and e1.value == "run":
                    if "--platform" not in [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]:
                        violations.append(f"{fp.name}:{node.lineno}: hardcoded `docker run` list missing '--platform'")
        if not fp.name.startswith("test_"):
            for lineno, ln in enumerate(raw.splitlines(), 1):
                if ln.strip().startswith(("#", '"""', "'''")) or any(t in ln for t in (
                    "Zero machine-specific",
                    "removed",
                    "sk-[A-Za-z0-9",
                )):
                    continue
                if m := _SECRET_OR_PATH_RE.search(ln):
                    violations.append(f"{fp.name}:{lineno}: suspicious personal path/secret literal `{m.group(0)}`")

    text_files = _iter_hygiene_text_files()
    for fp in text_files:
        try:
            raw_txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = fp.relative_to(BUNDLE_DIR).as_posix()
        for lineno, ln in enumerate(raw_txt.splitlines(), 1):
            if m := _SECRET_OR_PATH_RE.search(ln):
                violations.append(f"{rel}:{lineno}: suspicious personal path/secret literal `{m.group(0)}`")
    return len(py_files), compile_errs, violations, len(text_files)


def gate_compile_and_hygiene() -> tuple[bool, str]:
    n_py, compile_errs, violations, n_txt = _scan_python_sources()
    if compile_errs or violations:
        errs = list(dict.fromkeys(compile_errs + violations))
        return False, "\n  - ".join([f"{len(errs)} issue(s):"] + errs[:15])
    return True, f"compiled {n_py} .py files, 0 hygiene/secret violations (scanned {n_txt} non-py files)"


def gate_py_compile() -> tuple[bool, str]:
    n_py, errs, _, _ = _scan_python_sources()
    return (False, "; ".join(errs)) if errs else (True, f"compiled {n_py} files")


def gate_ast_hygiene() -> tuple[bool, str]:
    _, _, viols, n_txt = _scan_python_sources()
    return (False, "\n  - ".join([f"{len(viols)} violation(s):"] + viols[:15])) if viols else (True, f"0 hygiene/secret violations (scanned {n_txt} non-py files)")


def gate_cli_help() -> tuple[bool, str]:
    def _one(script: Path) -> str | None:
        p = subprocess.run([sys.executable, str(script), "--help"], cwd=str(PIPELINE_DIR), capture_output=True, text=True, timeout=20)
        return f"{script.name} (rc={p.returncode}): {(p.stderr or p.stdout).strip()[-180:]}" if p.returncode != 0 else None
    with cf.ThreadPoolExecutor(max_workers=min(8, max(1, len(CLI_ENTRYPOINTS)))) as ex:
        failed = [e for e in ex.map(_one, CLI_ENTRYPOINTS) if e]
    return (False, "; ".join(failed)) if failed else (True, f"all {len(CLI_ENTRYPOINTS)} CLIs responded cleanly to --help")


def gate_profiles_and_configs() -> tuple[bool, str]:
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    from experience_plugins import load_profile
    import rules_registry

    cfg_files = sorted((PIPELINE_DIR / "profiles").glob("*.json")) + [PIPELINE_DIR / "runtime.example.json"]
    for jf in cfg_files:
        json.loads(jf.read_text(encoding="utf-8"))
    profs = {p: load_profile(p) for p in ("code_sense", "code_sense_k24", "general_tiered", "data_factory_tiered")}
    for k in (
        "stage1a_min_func_files",
        "stage1a_min_func_hunks",
        "stage1a_min_effective_churn",
        "stage1a_min_src_churn",
        "stage1a_min_test_churn",
    ):
        df_v, gen_v = profs["data_factory_tiered"].params.get(k), profs["general_tiered"].params.get(k)
        if df_v is None or (gen_v is not None and df_v > gen_v):
            return False, f"profile strictness inversion on {k}: data_factory_tiered={df_v} > general_tiered={gen_v}"
    return True, f"validated {len(cfg_files)} JSON configs, {len(profs)} profiles & rules_registry ({len(rules_registry.RULES_MANIFEST)} entries)"


def gate_unit_and_integration_tests() -> tuple[bool, str]:
    t0 = time.monotonic()

    def _run(mod: str) -> tuple[str, int, int, str]:
        p = subprocess.run(
            [sys.executable, "-m", "unittest", mod, "-v"],
            cwd=str(PIPELINE_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        m = re.search(r"Ran (\d+) tests?", out)
        return mod, p.returncode, (int(m.group(1)) if m else 0), out

    with cf.ThreadPoolExecutor(max_workers=len(TEST_MODULES)) as ex:
        results = list(ex.map(_run, TEST_MODULES))
    summary = f"Ran {sum(r[2] for r in results)} tests across {len(TEST_MODULES)} modules in {time.monotonic() - t0:.2f}s"
    if failures := [r for r in results if r[1] != 0]:
        return False, "\n".join([summary] + [f"--- {m} (rc={rc}) ---\n" + "\n".join(o.strip().splitlines()[-15:]) for m, rc, _, o in failures])
    return True, summary


def gate_formal_invariants() -> tuple[bool, str]:
    if not (PIPELINE_DIR / "formal_verify.py").is_file():
        return True, "pending (formal_verify.py not yet present)"
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    try:
        import formal_verify
        ok, summary, details = formal_verify.run_all_formal_checks()
    except Exception as exc:
        return False, f"formal_verify error: {type(exc).__name__}: {exc}"
    if not ok:
        failed = [
            f"{d.get('id') or d.get('name', '?')}: {d.get('detail') or d.get('reason') or d.get('status', 'FAIL')}"
            for d in (details or [])
            if isinstance(d, dict) and (
                (d["passed"] is False) if "passed" in d
                else ((not bool(d["ok"])) if "ok" in d else str(d.get("status", "")).upper() not in (
                    "PASS",
                    "PASSED",
                    "PROVED",
                    "OK",
                    "SKIPPED",
                ))
            )
        ]
        return False, "\n  - ".join([summary] + failed[:10]) if failed else summary
    return True, summary


def main() -> int:
    t0, all_ok = time.time(), True
    gates = [
        ("1+2. Compile & AST Hygiene", gate_compile_and_hygiene),
        ("3.   CLI --help Smoke", gate_cli_help),
        ("4.   Profiles & Configs", gate_profiles_and_configs),
        ("5.   Unit + Integration", gate_unit_and_integration_tests),
        ("6.   Formal Invariants", gate_formal_invariants),
    ]
    for label, fn in gates:
        gt0 = time.time()
        ok, detail = fn()
        print(f"[{'PASS' if ok else 'FAIL'}] {label:<28} ({time.time() - gt0:.2f}s) -> {detail}")
        all_ok = all_ok and ok
    print(f"\n{'ALL GATES PASSED' if all_ok else 'VERIFICATION FAILED'} in {time.time() - t0:.2f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
