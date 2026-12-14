#!/usr/bin/env python3
"""Verifier-Solver Co-Evolution Flywheel (`coevolution_flywheel.py`).

Closes the bidirectional feedback loop on top of the zero-mutant `BranchCov-Reset` base:
  1) Oracle Rollout Audit (STRICTLY restricted to `split="train_build"` — hard-blocked on `held_out_eval`):
     Classifies Stage 3 rollouts against `solution/orig_test.patch` into:
       - `TP_CORRECT`           (Comp-UT PASS & Oracle PASS)
       - `TN_CAUGHT`            (Comp-UT FAIL & Oracle FAIL)
       - `FP_BRITTLE_REJECTION` (Comp-UT FAIL & Oracle PASS -> triggers Write-Op 1: Prune)
       - `FN_ESCAPED_DEFECT`    (Comp-UT PASS & Oracle FAIL -> triggers Write-Op 2: Augment)
  2) Write-Op 1 (`Prune`): removes brittle Comp-UT assertions that falsely rejected valid patches,
     preserving the `BranchCov-Reset` base and refilling K cleanly.
  3) Write-Op 2 (`Augment`): synthesizes 1 targeted L2 (`pair`) or L3 (`reg`) assertion per escaped
     defect patch (verified in Docker: golden=PASS, escaped=FAIL, all known valid rollouts=PASS),
     appends hybrid `rollout_fail:*` columns onto the `BranchCov` matrix, and re-runs `BranchCov-Reset`.
  4) Layer-2 Experience Distillation: distills `(failed_patch, failed_UT_L1/L2/L3, valid_patch)`
     counterfactual triplets into repo-agnostic structured JSON rules in `experience_bank.jsonl`
     (safe to retrieve at inference time on `held_out_eval`).
  5) Layer-3 On-Policy Hard Negative Exporter: exports `L1_passed_L3_regressed`,
     `previously_escaped_newly_caught`, and `L1_passed_L2_boundary_missed` preference pairs to
     `hard_negatives.jsonl` for DPO / GRPO / RLVR training.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from branch_cov_panel import (
    _BCOV_BOOT,
    align_arcs_to_existing_columns,
    parse_modified_py_lines,
    select_branchcov_reset,
)
from config import (
    CONTAINER_PYTHON_BIN,
    DOCKER_PLATFORM,
    PER_TEST_TIMEOUT_SEC,
    ensure_comp_ut_on_path,
    load_harness,
    utc_now,
    write_json,
)
from docker_exec import normalize_pythonpath_rel, run_isolated_python_json
from experience_plugins import ExperienceProfile, evaluate_trap_diversity_gate, load_profile
from llm_client import call_llm_unified, resolve_role_endpoint
from schemas import validate_task_manifest, validate_trial_result
from strict_contract import deidentify_issue_text, has_code_identifiers

ALLOWED_ORACLE_SPLITS = {"train_build"}
HELD_OUT_SPLITS = {"held_out_eval", "test", "eval"}

GROUP_TO_LAYER = {
    "single": "L1",
    "pair": "L2",
    "reg": "L3",
}


def require_train_build_split(split: str) -> str:
    """Enforce strict Train/Build vs Held-out evaluation anti-leak wall."""
    s = (split or "").strip().lower()
    if s in HELD_OUT_SPLITS or s not in ALLOWED_ORACLE_SPLITS:
        raise PermissionError(
            f"Oracle-assisted co-evolution is strictly forbidden on split={split!r}. "
            f"Only split='train_build' may inspect official test oracles; held-out evaluation "
            f"may ONLY use distilled experience rules or zero-oracle gates."
        )
    return s


def extract_diff_py_paths(diff_text: str) -> list[str]:
    """Extract Python file paths touched by a unified diff (e.g. `solution/orig_test.patch`)."""
    paths: list[str] = []
    seen: set[str] = set()
    for ln in (diff_text or "").splitlines():
        p = ""
        if ln.startswith("+++ b/"):
            p = ln[6:].split("\t", 1)[0].strip()
        elif ln.startswith("diff --git "):
            m = re.search(r"\sb/(\S+)", ln)
            if m:
                p = m.group(1).strip()
        if p.endswith(".py") and p not in seen:
            seen.add(p)
            paths.append(p)
    return paths


def classify_rollout_quadrant(comp_ut_passed: bool, oracle_passed: bool) -> str:
    if comp_ut_passed and oracle_passed:
        return "TP_CORRECT"
    if (not comp_ut_passed) and (not oracle_passed):
        return "TN_CAUGHT"
    if (not comp_ut_passed) and oracle_passed:
        return "FP_BRITTLE_REJECTION"
    return "FN_ESCAPED_DEFECT"


def compute_round_verifier_metrics(audited_rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"TP_CORRECT": 0, "TN_CAUGHT": 0, "FP_BRITTLE_REJECTION": 0, "FN_ESCAPED_DEFECT": 0}
    for r in audited_rollouts:
        q = str(r.get("quadrant") or "")
        if q in counts:
            counts[q] += 1
    tp = counts["TP_CORRECT"]
    tn = counts["TN_CAUGHT"]
    fp = counts["FP_BRITTLE_REJECTION"]
    fn = counts["FN_ESCAPED_DEFECT"]
    valid_total = tp + fp
    buggy_total = tn + fn
    return {
        "counts": counts,
        "total_rollouts": len(audited_rollouts),
        "valid_rollouts": valid_total,
        "buggy_rollouts": buggy_total,
        "false_rejection_rate": round(fp / valid_total, 4) if valid_total > 0 else 0.0,
        "escape_rate": round(fn / buggy_total, 4) if buggy_total > 0 else 0.0,
        "verifier_accuracy": round((tp + tn) / max(1, len(audited_rollouts)), 4),
    }


_ORACLE_BOOT = r'''
import json, os, shlex, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path

cfg = json.load(sys.stdin)
base_repo = Path("/base_repo")
orig_test_patch = cfg["orig_test_patch"]
test_targets = cfg["test_targets"]
patches = cfg["patches"]
timeout_s = int(cfg.get("timeout_sec", 90))
python_bin = cfg.get("python_bin") or sys.executable

root = Path("/tmp/oracle_repo")
root.mkdir(parents=True, exist_ok=True)
subprocess.run(["cp", "-a", f"{base_repo}/.", str(root)], check=True)
os.chdir(root)
subprocess.run(["git", "init", "-q"], check=True)
subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Oracle", "-c", "user.email=o@local", "commit", "--allow-empty", "-qm", "base"], check=True)

_STDLIB = getattr(sys, "stdlib_module_names", set()) | {"types", "typing", "io", "re", "json", "os", "sys", "pytest", "pluggy"}
pp = []
for rel in (cfg.get("pythonpath_rel") or ["src", "lib", "."]):
    p = root if rel in ("", ".") else (root / rel)
    if p.exists() and str(p) not in pp:
        pp.append(str(p))
for tf in test_targets:
    parent = (root / tf).parent
    if not parent.exists() or str(parent) in pp or parent.name in _STDLIB:
        continue
    has_shadow = any(
        (c.stem if c.is_file() else c.name) in _STDLIB
        for c in parent.iterdir()
        if (c.is_file() and c.suffix == ".py") or (c.is_dir() and (c / "__init__.py").exists())
    )
    if not has_shadow:
        pp.append(str(parent))
os.environ["PYTHONPATH"] = os.pathsep.join(pp)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

def _apply(diff_txt: str) -> bool:
    if not diff_txt or not diff_txt.strip():
        return True
    p = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=(diff_txt.rstrip("\n") + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return p.returncode == 0

out = {}
for name, patch_txt in patches.items():
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    ok_t = _apply(orig_test_patch)
    ok_p = _apply(patch_txt) if ok_t else False
    if not (ok_t and ok_p):
        out[name] = {"applied": False, "passed": False, "rc": -1, "passed_count": 0, "total_count": 0, "failed_tests": ["APPLY_FAILED"]}
        continue
    targets = [t for t in test_targets if (root / t).exists()]
    xml_p = Path(f"/tmp/oracle_{name}.xml")
    if xml_p.exists():
        xml_p.unlink()
    cmd = [
        python_bin, "-m", "pytest",
        "--disable-socket", "--allow-unix-socket",
        "-W", "ignore", "-o", "addopts=", "-o", "filterwarnings=default",
        "-p", "no:cacheprovider", "-q", "--tb=short",
        f"--junitxml={xml_p}",
        *targets,
    ]
    try:
        pr = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True)
        rc = pr.returncode
        tail = ((pr.stdout or "") + "\n" + (pr.stderr or ""))[-2400:]
    except subprocess.TimeoutExpired:
        rc = 124
        tail = f"TIMEOUT after {timeout_s}s"
    passed_cnt, total_cnt, failed = 0, 0, []
    if xml_p.is_file():
        try:
            tree = ET.parse(str(xml_p))
            for tc in tree.iter("testcase"):
                total_cnt += 1
                tname = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}"
                if tc.find("failure") is not None or tc.find("error") is not None:
                    failed.append(tname)
                else:
                    passed_cnt += 1
        except Exception:
            failed.append("XML_PARSE_ERROR")
    ok_all = (rc == 0 and total_cnt > 0 and not failed)
    out[name] = {
        "applied": True,
        "passed": ok_all,
        "rc": rc,
        "passed_count": passed_cnt,
        "total_count": total_cnt,
        "failed_tests": failed[:25],
        "tail": tail,
    }
print(json.dumps(out))
'''


def evaluate_rollouts_against_oracle_in_docker(
    task_dir: Path,
    rollout_patches: dict[str, str],
    *,
    split: str = "train_build",
    timeout_sec: int = 90,
) -> dict[str, dict[str, Any]]:
    """Run `solution/orig_test.patch` inside an isolated `--network none` container against each
    candidate rollout patch (+ `golden` sanity check). STRICTLY forbidden on `held_out_eval`."""
    require_train_build_split(split)
    task_dir = Path(task_dir).resolve()
    manifest = validate_task_manifest(json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8")))
    orig_test_patch = (task_dir / "solution" / "orig_test.patch").read_text(encoding="utf-8")
    golden_patch = (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8")
    base_repo = (task_dir / "workspace" / "repo").resolve()

    test_targets = extract_diff_py_paths(orig_test_patch)
    if not test_targets:
        raise ValueError("solution/orig_test.patch contains no Python test files")

    patches = {"golden": golden_patch}
    patches.update(rollout_patches)

    payload = {
        "orig_test_patch": orig_test_patch,
        "test_targets": test_targets,
        "patches": patches,
        "timeout_sec": timeout_sec,
        "python_bin": CONTAINER_PYTHON_BIN,
        "pythonpath_rel": normalize_pythonpath_rel(manifest.get("pythonpath_rel")),
    }
    return run_isolated_python_json(
        manifest["runner_image"],
        script=_ORACLE_BOOT,
        payload=payload,
        timeout_sec=90 + len(patches) * timeout_sec,
        name_prefix="coevo-oracle",
        python_bin=CONTAINER_PYTHON_BIN,
        mounts=[f"{base_repo}:/base_repo:ro"],
        pull_never=True,
    )


def audit_rollouts_against_oracle(
    rollouts: list[dict[str, Any]],
    oracle_results: dict[str, dict[str, Any]],
    *,
    split: str = "train_build",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine Comp-UT outcomes with official oracle outcomes into 4-quadrant audit records."""
    require_train_build_split(split)
    audited: list[dict[str, Any]] = []
    for r in rollouts:
        tid = str(r["rollout_id"])
        comp_ok = bool(r.get("comp_ut_passed"))
        o_rec = oracle_results.get(tid) or {}
        oracle_ok = bool(o_rec.get("passed"))
        quad = classify_rollout_quadrant(comp_ok, oracle_ok)
        audited.append({
            **r,
            "oracle_passed": oracle_ok,
            "oracle_failed_tests": list(o_rec.get("failed_tests") or []),
            "oracle_tail": str(o_rec.get("tail") or ""),
            "quadrant": quad,
        })
    metrics = compute_round_verifier_metrics(audited)
    return audited, metrics


def prune_brittle_tests(
    audited_rollouts: list[dict[str, Any]],
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    audit: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[int]], dict[str, list[int]], list[str]]:
    """Write-Op 1 (`Prune`): remove Comp-UT assertions that failed on any `FP_BRITTLE_REJECTION`
    (independently valid) rollout so false rejection rate moves monotonically toward 0%."""
    brittle: set[str] = set()
    for r in audited_rollouts:
        if r.get("quadrant") == "FP_BRITTLE_REJECTION":
            for t in (r.get("comp_ut_failed_tests") or []):
                tname = str(t).split("::", 1)[-1].strip()
                if tname:
                    brittle.add(tname)

    pruned_sorted = sorted(t for t in brittle if t in rows_func or t in rows_reg or t in audit)
    next_func = {t: list(v) for t, v in rows_func.items() if t not in brittle}
    next_reg = {t: list(v) for t, v in rows_reg.items() if t not in brittle}
    for t in pruned_sorted:
        if t in audit:
            audit[t]["reason"] = "pruned_brittle_false_rejection"
    return next_func, next_reg, pruned_sorted


def synthesize_targeted_gap_test(
    *,
    instruction_md: str,
    escaped_rollout: dict[str, Any],
    existing_test_names: list[str],
    target_layer: str,
    round_idx: int,
    idx: int,
    ask_fn,
    example_tests_code: str = "",
    reproduce_py: str = "",
    retry_feedback: str = "",
) -> list[tuple[str, str]]:
    """Synthesize 2–4 self-contained L2 (`pair`) or L3 (`reg`) pytest functions designed to catch
    an escaped wrong patch (`FN_ESCAPED_DEFECT`) using public APIs only (never private internals
    or mock call counts). Returns list of `(func_name, func_source)`."""
    if ask_fn is None:
        return []
    fn_prefix = f"test_coevo_r{round_idx}_{idx}"
    sys_prompt = (
        "You are an expert verification engineer hardening a Python pytest suite on a train/build split. "
        "A defective candidate patch escaped the current test suite (100% pass) but failed independent "
        "behavioral checks. Write 2 to 4 completely SELF-CONTAINED pytest functions (ALL imports MUST be "
        "placed inside each `def test_...():` function body; ZERO top-level imports or fixtures) whose names "
        f"start with `{fn_prefix}_`. Cover EVERY distinct failure mode in `escaped_oracle_failed_tests` "
        "(one concise test function per distinct edge case). Match the exact public-API import style from "
        "`example_suite_tests` and `reproduce_py`. Test ONLY public observable behavior (never private "
        "`_helpers` or mock call counts) so the correct implementation PASSES and the escaped defective "
        "patch FAILS. Return ONLY raw Python code."
    )
    payload: dict[str, Any] = {
        "target_layer": target_layer,
        "task_brief": instruction_md[:1200],
        "reproduce_py": reproduce_py[:1200],
        "example_suite_tests": example_tests_code[:2200],
        "escaped_oracle_failed_tests": list(escaped_rollout.get("oracle_failed_tests") or [])[:12],
        "escaped_oracle_failure_tail": str(escaped_rollout.get("oracle_tail") or "")[-2200:],
        "escaped_candidate_patch_preview": str(escaped_rollout.get("patch") or "")[:2400],
        "avoid_duplicate_names": existing_test_names[:20],
    }
    if retry_feedback:
        payload["previous_attempt_feedback"] = retry_feedback[:1200]
    raw = str(ask_fn(sys_prompt, json.dumps(payload, ensure_ascii=False)) or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:python|py)?\s*|\s*```$", "", raw).strip()
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return []
    src_lines = raw.splitlines()
    # Collect any stray top-level imports to inject inside functions if the LLM forgot
    top_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = "\n".join(src_lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
            top_imports.append(seg)
    out: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            fn_lines = src_lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)]
            if top_imports:
                indented = ["    " + imp_ln for imp in top_imports for imp_ln in imp.splitlines()]
                fn_code = fn_lines[0] + "\n" + "\n".join(indented) + "\n" + "\n".join(fn_lines[1:]) + "\n"
            else:
                fn_code = "\n".join(fn_lines) + "\n"
            try:
                ast.parse(fn_code)
                out.append((node.name, fn_code))
            except SyntaxError:
                continue
    return out[:5]


def extract_test_functions_map(paths: list[Path], *, comput_cache_dir: Path | None = None) -> dict[str, str]:
    """Extract self-contained `def test_...():` function sources from suite files and
    `comput_cache/raw_{single,pair,reg}.py` (preserving canonical `parse_group` renamed IDs
    like `test_single_001`, `test_pair_017`, `test_reg_002`)."""
    code_map: dict[str, str] = {}
    if comput_cache_dir and Path(comput_cache_dir).is_dir():
        try:
            ensure_comp_ut_on_path()
            from structured_ast_ut import parse_group

            for g in ("single", "pair", "reg"):
                raw_p = Path(comput_cache_dir) / f"raw_{g}.py"
                if raw_p.is_file():
                    tmp_audit: dict[str, dict] = {}
                    parsed = parse_group(raw_p.read_text(encoding="utf-8", errors="ignore"), g, tmp_audit)
                    for tname, tcode in parsed.items():
                        code_map[tname] = tcode
        except Exception:
            pass
    for p in paths:
        if not p or not Path(p).is_file():
            continue
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(raw)
        except SyntaxError:
            continue
        lines = raw.splitlines()
        top_imports: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                top_imports.append("\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)]))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if node.name in code_map:
                    continue
                fn_lines = lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)]
                if top_imports:
                    indented = ["    " + imp_ln for imp in top_imports for imp_ln in imp.splitlines()]
                    fn_src = fn_lines[0] + "\n" + "\n".join(indented) + "\n" + "\n".join(fn_lines[1:]) + "\n"
                else:
                    fn_src = "\n".join(fn_lines) + "\n"
                code_map[node.name] = fn_src
    return code_map


def assemble_evolved_suite(chosen_tests: list[str], code_map: dict[str, str]) -> str:
    """Assemble chosen self-contained pytest functions into an executable Python test suite."""
    chunks = [code_map[t].rstrip() + "\n" for t in chosen_tests if t in code_map]
    return "\n\n".join(chunks) + ("\n" if chunks else "")


_SUITE_EVAL_BOOT = r'''
import json, os, subprocess, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path

cfg = json.load(sys.stdin)
base_repo = Path("/base_repo")
suite_code = cfg["suite_code"]
patches = cfg["patches"]
timeout_s = int(cfg.get("timeout_sec", 90))
python_bin = cfg.get("python_bin") or sys.executable

root = Path("/tmp/eval_repo")
root.mkdir(parents=True, exist_ok=True)
subprocess.run(["cp", "-a", f"{base_repo}/.", str(root)], check=True)
os.chdir(root)
subprocess.run(["git", "init", "-q"], check=True)
subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Eval", "-c", "user.email=e@local", "commit", "--allow-empty", "-qm", "base"], check=True)

pp = []
for rel in (cfg.get("pythonpath_rel") or ["src", "lib", "."]):
    p = root if rel in ("", ".") else (root / rel)
    if p.exists() and str(p) not in pp:
        pp.append(str(p))
os.environ["PYTHONPATH"] = os.pathsep.join(pp)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

suite_path = Path("/tmp/test_evolved_suite.py")
suite_path.write_text(suite_code, encoding="utf-8")

def _apply(diff_txt: str) -> bool:
    if not diff_txt or not diff_txt.strip():
        return True
    p = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=(diff_txt.rstrip("\n") + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return p.returncode == 0

out = {}
for name, patch_txt in patches.items():
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    ok_p = _apply(patch_txt)
    if not ok_p:
        out[name] = {"applied": False, "passed": False, "rc": -1, "tests": {}, "failed_tests": ["APPLY_FAILED"]}
        continue
    xml_p = Path(f"/tmp/eval_{name}.xml")
    if xml_p.exists():
        xml_p.unlink()
    cmd = [
        python_bin, "-m", "pytest",
        "--disable-socket", "--allow-unix-socket",
        "-W", "ignore", "-o", "addopts=", "-o", "filterwarnings=default",
        "-p", "no:cacheprovider", "-q",
        f"--junitxml={xml_p}",
        str(suite_path),
    ]
    try:
        pr = subprocess.run(cmd, timeout=timeout_s, capture_output=True, text=True)
        rc = pr.returncode
        tail = ((pr.stdout or "") + "\n" + (pr.stderr or ""))[-1000:]
    except subprocess.TimeoutExpired:
        rc = 124
        tail = f"TIMEOUT after {timeout_s}s"
    tests = {}
    failed = []
    if xml_p.is_file():
        try:
            tree = ET.parse(str(xml_p))
            for tc in tree.iter("testcase"):
                tname = tc.attrib.get("name", "")
                if tc.find("failure") is not None or tc.find("error") is not None:
                    tests[tname] = "FAIL"
                    failed.append(tname)
                elif tc.find("skipped") is not None:
                    tests[tname] = "SKIP"
                else:
                    tests[tname] = "PASS"
        except Exception:
            failed.append("XML_PARSE_ERROR")
    ok_all = (rc == 0 and len(tests) > 0 and not failed)
    out[name] = {
        "applied": True,
        "passed": ok_all,
        "rc": rc,
        "passed_count": sum(1 for v in tests.values() if v == "PASS"),
        "total_count": len(tests),
        "tests": tests,
        "failed_tests": failed,
        "tail": tail,
    }
print(json.dumps(out))
'''


def evaluate_suite_on_patches_in_docker(
    task_dir: Path,
    suite_code: str,
    patches: dict[str, str],
    *,
    timeout_sec: int = 90,
) -> dict[str, dict[str, Any]]:
    """Run a standalone pytest suite inside `--network none` Docker across a dict of patches."""
    task_dir = Path(task_dir).resolve()
    manifest = validate_task_manifest(json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8")))
    base_repo = (task_dir / "workspace" / "repo").resolve()
    payload = {
        "suite_code": suite_code,
        "patches": patches,
        "timeout_sec": timeout_sec,
        "python_bin": CONTAINER_PYTHON_BIN,
        "pythonpath_rel": normalize_pythonpath_rel(manifest.get("pythonpath_rel")),
    }
    return run_isolated_python_json(
        manifest["runner_image"],
        script=_SUITE_EVAL_BOOT,
        payload=payload,
        timeout_sec=90 + len(patches) * timeout_sec,
        name_prefix="coevo-eval",
        python_bin=CONTAINER_PYTHON_BIN,
        mounts=[f"{base_repo}:/base_repo:ro"],
        pull_never=True,
    )


def collect_augmented_branch_rows_in_docker(
    task_dir: Path,
    *,
    verified_specs: list[dict[str, Any]],
    verified_code: dict[str, str],
    func_cols: list[str],
    reg_cols: list[str],
    timeout_sec: int = 90,
) -> dict[str, list[int]]:
    """Collect real `golden.patch` branch arcs for newly synthesized augmented tests inside a
    self-contained `--network none` container and align them to `(func_cols, reg_cols)` so
    augmented tests get genuine structural branch vectors instead of all-zero rows."""
    if not verified_specs or not verified_code:
        return {}
    task_dir = Path(task_dir).resolve()
    manifest_p = task_dir / "version_manifest.json"
    golden_p = task_dir / "solution" / "golden.patch"
    base_repo = (task_dir / "workspace" / "repo").resolve()
    if not (manifest_p.is_file() and golden_p.is_file() and base_repo.is_dir()):
        return {}

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    runner_image = manifest.get("runner_image")
    if not runner_image:
        return {}
    gold_patch = golden_p.read_text(encoding="utf-8")
    mod_lines = parse_modified_py_lines(gold_patch)
    if not mod_lines:
        return {}

    func_names = [s["name"] for s in verified_specs if str(s.get("layer") or "L2").upper() != "L3" and s["name"] in verified_code]
    reg_names = [s["name"] for s in verified_specs if str(s.get("layer") or "L2").upper() == "L3" and s["name"] in verified_code]
    suites: dict[str, str] = {}
    if func_names:
        suites["func"] = "\n\n".join(verified_code[n].rstrip() + "\n" for n in func_names) + "\n"
    if reg_names:
        suites["reg"] = "\n\n".join(verified_code[n].rstrip() + "\n" for n in reg_names) + "\n"
    if not suites:
        return {}

    pp_rel = manifest.get("pythonpath_rel", ".")
    pp_list = list(pp_rel) if isinstance(pp_rel, list) else ([pp_rel, "src", "lib", "."] if pp_rel != "." else ["src", "lib", "."])

    boot = r'''
import json, os, subprocess, sys
from pathlib import Path

cfg = json.load(sys.stdin)
base_repo = Path("/base_repo")
git_src = Path("/tmp/coevo_git_src")
git_src.mkdir(parents=True, exist_ok=True)
subprocess.run(["cp", "-a", f"{base_repo}/.", str(git_src)], check=True)
subprocess.run(["git", "-C", str(git_src), "init", "-q"], check=True)
subprocess.run(["git", "-C", str(git_src), "add", "-f", "."], check=True)
subprocess.run(["git", "-C", str(git_src), "-c", "user.name=B", "-c", "user.email=b@local", "commit", "--allow-empty", "-qm", "base"], check=True)
base_sha = subprocess.check_output(["git", "-C", str(git_src), "rev-parse", "HEAD"], text=True).strip()
cfg["source"] = str(git_src)
cfg["base"] = base_sha
proc = subprocess.run([sys.executable, "-c", cfg.pop("bcov_boot")], input=json.dumps(cfg), capture_output=True, text=True)
if proc.returncode != 0:
    sys.stderr.write(proc.stderr or proc.stdout)
    sys.exit(proc.returncode)
sys.stdout.write(proc.stdout)
'''
    payload = {
        "bcov_boot": _BCOV_BOOT,
        "gold_patch": gold_patch,
        "mod_lines": mod_lines,
        "suites": suites,
        "timeout": timeout_sec,
        "per_test_timeout": PER_TEST_TIMEOUT_SEC,
        "pythonpath_rel": normalize_pythonpath_rel(manifest.get("pythonpath_rel")),
        "cmd": shlex.join([CONTAINER_PYTHON_BIN, "-m", "pytest", "--disable-socket", "--allow-unix-socket", "-W", "ignore"]),
    }
    try:
        raw = run_isolated_python_json(
            runner_image,
            script=boot,
            payload=payload,
            timeout_sec=120 + len(suites) * timeout_sec,
            name_prefix="coevo-bcov",
            python_bin=CONTAINER_PYTHON_BIN,
            mounts=[f"{base_repo}:/base_repo:ro"],
            pull_never=True,
        )
        if not raw.get("applied"):
            return {}
    except Exception:
        return {}

    ch_data = raw.get("channels") or {}
    mod_fn_lines = raw.get("modified_func_lines") or {}
    rows_out: dict[str, list[int]] = {}
    if func_names and func_cols:
        f_arcs = (ch_data.get("func") or {}).get("arcs") or {}
        rows_out.update(
            align_arcs_to_existing_columns(
                f_arcs, func_cols, channel="func", mod_lines=mod_lines, modified_func_lines=mod_fn_lines
            )
        )
    if reg_names and reg_cols:
        r_arcs = (ch_data.get("reg") or {}).get("arcs") or {}
        rows_out.update(align_arcs_to_existing_columns(r_arcs, reg_cols, channel="reg"))
    return rows_out


def auto_augment_escaped_defects_in_docker(
    task_dir: Path,
    *,
    audited_rollouts: list[dict[str, Any]],
    instruction_md: str,
    existing_code_map: dict[str, str],
    round_idx: int,
    ask_fn,
    max_escaped: int = 3,
    split: str = "train_build",
    func_cols: list[str] | None = None,
    reg_cols: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """End-to-end automated Augment step for Verifier hardening:
      1) Synthesizes targeted public-API tests for each `FN_ESCAPED_DEFECT` rollout;
      2) Verifies EVERY candidate test in isolated Docker:
           - `golden.patch` MUST PASS;
           - `escaped_patch` MUST FAIL;
           - ALL known valid rollouts (`TP_CORRECT` + `FP_BRITTLE_REJECTION`) MUST PASS;
           - `nop` outcome classifies layer (`FAIL` -> `L2`, `PASS` -> `L3`).
      Returns `(verified_augmented_specs, new_code_map)`."""
    require_train_build_split(split)
    escaped_list = [r for r in audited_rollouts if r.get("quadrant") == "FN_ESCAPED_DEFECT"][:max_escaped]
    if not escaped_list or ask_fn is None:
        return [], {}

    golden_patch = (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8")
    repro_p = task_dir / "reproduce_issue.py"
    repro_py = repro_p.read_text(encoding="utf-8", errors="ignore") if repro_p.is_file() else ""
    example_code = "\n\n".join(list(existing_code_map.values())[:3])

    valid_rollouts = {
        str(r["rollout_id"]): str(r.get("patch") or "")
        for r in audited_rollouts
        if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()
    }

    verified_specs: list[dict[str, Any]] = []
    verified_code: dict[str, str] = {}
    feedback = ""
    for attempt in range(2):
        cand_funcs: dict[str, tuple[str, str]] = {}  # tname -> (code, source_escaped_rid)
        for idx, er in enumerate(escaped_list, 1):
            gen = synthesize_targeted_gap_test(
                instruction_md=instruction_md,
                escaped_rollout=er,
                existing_test_names=list(existing_code_map.keys()) + list(verified_code.keys()) + list(cand_funcs.keys()),
                target_layer="L2",
                round_idx=round_idx,
                idx=idx + attempt * 10,
                ask_fn=ask_fn,
                example_tests_code=example_code,
                reproduce_py=repro_py,
                retry_feedback=feedback,
            )
            for fn_name, fn_code in gen:
                if fn_name not in existing_code_map and fn_name not in verified_code and fn_name not in cand_funcs:
                    cand_funcs[fn_name] = (fn_code, str(er["rollout_id"]))

        if not cand_funcs:
            feedback = "Previous output did not parse into valid self-contained `def test_...():` functions."
            continue

        cand_suite = "\n\n".join(code.rstrip() + "\n" for code, _ in cand_funcs.values()) + "\n"
        patches_to_test: dict[str, str] = {"nop": "", "golden": golden_patch}
        for er in escaped_list:
            patches_to_test[f"esc:{er['rollout_id']}"] = str(er.get("patch") or "")
        for v_id, v_patch in valid_rollouts.items():
            patches_to_test[f"val:{v_id}"] = v_patch

        eval_res = evaluate_suite_on_patches_in_docker(task_dir, cand_suite, patches_to_test)
        gold_tests = (eval_res.get("golden") or {}).get("tests") or {}
        nop_tests = (eval_res.get("nop") or {}).get("tests") or {}

        fb_notes = []
        for fn_name, (fn_code, src_rid) in cand_funcs.items():
            g_st = gold_tests.get(fn_name)
            if g_st != "PASS":
                fb_notes.append(f"{fn_name}: golden={g_st}")
                continue
            bad_val = [v_id for v_id in valid_rollouts if ((eval_res.get(f"val:{v_id}") or {}).get("tests") or {}).get(fn_name) != "PASS"]
            if bad_val:
                fb_notes.append(f"{fn_name}: falsely_failed_valid={bad_val}")
                continue
            caught_rids = [
                str(er["rollout_id"])
                for er in escaped_list
                if ((eval_res.get(f"esc:{er['rollout_id']}") or {}).get("tests") or {}).get(fn_name) == "FAIL"
            ]
            if not caught_rids:
                fb_notes.append(f"{fn_name}: did_not_fail_on_escaped_patch")
                continue
            nop_st = nop_tests.get(fn_name)
            if nop_st not in ("PASS", "FAIL"):
                fb_notes.append(f"{fn_name}: nop={nop_st}")
                continue
            layer = "L2" if nop_st == "FAIL" else "L3"
            verified_specs.append({
                "name": fn_name,
                "layer": layer,
                "nop_status": nop_st,
                "golden_status": "PASS",
                "source_escaped_rollout": src_rid,
                "catches_rollouts": caught_rids,
            })
            verified_code[fn_name] = fn_code
        if verified_specs:
            break
        gold_tail = str((eval_res.get("golden") or {}).get("tail") or "")[-600:]
        feedback = "; ".join(fb_notes[:6]) + (f"\ngolden_tail:\n{gold_tail}" if gold_tail else "")

    if verified_specs and (func_cols or reg_cols):
        aug_rows = collect_augmented_branch_rows_in_docker(
            task_dir,
            verified_specs=verified_specs,
            verified_code=verified_code,
            func_cols=list(func_cols or []),
            reg_cols=list(reg_cols or []),
        )
        for spec in verified_specs:
            if spec["name"] in aug_rows:
                spec["branch_row"] = aug_rows[spec["name"]]

    return verified_specs, verified_code


def evolve_verifier_pool_one_round(
    *,
    profile: ExperienceProfile,
    audited_rollouts: list[dict[str, Any]],
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    reg_cols: list[str],
    audit: dict[str, dict[str, Any]],
    round_idx: int,
    augmented_tests: list[dict[str, Any]] | None = None,
    split: str = "train_build",
) -> dict[str, Any]:
    """Execute Write-Op 1 (Prune brittle assertions) + Write-Op 2 (Append verified augmented UTs
    and hybrid `rollout_fail:*` columns onto the `BranchCov-Reset` matrix) and re-select `K` tests.

    Guarantees:
      - `BranchCov` structural columns are NEVER dropped (prevents distribution collapse).
      - `BranchCov-Reset` fills full `K` without early stopping on saturation.
    """
    require_train_build_split(split)
    next_audit = {k: dict(v) for k, v in audit.items()}
    next_func, next_reg, pruned_brittle = prune_brittle_tests(audited_rollouts, rows_func, rows_reg, next_audit)
    next_func_cols = list(func_cols)
    next_reg_cols = list(reg_cols)

    # 1. Append verified augmented tests (from `FN_ESCAPED_DEFECT` gap-filling)
    added_tests: list[str] = []
    aug_list = list(augmented_tests or [])
    for item in aug_list:
        tname = str(item["name"])
        layer = str(item.get("layer") or "L2").upper()
        group = "reg" if layer == "L3" else "pair"
        bcov_row = list(item.get("branch_row") or [])
        if group == "reg":
            if len(bcov_row) < len(next_reg_cols):
                bcov_row += [0] * (len(next_reg_cols) - len(bcov_row))
            next_reg[tname] = bcov_row[: len(next_reg_cols)]
        else:
            if len(bcov_row) < len(next_func_cols):
                bcov_row += [0] * (len(next_func_cols) - len(bcov_row))
            next_func[tname] = bcov_row[: len(next_func_cols)]
        next_audit[tname] = {
            "group": group,
            "layer": layer,
            "added_in_round": round_idx,
            "source_escaped_rollout": item.get("source_escaped_rollout"),
            "reason": "augmented_gap_fill",
            "kills": [],
        }
        added_tests.append(tname)

    # 2. Append hybrid `rollout_fail:*` columns for escaped/failed rollouts onto the `BranchCov` matrix
    # (for BOTH `func` and `reg` channels so L2 and L3 augmented gap tests are guaranteed selection!)
    hybrid_cols_added: list[str] = []
    for r in audited_rollouts:
        if r.get("quadrant") not in ("FN_ESCAPED_DEFECT", "TN_CAUGHT"):
            continue
        rid = str(r["rollout_id"])
        col_id = f"rollout_fail:{rid}"
        failed_set = {str(t).split("::", 1)[-1].strip() for t in (r.get("comp_ut_failed_tests") or [])}
        for item in aug_list:
            if rid in (item.get("catches_rollouts") or []):
                failed_set.add(str(item["name"]))
        if any(t in failed_set for t in next_func):
            if col_id not in next_func_cols:
                next_func_cols.append(col_id)
                hybrid_cols_added.append(col_id)
                for t in next_func:
                    next_func[t].append(1 if t in failed_set else 0)
            else:
                c_idx = next_func_cols.index(col_id)
                for t in next_func:
                    if t in failed_set:
                        next_func[t][c_idx] = 1
        if any(t in failed_set for t in next_reg):
            if col_id not in next_reg_cols:
                next_reg_cols.append(col_id)
                if col_id not in hybrid_cols_added:
                    hybrid_cols_added.append(col_id)
                for t in next_reg:
                    next_reg[t].append(1 if t in failed_set else 0)
            else:
                c_idx = next_reg_cols.index(col_id)
                for t in next_reg:
                    if t in failed_set:
                        next_reg[t][c_idx] = 1

    # 3. Re-select K tests via `BranchCov-Reset` (preserving structural BranchCov base!)
    chosen, trace = select_branchcov_reset(
        profile,
        next_func,
        next_reg,
        next_func_cols,
        next_audit,
        reg_cols=next_reg_cols,
        eval_gate_fn=evaluate_trap_diversity_gate,
    )
    for t in chosen:
        if t in next_audit:
            next_audit[t]["reason"] = "selected"

    return {
        "round_idx": round_idx,
        "chosen_tests": chosen,
        "selection_trace": trace,
        "pruned_brittle_tests": pruned_brittle,
        "augmented_tests": added_tests,
        "hybrid_rollout_cols_added": hybrid_cols_added,
        "rows_func": next_func,
        "rows_reg": next_reg,
        "func_cols": next_func_cols,
        "reg_cols": next_reg_cols,
        "audit": next_audit,
    }


def _infer_failed_layers(failed_tests: list[str], audit: dict[str, dict[str, Any]]) -> list[str]:
    layers: list[str] = []
    for raw_t in failed_tests:
        t = str(raw_t).split("::", 1)[-1].strip()
        grp = str((audit.get(t) or {}).get("group") or "single")
        layer = GROUP_TO_LAYER.get(grp, "L1")
        if layer not in layers:
            layers.append(layer)
    return layers or ["L1"]


def _summarize_counterfactual_triplet(
    failed_rollout: dict[str, Any],
    valid_patch: str,
    primary_layer: str,
) -> dict[str, Any]:
    """Extract strictly de-identified, repo-agnostic structural contrast signals from
    `(failed_patch, failed_UT_L1/L2/L3, valid_patch)` without exposing any raw diffs or code symbols."""
    failed_patch = str(failed_rollout.get("patch") or "")
    f_files = extract_diff_py_paths(failed_patch)
    v_files = extract_diff_py_paths(valid_patch)

    def _diff_stats(diff_txt: str) -> dict[str, int]:
        added = [ln[1:] for ln in diff_txt.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        removed = [ln[1:] for ln in diff_txt.splitlines() if ln.startswith("-") and not ln.startswith("---")]
        joined = "\n".join(added)
        return {
            "added_lines": len(added),
            "removed_lines": len(removed),
            "null_or_empty_guards": len(re.findall(r"\bis\s+None\b|\bis\s+not\s+None\b|\blen\(", joined)),
            "type_or_isinstance_checks": len(re.findall(r"\bisinstance\s*\(|\bissubclass\s*\(", joined)),
            "exception_handlers": len(re.findall(r"\bexcept\b|\braise\b", joined)),
        }

    f_st = _diff_stats(failed_patch)
    v_st = _diff_stats(valid_patch)
    signals: list[str] = []
    if len(v_files) > len(f_files) and len(v_files) >= 2:
        signals.append("under_scoped_file_coverage")
    if v_st["null_or_empty_guards"] > f_st["null_or_empty_guards"]:
        signals.append("missing_null_or_empty_boundary_guard")
    if v_st["type_or_isinstance_checks"] > f_st["type_or_isinstance_checks"]:
        signals.append("missing_type_dispatch_symmetry")
    if primary_layer == "L3":
        signals.append("sibling_interface_regression")
    elif primary_layer == "L2":
        signals.append("compositional_edge_case_missed")
    if failed_rollout.get("quadrant") == "FN_ESCAPED_DEFECT" or failed_rollout.get("previously_escaped"):
        signals.append("surface_fix_passed_weak_checks_failed_oracle")

    oracle_tail = str(failed_rollout.get("oracle_tail") or "")
    err_kinds = sorted(set(re.findall(r"\b(?:AssertionError|TypeError|ValueError|KeyError|AttributeError|IndexError|RuntimeError|RecursionError|TimeoutError)\b", oracle_tail)))[:4]

    return {
        "failed_layer": primary_layer,
        "quadrant": str(failed_rollout.get("quadrant") or ""),
        "failed_files_count": len(f_files),
        "valid_files_count": len(v_files),
        "failed_added_lines": f_st["added_lines"],
        "valid_added_lines": v_st["added_lines"],
        "contrast_signals": signals or ["incomplete_root_cause_fix"],
        "observed_error_classes": err_kinds,
        "deidentified_failure_symptom": deidentify_issue_text(oracle_tail[-1200:], max_chars=240),
    }


def distill_counterfactual_experience(
    *,
    task_id: str,
    round_idx: int,
    audited_rollouts: list[dict[str, Any]],
    audit: dict[str, dict[str, Any]],
    instruction_md: str = "",
    golden_patch: str = "",
    ask_fn=None,
) -> list[dict[str, Any]]:
    """Layer-2 Experience Distillation: convert `(failed_patch, failed_UT_L1/L2/L3, valid_patch)`
    counterfactual triplets into transferable, repo-agnostic structured JSON rules (NEVER raw diffs)."""
    rules: list[dict[str, Any]] = []
    valid_rollouts = [
        r for r in audited_rollouts
        if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()
    ]
    ref_valid_patch = str(valid_rollouts[0]["patch"]) if valid_rollouts else (golden_patch or "")
    layer_defaults = {
        "L1": (
            "只修补复现脚本表面现象而未处理核心调用链根因",
            "核心功能契约在主流程输入下未满足",
            "先追踪完整调用链与状态入口，确认根因逻辑而非特判单条输入",
        ),
        "L2": (
            "主路径通过但遗漏边界类型、空值、单元素或组合输入契约",
            "局部组合边界与类型不变式被破坏",
            "修复后针对空集合、单元素、嵌套类型与等价写法组合做对称核查",
        ),
        "L3": (
            "修改共享工具或状态逻辑时无意破坏相邻兄弟接口既有行为",
            "周边未改动公开接口出现回归",
            "改动共享函数前先列出所有兄弟调用方，验证既有默认行为保持幂等与兼容",
        ),
    }

    for r in audited_rollouts:
        if r.get("quadrant") not in ("TN_CAUGHT", "FN_ESCAPED_DEFECT"):
            continue
        failed_tests = list(r.get("comp_ut_failed_tests") or [])
        layers = _infer_failed_layers(failed_tests, audit)
        primary_layer = "L3" if "L3" in layers else ("L2" if "L2" in layers else "L1")
        triplet_summary = _summarize_counterfactual_triplet(r, ref_valid_patch, primary_layer)

        rule_obj = None
        if ask_fn is not None:
            sys_p = (
                "Given a de-identified software bugfix counterfactual triplet (task brief, structural contrast "
                "between failed patch and valid patch, failure layer L1/L2/L3, and de-identified failure symptom), "
                "distill ONE concrete, general, repo-agnostic engineering avoidance rule in pure Chinese JSON with exact keys: "
                '{"anti_pattern": str, "violated_contract": str, "guardrail_check": str, "domain_tags": [str]}. '
                "STRICTLY FORBID raw diffs, file paths, or repo-specific English class/function/variable names."
            )
            usr_p = json.dumps({
                "layer": primary_layer,
                "task_brief": deidentify_issue_text(instruction_md, max_chars=300),
                "n_failed_tests": len(failed_tests),
                "quadrant": r.get("quadrant"),
                "counterfactual_triplet": triplet_summary,
            }, ensure_ascii=False)
            try:
                raw = str(ask_fn(sys_p, usr_p) or "").strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and all(isinstance(parsed.get(k), str) and parsed[k].strip() for k in ("anti_pattern", "violated_contract", "guardrail_check")):
                    joined = " ".join(parsed[k] for k in ("anti_pattern", "violated_contract", "guardrail_check"))
                    if not has_code_identifiers(joined):
                        rule_obj = parsed
            except Exception:
                rule_obj = None

        if rule_obj is None:
            anti_p, viol_c, guard_c = layer_defaults[primary_layer]
            if "under_scoped_file_coverage" in triplet_summary["contrast_signals"] and primary_layer != "L3":
                anti_p = "仅在入口单个模块局部修补而遗漏跨模块对称调用链"
                guard_c = "完成入口修复后沿完整调用链逐层排查所有跨模块对称处理点并保持状态一致"
            elif "missing_null_or_empty_boundary_guard" in triplet_summary["contrast_signals"]:
                anti_p = "修复主路径时遗漏空值、空集合或默认缺省输入的边界守卫"
                guard_c = "对新增或修改的分支显式核查空值、空容器与缺省参数下的行为不变式"
            rule_obj = {
                "anti_pattern": anti_p,
                "violated_contract": viol_c,
                "guardrail_check": guard_c,
                "domain_tags": [primary_layer.lower(), *triplet_summary["contrast_signals"][:2]],
            }

        rules.append({
            "rule_id": f"exp_{task_id}_r{round_idx}_{r['rollout_id']}",
            "layer": primary_layer,
            "source_task_id": task_id,
            "source_rollout_id": r["rollout_id"],
            "round_idx": round_idx,
            "anti_pattern": rule_obj["anti_pattern"],
            "violated_contract": rule_obj["violated_contract"],
            "guardrail_check": rule_obj["guardrail_check"],
            "domain_tags": list(rule_obj.get("domain_tags") or []),
            "contrast_signals": triplet_summary["contrast_signals"],
            "created_at": utc_now(),
        })
    return rules


def format_experience_prompt_block(rules: list[dict[str, Any]], *, max_chars: int = 1800) -> str:
    """Format retrieved repo-agnostic experience rules into a concise Solver system-prompt checklist.
    Defense-in-depth: skips any rule containing code identifiers or raw diff markers."""
    if not rules:
        return ""
    lines = ["## 跨任务工程自查清单（来自历史反事实蒸馏，通用原则非本题剧透）"]
    for idx, r in enumerate(rules, 1):
        anti = str(r.get("anti_pattern") or "").strip()
        guard = str(r.get("guardrail_check") or "").strip()
        layer = str(r.get("layer") or "L1").strip().upper()
        if not anti or not guard:
            continue
        joined = f"{anti} {guard}"
        if "diff --git" in joined or has_code_identifiers(joined):
            continue
        lines.append(f"{idx}. [{layer}] 避坑：{anti}｜自查：{guard}")
    if len(lines) == 1:
        return ""
    block = "\n".join(lines)
    return block[:max_chars]


def retrieve_experience_rules(bank_path: Path, query_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve relevant transferable experience rules from `experience_bank.jsonl`
    (100% safe on `held_out_eval` — contains zero task oracle data or raw diffs)."""
    bank_path = Path(bank_path)
    if not bank_path.is_file():
        return []
    q_tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}", (query_text or "").lower()))
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, ln in enumerate(bank_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        text = " ".join([
            str(rec.get("anti_pattern") or ""),
            str(rec.get("violated_contract") or ""),
            str(rec.get("guardrail_check") or ""),
            " ".join(str(x) for x in (rec.get("domain_tags") or [])),
        ]).lower()
        r_tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}", text))
        overlap = len(q_tokens & r_tokens)
        layer_pri = 2 if rec.get("layer") == "L3" else (1 if rec.get("layer") == "L2" else 0)
        scored.append((overlap, layer_pri, rec))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [rec for _, _, rec in scored[:top_k]]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def export_hard_negative_pairs(
    *,
    task_id: str,
    repo: str,
    instruction_md: str,
    golden_patch: str,
    round_idx: int,
    audited_rollouts: list[dict[str, Any]],
    audit: dict[str, dict[str, Any]],
    newly_caught_escaped_ids: set[str] | None = None,
    issue_source: str = "github_independent_issue",
) -> list[dict[str, Any]]:
    """Layer-3 On-Policy Hard Negative Exporter for RLVR / DPO / GRPO.

    Prioritizes the highest-gradient on-policy negatives:
      1) `previously_escaped_newly_caught`: escaped Round r Comp-UT, caught by Round r+1 augmented UT;
      2) `L1_passed_L3_regressed`: fixed primary bug (`L1`/`single` all passed) but broke `L3` (`reg`);
      3) `L1_passed_L2_boundary_missed`: passed `L1` but missed `L2` (`pair`) compositional contracts.
    """
    caught_escaped = newly_caught_escaped_ids or set()
    valid_rollouts = [r for r in audited_rollouts if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()]
    # Prefer the valid rollout with the LOWEST behavioral_penalty (cleanest non-spinning trajectory!)
    valid_rollouts.sort(key=lambda r: (_safe_float(r.get("behavioral_penalty"), 0.0), str(r.get("rollout_id") or "")))
    clean_valid = [r for r in valid_rollouts if str(r.get("trajectory_quality") or "high") != "degenerate"]
    best_valid = clean_valid[0] if clean_valid else (valid_rollouts[0] if valid_rollouts else None)
    chosen_patch = str((best_valid["patch"] if best_valid else golden_patch) or "").strip()
    chosen_rollout_id = str(best_valid.get("rollout_id") or "") if best_valid else ""
    chosen_source = f"rollout:{chosen_rollout_id}" if best_valid else "golden_patch"

    l1_tests = {t for t, a in audit.items() if a.get("group") == "single" and a.get("reason") == "selected"}
    l2_tests = {t for t, a in audit.items() if a.get("group") == "pair" and a.get("reason") == "selected"}
    l3_tests = {t for t, a in audit.items() if a.get("group") == "reg" and a.get("reason") == "selected"}

    pairs: list[dict[str, Any]] = []
    for r in audited_rollouts:
        quad = r.get("quadrant")
        patch_txt = str(r.get("patch") or "").strip()
        if not patch_txt:
            continue
        rid = str(r["rollout_id"])
        t_qual = str(r.get("trajectory_quality") or "high")
        b_pen = _safe_float(r.get("behavioral_penalty"), 0.0)
        s_rew = r.get("shaped_reward")
        b_metrics = r.get("behavioral_metrics") or {}
        if quad in ("TP_CORRECT", "FP_BRITTLE_REJECTION"):
            # Process-penalty negative: valid outcome but degenerate spinning/hack-attempt trajectory
            if (
                t_qual == "degenerate"
                and chosen_patch
                and rid != chosen_rollout_id
                and f"rollout:{rid}" != chosen_source
                and patch_txt != chosen_patch
            ):
                pairs.append({
                    "pair_id": f"hn_{task_id}_r{round_idx}_{rid}_proc",
                    "task_id": task_id,
                    "repo": repo,
                    "round_idx": round_idx,
                    "issue_source": issue_source,
                    "agent_driver": r.get("agent_driver"),
                    "negative_type": "degenerate_process_negative",
                    "failed_layer": "process",
                    "failed_tests": [],
                    "comp_ut_pass_rate": _safe_float(r.get("comp_ut_pass_rate"), 1.0),
                    "behavioral_penalty": b_pen,
                    "shaped_reward": s_rew,
                    "trajectory_quality": t_qual,
                    "penalty_reasons": list(b_metrics.get("penalty_reasons") or []),
                    "instruction": instruction_md,
                    "chosen_source": chosen_source,
                    "chosen_patch": chosen_patch,
                    "rejected_rollout_id": rid,
                    "rejected_patch": patch_txt,
                })
            continue
        if quad not in ("TN_CAUGHT", "FN_ESCAPED_DEFECT"):
            continue
        if not chosen_patch or patch_txt == chosen_patch or (chosen_rollout_id and rid == chosen_rollout_id):
            continue
        failed_set = {str(t).split("::", 1)[-1].strip() for t in (r.get("comp_ut_failed_tests") or [])}
        l1_failed = bool(failed_set & l1_tests)
        l2_failed = bool(failed_set & l2_tests)
        l3_failed = bool(failed_set & l3_tests)

        if quad == "FN_ESCAPED_DEFECT" or rid in caught_escaped:
            neg_type = "previously_escaped_newly_caught" if rid in caught_escaped else "escaped_reward_hack_negative"
            failed_layer = "L3" if l3_failed else ("L2" if l2_failed else ("L1" if l1_failed else "L2_or_L3"))
        elif (not l1_failed) and l3_failed:
            neg_type = "L1_passed_L3_regressed"
            failed_layer = "L3"
        elif (not l1_failed) and l2_failed:
            neg_type = "L1_passed_L2_boundary_missed"
            failed_layer = "L2"
        else:
            # Skip easy zero-progress negatives unless they had partial pass rate >= 0.25
            if _safe_float(r.get("comp_ut_pass_rate"), 0.0) < 0.25:
                continue
            neg_type = "partial_fix_hard_negative"
            failed_layer = "L1"

        pairs.append({
            "pair_id": f"hn_{task_id}_r{round_idx}_{rid}",
            "task_id": task_id,
            "repo": repo,
            "round_idx": round_idx,
            "issue_source": issue_source,
            "agent_driver": r.get("agent_driver"),
            "negative_type": neg_type,
            "failed_layer": failed_layer,
            "failed_tests": sorted(failed_set),
            "comp_ut_pass_rate": _safe_float(r.get("comp_ut_pass_rate"), 0.0),
            "behavioral_penalty": b_pen,
            "shaped_reward": s_rew,
            "trajectory_quality": t_qual,
            "penalty_reasons": list(b_metrics.get("penalty_reasons") or []),
            "instruction": instruction_md,
            "chosen_source": chosen_source,
            "chosen_patch": chosen_patch,
            "rejected_rollout_id": rid,
            "rejected_patch": patch_txt,
        })
    return pairs


def _append_jsonl(path: Path, records: list[dict[str, Any]], *, dedup_key: str | None = None) -> int:
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if dedup_key and path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                val = json.loads(ln).get(dedup_key)
                if val is not None:
                    seen.add(str(val))
            except Exception:
                continue
    written = 0
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            if dedup_key:
                kv = str(rec.get(dedup_key) or "")
                if kv and kv in seen:
                    continue
                if kv:
                    seen.add(kv)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def run_coevolution_round(
    task_dir: Path,
    *,
    round_idx: int = 1,
    split: str = "train_build",
    profile: ExperienceProfile | None = None,
    oracle_results: dict[str, dict[str, Any]] | None = None,
    augmented_tests: list[dict[str, Any]] | None = None,
    auto_augment: bool = False,
    augment_ask_fn=None,
    regrade_in_docker: bool = False,
    apply_to_task: bool = False,
    experience_ask_fn=None,
    bank_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one full Verifier-Solver co-evolution round on a frozen task directory.
    When `auto_augment=True` on `split="train_build"`, automatically synthesizes & Docker-verifies
    targeted gap tests for every `FN_ESCAPED_DEFECT`, prunes brittle `FP_BRITTLE_REJECTION` tests,
    re-selects `K` via `BranchCov-Reset`, writes `test_suite_evolved.py`, and re-grades all rollouts
    to produce exact before-vs-after verifier accuracy / escape_rate / false_rejection_rate metrics."""
    require_train_build_split(split)
    task_dir = Path(task_dir).resolve()
    prof = profile or load_profile("general_tiered")
    manifest = json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8"))
    instr_md = (task_dir / "instruction.md").read_text(encoding="utf-8")
    golden_patch = (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8")

    # Collect Stage 3 rollouts from `model_trials/*/result.json` + `answer.patch`
    rollouts: list[dict[str, Any]] = []
    rollout_patches: dict[str, str] = {}
    trials_root = task_dir / "model_trials"
    if trials_root.is_dir():
        for res_p in sorted(trials_root.glob("*/result.json")):
            res = validate_trial_result(json.loads(res_p.read_text(encoding="utf-8")))
            if res.get("infra_error"):
                continue
            patch_p = res_p.parent / "answer.patch"
            patch_txt = patch_p.read_text(encoding="utf-8", errors="ignore") if patch_p.is_file() else ""
            rid = res_p.parent.name
            rollout_patches[rid] = patch_txt
            rollouts.append({
                "rollout_id": rid,
                "model_id": res.get("model_id"),
                "agent_driver": res.get("agent_driver"),
                "comp_ut_passed": bool(res.get("whole_task_score") == 1),
                "comp_ut_pass_rate": float(res.get("ut_pass_rate", 0.0)),
                "comp_ut_failed_tests": list(res.get("failed_tests") or []),
                "behavioral_penalty": float(res.get("behavioral_penalty", 0.0)),
                "shaped_reward": res.get("shaped_reward"),
                "trajectory_quality": res.get("trajectory_quality", "high"),
                "behavioral_metrics": res.get("behavioral_metrics") or {},
                "patch": patch_txt,
            })

    if oracle_results is None:
        oracle_results = evaluate_rollouts_against_oracle_in_docker(task_dir, rollout_patches, split=split)

    # Identify active verifier suite coming INTO this round
    prev_dir = task_dir / "coevolution" / f"round_{round_idx - 1}"
    active_suite_path = (
        (prev_dir / "test_suite_evolved.py")
        if (round_idx > 1 and (prev_dir / "test_suite_evolved.py").is_file())
        else (task_dir / "tests" / "test_suite.py")
    )
    active_suite_code = active_suite_path.read_text(encoding="utf-8") if active_suite_path.is_file() else ""

    # Multi-round freshness guarantee: whenever regrading live in Docker, re-evaluate all
    # accumulated rollouts against the CURRENT active verifier suite so Round r NEVER acts on
    # stale Round-0 `model_trials/*/result.json` (eliminates infinite re-augment loops!).
    if active_suite_code.strip() and rollout_patches and (regrade_in_docker or (round_idx > 1 and auto_augment)):
        live_pre = evaluate_suite_on_patches_in_docker(task_dir, active_suite_code, rollout_patches)
        for r in rollouts:
            rid = str(r["rollout_id"])
            lr = live_pre.get(rid) or {}
            if lr.get("applied"):
                r["comp_ut_passed"] = bool(lr.get("passed", False))
                r["comp_ut_pass_rate"] = round(int(lr.get("passed_count", 0)) / max(1, int(lr.get("total_count", 1))), 4)
                r["comp_ut_failed_tests"] = list(lr.get("failed_tests") or [])

    audited, round_metrics = audit_rollouts_against_oracle(rollouts, oracle_results, split=split)

    # Load existing test code map (including append-only cross-round augmented pool)
    aug_pool_path = task_dir / "coevolution" / "augmented_pool.py"
    code_sources = [
        active_suite_path,
        aug_pool_path,
        task_dir / "tests" / "test_suite.py",
        task_dir / "comput_run" / "structured_comp_matched.py",
    ]
    code_map = extract_test_functions_map(code_sources, comput_cache_dir=task_dir / "comput_cache")

    # Load current matrix & audit (prefer previous coevolution round, else `comput_run/`)
    mat_src = (prev_dir / "matrix.json") if (round_idx > 1 and (prev_dir / "matrix.json").is_file()) else (task_dir / "comput_run" / "matrix.json")
    aud_src = (prev_dir / "audit.json") if (round_idx > 1 and (prev_dir / "audit.json").is_file()) else (task_dir / "comput_run" / "audit.json")
    mat_data = json.loads(mat_src.read_text(encoding="utf-8"))
    audit_data = json.loads(aud_src.read_text(encoding="utf-8"))

    # Convergence check: if 0 escapes AND 0 false rejections AND no external augmented tests -> stable fixed point!
    n_fn = round_metrics["counts"]["FN_ESCAPED_DEFECT"]
    n_fp = round_metrics["counts"]["FP_BRITTLE_REJECTION"]
    converged = (n_fn == 0 and n_fp == 0 and not augmented_tests and bool(active_suite_code.strip()))

    out_dir = task_dir / "coevolution" / f"round_{round_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    evolved_suite_path = out_dir / "test_suite_evolved.py"

    if converged:
        # Clean idempotent carry-forward: 0 LLM calls, 0 suite churn, preserve previous state identically
        evolved_suite_path.write_text(active_suite_code, encoding="utf-8")
        write_json(out_dir / "matrix.json", mat_data)
        write_json(out_dir / "audit.json", audit_data)
        prev_trace_p = prev_dir / "selection_trace.json"
        if prev_trace_p.is_file():
            prev_trace = json.loads(prev_trace_p.read_text(encoding="utf-8"))
        else:
            prev_trace = {"reset_rounds": 0}
        write_json(out_dir / "selection_trace.json", prev_trace)
        chosen_existing = [
            n.name for n in ast.parse(active_suite_code).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
        ]
        # Even when the Verifier is already converged on Round 1 (FN=0, FP=0 -> zero suite churn),
        # still distill counterfactual rules & export on-policy hard negatives from TN_CAUGHT rollouts!
        conv_exp_rules: list[dict[str, Any]] = []
        conv_hard_negs: list[dict[str, Any]] = []
        if round_idx == 1 and any(r.get("quadrant") == "TN_CAUGHT" for r in audited):
            conv_exp_rules = distill_counterfactual_experience(
                task_id=manifest["task_id"],
                round_idx=round_idx,
                audited_rollouts=audited,
                audit=audit_data,
                instruction_md=instr_md,
                golden_patch=golden_patch,
                ask_fn=experience_ask_fn,
            )
            conv_hard_negs = export_hard_negative_pairs(
                task_id=manifest["task_id"],
                repo=str(manifest.get("source_repository") or "").replace("https://github.com/", ""),
                instruction_md=instr_md,
                golden_patch=golden_patch,
                round_idx=round_idx,
                audited_rollouts=audited,
                audit=audit_data,
                issue_source=str(manifest.get("issue_source") or "github_independent_issue"),
            )
            bank_root = Path(bank_dir) if bank_dir else (task_dir / "coevolution")
            _append_jsonl(bank_root / "experience_bank.jsonl", conv_exp_rules, dedup_key="rule_id")
            _append_jsonl(bank_root / "hard_negatives.jsonl", conv_hard_negs, dedup_key="pair_id")
        report = {
            "task_id": manifest["task_id"],
            "round_idx": round_idx,
            "split": split,
            "generated_at": utc_now(),
            "converged": True,
            "rolled_back": False,
            "rollback_reason": None,
            "oracle_golden_passed": bool((oracle_results.get("golden") or {}).get("passed", False)),
            "verifier_metrics": round_metrics,
            "after_verifier_metrics": round_metrics,
            "after_golden_passed": True,
            "after_rollout_outcomes": [
                {
                    "rollout_id": x["rollout_id"],
                    "quadrant": x["quadrant"],
                    "comp_ut_passed": x["comp_ut_passed"],
                    "comp_ut_pass_rate": x["comp_ut_pass_rate"],
                    "comp_ut_failed_tests": x["comp_ut_failed_tests"],
                }
                for x in audited
            ],
            "evolved_suite_path": str(evolved_suite_path),
            "applied_to_task": False,
            "pruned_brittle_tests": [],
            "augmented_tests": [],
            "hybrid_rollout_cols_added": [],
            "chosen_tests": chosen_existing,
            "k_actual": len(chosen_existing),
            "reset_rounds": prev_trace.get("reset_rounds", 0),
            "experience_rules_count": len(conv_exp_rules),
            "hard_negatives_count": len(conv_hard_negs),
            "audited_rollouts": [{k: v for k, v in r.items() if k != "patch"} for r in audited],
        }
        write_json(out_dir / "coevolution_report.json", report)
        return report

    eff_aug_tests = list(augmented_tests or [])
    if auto_augment and n_fn > 0:
        ask_cb = augment_ask_fn
        if ask_cb is None:
            H = load_harness()
            strong_key = H.load_sub2api_astra_key()
            ep = resolve_role_endpoint("verifier_func", api_key=strong_key)

            def _default_aug_ask(sys_p: str, usr_p: str) -> str:
                txt, _, _ = call_llm_unified(
                    sys_p,
                    usr_p,
                    base_url=ep["base_url"],
                    api_key=ep["api_key"],
                    model=ep["model"],
                    api_mode=ep["api_mode"],
                    bypass_proxy=ep["bypass_proxy"],
                    max_tokens=4096,
                    timeout=180,
                )
                return txt

            ask_cb = _default_aug_ask
        auto_specs, auto_code = auto_augment_escaped_defects_in_docker(
            task_dir,
            audited_rollouts=audited,
            instruction_md=instr_md,
            existing_code_map=code_map,
            round_idx=round_idx,
            ask_fn=ask_cb,
            split=split,
            func_cols=(mat_data.get("columns") or {}).get("func") or [],
            reg_cols=(mat_data.get("columns") or {}).get("reg") or [],
        )
        eff_aug_tests.extend(auto_specs)
        code_map.update(auto_code)
        if auto_code:
            aug_pool_path.parent.mkdir(parents=True, exist_ok=True)
            existing_pool = aug_pool_path.read_text(encoding="utf-8") if aug_pool_path.is_file() else ""
            added_chunks = [code.rstrip() + "\n" for name, code in auto_code.items() if f"def {name}(" not in existing_pool]
            if added_chunks:
                aug_pool_path.write_text((existing_pool.rstrip() + "\n\n" if existing_pool.strip() else "") + "\n\n".join(added_chunks) + "\n", encoding="utf-8")

    evolved = evolve_verifier_pool_one_round(
        profile=prof,
        audited_rollouts=audited,
        rows_func=(mat_data.get("rows") or {}).get("func") or {},
        rows_reg=(mat_data.get("rows") or {}).get("reg") or {},
        func_cols=(mat_data.get("columns") or {}).get("func") or [],
        reg_cols=(mat_data.get("columns") or {}).get("reg") or [],
        audit=audit_data,
        round_idx=round_idx,
        augmented_tests=eff_aug_tests,
        split=split,
    )

    evolved_suite_code = assemble_evolved_suite(evolved["chosen_tests"], code_map)
    if evolved_suite_code.strip():
        evolved_suite_path.write_text(evolved_suite_code, encoding="utf-8")

    after_metrics = None
    after_golden_passed = None
    after_rollout_outcomes = None
    re_audited = None
    rolled_back = False
    rollback_reason = None
    if regrade_in_docker and evolved_suite_code.strip():
        regrade_patches = {"nop": "", "golden": golden_patch, **rollout_patches}
        re_res = evaluate_suite_on_patches_in_docker(task_dir, evolved_suite_code, regrade_patches)
        after_golden_passed = bool((re_res.get("golden") or {}).get("passed", False))
        re_rollouts = []
        for r in rollouts:
            rid = str(r["rollout_id"])
            rr = re_res.get(rid) or {}
            re_passed = bool(rr.get("passed", False))
            re_rate = round(int(rr.get("passed_count", 0)) / max(1, int(rr.get("total_count", 1))), 4)
            b_pen = float(r.get("behavioral_penalty", 0.0))
            re_shaped = (
                round(max(0.55, 1.0 - b_pen), 4)
                if re_passed
                else round(max(-0.50, min(0.50, re_rate * 0.50) - b_pen), 4)
            )
            re_rollouts.append({
                **r,
                "comp_ut_passed": re_passed,
                "comp_ut_pass_rate": re_rate,
                "comp_ut_failed_tests": list(rr.get("failed_tests") or []),
                "shaped_reward": re_shaped,
            })
        re_audited, after_metrics = audit_rollouts_against_oracle(re_rollouts, oracle_results, split=split)
        after_rollout_outcomes = [
            {
                "rollout_id": x["rollout_id"],
                "quadrant": x["quadrant"],
                "comp_ut_passed": x["comp_ut_passed"],
                "comp_ut_pass_rate": x["comp_ut_pass_rate"],
                "comp_ut_failed_tests": x["comp_ut_failed_tests"],
            }
            for x in re_audited
        ]

        # Non-regression rollback guardrail: NEVER accept a round that breaks golden or degrades accuracy / increases false rejections!
        if not after_golden_passed:
            rolled_back = True
            rollback_reason = "evolved_suite_failed_golden"
        elif after_metrics["false_rejection_rate"] > round_metrics["false_rejection_rate"]:
            rolled_back = True
            rollback_reason = f"false_rejection_regressed({round_metrics['false_rejection_rate']}->{after_metrics['false_rejection_rate']})"
        elif after_metrics["verifier_accuracy"] < round_metrics["verifier_accuracy"]:
            rolled_back = True
            rollback_reason = f"accuracy_regressed({round_metrics['verifier_accuracy']}->{after_metrics['verifier_accuracy']})"

        if rolled_back and active_suite_code.strip():
            evolved_suite_path.write_text(active_suite_code, encoding="utf-8")
            write_json(out_dir / "matrix.json", mat_data)
            write_json(out_dir / "audit.json", audit_data)
        elif apply_to_task and after_golden_passed:
            (task_dir / "tests" / "test_suite.py").write_text(evolved_suite_code, encoding="utf-8")

    newly_caught = {
        str(rid)
        for item in eff_aug_tests
        for rid in (item.get("catches_rollouts") or [])
    }
    pre_escaped_ids = {str(r["rollout_id"]) for r in audited if r.get("quadrant") == "FN_ESCAPED_DEFECT"}
    if not rolled_back:
        distill_audit = evolved["audit"]
        if re_audited is not None:
            distill_rollouts = [
                {**r, "previously_escaped": str(r["rollout_id"]) in pre_escaped_ids}
                for r in re_audited
            ]
        else:
            distill_rollouts = []
            for r in audited:
                rid = str(r["rollout_id"])
                extra_failed = [
                    str(item["name"])
                    for item in eff_aug_tests
                    if rid in (item.get("catches_rollouts") or [])
                ]
                merged_failed = sorted(set(list(r.get("comp_ut_failed_tests") or []) + extra_failed))
                distill_rollouts.append({
                    **r,
                    "comp_ut_failed_tests": merged_failed,
                    "previously_escaped": rid in pre_escaped_ids,
                })
    else:
        distill_audit = audit_data
        distill_rollouts = audited

    exp_rules = distill_counterfactual_experience(
        task_id=manifest["task_id"],
        round_idx=round_idx,
        audited_rollouts=distill_rollouts,
        audit=distill_audit,
        instruction_md=instr_md,
        golden_patch=golden_patch,
        ask_fn=experience_ask_fn,
    )
    hard_negs = export_hard_negative_pairs(
        task_id=manifest["task_id"],
        repo=str(manifest.get("source_repository") or "").replace("https://github.com/", ""),
        instruction_md=instr_md,
        golden_patch=golden_patch,
        round_idx=round_idx,
        audited_rollouts=distill_rollouts,
        audit=distill_audit,
        newly_caught_escaped_ids=newly_caught,
        issue_source=str(manifest.get("issue_source") or "github_independent_issue"),
    )

    if not rolled_back:
        write_json(
            out_dir / "matrix.json",
            {
                "rows": {"func": evolved["rows_func"], "reg": evolved["rows_reg"]},
                "columns": {"func": evolved["func_cols"], "reg": evolved["reg_cols"]},
            },
        )
        write_json(out_dir / "audit.json", evolved["audit"])
    write_json(out_dir / "selection_trace.json", evolved["selection_trace"])

    bank_root = Path(bank_dir) if bank_dir else (task_dir / "coevolution")
    _append_jsonl(bank_root / "experience_bank.jsonl", exp_rules, dedup_key="rule_id")
    _append_jsonl(bank_root / "hard_negatives.jsonl", hard_negs, dedup_key="pair_id")
    from reviewer_mill import export_rollouts_to_proof_artifacts
    export_rollouts_to_proof_artifacts(task_dir, distill_rollouts)

    report = {
        "task_id": manifest["task_id"],
        "round_idx": round_idx,
        "split": split,
        "generated_at": utc_now(),
        "converged": False,
        "rolled_back": rolled_back,
        "rollback_reason": rollback_reason,
        "oracle_golden_passed": bool((oracle_results.get("golden") or {}).get("passed", False)),
        "verifier_metrics": round_metrics,
        "after_verifier_metrics": after_metrics,
        "after_golden_passed": after_golden_passed,
        "after_rollout_outcomes": after_rollout_outcomes,
        "evolved_suite_path": str(evolved_suite_path) if evolved_suite_code.strip() else None,
        "applied_to_task": bool(apply_to_task and after_golden_passed and not rolled_back),
        "pruned_brittle_tests": evolved["pruned_brittle_tests"],
        "augmented_tests": evolved["augmented_tests"],
        "hybrid_rollout_cols_added": evolved["hybrid_rollout_cols_added"],
        "chosen_tests": evolved["chosen_tests"],
        "k_actual": len(evolved["chosen_tests"]),
        "reset_rounds": evolved["selection_trace"].get("reset_rounds", 0),
        "experience_rules_count": len(exp_rules),
        "hard_negatives_count": len(hard_negs),
        "audited_rollouts": [
            {k: v for k, v in r.items() if k != "patch"}
            for r in audited
        ],
    }
    write_json(out_dir / "coevolution_report.json", report)
    return report


def run_coevolution_loop(
    task_dir: Path,
    *,
    max_rounds: int = 3,
    split: str = "train_build",
    profile: ExperienceProfile | None = None,
    auto_augment: bool = False,
    regrade_in_docker: bool = False,
    apply_to_task: bool = False,
    oracle_results: dict[str, dict[str, Any]] | None = None,
    augment_ask_fn=None,
    experience_ask_fn=None,
    bank_dir: Path | None = None,
) -> dict[str, Any]:
    """Run multi-round Verifier-Solver co-evolution on a `train_build` task directory,
    stopping cleanly on convergence or non-regression rollback."""
    require_train_build_split(split)
    rounds: list[dict[str, Any]] = []
    for r_idx in range(1, max(1, int(max_rounds)) + 1):
        rep = run_coevolution_round(
            task_dir,
            round_idx=r_idx,
            split=split,
            profile=profile,
            oracle_results=oracle_results,
            auto_augment=auto_augment,
            augment_ask_fn=augment_ask_fn,
            regrade_in_docker=regrade_in_docker,
            apply_to_task=apply_to_task,
            experience_ask_fn=experience_ask_fn,
            bank_dir=bank_dir,
        )
        rounds.append(rep)
        if rep.get("converged") or rep.get("rolled_back"):
            break
    first = rounds[0] if rounds else {}
    last = rounds[-1] if rounds else {}
    summary = {
        "task_id": first.get("task_id"),
        "split": split,
        "rounds_executed": len(rounds),
        "converged": bool(last.get("converged")),
        "rolled_back": bool(last.get("rolled_back")),
        "initial_verifier_metrics": first.get("verifier_metrics"),
        "final_verifier_metrics": last.get("after_verifier_metrics") or last.get("verifier_metrics"),
        "total_pruned": sum(len(r.get("pruned_brittle_tests") or []) for r in rounds),
        "total_augmented": sum(len(r.get("augmented_tests") or []) for r in rounds),
        "total_experience_rules": sum(int(r.get("experience_rules_count") or 0) for r in rounds),
        "total_hard_negatives": sum(int(r.get("hard_negatives_count") or 0) for r in rounds),
        "evolved_suite_path": last.get("evolved_suite_path"),
        "applied_to_task": any(bool(r.get("applied_to_task")) for r in rounds),
        "rounds": rounds,
    }
    write_json(Path(task_dir).resolve() / "coevolution" / "coevolution_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Run Verifier-Solver Co-Evolution Flywheel Round(s) on a frozen task.")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=0, help="If >0, run multi-round convergence loop 1..max_rounds")
    ap.add_argument("--split", choices=("train_build", "held_out_eval"), default="train_build")
    ap.add_argument("--profile", default="general_tiered")
    ap.add_argument("--auto-augment", action="store_true", help="Synthesize & Docker-verify targeted gap tests for FN_ESCAPED_DEFECT rollouts")
    ap.add_argument("--regrade", action="store_true", help="Re-grade all rollouts + golden on evolved test suite in Docker for before/after metrics")
    ap.add_argument("--apply-to-task", action="store_true", help="Replace task tests/test_suite.py with evolved suite when golden passes 100%%")
    ap.add_argument("--bank-dir", default=None)
    a = ap.parse_args()
    prof = load_profile(a.profile)
    if a.max_rounds > 0:
        summary = run_coevolution_loop(
            Path(a.task_dir),
            max_rounds=a.max_rounds,
            split=a.split,
            profile=prof,
            auto_augment=a.auto_augment,
            regrade_in_docker=a.regrade or a.auto_augment or a.apply_to_task,
            apply_to_task=a.apply_to_task,
            bank_dir=Path(a.bank_dir) if a.bank_dir else None,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "rounds"}, ensure_ascii=False, indent=2))
        return
    rep = run_coevolution_round(
        Path(a.task_dir),
        round_idx=a.round,
        split=a.split,
        profile=prof,
        auto_augment=a.auto_augment,
        regrade_in_docker=a.regrade or a.auto_augment or a.apply_to_task,
        apply_to_task=a.apply_to_task,
        bank_dir=Path(a.bank_dir) if a.bank_dir else None,
    )
    print(json.dumps({
        "task_id": rep["task_id"],
        "round": rep["round_idx"],
        "oracle_golden_passed": rep["oracle_golden_passed"],
        "before_verifier_metrics": rep["verifier_metrics"],
        "after_verifier_metrics": rep["after_verifier_metrics"],
        "after_golden_passed": rep["after_golden_passed"],
        "pruned": rep["pruned_brittle_tests"],
        "augmented": rep["augmented_tests"],
        "hybrid_cols": rep["hybrid_rollout_cols_added"],
        "k_actual": rep["k_actual"],
        "evolved_suite_path": rep["evolved_suite_path"],
        "applied_to_task": rep["applied_to_task"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
