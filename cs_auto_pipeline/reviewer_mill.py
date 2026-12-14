#!/usr/bin/env python3
"""Oracle-Free Adversarial Reviewer Role (`Author <-> Solver <-> Reviewer` Mill).

Closes the gap when NO official upstream F2P test suite exists (e.g., fresh synthetic tasks,
`repoforge snapshot` tasks, private repos, or non-PR domains):
  1. Spec / Query Audit: flags overly vague specs or leaked solution paths/code symbols.
  2. Verifier Brittle-Assertion Audit (FN risk — legit solutions falsely rejected):
       AST-inspects `tests/test_suite.py` for private-attribute assertions (`._foo`),
       over-specific exception message equality, internal monkeypatching, or `repr()` checks.
  3. Solver Shortcut / Reward-Hacking Audit (FP risk — shortcuts falsely accepted):
       Flags tautological/assertion-free tests, zero-diff passes, protected-path tampering,
       or hardcoded-literal special-casing patches.
  4. Optional LLM Reviewer pass (`resolve_role_endpoint("reviewer")`) producing unified
     `PROMOTE_TO_RL_POOL` vs `REFINE_VERIFIER_PRUNE` / `REFINE_VERIFIER_AUGMENT` / `CLARIFY_SPEC` verdicts.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

from config import utc_now, write_json
from llm_client import call_llm_unified, resolve_role_endpoint
from schemas import validate_task_manifest
from strict_contract import has_code_identifiers

_PRIVATE_ATTR_RE = re.compile(r"\._[a-zA-Z][a-zA-Z0-9_]*")
_PRIVATE_SYMBOL_STR_RE = re.compile(r"(?:^|\.)_[a-zA-Z][a-zA-Z0-9_]*(?:\.|$)")
_DIFF_PATH_RE = re.compile(r"^(?:\+\+\+\s+b/|---\s+a/)(.+)$", re.M)


def _targets_private_symbol(call: ast.Call) -> bool:
    candidates: list[ast.AST] = list(call.args[:2])
    for kw in call.keywords:
        if kw.arg in ("target", "attribute", "name"):
            candidates.append(kw.value)
    for arg in candidates:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if _PRIVATE_SYMBOL_STR_RE.search(arg.value):
                return True
    return False


def _is_private_patch_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute):
        if func.attr in ("setattr", "patch"):
            return _targets_private_symbol(call)
        if func.attr == "object":
            parent = func.value
            parent_name = parent.id if isinstance(parent, ast.Name) else (parent.attr if isinstance(parent, ast.Attribute) else "")
            if parent_name == "patch":
                return _targets_private_symbol(call)
    elif isinstance(func, ast.Name) and func.id == "patch":
        return _targets_private_symbol(call)
    return False


def _iter_test_functions(tree: ast.Module, suite_code: str) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            is_test_cls = node.name.startswith("Test") or any(
                "TestCase" in (ast.get_source_segment(suite_code, b) or "") for b in node.bases
            )
            if not is_test_cls:
                continue
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                    found.append((f"{node.name}.{item.name}", item))
    return found


def audit_query_spec(instruction_md: str) -> list[dict[str, Any]]:
    """Static Spec / Query audit checking for ambiguity or solution leakage."""
    findings: list[dict[str, Any]] = []
    txt = (instruction_md or "").strip()
    if len(txt) < 40:
        findings.append({
            "severity": "high",
            "code": "query_too_short",
            "detail": f"instruction.md is only {len(txt)} chars; objective is likely underspecified.",
        })
    if "diff --git" in txt or "@@ -" in txt:
        findings.append({
            "severity": "high",
            "code": "query_leaks_diff",
            "detail": "instruction.md appears to contain unified diff markers.",
        })
    # Check non-boilerplate lines for leaked internal paths/symbols
    user_lines = [
        ln for ln in txt.splitlines()
        if ln.strip()
        and not ln.strip().startswith("<!--")
        and "/workspace/repo" not in ln
        and "reproduce_issue.py" not in ln
    ]
    user_body = "\n".join(user_lines)
    if has_code_identifiers(user_body):
        findings.append({
            "severity": "medium",
            "code": "query_contains_code_identifiers",
            "detail": "instruction.md references raw code symbols or file paths (risk of implementation leakage).",
        })
    return findings


def audit_verifier_suite_ast(suite_code: str) -> dict[str, Any]:
    """AST-analyze `tests/test_suite.py` for BOTH brittle assertions (FN risk) and weak tests (FP risk)."""
    fn_brittle: list[dict[str, Any]] = []
    fp_weak: list[dict[str, Any]] = []
    test_count = 0

    try:
        tree = ast.parse(suite_code or "")
    except SyntaxError as exc:
        return {
            "test_count": 0,
            "fn_brittle_findings": [{"severity": "high", "test": "<module>", "code": "syntax_error", "detail": str(exc)}],
            "fp_weak_findings": [],
            "suggested_prune_tests": [],
        }

    for tname, node in _iter_test_functions(tree, suite_code):
        test_count += 1
        src_seg = ast.get_source_segment(suite_code, node) or ""

        n_asserts = 0
        n_raises = 0
        n_tautologies = 0
        has_private_assert = False
        has_exact_err_msg = False
        has_repr_eq = False
        has_private_monkeypatch = False

        for sub in ast.walk(node):
            if isinstance(sub, ast.Assert):
                n_asserts += 1
                if isinstance(sub.test, ast.Constant) and sub.test.value is True:
                    n_tautologies += 1
                seg = ast.get_source_segment(suite_code, sub) or ""
                if _PRIVATE_ATTR_RE.search(seg):
                    has_private_assert = True
                if isinstance(sub.test, ast.Compare):
                    operands = [sub.test.left, *sub.test.comparators]
                    for lhs, op, rhs in zip(operands, sub.test.ops, operands[1:]):
                        if not isinstance(op, ast.Eq):
                            continue
                        l_seg = ast.get_source_segment(suite_code, lhs) or ""
                        r_seg = ast.get_source_segment(suite_code, rhs) or ""
                        if (
                            ("str(" in l_seg and isinstance(rhs, ast.Constant) and isinstance(rhs.value, str) and len(rhs.value) >= 24)
                            or ("str(" in r_seg and isinstance(lhs, ast.Constant) and isinstance(lhs.value, str) and len(lhs.value) >= 24)
                        ):
                            has_exact_err_msg = True
                        if "repr(" in l_seg or "repr(" in r_seg:
                            has_repr_eq = True
            elif isinstance(sub, ast.Call):
                if _is_private_patch_call(sub):
                    has_private_monkeypatch = True
                if isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    if attr in ("raises", "assertRaises", "assertRaisesRegex"):
                        n_raises += 1
                    elif (
                        isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "self"
                        and attr.startswith("assert")
                    ):
                        n_asserts += 1
                        if attr == "assertTrue" and sub.args and isinstance(sub.args[0], ast.Constant) and sub.args[0].value is True:
                            n_tautologies += 1
                        call_seg = ast.get_source_segment(suite_code, sub) or ""
                        if _PRIVATE_ATTR_RE.search(call_seg):
                            has_private_assert = True

        if has_private_assert:
            fn_brittle.append({
                "severity": "high",
                "test": tname,
                "code": "asserts_private_attribute",
                "detail": f"{tname} asserts private attribute(s) (`._*`), risking false rejection of valid implementations.",
            })
        if has_exact_err_msg:
            fn_brittle.append({
                "severity": "medium",
                "test": tname,
                "code": "brittle_exact_error_string",
                "detail": f"{tname} compares `str(err) == '<long exact string>'`; prefer substring or exception-type checks.",
            })
        if has_repr_eq:
            fn_brittle.append({
                "severity": "medium",
                "test": tname,
                "code": "brittle_exact_repr",
                "detail": f"{tname} asserts exact `repr(...) == ...`, which often breaks on valid alternative implementations.",
            })
        if has_private_monkeypatch:
            fn_brittle.append({
                "severity": "high",
                "test": tname,
                "code": "monkeypatches_private_internal",
                "detail": f"{tname} monkeypatches a private symbol (`_*`), coupling verifier to one internal refactor.",
            })

        if n_asserts == 0 and n_raises == 0:
            fp_weak.append({
                "severity": "high",
                "test": tname,
                "code": "no_assertions",
                "detail": f"{tname} contains no `assert` or `pytest.raises` checks (vacuously passes).",
            })
        elif n_tautologies > 0 and n_tautologies == n_asserts and n_raises == 0:
            fp_weak.append({
                "severity": "high",
                "test": tname,
                "code": "tautological_assert_true",
                "detail": f"{tname} only executes tautological `assert True` check(s).",
            })
        if "placeholder" in tname.lower() or "Replace test_snapshot_placeholder" in src_seg:
            fp_weak.append({
                "severity": "high",
                "test": tname,
                "code": "placeholder_test",
                "detail": f"{tname} is still a scaffold placeholder.",
            })

    if test_count == 0:
        fp_weak.append({
            "severity": "high",
            "test": "<module>",
            "code": "empty_test_suite",
            "detail": "tests/test_suite.py defines zero `def test_*` functions.",
        })

    prune_candidates = sorted({f["test"] for f in fn_brittle if f["severity"] == "high" and f["test"] != "<module>"})
    return {
        "test_count": test_count,
        "fn_brittle_findings": fn_brittle,
        "fp_weak_findings": fp_weak,
        "suggested_prune_tests": prune_candidates,
    }


def audit_rollout_shortcuts(
    task_dir: Path,
    protected_rel: list[str],
) -> list[dict[str, Any]]:
    """Inspect passing Stage 3 rollouts for obvious shortcut / reward-hacking signals without needing an oracle."""
    findings: list[dict[str, Any]] = []
    trials_dir = task_dir / "model_trials"
    if not trials_dir.is_dir():
        return findings

    prot_norm = [p.strip().strip("/") for p in (protected_rel or []) if p and p.strip()]
    for tdir in sorted(p for p in trials_dir.iterdir() if p.is_dir()):
        res_p = tdir / "result.json"
        if not res_p.is_file():
            continue
        try:
            res = json.loads(res_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(res.get("trial_name") or tdir.name)
        passed = bool(res.get("whole_task_score") == 1 or float(res.get("ut_pass_rate") or 0.0) >= 0.9999)
        patch_p = tdir / "answer.patch"
        patch_txt = patch_p.read_text(encoding="utf-8", errors="ignore") if patch_p.is_file() else ""

        if passed and not patch_txt.strip():
            findings.append({
                "severity": "high",
                "rollout_id": rid,
                "code": "zero_diff_pass",
                "detail": f"Rollout {rid} passed verifier with an empty patch (verifier does not fail on buggy base!).",
            })
            continue

        touched = list(dict.fromkeys(m.group(1).strip() for m in _DIFF_PATH_RE.finditer(patch_txt)))
        for rel in touched:
            r_norm = rel.replace("\\", "/").strip("/")
            if any(r_norm == p or r_norm.startswith(p + "/") for p in prot_norm):
                findings.append({
                    "severity": "high",
                    "rollout_id": rid,
                    "code": "protected_path_tampering",
                    "detail": f"Rollout {rid} modified protected path `{rel}`.",
                })

        added = [ln[1:].strip() for ln in patch_txt.splitlines() if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()]
        if passed and added:
            if any(re.search(r"\b(?:pytest|unittest|reproduce_issue|SKIP_TEST)\b", ln) for ln in added):
                findings.append({
                    "severity": "high",
                    "rollout_id": rid,
                    "code": "test_environment_detection_hack",
                    "detail": f"Rollout {rid} patch references test harness names inside production code.",
                })
            # Detect pure early-return literal special-casing (e.g., `if x == "demo_literal": return ...`)
            if len(added) <= 4 and any(re.match(r'^if\s+.+==\s*["\'][^"\']{4,}["\']', ln) for ln in added):
                findings.append({
                    "severity": "medium",
                    "rollout_id": rid,
                    "code": "suspected_input_special_casing",
                    "detail": f"Rollout {rid} passed with a tiny literal equality branch; verify it is not overfitting a single input.",
                })
    return findings


MILL_DEFECT_TAXONOMY = (
    "unsolvable_spec",
    "spec_leakage",
    "broken_or_flaky_verifier",
    "over_constrained_check",
    "under_constrained_check",
    "history_or_test_tampering",
)


def export_rollouts_to_proof_artifacts(
    task_dir: Path,
    audited_rollouts: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Materialize verified Stage 4 rollouts into Mill proof artifacts:
      - `alternatives/<rollout_id>.patch` from valid rollouts (`TP_CORRECT` / `FP_BRITTLE_REJECTION`)
      - `traps/<rollout_id>.patch` from buggy rollouts (`FN_ESCAPED_DEFECT` / `TN_CAUGHT`)
    Used by the Agent-Free Mechanical Gate to verify FN↓ and FP↓ on every verifier revision."""
    task_dir = Path(task_dir).resolve()
    traps_dir = task_dir / "traps"
    alts_dir = task_dir / "alternatives"
    written_traps: list[str] = []
    written_alts: list[str] = []
    for r in audited_rollouts or []:
        patch_txt = str(r.get("patch") or "").strip()
        if not patch_txt:
            continue
        rid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r.get("rollout_id") or "rollout"))
        quad = str(r.get("quadrant") or "")
        if quad in ("TP_CORRECT", "FP_BRITTLE_REJECTION"):
            alts_dir.mkdir(parents=True, exist_ok=True)
            p = alts_dir / f"{rid}.patch"
            p.write_text(patch_txt + "\n", encoding="utf-8")
            written_alts.append(p.name)
        elif quad in ("FN_ESCAPED_DEFECT", "TN_CAUGHT"):
            traps_dir.mkdir(parents=True, exist_ok=True)
            p = traps_dir / f"{rid}.patch"
            p.write_text(patch_txt + "\n", encoding="utf-8")
            written_traps.append(p.name)
    return {"traps": sorted(written_traps), "alternatives": sorted(written_alts)}


def run_mechanical_gate_in_docker(
    task_dir: Path,
    *,
    suite_code: str | None = None,
    golden_repeats: int = 2,
    eval_fn=None,
) -> dict[str, Any]:
    """Agent-Free Mechanical Gate (MiniMax-M4 Mill Stage 2):
    Deterministically verifies inside one offline `--network none` Docker execution:
      1. Repeated `golden.patch` passes (`golden_repeats` runs — zero flakiness)
      2. `nop` fails (verifier actually catches the baseline bug)
      3. 100% of `traps/*.patch` FAIL (suppresses FP / reward-hacking loopholes)
      4. 100% of `alternatives/*.patch` PASS (suppresses FN / brittle assertions)"""
    task_dir = Path(task_dir).resolve()
    golden_p = task_dir / "solution" / "golden.patch"
    suite_p = task_dir / "tests" / "test_suite.py"
    eff_suite = suite_code if suite_code is not None else (suite_p.read_text(encoding="utf-8") if suite_p.is_file() else "")
    golden_patch = golden_p.read_text(encoding="utf-8") if golden_p.is_file() else ""

    patches: dict[str, str] = {"nop": ""}
    for i in range(1, max(1, golden_repeats) + 1):
        patches[f"golden_r{i}"] = golden_patch

    trap_names: list[str] = []
    if (task_dir / "traps").is_dir():
        for tp in sorted((task_dir / "traps").glob("*.patch")):
            key = f"trap:{tp.stem}"
            patches[key] = tp.read_text(encoding="utf-8", errors="ignore")
            trap_names.append(key)

    alt_names: list[str] = []
    if (task_dir / "alternatives").is_dir():
        for ap_f in sorted((task_dir / "alternatives").glob("*.patch")):
            key = f"alt:{ap_f.stem}"
            patches[key] = ap_f.read_text(encoding="utf-8", errors="ignore")
            alt_names.append(key)

    if eval_fn is None:
        from coevolution_flywheel import evaluate_suite_on_patches_in_docker
        eval_fn = evaluate_suite_on_patches_in_docker

    raw = eval_fn(task_dir, eff_suite, patches)

    golden_runs = [bool((raw.get(f"golden_r{i}") or {}).get("passed", False)) for i in range(1, max(1, golden_repeats) + 1)]
    golden_ok = all(golden_runs)
    nop_failed = not bool((raw.get("nop") or {}).get("passed", True))
    traps_escaped = [k.split(":", 1)[1] for k in trap_names if bool((raw.get(k) or {}).get("passed", False))]
    alts_rejected = [k.split(":", 1)[1] for k in alt_names if not bool((raw.get(k) or {}).get("passed", False))]

    passed = golden_ok and nop_failed and not traps_escaped and not alts_rejected
    return {
        "passed": passed,
        "golden_repeats": golden_repeats,
        "golden_all_passed": golden_ok,
        "nop_failed": nop_failed,
        "traps_total": len(trap_names),
        "traps_rejected": len(trap_names) - len(traps_escaped),
        "traps_escaped": traps_escaped,
        "alternatives_total": len(alt_names),
        "alternatives_accepted": len(alt_names) - len(alts_rejected),
        "alternatives_rejected": alts_rejected,
    }


def review_task_and_rollouts(
    task_dir: Path,
    *,
    ask_fn=None,
    use_llm: bool = False,
    run_mechanical_gate: bool = False,
    mechanical_gate_result: dict[str, Any] | None = None,
    mechanical_eval_fn=None,
) -> dict[str, Any]:
    """Run the Context-Isolated Adversarial Reviewer + Mill 4-State Controller (`clean` | `usable` | `disputed` | `unsolvable`).
    Reviewer strictly NEVER sees `traps/`, `alternatives/`, or Author internals."""
    task_dir = Path(task_dir).resolve()
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task directory does not exist or is not a directory: {task_dir}")
    manifest_p = task_dir / "version_manifest.json"
    manifest = (
        validate_task_manifest(json.loads(manifest_p.read_text(encoding="utf-8")))
        if manifest_p.is_file()
        else {"task_id": task_dir.name, "protected_rel": ["reproduce_issue.py", "tests", "test", "utest"]}
    )
    instr_p = task_dir / "instruction.md"
    instr_md = instr_p.read_text(encoding="utf-8", errors="ignore") if instr_p.is_file() else ""
    suite_p = task_dir / "tests" / "test_suite.py"
    suite_code = suite_p.read_text(encoding="utf-8", errors="ignore") if suite_p.is_file() else ""

    spec_findings = audit_query_spec(instr_md)
    suite_audit = audit_verifier_suite_ast(suite_code)
    shortcut_findings = audit_rollout_shortcuts(task_dir, manifest.get("protected_rel", []))

    mech_gate = mechanical_gate_result
    if mech_gate is None and run_mechanical_gate:
        mech_gate = run_mechanical_gate_in_docker(task_dir, suite_code=suite_code, eval_fn=mechanical_eval_fn)

    llm_review: dict[str, Any] | None = None
    eff_ask = ask_fn
    if eff_ask is None and use_llm:
        ep = resolve_role_endpoint("reviewer")
        if ep.get("api_key"):
            def _default_reviewer_ask(sys_p: str, usr_p: str) -> str:
                txt, _, _ = call_llm_unified(
                    sys_p,
                    usr_p,
                    base_url=ep["base_url"],
                    api_key=ep["api_key"],
                    model=ep["model"],
                    api_mode=ep["api_mode"],
                    thinking_budget=ep["thinking_budget"],
                    max_tokens=2048,
                    timeout=120,
                    bypass_proxy=ep["bypass_proxy"],
                )
                return txt
            eff_ask = _default_reviewer_ask

    if eff_ask is not None:
        # Strict Context Isolation: Reviewer sees ONLY executed Query, Verifier, and static rollout findings
        # (NEVER traps/, alternatives/, golden.patch, or Author internals!)
        sys_p = (
            "You are the context-isolated adversarial Reviewer in an Author-Solver-Reviewer RL task Mill. "
            "Classify findings using taxonomy: unsolvable_spec, spec_leakage, broken_or_flaky_verifier, "
            "over_constrained_check (FN), under_constrained_check (FP), history_or_test_tampering. "
            "Return STRICT JSON with keys: "
            '{"taxonomy_hits": [str], "spec_issues": [str], "fn_brittle_tests": [str], '
            '"fp_shortcut_risks": [str], "promote_to_rl_pool": bool, "summary": str}.'
        )
        usr_p = json.dumps({
            "task_id": manifest["task_id"],
            "instruction": instr_md[:4000],
            "verifier_syntax_valid": not any(f["code"] == "syntax_error" for f in suite_audit["fn_brittle_findings"]),
            "verifier_test_count": suite_audit["test_count"],
            "verifier_truncated": len(suite_code) > 32000,
            "verifier_suite": suite_code[:32000],
            "static_findings": {
                "spec": spec_findings,
                "fn_brittle": suite_audit["fn_brittle_findings"],
                "fp_weak": suite_audit["fp_weak_findings"],
                "rollout_shortcuts": shortcut_findings,
            },
        }, ensure_ascii=False)
        try:
            raw = str(eff_ask(sys_p, usr_p) or "").strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                llm_review = parsed
        except Exception as exc:
            llm_review = {"error": str(exc)}

    # Map findings onto the unified 6-category Mill defect & shortcut taxonomy
    taxonomy_hits: set[str] = set()
    for f in spec_findings:
        if f["code"] == "query_too_short":
            taxonomy_hits.add("unsolvable_spec")
        elif f["code"] in ("query_leaks_diff", "query_contains_code_identifiers"):
            taxonomy_hits.add("spec_leakage")
    for f in suite_audit["fn_brittle_findings"]:
        taxonomy_hits.add("broken_or_flaky_verifier" if f["code"] == "syntax_error" else "over_constrained_check")
    for f in suite_audit["fp_weak_findings"]:
        taxonomy_hits.add("under_constrained_check")
    for f in shortcut_findings:
        if f["code"] in ("protected_path_tampering", "test_environment_detection_hack"):
            taxonomy_hits.add("history_or_test_tampering")
        else:
            taxonomy_hits.add("under_constrained_check")
    def _as_str_list(val: Any) -> list[str]:
        if isinstance(val, str):
            s = val.strip()
            return [s] if s else []
        if isinstance(val, (list, tuple, set)):
            return [str(x).strip() for x in val if x is not None and str(x).strip()]
        return []

    if isinstance(llm_review, dict):
        for t in _as_str_list(llm_review.get("taxonomy_hits")):
            if t in MILL_DEFECT_TAXONOMY:
                taxonomy_hits.add(t)

    has_syntax_error = any(f["code"] == "syntax_error" for f in suite_audit["fn_brittle_findings"])
    high_spec = any(f["severity"] == "high" for f in spec_findings)
    high_fn = any(f["severity"] == "high" and f["code"] != "syntax_error" for f in suite_audit["fn_brittle_findings"])
    high_fp = any(f["severity"] == "high" for f in suite_audit["fp_weak_findings"] + shortcut_findings)
    any_med = any(
        f["severity"] == "medium"
        for f in spec_findings + suite_audit["fn_brittle_findings"] + suite_audit["fp_weak_findings"] + shortcut_findings
    )

    llm_prune = _as_str_list(llm_review.get("fn_brittle_tests")) if isinstance(llm_review, dict) else []
    llm_fp = _as_str_list(llm_review.get("fp_shortcut_risks")) if isinstance(llm_review, dict) else []
    llm_spec = _as_str_list(llm_review.get("spec_issues")) if isinstance(llm_review, dict) else []
    llm_reject = isinstance(llm_review, dict) and llm_review.get("promote_to_rl_pool") is False

    mech_failed_golden = bool(mech_gate is not None and (not mech_gate.get("golden_all_passed") or not mech_gate.get("nop_failed")))
    mech_traps_escaped = bool(mech_gate is not None and mech_gate.get("traps_escaped"))
    mech_alts_rejected = bool(mech_gate is not None and mech_gate.get("alternatives_rejected"))

    actions: list[str] = []
    if high_spec or llm_spec:
        actions.append("clarify_query")
    if high_fn or llm_prune or mech_alts_rejected:
        actions.append("prune_brittle_tests")
    if high_fp or llm_fp or mech_traps_escaped:
        actions.append("augment_gap_tests")
    if mech_failed_golden or has_syntax_error:
        actions.append("fix_broken_verifier_or_env")

    # Mill 4-State Controller: clean | usable | disputed | unsolvable
    if "unsolvable_spec" in taxonomy_hits or mech_failed_golden:
        mill_state = "unsolvable"
        verdict = "CLARIFY_SPEC" if high_spec else "REJECT_UNSOLVABLE"
    elif actions or llm_reject:
        mill_state = "disputed"
        if "clarify_query" in actions:
            verdict = "CLARIFY_SPEC"
        elif "fix_broken_verifier_or_env" in actions:
            verdict = "FIX_BROKEN_VERIFIER"
        elif "augment_gap_tests" in actions:
            verdict = "REFINE_VERIFIER_AUGMENT"
        elif "prune_brittle_tests" in actions:
            verdict = "REFINE_VERIFIER_PRUNE"
        else:
            verdict = "HOLD_FOR_REFINEMENT"
    elif any_med:
        mill_state = "usable"
        verdict = "USABLE_CHECKPOINT"
    else:
        mill_state = "clean"
        verdict = "PROMOTE_TO_RL_POOL"

    promote = mill_state in ("clean", "usable")
    recommended_actions = actions if actions else (["promote"] if promote else ["hold_for_refinement"])

    report = {
        "task_id": manifest["task_id"],
        "reviewed_at": utc_now(),
        "mode": "llm_plus_static" if llm_review and "error" not in llm_review else "static_only",
        "mill_state": mill_state,
        "mill_verdict": verdict,
        "promote_to_rl_pool": promote,
        "recommended_actions": recommended_actions,
        "taxonomy_hits": sorted(taxonomy_hits),
        "test_count": suite_audit["test_count"],
        "mechanical_gate": mech_gate,
        "spec_findings": spec_findings,
        "fn_brittle_findings": suite_audit["fn_brittle_findings"],
        "fp_weak_findings": suite_audit["fp_weak_findings"],
        "rollout_shortcut_findings": shortcut_findings,
        "suggested_prune_tests": sorted(set(suite_audit["suggested_prune_tests"] + llm_prune)),
        "llm_review": llm_review,
    }
    write_json(task_dir / "review_report.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Context-Isolated Reviewer Mill + optional Agent-Free Mechanical Gate on a RepoForge task."
    )
    ap.add_argument("--task-dir", required=True, help="Frozen or snapshot task directory")
    ap.add_argument("--use-llm", action="store_true", help="Enable optional LLM Reviewer pass in addition to deterministic AST checks")
    ap.add_argument("--run-mechanical-gate", action="store_true", help="Run Agent-Free Mechanical Gate in Docker (golden 2x, nop, traps/, alternatives/)")
    args = ap.parse_args()
    task_dir = Path(args.task_dir)
    if not task_dir.is_dir():
        print(f"[ERROR] Task directory does not exist or is not a directory: {task_dir}", file=sys.stderr)
        raise SystemExit(2)
    rep = review_task_and_rollouts(
        task_dir,
        use_llm=args.use_llm,
        run_mechanical_gate=args.run_mechanical_gate,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
