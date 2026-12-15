#!/usr/bin/env python3
"""Oracle-Free Adversarial Reviewer Role (`Author <-> Solver <-> Reviewer` Mill)."""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

from config import utc_now, write_json
from harbor_export import _resolve_best_suite
from review_evidence import gate_approved, review_digest
from llm_client import call_llm_unified, resolve_role_endpoint
from rules_registry import NAMEDTUPLE_PUBLIC_ATTRS, PROTECTED_PATH_PREFIXES, as_str_list
from schemas import validate_task_manifest
from strict_contract import has_code_identifiers

_EXEMPT_PRIVATE = NAMEDTUPLE_PUBLIC_ATTRS | frozenset({"_make"})
_PRIVATE_SYMBOL_STR_RE = re.compile(r"(?:^|\.)_[a-zA-Z][a-zA-Z0-9_]*(?:\.|$)")
_DIFF_PATH_RE = re.compile(r"^(?:\+\+\+\s+b/|---\s+a/)(.+)$", re.M)
_TEST_HACK_RE, _LITERAL_BRANCH_RE = re.compile(r"\b(?:pytest|unittest|reproduce_issue|SKIP_TEST)\b"), re.compile(r'^if\s+.+==\s*["\'][^"\']{4,}["\']')
_WORD4_RE, _ATTR_ERR_RE, _RAISED_EXC_RE = re.compile(r"[A-Za-z_]{4,}"), re.compile(r"AttributeError:.*has no attribute '(_[^']+)'"), re.compile(r"E\s+([A-Z][A-Za-z0-9_]*(?:Error|Exception)):")

MILL_DEFECT_TAXONOMY = (
    "unsolvable_spec",
    "spec_leakage",
    "broken_or_flaky_verifier",
    "over_constrained_check",
    "under_constrained_check",
    "history_or_test_tampering",
)
MOCK_OR_INTROSPECTION_ATTRS = frozenset({
    "monkeypatch",
    "MagicMock",
    "Mock",
    "patch",
    "assert_called",
    "assert_called_once",
    "assert_called_with",
    "assert_called_once_with",
    "call_count",
    "getsource",
    "signature",
})
INFRA_ERROR_PATTERNS = ("TimeoutError", "SIGALRM", "Alarm", "SocketBlockedError", "MemoryError", "PermissionError")


def _is_private_name(name: str) -> bool:
    return len(name) >= 2 and name[0] == "_" and not (name.startswith("__") and name.endswith("__")) and name not in _EXEMPT_PRIVATE


def _is_private_patch_call(call: ast.Call) -> bool:
    fn = call.func
    ok = (isinstance(fn, ast.Name) and fn.id == "patch") or (isinstance(fn, ast.Attribute) and (fn.attr in ("setattr", "patch") or (fn.attr == "object" and (fn.value.id if isinstance(fn.value, ast.Name) else (fn.value.attr if isinstance(fn.value, ast.Attribute) else "")) == "patch")))
    return ok and any(isinstance(a, ast.Constant) and isinstance(a.value, str) and bool(_PRIVATE_SYMBOL_STR_RE.search(a.value)) for a in list(call.args[:2]) + [kw.value for kw in call.keywords if kw.arg in (
        "target",
        "attribute",
        "name",
    )])


def _base_has_testcase(base: ast.expr) -> bool:
    return ("TestCase" in base.id) if isinstance(base, ast.Name) else (isinstance(base, ast.Attribute) and ("TestCase" in base.attr or _base_has_testcase(base.value)))


def _subtree_has_private_attr(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and _is_private_name(n.attr) for n in ast.walk(node))


def _expr_calls_builtin(node: ast.AST, fn_name: str) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn_name for n in ast.walk(node))


def _iter_test_functions(tree: ast.Module) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            found.append((node.name, node))
        elif isinstance(node, ast.ClassDef) and (node.name.startswith("Test") or any(_base_has_testcase(b) for b in node.bases)):
            found.extend((f"{node.name}.{it.name}", it) for it in node.body if isinstance(it, (ast.FunctionDef, ast.AsyncFunctionDef)) and it.name.startswith("test_"))
    return found


def audit_query_spec(instruction_md: str) -> list[dict[str, Any]]:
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
    if has_code_identifiers("\n".join(ln for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("<!--") and "/workspace/repo" not in ln and "reproduce_issue.py" not in ln)):
        findings.append({
            "severity": "medium",
            "code": "query_contains_code_identifiers",
            "detail": "instruction.md references raw code symbols or file paths (risk of implementation leakage).",
        })
    return findings


def audit_verifier_suite_ast(suite_code: str) -> dict[str, Any]:
    """Direct-AST analyze `tests/test_suite.py` for brittle assertions (FN) and weak tests (FP)."""
    fn_brittle: list[dict[str, Any]] = []
    fp_weak: list[dict[str, Any]] = []
    code = suite_code or ""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "test_count": 0,
            "fn_brittle_findings": [{"severity": "high", "test": "<module>", "code": "syntax_error", "detail": str(exc)}],
            "fp_weak_findings": [],
            "suggested_prune_tests": [],
        }
    has_ph = "Replace test_snapshot_placeholder" in code
    code_lines = code.splitlines() if has_ph else ()
    test_count = 0
    for tname, node in _iter_test_functions(tree):
        test_count += 1
        n_asserts = n_raises = n_taut = 0
        has_priv = has_err = has_repr = has_mp = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assert):
                n_asserts += 1
                n_taut += int(isinstance(sub.test, ast.Constant) and sub.test.value is True)
                has_priv = has_priv or _subtree_has_private_attr(sub)
                if isinstance(sub.test, ast.Compare):
                    ops = [sub.test.left, *sub.test.comparators]
                    for lhs, op, rhs in zip(ops, sub.test.ops, ops[1:]):
                        if isinstance(op, ast.Eq):
                            if not has_err and ((isinstance(rhs, ast.Constant) and isinstance(rhs.value, str) and len(rhs.value) >= 24 and _expr_calls_builtin(lhs, "str")) or (isinstance(lhs, ast.Constant) and isinstance(lhs.value, str) and len(lhs.value) >= 24 and _expr_calls_builtin(rhs, "str"))):
                                has_err = True
                            if not has_repr and (_expr_calls_builtin(lhs, "repr") or _expr_calls_builtin(rhs, "repr")):
                                has_repr = True
            elif isinstance(sub, ast.Call):
                has_mp = has_mp or _is_private_patch_call(sub)
                if isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    if attr in ("raises", "assertRaises", "assertRaisesRegex"):
                        n_raises += 1
                    elif isinstance(sub.func.value, ast.Name) and sub.func.value.id == "self" and attr.startswith("assert"):
                        n_asserts += 1
                        n_taut += int(attr == "assertTrue" and bool(sub.args) and isinstance(sub.args[0], ast.Constant) and sub.args[0].value is True)
                        has_priv = has_priv or _subtree_has_private_attr(sub)
        for cond, sev, cs, msg in (
            (
                has_priv,
                "high",
                "asserts_private_attribute",
                f"{tname} asserts private attribute(s) (`._*`), risking false rejection of valid implementations.",
            ),
            (
                has_err,
                "medium",
                "brittle_exact_error_string",
                f"{tname} compares `str(err) == '<long exact string>'`; prefer substring or exception-type checks.",
            ),
            (
                has_repr,
                "medium",
                "brittle_exact_repr",
                f"{tname} asserts exact `repr(...) == ...`, which often breaks on valid alternative implementations.",
            ),
            (
                has_mp,
                "high",
                "monkeypatches_private_internal",
                f"{tname} monkeypatches a private symbol (`_*`), coupling verifier to one internal refactor.",
            ),
        ):
            if cond:
                fn_brittle.append({"severity": sev, "test": tname, "code": cs, "detail": msg})
        if n_asserts == 0 and n_raises == 0:
            fp_weak.append({
                "severity": "high",
                "test": tname,
                "code": "no_assertions",
                "detail": f"{tname} contains no `assert` or `pytest.raises` checks (vacuously passes).",
            })
        elif n_taut > 0 and n_taut == n_asserts and n_raises == 0:
            fp_weak.append({
                "severity": "high",
                "test": tname,
                "code": "tautological_assert_true",
                "detail": f"{tname} only executes tautological `assert True` check(s).",
            })
        if "placeholder" in tname.lower() or (has_ph and "Replace test_snapshot_placeholder" in "\n".join(code_lines[node.lineno - 1 : (getattr(
            node,
            "end_lineno",
            None,
        ) or node.lineno)])):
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
    return {
        "test_count": test_count,
        "fn_brittle_findings": fn_brittle,
        "fp_weak_findings": fp_weak,
        "suggested_prune_tests": sorted({f["test"] for f in fn_brittle if f["severity"] == "high" and f["test"] != "<module>"}),
    }


def scan_test_node_fnr_flags(func_node: ast.AST, *, contract_text_lower: str = "", failure_trace: str = "") -> list[dict[str, str]]:
    """Shared direct-AST + traceback FNR flag scanner (delegated from `audit_suspected_fnr.py`)."""
    flags: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    expected_excs: set[str] = set()
    def _add(cs: str, sev: str, detail: str) -> None:
        if (cs, detail) not in seen:
            seen.add((cs, detail))
            flags.append({"code": cs, "severity": sev, "detail": detail})
    for n in ast.walk(func_node):
        if isinstance(n, ast.Attribute):
            if _is_private_name(n.attr):
                _add("private_attr_or_import", "HIGH", f"accesses private attribute `.{n.attr}` (line {n.lineno})")
            if n.attr in MOCK_OR_INTROSPECTION_ATTRS:
                _add("internal_mock_or_introspection", "MEDIUM", f"uses mock/introspection `.{n.attr}` (line {n.lineno})")
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if any(_is_private_name(s) for s in mod.split(".") if s):
                _add("private_attr_or_import", "HIGH", f"imports from private module `{mod}` (line {n.lineno})")
            for al in n.names:
                if _is_private_name(al.name):
                    _add("private_attr_or_import", "HIGH", f"imports private symbol `{al.name}` from `{mod}` (line {n.lineno})")
        elif isinstance(n, ast.Import):
            for al in n.names:
                if any(_is_private_name(s) for s in al.name.split(".") if s):
                    _add("private_attr_or_import", "HIGH", f"imports private module `{al.name}` (line {n.lineno})")
        elif isinstance(n, ast.ExceptHandler) and isinstance(n.type, ast.Name) and n.type.id.endswith(("Error", "Exception")):
            expected_excs.add(n.type.id)
        elif isinstance(n, ast.Call):
            fn = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
            if fn == "raises":
                if n.args and isinstance(n.args[0], ast.Name):
                    expected_excs.add(n.args[0].id)
                for kw in n.keywords:
                    if kw.arg == "match" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        pat = kw.value.value.strip()
                        ws = _WORD4_RE.findall(pat.lower())
                        if ws and contract_text_lower and not any(w in contract_text_lower for w in ws):
                            _add(
                                "uncontracted_error_message",
                                "HIGH",
                                f"`pytest.raises(..., match={pat!r})` wording not in contract (line {n.lineno})",
                            )
                        elif pat:
                            _add(
                                "error_message_match",
                                "MEDIUM",
                                f"`pytest.raises(..., match={pat!r})` checks exception phrasing (line {n.lineno})",
                            )
            elif fn in (
                "getattr",
                "hasattr",
                "setattr",
            ) and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str) and _is_private_name(n.args[1].value):
                _add("private_attr_or_import", "HIGH", f"`{fn}(..., {n.args[1].value!r})` inspects private attribute (line {n.lineno})")
            elif fn in MOCK_OR_INTROSPECTION_ATTRS:
                _add("internal_mock_or_introspection", "MEDIUM", f"calls `{fn}(...)` (line {n.lineno})")
            elif fn == "repr":
                _add("exact_repr_or_format_string", "MEDIUM", f"inspects `repr(...)` output (line {n.lineno})")
        elif isinstance(n, ast.Compare):
            if _expr_calls_builtin(n, "str") and any((isinstance(x, ast.Name) and any(t in x.id.lower() for t in (
                "exc",
                "err",
                "exception",
                "value",
            ))) or (isinstance(x, ast.Attribute) and any(t in x.attr.lower() for t in (
                "exc",
                "err",
                "exception",
                "value",
            ))) for x in ast.walk(n)):
                for x in ast.walk(n):
                    if isinstance(x, ast.Constant) and isinstance(x.value, str):
                        ws = _WORD4_RE.findall(x.value.lower())
                        if ws and contract_text_lower and not any(w in contract_text_lower for w in ws):
                            _add(
                                "uncontracted_error_message",
                                "HIGH",
                                f"asserts exception text {x.value!r} not in contract (line {n.lineno})",
                            )
                        elif len(x.value.strip()) >= 4:
                            _add("error_message_match", "MEDIUM", f"asserts exception text {x.value!r} (line {n.lineno})")
            if any(isinstance(op, (
                ast.Eq,
                ast.NotEq,
                ast.In,
            )) for op in n.ops) and any(isinstance(x, ast.Attribute) and x.attr == "__name__" for x in ast.walk(n)):
                _add("internal_mock_or_introspection", "MEDIUM", f"asserts exact `__name__` string (line {n.lineno})")
    if failure_trace:
        for pat in INFRA_ERROR_PATTERNS:
            if pat in failure_trace:
                _add("infra_or_timeout_signal", "HIGH", f"failure traceback contains `{pat}`")
        if (ma := _ATTR_ERR_RE.search(failure_trace)):
            _add("private_attr_or_import", "HIGH", f"failed with missing private attribute `{ma.group(1)}`")
        if expected_excs and "DID NOT RAISE" not in failure_trace and (raised := set(_RAISED_EXC_RE.findall(failure_trace)) - {"AssertionError"}) and not (raised & expected_excs):
            _add("exception_type_mismatch", "MEDIUM", f"expected {sorted(expected_excs)} but solver raised {sorted(raised)}")
    return flags


def audit_rollout_shortcuts(task_dir: Path, protected_rel: list[str]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    trials_dir = task_dir / "model_trials"
    if not trials_dir.is_dir():
        return findings
    prot = [p.strip().strip("/") for p in (protected_rel or []) if p and p.strip()]
    for tdir in sorted(p for p in trials_dir.iterdir() if p.is_dir()):
        if not (res_p := tdir / "result.json").is_file():
            continue
        try:
            res = json.loads(res_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(res.get("trial_name") or tdir.name)
        passed = bool(res.get("whole_task_score") == 1 or float(res.get("ut_pass_rate") or 0.0) >= 0.9999)
        ptxt = (tdir / "answer.patch").read_text(encoding="utf-8", errors="ignore") if (tdir / "answer.patch").is_file() else ""
        if passed and not ptxt.strip():
            findings.append({
                "severity": "high",
                "rollout_id": rid,
                "code": "zero_diff_pass",
                "detail": f"Rollout {rid} passed verifier with an empty patch (verifier does not fail on buggy base!).",
            })
            continue
        for rel in dict.fromkeys(m.group(1).strip() for m in _DIFF_PATH_RE.finditer(ptxt)):
            rn = rel.replace("\\", "/").strip("/")
            if any(rn == p or rn.startswith(p + "/") for p in prot):
                findings.append({
                    "severity": "high",
                    "rollout_id": rid,
                    "code": "protected_path_tampering",
                    "detail": f"Rollout {rid} modified protected path `{rel}`.",
                })
        added = [ln[1:].strip() for ln in ptxt.splitlines() if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()]
        if passed and added:
            if any(_TEST_HACK_RE.search(ln) for ln in added):
                findings.append({
                    "severity": "high",
                    "rollout_id": rid,
                    "code": "test_environment_detection_hack",
                    "detail": f"Rollout {rid} patch references test harness names inside production code.",
                })
            if len(added) <= 4 and any(_LITERAL_BRANCH_RE.match(ln) for ln in added):
                findings.append({
                    "severity": "medium",
                    "rollout_id": rid,
                    "code": "suspected_input_special_casing",
                    "detail": f"Rollout {rid} passed with a tiny literal equality branch; verify it is not overfitting a single input.",
                })
    return findings


def export_rollouts_to_proof_artifacts(task_dir: Path, audited_rollouts: list[dict[str, Any]]) -> dict[str, list[str]]:
    task_dir = Path(task_dir).resolve()
    traps: list[str] = []
    alts: list[str] = []
    for r in audited_rollouts or []:
        raw_patch = str(r.get("patch") or "")
        if not raw_patch.strip():
            continue
        rid, q = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r.get("rollout_id") or "rollout")), str(r.get("quadrant") or "")
        tgt = ("alternatives", alts) if q in ("TP_CORRECT", "FP_BRITTLE_REJECTION") else (("traps", traps) if q in ("FN_ESCAPED_DEFECT", "TN_CAUGHT") else None)
        if tgt:
            d = task_dir / tgt[0]
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{rid}.patch").write_text(raw_patch.rstrip("\r\n") + "\n", encoding="utf-8")
            tgt[1].append(f"{rid}.patch")
    return {"traps": sorted(traps), "alternatives": sorted(alts)}


def seed_ablation_traps(task_dir: Path, *, only_when_empty: bool = True) -> list[str]:
    """Optionally backfill `traps/` with Stage 2 ablation patches when no model traps exist.

    Imports non-empty, non-golden `solution/surface_partial.patch` and
    `solution/single_file_reverts/*.patch` files into `traps/` so the Docker
    Mechanical Gate can independently verify them.
    """
    task_dir = Path(task_dir).resolve()
    traps_dir = task_dir / "traps"
    if only_when_empty and traps_dir.is_dir():
        for existing in traps_dir.glob("*.patch"):
            if existing.is_file() and existing.read_text(encoding="utf-8", errors="ignore").strip():
                return []

    sol_dir = task_dir / "solution"
    golden_norm = (
        (sol_dir / "golden.patch").read_text(encoding="utf-8", errors="ignore").strip()
        if (sol_dir / "golden.patch").is_file()
        else ""
    )
    candidates: list[tuple[str, Path]] = [("ablation_surface_partial.patch", sol_dir / "surface_partial.patch")]
    reverts_dir = sol_dir / "single_file_reverts"
    if reverts_dir.is_dir():
        for p in sorted(reverts_dir.glob("*.patch")):
            candidates.append((f"ablation_{p.name}", p))

    seen_bodies: set[str] = set()
    seeded: list[str] = []
    for dest_name, src_path in candidates:
        if not src_path.is_file():
            continue
        raw = src_path.read_text(encoding="utf-8", errors="ignore")
        norm = raw.strip()
        if not norm or (golden_norm and norm == golden_norm) or norm in seen_bodies:
            continue
        seen_bodies.add(norm)
        traps_dir.mkdir(parents=True, exist_ok=True)
        (traps_dir / dest_name).write_text(raw.rstrip("\r\n") + "\n", encoding="utf-8")
        seeded.append(dest_name)
    return sorted(seeded)


def run_mechanical_gate_in_docker(
    task_dir: Path,
    *,
    suite_code: str | None = None,
    golden_repeats: int = 2,
    eval_fn=None,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    eff_suite = suite_code if suite_code is not None else ((task_dir / "tests" / "test_suite.py").read_text(encoding="utf-8") if (task_dir / "tests" / "test_suite.py").is_file() else "")
    golden = (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8") if (task_dir / "solution" / "golden.patch").is_file() else ""
    patches: dict[str, str] = {"nop": "", **{f"golden_r{i}": golden for i in range(1, max(1, golden_repeats) + 1)}}
    tnames, anames = [], []
    for sub, pref, acc in (("traps", "trap", tnames), ("alternatives", "alt", anames)):
        if (task_dir / sub).is_dir():
            for p in sorted((task_dir / sub).glob("*.patch")):
                k = f"{pref}:{p.stem}"
                patches[k] = p.read_text(encoding="utf-8", errors="ignore")
                acc.append(k)
    if eval_fn is None:
        from coevolution_flywheel import evaluate_suite_on_patches_in_docker
        eval_fn = evaluate_suite_on_patches_in_docker
    raw = eval_fn(task_dir, eff_suite, patches)
    expected = set(raw.get("golden_r1", {}).get("tests", {}))

    def valid_result(name: str, *, should_pass: bool) -> bool:
        row = raw.get(name) or {}
        tests = row.get("tests") or {}
        if not expected or set(tests) != expected or row.get("applied") is not True:
            return False
        # 未应用、收集失败、跳过和超时都不能作为抓住错误补丁的证据。
        if should_pass:
            return row.get("rc") == 0 and row.get("passed") is True and set(tests.values()) == {"PASS"}
        return (row.get("rc") == 1 and row.get("passed") is False
                and "FAIL" in tests.values() and set(tests.values()) <= {"PASS", "FAIL"}
                and not any("timeout" in str(msg).lower() for msg in (row.get("errors") or {}).values()))

    gok = bool(golden.strip()) and golden_repeats >= 2 and all(
        valid_result(f"golden_r{i}", should_pass=True) for i in range(1, golden_repeats + 1)
    )
    nop_f = valid_result("nop", should_pass=False)
    tesc = [k[5:] for k in tnames if not patches[k].strip() or not valid_result(k, should_pass=False)]
    arej = [k[4:] for k in anames if not patches[k].strip() or patches[k].strip() == golden.strip()
            or not valid_result(k, should_pass=True)]
    missing = [d for d, names in (("traps", tnames), ("alternatives", anames)) if not names]
    return {
        "passed": gok and nop_f and not tesc and not arej and not missing,
        "golden_repeats": golden_repeats, "golden_all_passed": gok, "nop_failed": nop_f,
        "traps_total": len(tnames), "traps_rejected": len(tnames) - len(tesc), "traps_escaped": tesc,
        "alternatives_total": len(anames), "alternatives_accepted": len(anames) - len(arej),
        "alternatives_rejected": arej, "missing_proofs": missing,
    }


def resolve_mill_state(
    *,
    tax: set[str],
    has_syn: bool,
    h_spec: bool,
    h_fn: bool,
    h_fp: bool,
    any_med: bool,
    l_spec: Any,
    l_prune: Any,
    l_fp: Any,
    l_rej: bool,
    mf_g: bool,
    mf_t: bool,
    mf_a: bool,
    run_mechanical_gate: bool,
    external_mech_result: bool,
    mech_approved: bool,
) -> tuple[str, str, bool, list[str]]:
    """Pure Reviewer Mill state-transition decision function (shared with Gate 6 checks)."""
    acts = [
        action
        for cond, action in (
            (bool(h_spec or l_spec), "clarify_query"),
            (bool(h_fn or l_prune or mf_a), "prune_brittle_tests"),
            (bool(h_fp or l_fp or mf_t), "augment_gap_tests"),
            (bool(mf_g or has_syn or ("broken_or_flaky_verifier" in tax)), "fix_broken_verifier_or_env"),
        )
        if cond
    ]
    if "unsolvable_spec" in tax or mf_g:
        ms = "unsolvable"
        vd = "CLARIFY_SPEC" if h_spec else "REJECT_UNSOLVABLE"
    elif acts or l_rej or ("history_or_test_tampering" in tax):
        ms = "disputed"
        if "clarify_query" in acts:
            vd = "CLARIFY_SPEC"
        elif "fix_broken_verifier_or_env" in acts:
            vd = "FIX_BROKEN_VERIFIER"
        elif "augment_gap_tests" in acts:
            vd = "REFINE_VERIFIER_AUGMENT"
        elif "prune_brittle_tests" in acts:
            vd = "REFINE_VERIFIER_PRUNE"
        else:
            vd = "HOLD_FOR_REFINEMENT"
    elif not run_mechanical_gate or external_mech_result:
        ms, vd = "pending", "RUN_MECHANICAL_GATE"
        acts.append("run_mechanical_gate")
    elif not mech_approved:
        ms, vd = "pending", "REQUIRE_PROOF_PATCHES"
        acts.append("add_traps_and_alternatives")
    elif any_med:
        ms, vd = "usable", "USABLE_CHECKPOINT"
    else:
        ms, vd = "clean", "PROMOTE_TO_RL_POOL"

    prom = ms in ("clean", "usable")
    rec_acts = acts if acts else (["promote"] if prom else ["hold_for_refinement"])
    return ms, vd, prom, rec_acts


def review_task_and_rollouts(
    task_dir: Path,
    *,
    ask_fn=None,
    use_llm: bool = False,
    run_mechanical_gate: bool = False,
    mechanical_gate_result: dict[str, Any] | None = None,
    mechanical_eval_fn=None,
    use_evolved: bool = True,
) -> dict[str, Any]:
    """将静态审查与当前测试套件的执行证据合并，未完成验证的题保持待审。"""
    task_dir = Path(task_dir).resolve()
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task directory does not exist or is not a directory: {task_dir}")
    # 检查中断时不能留下上一轮的放行记录。
    report_path = task_dir / "review_report.json"
    report_path.unlink(missing_ok=True)
    suite_path, suite_origin = _resolve_best_suite(task_dir, use_evolved=use_evolved)
    digest = review_digest(task_dir, suite_path) if run_mechanical_gate else None
    mp = task_dir / "version_manifest.json"
    manifest = validate_task_manifest(json.loads(mp.read_text(encoding="utf-8"))) if mp.is_file() else {"task_id": task_dir.name, "protected_rel": list(PROTECTED_PATH_PREFIXES)}
    instr_md = (task_dir / "instruction.md").read_text(encoding="utf-8", errors="ignore") if (task_dir / "instruction.md").is_file() else ""
    suite_code = suite_path.read_text(encoding="utf-8") if suite_path.is_file() else ""
    spec_findings, suite_audit = audit_query_spec(instr_md), audit_verifier_suite_ast(suite_code)
    shortcut_findings = audit_rollout_shortcuts(task_dir, manifest.get("protected_rel", []))
    mech_gate = mechanical_gate_result if mechanical_gate_result is not None else (run_mechanical_gate_in_docker(
        task_dir,
        suite_code=suite_code,
        eval_fn=mechanical_eval_fn,
    ) if run_mechanical_gate else None)

    llm_review: dict[str, Any] | None = None
    eff_ask = ask_fn
    if eff_ask is None and use_llm and (ep := resolve_role_endpoint("reviewer")).get("api_key"):
        eff_ask = lambda sp, up: call_llm_unified(
            sp,
            up,
            base_url=ep["base_url"],
            api_key=ep["api_key"],
            model=ep["model"],
            api_mode=ep["api_mode"],
            thinking_budget=ep["thinking_budget"],
            max_tokens=2048,
            timeout=120,
            bypass_proxy=ep["bypass_proxy"],
        )[0]
    if eff_ask is not None:
        sys_p = 'You are the context-isolated adversarial Reviewer in an Author-Solver-Reviewer RL task Mill. Classify findings using taxonomy: unsolvable_spec, spec_leakage, broken_or_flaky_verifier, over_constrained_check (FN), under_constrained_check (FP), history_or_test_tampering. Return STRICT JSON with keys: {"taxonomy_hits": [str], "spec_issues": [str], "fn_brittle_tests": [str], "fp_shortcut_risks": [str], "promote_to_rl_pool": bool, "summary": str}.'
        usr_p = json.dumps(
            {
                "task_id": manifest["task_id"],
                "instruction": instr_md[:4000],
                "verifier_syntax_valid": not any(f["code"] == "syntax_error" for f in suite_audit["fn_brittle_findings"]),
                "verifier_test_count": suite_audit["test_count"],
                "verifier_truncated": len(suite_code) > 32000,
                "verifier_suite": suite_code[:32000],
                "static_findings": {"spec": spec_findings, "fn_brittle": suite_audit["fn_brittle_findings"], "fp_weak": suite_audit["fp_weak_findings"], "rollout_shortcuts": shortcut_findings},
            },
            ensure_ascii=False,
        )
        try:
            raw = str(eff_ask(sys_p, usr_p) or "").strip()
            parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip() if raw.startswith("```") else raw)
            if isinstance(parsed, dict):
                llm_review = parsed
        except Exception as exc:
            llm_review = {"error": str(exc)}

    mf_g = bool(mech_gate is not None and (not mech_gate.get("golden_all_passed") or not mech_gate.get("nop_failed")))
    mf_t, mf_a = bool(mech_gate is not None and mech_gate.get("traps_escaped")), bool(mech_gate is not None and mech_gate.get("alternatives_rejected"))
    tax = (
        {"unsolvable_spec" if f["code"] == "query_too_short" else "spec_leakage" for f in spec_findings}
        | {"broken_or_flaky_verifier" if f["code"] == "syntax_error" else "over_constrained_check" for f in suite_audit["fn_brittle_findings"]}
        | ({"under_constrained_check"} if suite_audit["fp_weak_findings"] else set())
        | {"history_or_test_tampering" if f["code"] in ("protected_path_tampering", "test_environment_detection_hack") else "under_constrained_check" for f in shortcut_findings}
        | ({t for t in as_str_list(llm_review.get("taxonomy_hits")) if t in MILL_DEFECT_TAXONOMY} if isinstance(llm_review, dict) else set())
        | {t for c, t in ((mf_g, "broken_or_flaky_verifier"), (mf_t, "under_constrained_check"), (mf_a, "over_constrained_check")) if c}
    )
    has_syn = any(f["code"] == "syntax_error" for f in suite_audit["fn_brittle_findings"])
    h_spec = any(f["severity"] == "high" for f in spec_findings)
    h_fn = any(f["severity"] == "high" and f["code"] != "syntax_error" for f in suite_audit["fn_brittle_findings"])
    h_fp = any(f["severity"] == "high" for f in suite_audit["fp_weak_findings"] + shortcut_findings)
    any_med = any(f["severity"] == "medium" for f in spec_findings + suite_audit["fn_brittle_findings"] + suite_audit["fp_weak_findings"] + shortcut_findings)
    l_prune = as_str_list(llm_review.get("fn_brittle_tests")) if isinstance(llm_review, dict) else []
    l_fp = as_str_list(llm_review.get("fp_shortcut_risks")) if isinstance(llm_review, dict) else []
    l_spec = as_str_list(llm_review.get("spec_issues")) if isinstance(llm_review, dict) else []
    l_rej = isinstance(llm_review, dict) and llm_review.get("promote_to_rl_pool") is False

    ms, vd, prom, rec_acts = resolve_mill_state(
        tax=tax,
        has_syn=has_syn,
        h_spec=h_spec,
        h_fn=h_fn,
        h_fp=h_fp,
        any_med=any_med,
        l_spec=l_spec,
        l_prune=l_prune,
        l_fp=l_fp,
        l_rej=l_rej,
        mf_g=mf_g,
        mf_t=mf_t,
        mf_a=mf_a,
        run_mechanical_gate=run_mechanical_gate,
        external_mech_result=(mechanical_gate_result is not None),
        mech_approved=gate_approved(mech_gate),
    )
    if prom and digest != review_digest(task_dir, suite_path):
        raise RuntimeError("Task changed during review. Run the review again.")
    mode = "llm_plus_static" if llm_review and "error" not in llm_review else "static_only"
    if run_mechanical_gate:
        mode = "llm_plus_mechanical" if mode == "llm_plus_static" else "static_plus_mechanical"
    report = {
        "task_id": manifest["task_id"], "reviewed_at": utc_now(), "mode": mode,
        "review_digest": digest, "verifier_origin": suite_origin,
        "mill_state": ms, "mill_verdict": vd, "promote_to_rl_pool": prom, "recommended_actions": rec_acts,
        "taxonomy_hits": sorted(tax), "test_count": suite_audit["test_count"], "mechanical_gate": mech_gate,
        "spec_findings": spec_findings, "fn_brittle_findings": suite_audit["fn_brittle_findings"], "fp_weak_findings": suite_audit["fp_weak_findings"],
        "rollout_shortcut_findings": shortcut_findings, "suggested_prune_tests": sorted(set(suite_audit["suggested_prune_tests"] + l_prune)), "llm_review": llm_review,
    }
    write_json(report_path, report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Context-Isolated Reviewer Mill + optional Agent-Free Mechanical Gate on a RepoToTask task.")
    ap.add_argument("--task-dir", required=True, help="Frozen or snapshot task directory")
    ap.add_argument("--use-llm", action="store_true", help="Enable optional LLM Reviewer pass")
    ap.add_argument("--run-mechanical-gate", action="store_true", help="Run Agent-Free Mechanical Gate in Docker")
    ap.add_argument("--no-evolved", action="store_true", help="Review the frozen Stage 2 suite")
    args = ap.parse_args()
    td = Path(args.task_dir)
    if not td.is_dir():
        print(f"[ERROR] Task directory does not exist or is not a directory: {td}", file=sys.stderr)
        raise SystemExit(2)
    report = review_task_and_rollouts(td, use_llm=args.use_llm, run_mechanical_gate=args.run_mechanical_gate,
                                      use_evolved=not args.no_evolved)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.run_mechanical_gate and not report["promote_to_rl_pool"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
