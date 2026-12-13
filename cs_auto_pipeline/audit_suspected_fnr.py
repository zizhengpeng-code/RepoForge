#!/usr/bin/env python3
"""Read-only post-Stage-3 Suspected False-Negative (FNR) Auditor.

Produces a concise 2-minute human review checklist (JSON + Markdown) for the small
set of tests failed by a SOTA model (e.g., 1-5 failed tests before formal 5x5 freeze).
Strictly read-only: NEVER modifies or deletes tests automatically.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from config import utc_now, write_json

PRIVATE_EXCEPTIONS = {
    "_fields",
    "_asdict",
    "_replace",
}

MOCK_OR_INTROSPECTION_ATTRS = {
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
}

INFRA_ERROR_PATTERNS = (
    "TimeoutError",
    "SIGALRM",
    "Alarm",
    "SocketBlockedError",
    "MemoryError",
    "PermissionError",
)


def _extract_test_functions(suite_code: str) -> dict[str, dict[str, Any]]:
    tree = ast.parse(suite_code)
    lines = suite_code.splitlines()
    funcs: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = getattr(node, "end_lineno", None) or node.lineno
            snippet = "\n".join(lines[start - 1 : end])
            funcs[node.name] = {
                "node": node,
                "start_line": start,
                "end_line": end,
                "source": snippet,
            }
    return funcs


def _parse_junit_failures(xml_path: Path) -> dict[str, str]:
    failures: dict[str, str] = {}
    if not xml_path.is_file():
        return failures
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return failures
    for tc in root.iter("testcase"):
        name = tc.attrib.get("name", "")
        for tag in ("failure", "error"):
            el = tc.find(tag)
            if el is not None:
                msg = (el.attrib.get("message") or "").strip()
                body = (el.text or "").strip()
                combined = f"{msg}\n{body}".strip()
                failures[name] = combined[-1200:]
                break
    return failures


def _load_contract_text(task_dir: Path) -> str:
    parts: list[str] = []
    instr = task_dir / "instruction.md"
    if instr.is_file():
        parts.append(instr.read_text(encoding="utf-8", errors="ignore"))
    reqs = task_dir / "verifier_issue_requirements.json"
    if reqs.is_file():
        parts.append(reqs.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts).lower()


def inspect_test_function_for_fnr_flags(
    test_name: str,
    func_node: ast.AST,
    func_source: str,
    *,
    full_source: str | None = None,
    contract_text_lower: str = "",
    failure_trace: str = "",
) -> dict[str, Any]:
    """Deterministically scan a single failed test's AST and failure traceback for FNR risk flags."""
    flags: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(code: str, severity: str, detail: str) -> None:
        key = (code, detail)
        if key not in seen:
            seen.add(key)
            flags.append({"code": code, "severity": severity, "detail": detail})

    for node in ast.walk(func_node):
        # 1. Private attribute access: obj._private (excluding dunder __x__)
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") and not (attr.startswith("__") and attr.endswith("__")) and attr not in PRIVATE_EXCEPTIONS:
                _add("private_attr_or_import", "HIGH", f"accesses private attribute `.{attr}` (line {node.lineno})")
            if attr in MOCK_OR_INTROSPECTION_ATTRS:
                _add("internal_mock_or_introspection", "MEDIUM", f"uses mock/introspection `.{attr}` (line {node.lineno})")

        # 2. Private imports: from pkg._mod import ... or import _helper
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(seg.startswith("_") and not (seg.startswith("__") and seg.endswith("__")) for seg in mod.split(".") if seg):
                _add("private_attr_or_import", "HIGH", f"imports from private module `{mod}` (line {node.lineno})")
            for alias in node.names:
                nm = alias.name
                if nm.startswith("_") and not (nm.startswith("__") and nm.endswith("__")):
                    _add("private_attr_or_import", "HIGH", f"imports private symbol `{nm}` from `{mod}` (line {node.lineno})")

        elif isinstance(node, ast.Import):
            for alias in node.names:
                if any(seg.startswith("_") and not (seg.startswith("__") and seg.endswith("__")) for seg in alias.name.split(".")):
                    _add("private_attr_or_import", "HIGH", f"imports private module `{alias.name}` (line {node.lineno})")

        # 3. Calls: pytest.raises(..., match=...), getattr(x, "_..."), repr(...)
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr

            if fn_name == "raises":
                for kw in node.keywords:
                    if kw.arg == "match" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        pat = kw.value.value.strip()
                        lit_words = [w for w in re.findall(r"[A-Za-z_]{4,}", pat.lower())]
                        if lit_words and contract_text_lower and not any(w in contract_text_lower for w in lit_words):
                            _add("uncontracted_error_message", "HIGH", f"`pytest.raises(..., match={pat!r})` wording not in contract (line {node.lineno})")
                        elif pat:
                            _add("error_message_match", "MEDIUM", f"`pytest.raises(..., match={pat!r})` checks exception phrasing (line {node.lineno})")

            elif fn_name in ("getattr", "hasattr", "setattr") and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                    an = arg1.value
                    if an.startswith("_") and not (an.startswith("__") and an.endswith("__")):
                        _add("private_attr_or_import", "HIGH", f"`{fn_name}(..., {an!r})` inspects private attribute (line {node.lineno})")

            elif fn_name in MOCK_OR_INTROSPECTION_ATTRS:
                _add("internal_mock_or_introspection", "MEDIUM", f"calls `{fn_name}(...)` (line {node.lineno})")

            elif fn_name == "repr":
                _add("exact_repr_or_format_string", "MEDIUM", f"inspects `repr(...)` output (line {node.lineno})")

        # 4. Assert exact exception string substring: `assert "foo" in str(exc.value)`
        elif isinstance(node, ast.Compare):
            src_ref = full_source if full_source is not None else func_source
            try:
                comp_src = ast.get_source_segment(src_ref, node) or ""
            except Exception:
                comp_src = ""
            if "str(" in comp_src and any(tok in comp_src.lower() for tok in ("exc", "err", "exception", "value")):
                for lit in [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]:
                    words = [w for w in re.findall(r"[A-Za-z_]{4,}", lit.lower())]
                    if words and contract_text_lower and not any(w in contract_text_lower for w in words):
                        _add("uncontracted_error_message", "HIGH", f"asserts exception text {lit!r} not in contract (line {node.lineno})")
                    elif len(lit.strip()) >= 4:
                        _add("error_message_match", "MEDIUM", f"asserts exception text {lit!r} (line {node.lineno})")
            if "__name__" in comp_src and any(isinstance(op, (ast.Eq, ast.NotEq, ast.In)) for op in node.ops):
                _add("internal_mock_or_introspection", "MEDIUM", f"asserts exact `__name__` string `{comp_src[:80]}` (line {node.lineno})")

    # 5. Failure traceback signals (timeout / sandbox / unexpected AttributeError / exception-class mismatch)
    if failure_trace:
        for pat in INFRA_ERROR_PATTERNS:
            if pat in failure_trace:
                _add("infra_or_timeout_signal", "HIGH", f"failure traceback contains `{pat}`")
        m_attr = re.search(r"AttributeError:.*has no attribute '(_[^']+)'", failure_trace)
        if m_attr:
            _add("private_attr_or_import", "HIGH", f"failed with missing private attribute `{m_attr.group(1)}`")
        # Detect narrow exception class mismatch: test checked for a specific Exception, solver raised a different one
        expected_excs: set[str] = set()
        for n in ast.walk(func_node):
            if isinstance(n, ast.ExceptHandler) and isinstance(n.type, ast.Name) and n.type.id.endswith(("Error", "Exception")):
                expected_excs.add(n.type.id)
            elif isinstance(n, ast.Call):
                fn_nm = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
                if fn_nm == "raises" and n.args and isinstance(n.args[0], ast.Name):
                    expected_excs.add(n.args[0].id)
        if expected_excs and "DID NOT RAISE" not in failure_trace:
            raised = set(re.findall(r"E\s+([A-Z][A-Za-z0-9_]*(?:Error|Exception)):", failure_trace))
            raised -= {"AssertionError"}
            if raised and not (raised & expected_excs):
                _add(
                    "exception_type_mismatch",
                    "MEDIUM",
                    f"expected {sorted(expected_excs)} but solver raised {sorted(raised)}",
                )

    severities = {f["severity"] for f in flags}
    if "HIGH" in severities:
        risk = "HIGH"
        recommendation = "重点复核（2分钟人工确认）：存在私有属性/未约定报错文案/超时信号，核对是否误杀等价解法。"
    elif "MEDIUM" in severities:
        risk = "MEDIUM"
        recommendation = "建议抽查：存在报错文案匹配/内部反射或 repr 断言，确认是否属于题面约定行为。"
    else:
        risk = "LOW"
        recommendation = "大概率为真实漏修深坑（纯公开行为断言，未发现内部耦合信号），切勿删测。"

    return {
        "test_name": test_name,
        "risk": risk,
        "flag_count": len(flags),
        "flags": flags,
        "recommendation": recommendation,
        "failure_excerpt": (failure_trace or "")[-450:],
        "source_preview": "\n".join(func_source.splitlines()[:28]),
    }


def audit_trial_for_suspected_fnr(
    task_dir: Path,
    trial_dir: Path,
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    trial_dir = Path(trial_dir).resolve()
    res_path = trial_dir / "result.json"
    suite_path = task_dir / "tests" / "test_suite.py"
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing result.json: {res_path}")
    if not suite_path.is_file():
        raise FileNotFoundError(f"Missing test_suite.py: {suite_path}")

    res = json.loads(res_path.read_text(encoding="utf-8"))
    failed_tests: list[str] = list(res.get("failed_tests") or [])
    suite_code = suite_path.read_text(encoding="utf-8")
    funcs = _extract_test_functions(suite_code)
    junit_failures = _parse_junit_failures(trial_dir / "tests.xml")
    contract_lower = _load_contract_text(task_dir)

    items: list[dict[str, Any]] = []
    for tname in failed_tests:
        info = funcs.get(tname)
        trace = junit_failures.get(tname, "")
        if not info:
            items.append({
                "test_name": tname,
                "risk": "HIGH",
                "flag_count": 1,
                "flags": [{"code": "missing_test_source", "severity": "HIGH", "detail": "failed test not found in top-level test_suite.py"}],
                "recommendation": "检查测试名是否来自动态参数化或收集错误。",
                "failure_excerpt": trace[-450:],
                "source_preview": "",
            })
            continue
        item = inspect_test_function_for_fnr_flags(
            tname,
            info["node"],
            info["source"],
            full_source=suite_code,
            contract_text_lower=contract_lower,
            failure_trace=trace,
        )
        item["line_span"] = [info["start_line"], info["end_line"]]
        items.append(item)

    high_cnt = sum(1 for it in items if it["risk"] == "HIGH")
    med_cnt = sum(1 for it in items if it["risk"] == "MEDIUM")
    low_cnt = sum(1 for it in items if it["risk"] == "LOW")
    report = {
        "audit_type": "read_only_suspected_fnr_checklist",
        "auto_delete_allowed": False,
        "generated_at": utc_now(),
        "task_id": res.get("task_id"),
        "trial_name": res.get("trial_name"),
        "model_id": res.get("model_id"),
        "ut_passed": res.get("ut_passed"),
        "ut_total": res.get("ut_total"),
        "ut_pass_rate": res.get("ut_pass_rate"),
        "failed_count": len(items),
        "summary": {"HIGH": high_cnt, "MEDIUM": med_cnt, "LOW": low_cnt},
        "items": items,
    }

    if write_outputs:
        write_json(trial_dir / "suspected_fnr_audit.json", report)
        md = render_suspected_fnr_markdown(report, suite_path=suite_path)
        (trial_dir / "SUSPECTED_FNR_AUDIT.md").write_text(md, encoding="utf-8")
    return report


def render_suspected_fnr_markdown(report: dict[str, Any], *, suite_path: Path | None = None) -> str:
    s = report["summary"]
    lines = [
        f"# 疑似误杀 2 分钟人工排查单 — `{report.get('task_id')}` / `{report.get('trial_name')}`",
        "",
        "> **严格只读审计**：本清单仅标疑供人工终审，**严禁自动删改隐藏测试**。",
        "",
        f"- **模型**：`{report.get('model_id')}` | **得分**：`{report.get('ut_passed')}/{report.get('ut_total')}`（`{(report.get('ut_pass_rate') or 0)*100:.1f}%`）",
        f"- **挂掉用例数**：`{report.get('failed_count')}`（高风险 `HIGH={s['HIGH']}` / 中风险 `MEDIUM={s['MEDIUM']}` / 低风险 `LOW={s['LOW']}`）",
    ]
    if suite_path:
        lines.append(f"- **测试套件**：`{suite_path}`")
    lines += [
        "",
        "| 用例名 | 误杀风险 | 命中信号 | 人工复核建议 |",
        "| :--- | :---: | :--- | :--- |",
    ]
    if not report["items"]:
        lines.append("| *(无挂掉用例)* | - | - | 模型满分通过，无需误杀排查 |")
    for it in report["items"]:
        flag_str = "; ".join(f"`{f['code']}`: {f['detail']}" for f in it["flags"]) if it["flags"] else "无内部耦合/文案硬编码信号"
        lines.append(f"| `{it['test_name']}` | **{it['risk']}** | {flag_str} | {it['recommendation']} |")

    for it in report["items"]:
        lines += [
            "",
            f"### `{it['test_name']}`（{it['risk']}）",
            f"- 建议：{it['recommendation']}",
        ]
        if it.get("failure_excerpt"):
            lines += ["", "**失败栈摘录：**", "```text", it["failure_excerpt"], "```"]
        if it.get("source_preview"):
            lines += ["", "**测试代码预览：**", "```python", it["source_preview"], "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only suspected-FNR checklist generator for SOTA Stage 3 trials.")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--trial-dir", required=True)
    args = ap.parse_args()
    rep = audit_trial_for_suspected_fnr(Path(args.task_dir), Path(args.trial_dir), write_outputs=True)
    print(
        f"[FNR-AUDIT] {rep['task_id']}/{rep['trial_name']} ({rep['ut_passed']}/{rep['ut_total']}): "
        f"HIGH={rep['summary']['HIGH']} MEDIUM={rep['summary']['MEDIUM']} LOW={rep['summary']['LOW']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
