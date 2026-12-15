#!/usr/bin/env python3
"""Read-only post-Stage-3 Suspected False-Negative (FNR) Auditor (delegates AST scan to `reviewer_mill`)."""
from __future__ import annotations

import argparse
import ast
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from config import utc_now, write_json
from reviewer_mill import INFRA_ERROR_PATTERNS, MOCK_OR_INTROSPECTION_ATTRS, scan_test_node_fnr_flags
from rules_registry import NAMEDTUPLE_PUBLIC_ATTRS as PRIVATE_EXCEPTIONS


def _extract_test_functions(suite_code: str) -> dict[str, dict[str, Any]]:
    lines = suite_code.splitlines()
    funcs: dict[str, dict[str, Any]] = {}
    for node in ast.parse(suite_code).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = getattr(node, "end_lineno", None) or node.lineno
            funcs[node.name] = {"node": node, "start_line": start, "end_line": end, "source": "\n".join(lines[start - 1 : end])}
    return funcs


def _parse_junit_failures(xml_path: Path) -> dict[str, str]:
    if not xml_path.is_file():
        return {}
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return {}
    failures: dict[str, str] = {}
    for tc in root.iter("testcase"):
        for tag in ("failure", "error"):
            if (el := tc.find(tag)) is not None:
                failures[tc.attrib.get("name", "")] = f"{(el.attrib.get('message') or '').strip()}\n{(el.text or '').strip()}".strip()[-1200:]
                break
    return failures


def inspect_test_function_for_fnr_flags(
    test_name: str, func_node: ast.AST, func_source: str, *, full_source: str | None = None, contract_text_lower: str = "", failure_trace: str = "",
) -> dict[str, Any]:
    flags = scan_test_node_fnr_flags(func_node, contract_text_lower=contract_text_lower, failure_trace=failure_trace)
    sevs = {f["severity"] for f in flags}
    risk, rec = (
        ("HIGH", "重点复核（2分钟人工确认）：存在私有属性/未约定报错文案/超时信号，核对是否误杀等价解法。") if "HIGH" in sevs else
        ("MEDIUM", "建议抽查：存在报错文案匹配/内部反射或 repr 断言，确认是否属于题面约定行为。") if "MEDIUM" in sevs else
        ("LOW", "大概率为真实漏修深坑（纯公开行为断言，未发现内部耦合信号），切勿删测。")
    )
    return {
        "test_name": test_name,
        "risk": risk,
        "flag_count": len(flags),
        "flags": flags,
        "recommendation": rec,
        "failure_excerpt": (failure_trace or "")[-450:],
        "source_preview": "\n".join(func_source.splitlines()[:28]),
    }


def audit_trial_for_suspected_fnr(task_dir: Path, trial_dir: Path, *, write_outputs: bool = True) -> dict[str, Any]:
    task_dir, trial_dir = Path(task_dir).resolve(), Path(trial_dir).resolve()
    res_path, suite_path = trial_dir / "result.json", task_dir / "tests" / "test_suite.py"
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing result.json: {res_path}")
    if not suite_path.is_file():
        raise FileNotFoundError(f"Missing test_suite.py: {suite_path}")
    res, suite_code = json.loads(res_path.read_text(encoding="utf-8")), suite_path.read_text(encoding="utf-8")
    funcs, junit_failures = _extract_test_functions(suite_code), _parse_junit_failures(trial_dir / "tests.xml")
    contract_lower = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (task_dir / "instruction.md", task_dir / "verifier_issue_requirements.json") if p.is_file()).lower()

    items: list[dict[str, Any]] = []
    for tname in list(res.get("failed_tests") or []):
        info, trace = funcs.get(tname), junit_failures.get(tname, "")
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

    report = {
        "audit_type": "read_only_suspected_fnr_checklist", "auto_delete_allowed": False, "generated_at": utc_now(),
        "task_id": res.get("task_id"), "trial_name": res.get("trial_name"), "model_id": res.get("model_id"),
        "ut_passed": res.get("ut_passed"), "ut_total": res.get("ut_total"), "ut_pass_rate": res.get("ut_pass_rate"),
        "failed_count": len(items), "summary": {k: sum(1 for it in items if it["risk"] == k) for k in ("HIGH", "MEDIUM", "LOW")}, "items": items,
    }
    if write_outputs:
        write_json(trial_dir / "suspected_fnr_audit.json", report)
        (trial_dir / "SUSPECTED_FNR_AUDIT.md").write_text(render_suspected_fnr_markdown(report, suite_path=suite_path), encoding="utf-8")
    return report


def render_suspected_fnr_markdown(report: dict[str, Any], *, suite_path: Path | None = None) -> str:
    s = report["summary"]
    lines = [
        f"# 疑似误杀 2 分钟人工排查单 — `{report.get('task_id')}` / `{report.get('trial_name')}`", "",
        "> **严格只读审计**：本清单仅标疑供人工终审，**严禁自动删改隐藏测试**。", "",
        f"- **模型**：`{report.get('model_id')}` | **得分**：`{report.get('ut_passed')}/{report.get('ut_total')}`（`{(report.get('ut_pass_rate') or 0)*100:.1f}%`）",
        f"- **挂掉用例数**：`{report.get('failed_count')}`（高风险 `HIGH={s['HIGH']}` / 中风险 `MEDIUM={s['MEDIUM']}` / 低风险 `LOW={s['LOW']}`）",
    ] + ([f"- **测试套件**：`{suite_path}`"] if suite_path else []) + ["", "| 用例名 | 误杀风险 | 命中信号 | 人工复核建议 |", "| :--- | :---: | :--- | :--- |"]
    if not report["items"]:
        lines.append("| *(无挂掉用例)* | - | - | 模型满分通过，无需误杀排查 |")
    for it in report["items"]:
        flag_str = "; ".join(f"`{f['code']}`: {f['detail']}" for f in it["flags"]) if it["flags"] else "无内部耦合/文案硬编码信号"
        lines.append(f"| `{it['test_name']}` | **{it['risk']}** | {flag_str} | {it['recommendation']} |")
    for it in report["items"]:
        lines += ["", f"### `{it['test_name']}`（{it['risk']}）", f"- 建议：{it['recommendation']}"]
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
        f"[FNR-AUDIT] {rep['task_id']}/{rep['trial_name']} ({rep['ut_passed']}/{rep['ut_total']}): HIGH={rep['summary']['HIGH']} MEDIUM={rep['summary']['MEDIUM']} LOW={rep['summary']['LOW']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
