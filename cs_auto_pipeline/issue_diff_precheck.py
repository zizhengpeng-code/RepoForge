"""Read-only Issue-Diff Semantic Alignment Precheck (P1-2).

Catches mismatched PR <-> linked-Issue pairs BEFORE spending Stage 2 blind UT synthesis
and Docker calibration budget (e.g., dlt #4052 where Issue describes DuckDB incremental
state while the PR modifies Airflow helper config).

STRICT BLIND-TO-PATCH REDLINE:
  - This module is a read-only Stage 1 -> Stage 2 entry gate.
  - Its output (`aligned`, `mismatch_type`, `confidence`, `reason`) is recorded ONLY in
    audit reports and MUST NEVER be passed into Solver's `instruction.md`,
    `reproduce_issue.py`, or Stage 2 Verifier prompts/contexts.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "when", "into", "after", "before",
    "only", "also", "have", "does", "should", "must", "need", "error", "issue", "bug", "fix",
    "fixes", "fixed", "test", "tests", "code", "file", "files", "line", "lines", "python",
    "class", "func", "function", "method", "module", "return", "value", "values", "none",
    "true", "false", "self", "init", "args", "kwargs", "using", "used", "default", "change",
    "changes", "update", "updated", "add", "added", "remove", "removed", "support", "handle",
    "check", "make", "work", "working", "fail", "fails", "failed", "failing", "broken",
    "crash", "crashes", "incorrect", "wrong", "expected", "actual", "result", "results",
    "src", "lib", "core", "utils", "util", "common", "helpers", "helper", "base", "types",
    "py", "data", "item", "items", "name", "type", "object", "list", "dict", "str", "int",
}

# Distinct third-party/framework subsystem anchors whose strong presence on one side only
# signals an unrelated subsystem mismatch (e.g., Airflow vs DuckDB).
_SUBSYSTEM_ANCHORS = {
    "airflow", "dagster", "prefect", "dbt", "duckdb", "postgres", "postgresql", "mysql",
    "mssql", "oracle", "sqlite", "bigquery", "snowflake", "redshift", "clickhouse",
    "kafka", "redis", "celery", "graphql", "openapi", "swagger", "websocket", "grpc",
    "fastapi", "flask", "django", "starlette", "litestar", "pydantic", "sqlalchemy",
    "pandas", "polars", "pyarrow", "numpy", "scipy", "plotly", "matplotlib", "docker",
    "kubernetes", "terraform", "github", "gitlab", "aws", "gcp", "azure", "s3", "gcs",
    "oauth", "jwt", "saml", "ldap", "cli", "tui", "gui", "migration", "migrations",
}


def _tokenize_domain(text: str) -> set[str]:
    if not text:
        return set()
    # Keep whole lowercased words BEFORE splitting camelCase/PascalCase so anchors like
    # `DuckDB`, `FastAPI`, `GraphQL`, `PostgreSQL`, `PyArrow` are preserved intact.
    toks: set[str] = set()
    for whole in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", text):
        wl = whole.lower()
        if len(wl) >= 3 and wl not in _STOPWORDS:
            toks.add(wl)
            if len(wl) >= 6 and wl.endswith("s"):
                toks.add(wl[:-1])
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", expanded):
        for piece in raw.split("_"):
            p = piece.lower()
            if len(p) >= 3 and p not in _STOPWORDS:
                toks.add(p)
                if len(p) >= 6 and p.endswith("s"):
                    toks.add(p[:-1])
    return toks


def summarize_diff_for_precheck(
    src_files: list[str],
    src_diff: str,
    subject: str = "",
    *,
    max_chars: int = 1600,
) -> dict[str, Any]:
    """Build a compact, token-efficient summary of changed files and touched symbols."""
    touched_defs: list[str] = []
    seen_defs: set[str] = set()
    hunk_headers: list[str] = []

    for ln in (src_diff or "").splitlines():
        if ln.startswith("@@ "):
            parts = ln.split("@@", 2)
            ctx = parts[2].strip() if len(parts) >= 3 else ""
            if ctx and ctx not in hunk_headers and len(hunk_headers) < 12:
                hunk_headers.append(ctx[:100])
        elif ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            m = re.match(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m and m.group(1) not in seen_defs:
                seen_defs.add(m.group(1))
                touched_defs.append(m.group(1))

    added_sample = [
        ln[1:].strip()[:120]
        for ln in (src_diff or "").splitlines()
        if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip() and not ln[1:].lstrip().startswith("#")
    ][:18]

    summary = {
        "commit_subject": (subject or "").strip()[:200],
        "changed_files": list(src_files[:12]),
        "touched_symbols": touched_defs[:20],
        "hunk_contexts": hunk_headers[:10],
        "added_lines_sample": added_sample,
    }
    encoded = json.dumps(summary, ensure_ascii=False)
    if len(encoded) > max_chars:
        summary["added_lines_sample"] = added_sample[:8]
    return summary


def heuristic_issue_diff_alignment(
    reports: list[dict[str, Any]],
    src_files: list[str],
    src_diff: str,
    subject: str = "",
) -> dict[str, Any]:
    """Fast, zero-LLM conservative semantic alignment heuristic.
    Flags only high-confidence disjoint subsystem mismatches so valid abstract issues are not false-positived."""
    if not reports:
        return {
            "checked": True,
            "aligned": False,
            "mismatch_type": "empty_issue",
            "confidence": 1.0,
            "reason": "no_independent_issue_reports",
            "mode": "heuristic_fallback",
            "elapsed_sec": 0.0,
        }

    issue_text = "\n".join(
        f"{r.get('title', '')}\n{r.get('summary', '')}"
        for r in reports
    )
    diff_summary = summarize_diff_for_precheck(src_files, src_diff, subject=subject)
    path_text = " ".join(src_files)
    diff_text = "\n".join([
        subject or "",
        path_text,
        " ".join(diff_summary["touched_symbols"]),
        " ".join(diff_summary["hunk_contexts"]),
        " ".join(diff_summary["added_lines_sample"]),
    ])

    issue_toks = _tokenize_domain(issue_text)
    diff_toks = _tokenize_domain(diff_text)
    path_toks = _tokenize_domain(path_text)

    overlap = issue_toks & diff_toks
    issue_anchors = issue_toks & _SUBSYSTEM_ANCHORS
    diff_anchors = (path_toks | _tokenize_domain(subject or "")) & _SUBSYSTEM_ANCHORS

    # Strong mismatch: both sides name concrete distinct subsystem anchors with ZERO anchor overlap
    # and near-zero lexical overlap (e.g., Issue="DuckDB incremental state", PR="helpers/airflow_helper.py").
    if issue_anchors and diff_anchors and not (issue_anchors & diff_anchors) and len(overlap) <= 1:
        return {
            "checked": True,
            "aligned": False,
            "mismatch_type": "unrelated_subsystem",
            "confidence": 0.88,
            "reason": (
                f"disjoint_subsystem_anchors: issue={sorted(issue_anchors)[:3]} "
                f"vs diff={sorted(diff_anchors)[:3]} (overlap={sorted(overlap)})"
            ),
            "mode": "heuristic_fallback",
            "elapsed_sec": 0.0,
        }

    # Moderate mismatch: rich issue + rich diff paths but literally zero shared tokens anywhere
    if len(issue_toks) >= 8 and len(path_toks) >= 4 and len(overlap) == 0 and diff_anchors:
        return {
            "checked": True,
            "aligned": False,
            "mismatch_type": "unrelated_subsystem",
            "confidence": 0.78,
            "reason": f"zero_lexical_overlap_with_diff_anchors:{sorted(diff_anchors)[:3]}",
            "mode": "heuristic_fallback",
            "elapsed_sec": 0.0,
        }

    return {
        "checked": True,
        "aligned": True,
        "mismatch_type": "ok",
        "confidence": 0.7 if overlap else 0.55,
        "reason": f"heuristic_aligned(overlap={len(overlap)})",
        "mode": "heuristic_fallback",
        "elapsed_sec": 0.0,
    }


def check_issue_diff_alignment(
    reports: list[dict[str, Any]],
    src_files: list[str],
    src_diff: str,
    *,
    subject: str = "",
    llm_ask: Callable[[str, str], str] | None = None,
    hard_gate: bool = False,
    min_confidence: float = 0.75,
) -> dict[str, Any]:
    """Run read-only Issue-Diff semantic consistency precheck.

    Returns a verdict dict containing `passed` (respecting `hard_gate` and `min_confidence`).
    When `llm_ask` is provided, uses one lightweight Flash-tier JSON judgment; otherwise
    falls back cleanly to `heuristic_issue_diff_alignment`.
    """
    t0 = time.time()
    if not reports:
        verdict = {
            "checked": True,
            "aligned": False,
            "mismatch_type": "empty_issue",
            "confidence": 1.0,
            "reason": "no_independent_issue_reports",
            "mode": "deterministic",
            "elapsed_sec": 0.0,
        }
    elif llm_ask is not None:
        issue_payload = [
            {
                "issue_number": int(r.get("issue_number", 0)),
                "title": str(r.get("title", ""))[:200],
                "summary": str(r.get("summary", ""))[:500],
            }
            for r in reports[:5]
        ]
        diff_summary = summarize_diff_for_precheck(src_files, src_diff, subject=subject)
        sys_prompt = (
            "You are a strict read-only benchmark QA gatekeeper. "
            "Given independent end-user GitHub issue report(s) and a compact summary of a PR's modified files/symbols, "
            "judge whether the PR actually fixes the bug(s) described in the issue report(s), OR whether the link is "
            "mismatched (e.g., issue reports a DuckDB runtime bug while the PR only edits Airflow helper config, "
            "or an unrelated subsystem/refactored feature). "
            "Return ONLY raw JSON (no markdown fences): "
            '{"aligned": bool, "mismatch_type": "ok"|"unrelated_subsystem"|"config_vs_runtime"|"too_vague", '
            '"confidence": float_0_to_1, "reason": "short <=120 char explanation"}.'
        )
        usr_prompt = json.dumps({"issues": issue_payload, "pr_diff_summary": diff_summary}, ensure_ascii=False)
        try:
            raw = llm_ask(sys_prompt, usr_prompt).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("aligned"), bool):
                verdict = {
                    "checked": True,
                    "aligned": bool(parsed["aligned"]),
                    "mismatch_type": str(parsed.get("mismatch_type") or ("ok" if parsed["aligned"] else "unrelated_subsystem")),
                    "confidence": round(max(0.0, min(1.0, float(parsed.get("confidence", 0.8)))), 3),
                    "reason": str(parsed.get("reason") or "")[:180],
                    "mode": "llm_flash",
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            else:
                verdict = heuristic_issue_diff_alignment(reports, src_files, src_diff, subject=subject)
                verdict["elapsed_sec"] = round(time.time() - t0, 2)
        except Exception as exc:
            verdict = heuristic_issue_diff_alignment(reports, src_files, src_diff, subject=subject)
            verdict["llm_fallback_error"] = str(exc)[:140]
            verdict["elapsed_sec"] = round(time.time() - t0, 2)
    else:
        verdict = heuristic_issue_diff_alignment(reports, src_files, src_diff, subject=subject)
        verdict["elapsed_sec"] = round(time.time() - t0, 2)

    rejected = bool(hard_gate and (not verdict["aligned"]) and verdict["confidence"] >= float(min_confidence))
    verdict["hard_gate"] = bool(hard_gate)
    verdict["min_confidence"] = float(min_confidence)
    verdict["passed"] = not rejected
    return verdict
