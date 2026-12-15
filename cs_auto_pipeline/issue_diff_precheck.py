"""Read-only Issue-Diff Semantic Alignment Precheck (Stage 1 -> Stage 2 entry gate)."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from rules_registry import safe_float

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "when", "into", "after", "before", "only", "also",
    "have", "does", "should", "must", "need", "error", "issue", "bug", "fix", "fixes", "fixed", "test", "tests",
    "code", "file", "files", "line", "lines", "python", "class", "func", "function", "method", "module", "return",
    "value", "values", "none", "true", "false", "self", "init", "args", "kwargs", "using", "used", "default",
    "change", "changes", "update", "updated", "add", "added", "remove", "removed", "support", "handle", "check",
    "make", "work", "working", "fail", "fails", "failed", "failing", "broken", "crash", "crashes", "incorrect",
    "wrong", "expected", "actual", "result", "results", "src", "lib", "core", "utils", "util", "common", "helpers",
    "helper", "base", "types", "py", "data", "item", "items", "name", "type", "object", "list", "dict", "str", "int",
})
_SUBSYSTEM_ANCHORS = frozenset({
    "airflow", "dagster", "prefect", "dbt", "duckdb", "postgres", "postgresql", "mysql", "mssql", "oracle",
    "sqlite", "bigquery", "snowflake", "redshift", "clickhouse", "kafka", "redis", "celery", "graphql", "openapi",
    "swagger", "websocket", "grpc", "fastapi", "flask", "django", "starlette", "litestar", "pydantic", "sqlalchemy",
    "pandas", "polars", "pyarrow", "numpy", "scipy", "plotly", "matplotlib", "docker", "kubernetes", "terraform",
    "github", "gitlab", "aws", "gcp", "azure", "s3", "gcs", "oauth", "jwt", "saml", "ldap", "cli", "tui", "gui",
    "migration", "migrations",
})

_PRECHECK_SYS_PROMPT = (
    "You are a strict read-only benchmark QA gatekeeper. "
    "Given independent end-user GitHub issue report(s) and a compact summary of a PR's modified files/symbols, "
    "judge whether the PR actually fixes the bug(s) described in the issue report(s), OR whether the link is "
    "mismatched (e.g., issue reports a DuckDB runtime bug while the PR only edits Airflow helper config, "
    "or an unrelated subsystem/refactored feature). "
    "Return ONLY raw JSON (no markdown fences): "
    '{"aligned": bool, "mismatch_type": "ok"|"unrelated_subsystem"|"config_vs_runtime"|"too_vague", '
    '"confidence": float_0_to_1, "reason": "short <=120 char explanation"}.'
)


def _tokenize_domain(text: str) -> set[str]:
    if not text:
        return set()
    toks: set[str] = set()
    pieces = re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", text) + [
        p for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)) for p in w.split("_")
    ]
    for raw in pieces:
        wl = raw.lower()
        if len(wl) >= 3 and wl not in _STOPWORDS:
            toks.add(wl)
            if len(wl) >= 6 and wl.endswith("s"):
                toks.add(wl[:-1])
    return toks


def summarize_diff_for_precheck(src_files: list[str], src_diff: str, subject: str = "", *, max_chars: int = 1600) -> dict[str, Any]:
    """Build a compact, token-efficient summary of changed files and touched symbols."""
    touched_defs, seen_defs, hunk_headers, added_sample = [], set(), [], []
    for ln in (src_diff or "").splitlines():
        if ln.startswith("@@ "):
            parts = ln.split("@@", 2)
            ctx = parts[2].strip()[:100] if len(parts) >= 3 else ""
            if ctx and ctx not in hunk_headers and len(hunk_headers) < 12:
                hunk_headers.append(ctx)
        elif ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            if (m := re.match(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ln)) and m.group(1) not in seen_defs:
                seen_defs.add(m.group(1))
                touched_defs.append(m.group(1))
            if ln.startswith("+") and len(added_sample) < 18 and (body := ln[1:].strip()) and not body.startswith("#"):
                added_sample.append(body[:120])

    summary = {
        "commit_subject": (subject or "").strip()[:200], "changed_files": list(src_files[:12]),
        "touched_symbols": touched_defs[:20], "hunk_contexts": hunk_headers[:10], "added_lines_sample": added_sample,
    }
    if len(json.dumps(summary, ensure_ascii=False)) > max_chars:
        summary["added_lines_sample"] = added_sample[:8]
    return summary


def heuristic_issue_diff_alignment(reports: list[dict[str, Any]], src_files: list[str], src_diff: str, subject: str = "") -> dict[str, Any]:
    """Fast, zero-LLM conservative semantic alignment heuristic."""
    _res = lambda a, mt, c, r: {
        "checked": True,
        "aligned": a,
        "mismatch_type": mt,
        "confidence": c,
        "reason": r,
        "mode": "heuristic_fallback",
        "elapsed_sec": 0.0,
    }
    if not reports:
        return _res(False, "empty_issue", 1.0, "no_independent_issue_reports")

    diff_s = summarize_diff_for_precheck(src_files, src_diff, subject=subject)
    path_text = " ".join(src_files)
    issue_toks = _tokenize_domain("\n".join(f"{r.get('title', '')}\n{r.get('summary', '')}" for r in reports))
    diff_toks = _tokenize_domain("\n".join([
        subject or "",
        path_text,
        " ".join(diff_s["touched_symbols"]),
        " ".join(diff_s["hunk_contexts"]),
        " ".join(diff_s["added_lines_sample"]),
    ]))
    path_toks = _tokenize_domain(path_text)
    overlap = issue_toks & diff_toks
    i_anc, d_anc = issue_toks & _SUBSYSTEM_ANCHORS, (path_toks | _tokenize_domain(subject or "")) & _SUBSYSTEM_ANCHORS

    if i_anc and d_anc and not (i_anc & d_anc) and len(overlap) <= 1:
        return _res(
            False,
            "unrelated_subsystem",
            0.88,
            f"disjoint_subsystem_anchors: issue={sorted(i_anc)[:3]} vs diff={sorted(d_anc)[:3]} (overlap={sorted(overlap)})",
        )
    if len(issue_toks) >= 8 and len(path_toks) >= 4 and not overlap and d_anc:
        return _res(False, "unrelated_subsystem", 0.78, f"zero_lexical_overlap_with_diff_anchors:{sorted(d_anc)[:3]}")
    return _res(True, "ok", 0.7 if overlap else 0.55, f"heuristic_aligned(overlap={len(overlap)})")


def check_issue_diff_alignment(
    reports: list[dict[str, Any]], src_files: list[str], src_diff: str, *,
    subject: str = "", llm_ask: Callable[[str, str], str] | None = None,
    hard_gate: bool = False, min_confidence: float = 0.75,
) -> dict[str, Any]:
    """Run read-only Issue-Diff semantic consistency precheck (LLM Flash or heuristic fallback)."""
    t0, verdict = time.time(), None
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
        issues = [{
            "issue_number": int(r.get("issue_number", 0)),
            "title": str(r.get("title", ""))[:200],
            "summary": str(r.get("summary", ""))[:500],
        } for r in reports[:5]]
        usr = json.dumps(
            {"issues": issues, "pr_diff_summary": summarize_diff_for_precheck(src_files, src_diff, subject=subject)},
            ensure_ascii=False,
        )
        try:
            parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", llm_ask(_PRECHECK_SYS_PROMPT, usr).strip()))
            if isinstance(parsed, dict) and isinstance(parsed.get("aligned"), bool):
                verdict = {
                    "checked": True, "aligned": bool(parsed["aligned"]),
                    "mismatch_type": str(parsed.get("mismatch_type") or ("ok" if parsed["aligned"] else "unrelated_subsystem")),
                    "confidence": round(max(0.0, min(1.0, safe_float(parsed.get("confidence"), 0.8))), 3),
                    "reason": str(parsed.get("reason") or "")[:180], "mode": "llm_flash", "elapsed_sec": round(time.time() - t0, 2),
                }
        except Exception as exc:
            verdict = {
                **heuristic_issue_diff_alignment(reports, src_files, src_diff, subject=subject),
                "llm_fallback_error": str(exc)[:140],
                "elapsed_sec": round(time.time() - t0, 2),
            }

    if verdict is None:
        verdict = {
            **heuristic_issue_diff_alignment(reports, src_files, src_diff, subject=subject),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    rejected = bool(hard_gate and (not verdict["aligned"]) and verdict["confidence"] >= safe_float(min_confidence, 0.75))
    return {**verdict, "hard_gate": bool(hard_gate), "min_confidence": float(min_confidence), "passed": not rejected}
