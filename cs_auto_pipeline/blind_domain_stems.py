"""Dynamic Blind Domain Stem Extractor (P1-4).

Replaces legacy hardcoded historical-repo vocabularies (`zh_hints`, `zh_map`, fixed
Litestar/Pyomo/Tortoise stem lists) with a general, repository-grounded extractor.

STRICT BLIND-TO-PATCH REDLINE:
  - Reads ONLY `base_sha` non-test module/directory names, `instruction_md`,
    `reproduce_issue.py`, and independent Issue titles/summaries.
  - NEVER touches `golden.patch`, `test_patch`, or post-fix commits.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

_SKIP_DIRS = {"test", "tests", "testing", "docs", "doc", "examples", "benchmarks", "scripts", "tools", ".github"}
_GENERIC_STEMS = {
    "init", "main", "base", "core", "util", "utils", "common", "helper", "helpers",
    "type", "types", "typing", "const", "constants", "config", "version", "compat",
    "error", "errors", "exception", "exceptions", "log", "logging", "misc", "internal",
    "test", "tests", "python", "from", "import", "return", "none", "true", "false",
    "self", "class", "with", "that", "this", "when", "then", "must", "should", "have",
    "does", "into", "only", "also", "assert", "print", "async", "await", "value", "data",
    "name", "item", "items", "list", "dict", "result", "issue", "reproduce",
    "any", "where", "keep", "avoid", "relax", "string", "pattern",
}


def stem_word(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", (word or "").lower())
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ions", "ion", "ies"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    if len(w) > 5 and w.endswith(("ches", "shes", "xes", "zes", "ses")):
        return w[:-2]
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def collect_base_repo_module_inventory(
    repo_path: Path | None,
    base_sha: str,
    *,
    max_entries: int = 120,
) -> list[str]:
    """Extract clean 1-to-3 level non-test Python module/package paths at `base_sha`."""
    if not repo_path or not Path(repo_path).exists() or not base_sha:
        return []
    try:
        all_files = subprocess.check_output(
            ["git", "-C", str(repo_path), "ls-tree", "-r", "--name-only", base_sha],
            text=True,
            errors="replace",
        ).splitlines()
    except Exception:
        return []

    inventory: list[str] = []
    seen: set[str] = set()
    for f in all_files:
        if not f.endswith(".py"):
            continue
        p = Path(f)
        parts = [seg.lower() for seg in p.parts]
        if any(seg in _SKIP_DIRS for seg in parts):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            continue
        # Normalize to <=3 path segments without .py/__init__.py for compact LLM grounding
        clean_parts = list(p.parts)
        if clean_parts and clean_parts[0] in ("src", "lib"):
            clean_parts = clean_parts[1:]
        if clean_parts and clean_parts[-1] == "__init__.py":
            clean_parts = clean_parts[:-1]
        elif clean_parts:
            clean_parts[-1] = Path(clean_parts[-1]).stem
        if not clean_parts:
            continue
        entry = "/".join(clean_parts[:3])
        if entry and entry not in seen:
            seen.add(entry)
            inventory.append(entry)
            if len(inventory) >= max_entries:
                break
    return inventory


def _extract_repro_identifiers(reproduce_py: str) -> set[str]:
    toks: set[str] = set()
    if not reproduce_py:
        return toks
    try:
        tree = ast.parse(reproduce_py)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    toks.update(al.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    toks.update(node.module.split("."))
                for al in node.names:
                    toks.add(al.name)
            elif isinstance(node, ast.Name):
                toks.add(node.id)
            elif isinstance(node, ast.Attribute):
                toks.add(node.attr)
    except SyntaxError:
        pass
    return toks


def extract_deterministic_blind_stems(
    query_text: str,
    reproduce_py: str = "",
    repo_inventory: list[str] | None = None,
    *,
    max_stems: int = 12,
) -> list[str]:
    """Repository-agnostic deterministic stem extractor with ZERO hardcoded historical repo tables.

    Cross-matches identifiers and English terms from `query_text` + `reproduce_py` against the
    target repository's actual `base_sha` module/package vocabulary.
    """
    raw_tokens: set[str] = set()
    raw_tokens |= _extract_repro_identifiers(reproduce_py)
    combined = f"{query_text or ''}\n{reproduce_py or ''}"
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", combined)
    for m in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", expanded):
        raw_tokens.add(m)
        for piece in m.split("_"):
            if len(piece) >= 3:
                raw_tokens.add(piece)

    query_stems: set[str] = set()
    for t in raw_tokens:
        s = stem_word(t)
        if len(s) >= 3 and s not in _GENERIC_STEMS:
            query_stems.add(s)

    # Extract real vocabulary segments from the repo's base_sha directory/module tree
    inv_segs: dict[str, int] = {}
    for entry in repo_inventory or []:
        for seg in re.split(r"[/_\-]+", entry.lower()):
            if len(seg) >= 3 and seg not in _GENERIC_STEMS:
                inv_segs[seg] = inv_segs.get(seg, 0) + 1

    scored: dict[str, float] = {}
    # Priority 1: stems that match actual module/directory names in THIS repo's base_sha tree
    for seg, freq in inv_segs.items():
        seg_st = stem_word(seg)
        for qs in query_stems:
            if qs == seg or qs == seg_st:
                scored[seg] = max(scored.get(seg, 0.0), 10.0 + min(2.0, freq * 0.2))
            elif len(qs) >= 4 and len(seg) >= 4 and (qs in seg or seg in qs):
                scored[seg] = max(scored.get(seg, 0.0), 6.0 + min(1.5, freq * 0.1))

    # Priority 2: remaining high-signal query stems (for repos with flat layouts)
    for qs in sorted(query_stems):
        if len(qs) >= 4 and qs not in scored:
            scored[qs] = 2.0

    ranked = sorted(scored.keys(), key=lambda s: (-scored[s], -len(s), s))
    return ranked[:max_stems]


def extract_blind_domain_stems(
    repo_path: Path | None,
    base_sha: str,
    query_text: str,
    *,
    reproduce_py: str = "",
    cache_path: Path | None = None,
    llm_ask: Callable[[str, str], str] | None = None,
    max_stems: int = 12,
) -> dict[str, Any]:
    """Dynamically extract repository-grounded English domain stems strictly from `base_sha`
    and public issue/repro signals (cached per task when `cache_path` is provided)."""
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("stems"), list) and cached["stems"]:
                return {**cached, "mode": "cached"}
        except Exception:
            pass

    inventory = collect_base_repo_module_inventory(repo_path, base_sha)
    det_stems = extract_deterministic_blind_stems(
        query_text, reproduce_py=reproduce_py, repo_inventory=inventory, max_stems=max_stems
    )

    llm_stems: list[str] = []
    mode = "deterministic"
    if llm_ask is not None and (query_text or reproduce_py):
        sys_prompt = (
            "Given a bug description/reproducer and a repository's baseline module directory inventory, "
            "output 5-12 concise lowercase English module/concept stems (3-24 chars, [a-z0-9_]) that help "
            "locate relevant source modules inside THIS repository. "
            "Translate any non-English technical concepts into English code stems matching the inventory. "
            "Return ONLY a raw JSON array of lowercase strings, e.g. [\"migration\", \"schema\", \"foreign\"]."
        )
        usr_payload = {
            "bug_description": (query_text or "")[:1800],
            "reproducer_excerpt": (reproduce_py or "")[:1200],
            "repo_module_inventory": inventory[:100],
        }
        try:
            raw = llm_ask(sys_prompt, json.dumps(usr_payload, ensure_ascii=False)).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, str):
                        continue
                    tok = re.sub(r"[^a-z0-9_]", "", item.strip().lower())
                    if 3 <= len(tok) <= 24 and tok not in _GENERIC_STEMS and tok not in llm_stems:
                        llm_stems.append(tok)
                if llm_stems:
                    mode = "llm_flash"
        except Exception:
            pass

    # Merge LLM stems first (handles cross-lingual Chinese -> English concepts), then deterministic stems
    merged: list[str] = []
    for s in llm_stems + det_stems:
        if s not in merged:
            merged.append(s)
        if len(merged) >= max_stems:
            break

    result = {
        "stems": merged,
        "llm_stems": llm_stems,
        "deterministic_stems": det_stems,
        "mode": mode,
        "inventory_count": len(inventory),
    }
    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
    return result
