"""Dynamic Blind Domain Stem Extractor (strictly blind to golden/test patches)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from rules_registry import NON_CODE_DIR_NAMES, is_test_path

_GENERIC_STEMS = frozenset({
    "init", "main", "base", "core", "util", "utils", "common", "helper", "helpers", "type", "types",
    "typing", "const", "constants", "config", "version", "compat", "error", "errors", "exception",
    "exceptions", "log", "logging", "misc", "internal", "test", "tests", "python", "from", "import",
    "return", "none", "true", "false", "self", "class", "with", "that", "this", "when", "then", "must",
    "should", "have", "does", "into", "only", "also", "assert", "print", "async", "await", "value",
    "data", "name", "item", "items", "list", "dict", "result", "issue", "reproduce", "any", "where",
    "keep", "avoid", "relax", "string", "pattern",
})

_STEM_SYS_PROMPT = (
    "Given a bug description/reproducer and a repository's baseline module directory inventory, "
    "output 5-12 concise lowercase English module/concept stems (3-24 chars, [a-z0-9_]) that help "
    "locate relevant source modules inside THIS repository. "
    "Translate any non-English technical concepts into English code stems matching the inventory. "
    'Return ONLY a raw JSON array of lowercase strings, e.g. ["migration", "schema", "foreign"].'
)


def stem_word(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", (word or "").lower())
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ions", "ion", "ies"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    if len(w) > 5 and w.endswith(("ches", "shes", "xes", "zes", "ses")):
        return w[:-2]
    return w[:-1] if (len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is"))) else w


def collect_base_repo_module_inventory(repo_path: Path | None, base_sha: str, *, max_entries: int = 120) -> list[str]:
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
    inventory, seen = [], set()
    for f in all_files:
        if not f.endswith(".py") or is_test_path(f):
            continue
        p = Path(f)
        if any(seg.lower() in NON_CODE_DIR_NAMES for seg in p.parts):
            continue
        parts = list(p.parts[1:] if p.parts and p.parts[0] in ("src", "lib") else p.parts)
        parts = parts[:-1] if (parts and parts[-1] == "__init__.py") else (parts[:-1] + [Path(parts[-1]).stem] if parts else [])
        entry = "/".join(parts[:3])
        if entry and entry not in seen:
            seen.add(entry)
            inventory.append(entry)
            if len(inventory) >= max_entries:
                break
    return inventory


def _extract_repro_identifiers(reproduce_py: str) -> set[str]:
    toks: set[str] = set()
    try:
        for node in ast.walk(ast.parse(reproduce_py or "")):
            if isinstance(node, ast.Import):
                toks.update(p for al in node.names for p in al.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                toks.update((node.module.split(".") if node.module else []) + [al.name for al in node.names])
            elif isinstance(node, (ast.Name, ast.Attribute)):
                toks.add(node.id if isinstance(node, ast.Name) else node.attr)
    except SyntaxError:
        pass
    return toks


def extract_deterministic_blind_stems(
    query_text: str, reproduce_py: str = "", repo_inventory: list[str] | None = None, *, max_stems: int = 12
) -> list[str]:
    """Repository-agnostic deterministic stem extractor grounded on `base_sha` module names."""
    raw_tokens = _extract_repro_identifiers(reproduce_py)
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", f"{query_text or ''}\n{reproduce_py or ''}")
    for m in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", expanded):
        raw_tokens.add(m)
        raw_tokens.update(piece for piece in m.split("_") if len(piece) >= 3)

    query_stems = {s for t in raw_tokens if len(s := stem_word(t)) >= 3 and s not in _GENERIC_STEMS}
    inv_segs: dict[str, int] = {}
    for entry in repo_inventory or []:
        for seg in re.split(r"[/_\-]+", entry.lower()):
            if len(seg) >= 3 and seg not in _GENERIC_STEMS:
                inv_segs[seg] = inv_segs.get(seg, 0) + 1

    scored: dict[str, float] = {}
    for seg, freq in inv_segs.items():
        seg_st = stem_word(seg)
        for qs in query_stems:
            if qs == seg or qs == seg_st:
                scored[seg] = max(scored.get(seg, 0.0), 10.0 + min(2.0, freq * 0.2))
            elif len(qs) >= 4 and len(seg) >= 4 and (qs in seg or seg in qs):
                scored[seg] = max(scored.get(seg, 0.0), 6.0 + min(1.5, freq * 0.1))
    for qs in sorted(query_stems):
        if len(qs) >= 4 and qs not in scored:
            scored[qs] = 2.0
    return sorted(scored, key=lambda s: (-scored[s], -len(s), s))[:max_stems]


def extract_blind_domain_stems(
    repo_path: Path | None, base_sha: str, query_text: str, *,
    reproduce_py: str = "", cache_path: Path | None = None,
    llm_ask: Callable[[str, str], str] | None = None, max_stems: int = 12,
) -> dict[str, Any]:
    """Dynamically extract repository-grounded English domain stems from `base_sha` + public signals."""
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("stems"), list) and cached["stems"]:
                return {**cached, "mode": "cached"}
        except Exception:
            pass

    inventory = collect_base_repo_module_inventory(repo_path, base_sha)
    det_stems = extract_deterministic_blind_stems(query_text, reproduce_py=reproduce_py, repo_inventory=inventory, max_stems=max_stems)
    llm_stems, mode = [], "deterministic"
    if llm_ask is not None and (query_text or reproduce_py):
        usr = {
            "bug_description": (query_text or "")[:1800],
            "reproducer_excerpt": (reproduce_py or "")[:1200],
            "repo_module_inventory": inventory[:100],
        }
        try:
            parsed = json.loads(re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                llm_ask(_STEM_SYS_PROMPT, json.dumps(usr, ensure_ascii=False)).strip(),
            ))
            if isinstance(parsed, list):
                llm_stems = list(dict.fromkeys(
                    tok for item in parsed if isinstance(item, str)
                    and 3 <= len(tok := re.sub(r"[^a-z0-9_]", "", item.strip().lower())) <= 24 and tok not in _GENERIC_STEMS
                ))
                if llm_stems:
                    mode = "llm_flash"
        except Exception:
            pass

    result = {
        "stems": list(dict.fromkeys(llm_stems + det_stems))[:max_stems],
        "llm_stems": llm_stems, "deterministic_stems": det_stems, "mode": mode, "inventory_count": len(inventory),
    }
    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
    return result
