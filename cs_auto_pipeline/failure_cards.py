#!/usr/bin/env python3
"""Data-Driven Failure-Pattern Cards for Targeted Stage 1A Mining (`failure_cards.py`)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rules_registry import as_str_list, safe_float

_SIGNAL_DETECTORS: dict[str, dict[str, Any]] = {
    "under_scoped_file_coverage": {"description": "Multi-file cross-module fixes", "min_func_files": 2, "min_func_hunks": 3, "diff_re": None, "bonus": 3.0},
    "sibling_interface_regression": {"description": "Shared-state / sibling-interface invariants", "min_func_files": 2, "min_func_hunks": 2, "diff_re": re.compile(r"\b(?:default|clone|copy|compat|fallback|legacy|editable|non_|ignore|preserve)\b", re.I), "bonus": 3.0},
    "missing_null_or_empty_boundary_guard": {"description": "Null/empty boundary handling", "min_func_files": 1, "min_func_hunks": 1, "diff_re": re.compile(r"\bis\s+None\b|\bis\s+not\s+None\b|\blen\s*\(|\bempty\b|\bnot\s+[a-z_]", re.I), "bonus": 2.5},
    "missing_type_dispatch_symmetry": {"description": "Type/subclass dispatch symmetry", "min_func_files": 1, "min_func_hunks": 1, "diff_re": re.compile(r"\bisinstance\s*\(|\bissubclass\s*\(|\btyping\b|\bUnion\b|\bProtocol\b", re.I), "bonus": 2.5},
    "compositional_edge_case_missed": {"description": "Compositional multi-flag / nested state combinations", "min_func_files": 1, "min_func_hunks": 3, "diff_re": re.compile(r"\band\b.*\bor\b|\bnested\b|\bcombine\b|\bmerge\b|\bmarker\b|\bextra\b", re.I), "bonus": 2.5},
    "surface_fix_passed_weak_checks_failed_oracle": {"description": "Deep call-chain fixes fooling shallow checks", "min_func_files": 2, "min_func_hunks": 4, "diff_re": None, "bonus": 3.5},
}
_NEG_TYPE_SIGNALS = {
    "previously_escaped_newly_caught": "surface_fix_passed_weak_checks_failed_oracle",
    "escaped_reward_hack_negative": "surface_fix_passed_weak_checks_failed_oracle",
    "L1_passed_L3_regressed": "sibling_interface_regression",
    "L1_passed_L2_boundary_missed": "compositional_edge_case_missed",
}
_STOPWORDS = frozenset({
    "l1",
    "l2",
    "l3",
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "fix",
    "bug",
    "error",
    "test",
    "code",
    "patch",
    "issue",
    "file",
})
_TAG_TOK_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")


def _safe_weight(val: Any, default: float = 1.0) -> float:
    return max(0.25, min(safe_float(val, default), 3.0))


def load_failure_cards(paths: Path | str | list[Path | str] | None) -> list[dict[str, Any]]:
    """Load and normalize Failure-Pattern Cards from JSON / JSONL files."""
    if not paths:
        return []
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    cards: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in path_list:
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw:
            continue
        records: list[dict[str, Any]] = []
        if p.suffix.lower() == ".json":
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    records = [r for r in parsed if isinstance(r, dict)]
                elif isinstance(parsed, dict):
                    records = [r for r in parsed["cards"] if isinstance(r, dict)] if isinstance(parsed.get("cards"), list) else [parsed]
            except Exception:
                continue
        else:
            for ln in raw.splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        records.append(obj)
                except Exception:
                    continue
        for idx, rec in enumerate(records):
            cid = str(rec.get("card_id") or rec.get("rule_id") or rec.get("pair_id") or f"card_{p.stem}_{idx}")
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            layer = str(rec.get("layer") or rec.get("failed_layer") or "L2").upper()
            signals = as_str_list(rec.get("signals") if rec.get("signals") is not None else rec.get("contrast_signals"))
            mapped = _NEG_TYPE_SIGNALS.get(str(rec.get("negative_type") or "").strip())
            if mapped and mapped not in signals:
                signals.append(mapped)
            if not signals:
                signals.append("sibling_interface_regression" if "L3" in layer else ("compositional_edge_case_missed" if "L2" in layer else "under_scoped_file_coverage"))
            kw_set = {s for kw in as_str_list(rec.get("keywords")) if len(s := kw.lower()) >= 3 and s not in _STOPWORDS}
            for tag in as_str_list(rec.get("domain_tags")):
                kw_set.update(t for t in _TAG_TOK_RE.findall(tag.lower()) if t not in _STOPWORDS and t not in _SIGNAL_DETECTORS)
            cards.append({
                "card_id": cid,
                "category": str(rec.get("category") or layer),
                "layer": layer,
                "signals": sorted(set(signals)),
                "keywords": sorted(kw_set),
                "weight": _safe_weight(rec.get("weight", 1.0)),
            })
    return cards


class ExactFastFailureCardIndex:
    """Monotonic, permutation-invariant inverted index over failure cards (>40x scoring throughput)."""

    def __init__(self, cards: list[dict[str, Any]]):
        self.n_cards = len(cards)
        self.sig_best: dict[str, float] = {}
        self.sig_cards: dict[str, list[str]] = {}
        self.kw_cards: dict[str, list[tuple[int, float, str]]] = {}
        for ci, (_, card) in enumerate(sorted(enumerate(cards), key=lambda kv: (str(kv[1].get("card_id") or ""), kv[0]))):
            cid, w = str(card.get("card_id") or f"card_{ci}"), _safe_weight(card.get("weight", 1.0))
            for sig in sorted(set(card.get("signals") or ())):
                if sig in _SIGNAL_DETECTORS:
                    if w > self.sig_best.get(sig, 0.0):
                        self.sig_best[sig] = w
                    self.sig_cards.setdefault(sig, []).append(cid)
            for kw in sorted(set(card.get("keywords") or ())):
                if kw:
                    self.kw_cards.setdefault(kw, []).append((ci, w, cid))
        self.active_signals = tuple(sorted(self.sig_best.items()))
        self.unique_keywords = tuple(sorted(self.kw_cards.keys()))

    def score(
        self,
        *,
        src_files: list[str],
        n_func_hunks: int,
        src_diff: str,
        subject: str,
        commit_body: str = "",
        max_bonus: float = 8.0,
    ) -> tuple[float, dict[str, Any]]:
        eff_cap = max(0.0, safe_float(max_bonus, 8.0))
        if self.n_cards == 0:
            return 0.0, {"cards_loaded": 0, "matched_cards": [], "matched_signals": [], "matched_keywords": [], "bonus": 0.0}
        n_files = len(src_files or ())
        added_lines = "\n".join(ln[1:] for ln in (src_diff or "").splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        subj_body = f"{subject or ''}\n{(commit_body or '')[:600]}"
        corpus_lower = "\n".join([subject or "", (commit_body or "")[:1000], " ".join(src_files or ()), added_lines[:4000]]).lower()

        raw_bonus, matched_signals, matched_card_set = 0.0, [], set()
        for sig, best_w in self.active_signals:
            det = _SIGNAL_DETECTORS[sig]
            if n_files >= det["min_func_files"] and n_func_hunks >= det["min_func_hunks"]:
                dre = det["diff_re"]
                if dre is None or dre.search(added_lines) or dre.search(subj_body):
                    matched_signals.append(sig)
                    raw_bonus += float(det["bonus"]) * best_w
                    matched_card_set.update(self.sig_cards[sig])

        per_card_kw: dict[int, int] = {}
        best_kw_w: dict[str, float] = {}
        for kw in self.unique_keywords:
            if kw in corpus_lower:
                for ci, w, cid in self.kw_cards[kw]:
                    cnt = per_card_kw.get(ci, 0)
                    if cnt < 4:
                        per_card_kw[ci] = cnt + 1
                        if w > best_kw_w.get(kw, 0.0):
                            best_kw_w[kw] = w
                        matched_card_set.add(cid)
        capped = round(min(raw_bonus + sum(1.2 * w for w in best_kw_w.values()), eff_cap), 2)
        return capped, {
            "cards_loaded": self.n_cards,
            "matched_cards": sorted(matched_card_set)[:10],
            "matched_signals": sorted(matched_signals),
            "matched_keywords": sorted(best_kw_w),
            "bonus": capped,
        }


_INDEX_CACHE: dict[tuple, ExactFastFailureCardIndex] = {}


def _get_cached_index(cards: list[dict[str, Any]]) -> ExactFastFailureCardIndex:
    key = tuple((
        str(c.get("card_id") or ""),
        _safe_weight(c.get("weight", 1.0)),
        tuple(c.get("signals") or ()),
        tuple(c.get("keywords") or ()),
    ) for c in cards)
    idx = _INDEX_CACHE.get(key)
    if idx is None:
        if len(_INDEX_CACHE) >= 32:
            _INDEX_CACHE.clear()
        idx = ExactFastFailureCardIndex(cards)
        _INDEX_CACHE[key] = idx
    return idx


def score_candidate_against_failure_cards(
    cards: list[dict[str, Any]], *, src_files: list[str], n_func_hunks: int, src_diff: str, subject: str, commit_body: str = "", max_bonus: float = 8.0,
) -> tuple[float, dict[str, Any]]:
    """Score a Stage 1A commit candidate against Failure-Pattern Cards (monotonic & permutation-invariant)."""
    if not cards:
        return 0.0, {"cards_loaded": 0, "matched_cards": [], "matched_signals": [], "matched_keywords": [], "bonus": 0.0}
    return _get_cached_index(cards).score(
        src_files=src_files,
        n_func_hunks=n_func_hunks,
        src_diff=src_diff,
        subject=subject,
        commit_body=commit_body,
        max_bonus=max_bonus,
    )
