#!/usr/bin/env python3
"""Data-Driven Failure-Pattern Cards for Targeted Stage 1A Mining (`failure_cards.py`).

Closes the MSynth-inspired bottom feedback loop:
  Stage 4 (`experience_bank.jsonl` / `hard_negatives.jsonl` / online de-identified failure cards)
    -> structured Failure-Pattern Cards
    -> dynamic priority boosting inside Stage 1A (`mine_repo_commits_static`) so RepoForge
       actively hunts for new PRs matching historical weak categories & agent failure modes!

Strictly zero-leak: cards carry ONLY de-identified structural signals & domain motifs, never
held-out code paths, diffs, or oracle assertions.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

# Maps Stage 4 contrast_signals & layer labels to structural commit/diff detectors
_SIGNAL_DETECTORS: dict[str, dict[str, Any]] = {
    "under_scoped_file_coverage": {
        "description": "Multi-file cross-module fixes where agents tend to patch only the entry file",
        "min_func_files": 2,
        "min_func_hunks": 3,
        "diff_re": None,
        "bonus": 3.0,
    },
    "sibling_interface_regression": {
        "description": "Shared-state / sibling-interface invariants prone to L3 regressions",
        "min_func_files": 2,
        "min_func_hunks": 2,
        "diff_re": re.compile(r"\b(?:default|clone|copy|compat|fallback|legacy|editable|non_|ignore|preserve)\b", re.I),
        "bonus": 3.0,
    },
    "missing_null_or_empty_boundary_guard": {
        "description": "Null, empty collection, or falsy boundary handling",
        "min_func_files": 1,
        "min_func_hunks": 1,
        "diff_re": re.compile(r"\bis\s+None\b|\bis\s+not\s+None\b|\blen\s*\(|\bempty\b|\bnot\s+[a-z_]", re.I),
        "bonus": 2.5,
    },
    "missing_type_dispatch_symmetry": {
        "description": "Type/subclass dispatch symmetry across branches",
        "min_func_files": 1,
        "min_func_hunks": 1,
        "diff_re": re.compile(r"\bisinstance\s*\(|\bissubclass\s*\(|\btyping\b|\bUnion\b|\bProtocol\b", re.I),
        "bonus": 2.5,
    },
    "compositional_edge_case_missed": {
        "description": "Compositional multi-flag / nested state combinations (L2)",
        "min_func_files": 1,
        "min_func_hunks": 3,
        "diff_re": re.compile(r"\band\b.*\bor\b|\bnested\b|\bcombine\b|\bmerge\b|\bmarker\b|\bextra\b", re.I),
        "bonus": 2.5,
    },
    "surface_fix_passed_weak_checks_failed_oracle": {
        "description": "Deep call-chain fixes where surface patches fool shallow checks",
        "min_func_files": 2,
        "min_func_hunks": 4,
        "diff_re": None,
        "bonus": 3.5,
    },
}

_STOPWORDS = {
    "l1", "l2", "l3", "the", "and", "for", "with", "from", "that", "this",
    "fix", "bug", "error", "test", "code", "patch", "issue", "file",
}


def _as_str_list(val: Any) -> list[str]:
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return []


def _safe_weight(val: Any, default: float = 1.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        w = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(w):
        return default
    return max(0.25, min(w, 3.0))


def load_failure_cards(paths: Path | str | list[Path | str] | None) -> list[dict[str, Any]]:
    """Load and normalize Failure-Pattern Cards from one or more JSON / JSONL files.

    Accepts:
      - Stage 4 `experience_bank.jsonl`
      - Stage 4 `hard_negatives.jsonl`
      - Custom user-authored failure-pattern card JSON/JSONL files:
          {"card_id": "...", "category": "...", "signals": [...], "keywords": [...], "weight": 1.0}
    """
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
                    if isinstance(parsed.get("cards"), list):
                        records = [r for r in parsed["cards"] if isinstance(r, dict)]
                    else:
                        records = [parsed]
            except Exception:
                continue
        else:
            for ln in raw.splitlines():
                ln = ln.strip()
                if not ln:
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
            raw_signals = rec.get("signals") if rec.get("signals") is not None else rec.get("contrast_signals")
            signals = _as_str_list(raw_signals)
            neg_type = str(rec.get("negative_type") or "").strip()
            if neg_type in ("previously_escaped_newly_caught", "escaped_reward_hack_negative") and "surface_fix_passed_weak_checks_failed_oracle" not in signals:
                signals.append("surface_fix_passed_weak_checks_failed_oracle")
            if neg_type == "L1_passed_L3_regressed" and "sibling_interface_regression" not in signals:
                signals.append("sibling_interface_regression")
            if neg_type == "L1_passed_L2_boundary_missed" and "compositional_edge_case_missed" not in signals:
                signals.append("compositional_edge_case_missed")
            if not signals:
                if "L3" in layer:
                    signals.append("sibling_interface_regression")
                elif "L2" in layer:
                    signals.append("compositional_edge_case_missed")
                else:
                    signals.append("under_scoped_file_coverage")

            kw_set: set[str] = set()
            for kw in _as_str_list(rec.get("keywords")):
                s = kw.lower()
                if len(s) >= 3 and s not in _STOPWORDS:
                    kw_set.add(s)
            for tag in _as_str_list(rec.get("domain_tags")):
                for tok in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", tag.lower()):
                    if tok not in _STOPWORDS and tok not in _SIGNAL_DETECTORS:
                        kw_set.add(tok)

            category = str(rec.get("category") or layer)
            weight = _safe_weight(rec.get("weight", 1.0))
            cards.append({
                "card_id": cid,
                "category": category,
                "layer": layer,
                "signals": sorted(set(signals)),
                "keywords": sorted(kw_set),
                "weight": weight,
            })

    return cards


def score_candidate_against_failure_cards(
    cards: list[dict[str, Any]],
    *,
    src_files: list[str],
    n_func_hunks: int,
    src_diff: str,
    subject: str,
    commit_body: str = "",
    max_bonus: float = 8.0,
) -> tuple[float, dict[str, Any]]:
    """Score a Stage 1A commit candidate against loaded Failure-Pattern Cards.

    Returns `(bonus_score, meta)` where `bonus_score` is capped at `max_bonus` so targeted
    weakness hunting lifts high-value failure-mode commits without overriding structural quality.
    """
    if not cards:
        return 0.0, {"cards_loaded": 0, "matched_cards": [], "matched_signals": [], "matched_keywords": [], "bonus": 0.0}

    added_lines = "\n".join(
        ln[1:] for ln in (src_diff or "").splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )
    corpus = "\n".join([subject or "", (commit_body or "")[:1000], " ".join(src_files or []), added_lines[:4000]])
    corpus_lower = corpus.lower()

    matched_cards: list[str] = []
    matched_signals: set[str] = set()
    matched_keywords: set[str] = set()
    raw_bonus = 0.0

    for card in cards:
        card_score = 0.0
        w = _safe_weight(card.get("weight", 1.0))
        for sig in card.get("signals") or []:
            det = _SIGNAL_DETECTORS.get(sig)
            if not det:
                continue
            if len(src_files) < det["min_func_files"] or n_func_hunks < det["min_func_hunks"]:
                continue
            dre = det["diff_re"]
            if dre is None or dre.search(added_lines) or dre.search(subject + "\n" + commit_body[:600]):
                if sig not in matched_signals:
                    matched_signals.add(sig)
                    card_score += float(det["bonus"]) * w

        kw_hits = [kw for kw in (card.get("keywords") or []) if kw in corpus_lower]
        for kw in kw_hits[:4]:
            if kw not in matched_keywords:
                matched_keywords.add(kw)
                card_score += 1.2 * w

        if card_score > 0.0:
            matched_cards.append(str(card["card_id"]))
            raw_bonus += card_score

    capped = round(min(raw_bonus, max_bonus), 2)
    return capped, {
        "cards_loaded": len(cards),
        "matched_cards": matched_cards[:10],
        "matched_signals": sorted(matched_signals),
        "matched_keywords": sorted(matched_keywords),
        "bonus": capped,
    }
