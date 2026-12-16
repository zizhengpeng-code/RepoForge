"""Pluggable Experience Layer for RepoToTask (`cs_auto_pipeline`)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from config import DEFAULT_BLIND_UT_K, DEFAULT_MAX_TURNS, PIPELINE_ROOT, REG_QUOTA_ALPHA
from rules_registry import is_finite_number, is_test_path, safe_float
from selector import select_branch_cov_reset_bitmask, select_two_phase_bitmask

PROFILES_DIR = PIPELINE_ROOT / "profiles"
WEAKNESS_MOTIF_RE = re.compile(
    r"(?i)\b(lazy|pickle|serializ\w*|deserializ\w*|state[-_ ]?machine|lifecycle|cache|"
    r"cycle|circular|diamond|topolog\w*|dag|ancest\w*|descend\w*|leak|close|cleanup|descriptor|fd|"
    r"disconnect|abort|cancel|notify|range|truncat\w*|bound\w*|zero|falsy|empty|null|nan|"
    r"duplicate|collision|ambig\w*|shadow|scope|context|reentr\w*|concurrent|race|"
    r"http2|stream\w*|chunk\w*|round[-_ ]?trip|idempoten\w*)\b"
)
KNOWN_CANDIDATE_PLUGINS = {
    "deep_single_pr",
    "anti_symmetry",
    "anti_symmetry_v2_diagnostic",
    "anti_symmetry_v2_gate",
    "weakness_hunter",
    "failure_pattern_targeting",
    "issue_diff_precheck",
    "issue_diff_precheck_gate",
}
KNOWN_PROMPT_PLUGINS = {
    "abl1_onduty_memo",
    "surface_decouple_diagnostic",
    "surface_decouple_gate",
    "surface_lazy_probe_diagnostic",
    "surface_lazy_hard_gate",
    "dynamic_blind_stems",
    "commit_issue_fallback",
    "no_repro_hint",
}
KNOWN_SELECTOR_PLUGINS = {"cs_k16_per_trap_cap", "trap_diversity_gate", "branchcov_reset_k16", "branchcov_reset_k8"}
KNOWN_EVAL_PLUGINS = {
    "cheap_first_1plus1",
    "tiered_1plus1",
    "formal_5x5_diversity",
    "rlvr_skip_screen",
    "reviewer_mill",
    "behavioral_penalty_filter",
}
ALL_KNOWN_PLUGINS = KNOWN_CANDIDATE_PLUGINS | KNOWN_PROMPT_PLUGINS | KNOWN_SELECTOR_PLUGINS | KNOWN_EVAL_PLUGINS

# plugin -> (param keys set True on enable, param keys set False on disable)
_PLUGIN_TOGGLES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "anti_symmetry_v2_gate": (("anti_symmetry_v2_hard_gate",), ("anti_symmetry_v2_hard_gate",)),
    "issue_diff_precheck": (("issue_diff_precheck_enabled",), ("issue_diff_precheck_enabled", "issue_diff_precheck_hard_gate")),
    "issue_diff_precheck_gate": (("issue_diff_precheck_enabled", "issue_diff_precheck_hard_gate"), ("issue_diff_precheck_hard_gate",)),
    "failure_pattern_targeting": (("failure_pattern_targeting_enabled",), ("failure_pattern_targeting_enabled",)),
    "surface_decouple_gate": (("surface_decouple_hard_gate",), ("surface_decouple_hard_gate",)),
    "surface_lazy_probe_diagnostic": (("surface_lazy_probe_enabled",), ("surface_lazy_probe_enabled",)),
    "surface_lazy_hard_gate": (("surface_lazy_probe_enabled", "surface_lazy_hard_gate"), ("surface_lazy_hard_gate",)),
    "dynamic_blind_stems": (("dynamic_blind_stems_enabled",), ("dynamic_blind_stems_enabled",)),
    "commit_issue_fallback": (("allow_commit_issue_fallback",), ("allow_commit_issue_fallback",)),
    "no_repro_hint": (("no_repro_hint",), ("no_repro_hint",)),
    "trap_diversity_gate": (("trap_diversity_hard_gate",), ("trap_diversity_hard_gate",)),
    "reviewer_mill": (("reviewer_mill_enabled",), ("reviewer_mill_enabled",)),
    "behavioral_penalty_filter": (("behavioral_penalty_filter_enabled",), ("behavioral_penalty_filter_enabled",)),
}


@dataclass
class ExperienceProfile:
    name: str = "code_sense"
    description: str = ""
    candidate_plugins: list[str] = field(default_factory=lambda: [
        "deep_single_pr",
        "anti_symmetry",
        "anti_symmetry_v2_diagnostic",
        "weakness_hunter",
    ])
    prompt_plugins: list[str] = field(default_factory=lambda: ["abl1_onduty_memo", "surface_decouple_diagnostic"])
    selector_plugin: str = "cs_k16_per_trap_cap"
    eval_plugin: str = "cheap_first_1plus1"
    params: dict[str, Any] = field(default_factory=lambda: {
        "k": DEFAULT_BLIND_UT_K, "alpha": REG_QUOTA_ALPHA, "min_pair": 3, "per_trap_cap": 3,
        "strict_per_trap_cap": True, "min_distinct_trap_sigs": 3, "max_single_trap_sig_ratio": 0.50,
        "trap_diversity_hard_gate": True, "max_turns": DEFAULT_MAX_TURNS, "min_distinct_basenames": 3,
        "anti_symmetry_v2_hard_gate": False, "surface_decouple_hard_gate": False,
        "surface_lazy_probe_enabled": False, "surface_lazy_hard_gate": False, "surface_lazy_max_ut_pass_rate": 0.50,
        "issue_diff_precheck_enabled": True, "issue_diff_precheck_hard_gate": False, "issue_diff_precheck_min_confidence": 0.75,
        "dynamic_blind_stems_enabled": True, "allow_commit_issue_fallback": False,
        "panel_mode": "patch_ast_v3", "bucket_mode": "strict_reject", "base_env_profile": "minimal",
        "stage0_exclude_benchmark_repos": False, "stage0_skip_license_audit": False, "prompt_lang": None,
        "qwen_max_pass_rate": 0.80, "require_qwen_edits": True, "astra_one_shot_max_turns": 18,
        "min_strong_weak_gap": 0.15, "medium_min_gap": 0.05,
        "reviewer_mill_enabled": False, "behavioral_penalty_filter_enabled": False,
    })

    def has_candidate(self, plugin: str) -> bool:
        return plugin in self.candidate_plugins
    def has_prompt(self, plugin: str) -> bool:
        return plugin in self.prompt_plugins
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "candidate_plugins": list(self.candidate_plugins),
            "prompt_plugins": list(self.prompt_plugins),
            "selector_plugin": self.selector_plugin,
            "eval_plugin": self.eval_plugin,
            "params": dict(self.params),
        }


def load_profile(
    profile_name: str = "code_sense", *, enable_plugins: list[str] | None = None,
    disable_plugins: list[str] | None = None, param_overrides: dict[str, Any] | None = None,
) -> ExperienceProfile:
    p_path = Path(profile_name)
    if not p_path.exists():
        p_path = PROFILES_DIR / f"{profile_name}.json"
    if p_path.exists():
        raw = json.loads(p_path.read_text(encoding="utf-8"))
        prof = ExperienceProfile(
            name=raw.get("name", p_path.stem), description=raw.get("description", ""),
            candidate_plugins=list(raw.get("candidate_plugins", [])), prompt_plugins=list(raw.get("prompt_plugins", [])),
            selector_plugin=raw.get("selector_plugin", "cs_k16_per_trap_cap"), eval_plugin=raw.get("eval_plugin", "cheap_first_1plus1"),
            params={**ExperienceProfile().params, **dict(raw.get("params", {}))},
        )
    elif profile_name == "code_sense":
        prof = ExperienceProfile()
    else:
        raise FileNotFoundError(f"Unknown experience profile: {profile_name}")

    orig_sel, orig_eval, orig_pm, orig_k = prof.selector_plugin, prof.eval_plugin, prof.params.get("panel_mode"), prof.params.get("k")
    for raw_pl in enable_plugins or []:
        if not (pl := raw_pl.strip()):
            continue
        if pl not in ALL_KNOWN_PLUGINS:
            print(f"[WARN] Unknown plugin in --enable-plugin: {pl!r}", file=sys.stderr)
            raise ValueError(f"Unknown plugin: {pl}")
        if pl in KNOWN_CANDIDATE_PLUGINS and pl not in prof.candidate_plugins:
            prof.candidate_plugins.append(pl)
        elif pl in KNOWN_PROMPT_PLUGINS and pl not in prof.prompt_plugins:
            prof.prompt_plugins.append(pl)
        elif pl in KNOWN_SELECTOR_PLUGINS and pl != "trap_diversity_gate":
            prof.selector_plugin = pl
            if pl.startswith("branchcov_reset"):
                prof.params["panel_mode"] = "branch_cov"
                if pl in ("branchcov_reset_k8", "branchcov_reset_k16"):
                    prof.params["k"] = 8 if pl.endswith("k8") else 16
            elif pl == "cs_k16_per_trap_cap":
                prof.params["panel_mode"] = "patch_ast_v3"
        elif pl in KNOWN_EVAL_PLUGINS and pl not in ("reviewer_mill", "behavioral_penalty_filter"):
            prof.eval_plugin = pl
        for pk in _PLUGIN_TOGGLES.get(pl, ((), ()))[0]:
            prof.params[pk] = True

    for raw_pl in disable_plugins or []:
        if not (pl := raw_pl.strip()):
            continue
        if pl not in ALL_KNOWN_PLUGINS:
            print(f"[WARN] Unknown plugin in --disable-plugin (ignored): {pl!r}", file=sys.stderr)
            continue
        if pl in prof.candidate_plugins:
            prof.candidate_plugins.remove(pl)
        if pl in prof.prompt_plugins:
            prof.prompt_plugins.remove(pl)
        for pk in _PLUGIN_TOGGLES.get(pl, ((), ()))[1]:
            prof.params[pk] = False
        if pl in KNOWN_EVAL_PLUGINS and pl == prof.eval_plugin:
            prof.eval_plugin = orig_eval if orig_eval != pl else "cheap_first_1plus1"
        if pl in KNOWN_SELECTOR_PLUGINS and pl == prof.selector_plugin:
            if orig_sel != pl:
                prof.selector_plugin = orig_sel
                if orig_pm is not None:
                    prof.params["panel_mode"] = orig_pm
                if orig_k is not None:
                    prof.params["k"] = orig_k
            else:
                prof.selector_plugin, prof.params["panel_mode"] = "cs_k16_per_trap_cap", "patch_ast_v3"

    for k, v in (param_overrides or {}).items():
        if v is not None:
            prof.params[k] = v
    return prof


def _effective_churn(diff: str) -> int:
    return sum(1 for ln in diff.splitlines() if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")) and ln[1:].strip() and not ln[1:].lstrip().startswith("#"))


def _extract_per_file_methods(diff: str) -> dict[str, set[str]]:
    per_file: dict[str, set[str]] = {}
    cur: str | None = None
    for ln in diff.splitlines():
        if ln.startswith("+++ b/"):
            cur = ln[6:].strip()
            per_file.setdefault(cur, set())
        elif cur and ln.startswith("@@ "):
            if m := re.search(r"(?:async\s+)?def\s+([A-Za-z_]\w*)", ln):
                per_file[cur].add(m.group(1))
        elif cur and ln.startswith(("+", "-", " ")) and not ln.startswith(("+++", "---")):
            if m := re.match(r"^[ +-]\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", ln):
                per_file[cur].add(m.group(1))
    return per_file


_AS2_STOPWORDS = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif",
    "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
    "pass", "raise", "return", "try", "while", "with", "yield", "self", "cls", "str", "int", "float", "bool", "list",
    "dict", "set", "tuple", "any", "Any", "Optional", "Union", "List", "Dict", "Set", "Tuple", "Type", "Callable",
    "Sequence", "Iterable", "Mapping", "typing", "len", "isinstance", "getattr", "setattr", "hasattr", "super", "object",
    "range", "enumerate", "zip", "map", "filter", "sorted", "min", "max", "sum", "all", "print", "format", "ValueError",
    "TypeError", "KeyError", "AttributeError", "RuntimeError", "NotImplementedError", "Exception", "Error", "args",
    "kwargs", "the", "this", "that", "have", "will", "when", "only", "into", "can", "use", "used", "using", "should",
    "must", "need", "check", "note", "value", "type", "name", "data", "item", "items", "result", "error", "default",
})
_AS2_IDENT_RE = re.compile(r"\b[A-Za-z_]\w{2,}\b")
_AS2_BRANCH_RE = re.compile(r"\b(if|elif|for|while|try|except|raise|match|case|and|or)\b")
_AS2_IMPORT_RE = re.compile(r"^\s*(from\s+\S+\s+import\s+|import\s+)")
_AS2_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
_AS2_PLUMB_RE = re.compile(r"^\s*(?:[A-Za-z_]\w*\s*=\s*(?:self\.)?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?\s*,?|[A-Za-z_]\w*\s*:\s*[^=]+(?:=\s*[^,]+)?,?|self\.[A-Za-z_]\w*\s*=\s*[A-Za-z_]\w*)\s*$")


def _as2_clean_lines(lines: list[str], *, strip_imports: bool = False) -> list[str]:
    out, in_triple, in_paren = [], None, False
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if in_triple is not None:
            if in_triple in s:
                in_triple = None
            continue
        if m := re.match(r"""^[rRbBuUfF]{0,2}('''|\"\"\")""", s):
            if m.group(1) not in s[m.end():]:
                in_triple = m.group(1)
            continue
        if strip_imports:
            if in_paren:
                if ")" in s:
                    in_paren = False
                continue
            if _AS2_IMPORT_RE.match(raw):
                if "(" in s and ")" not in s:
                    in_paren = True
                continue
        out.append(raw)
    return out


def _as2_is_import_only_hunk(h: dict[str, list[str]]) -> bool:
    na, nr = _as2_clean_lines(h["added"], strip_imports=True), _as2_clean_lines(h["removed"], strip_imports=True)
    if not na and not nr:
        return True
    ctx_head = "\n".join(h["context"][:4])
    return bool(("import (" in ctx_head or _AS2_IMPORT_RE.search(ctx_head)) and all(re.match(r"^\s*[A-Za-z_]\w*(\s+as\s+[A-Za-z_]\w*)?,?\s*$", l) for l in na + nr))


def analyze_anti_symmetry_v2(src_diff: str) -> dict[str, Any]:
    """Locked-threshold anti_symmetry v2 static analyzer (A1/A2/B1/B2 joint hit + C diagnostic)."""
    files: dict[str, list[dict[str, list[str]]]] = {}
    cur_file, cur_hunk = None, None
    for ln in src_diff.splitlines():
        if ln.startswith("+++ b/"):
            cand = ln[6:].split("\t")[0].strip()
            cur_file = cand if (cand.endswith(".py") and not cand.endswith("__init__.py") and not is_test_path(cand)) else None
            if cur_file:
                files.setdefault(cur_file, [])
            cur_hunk = None
        elif ln.startswith("+++ "):
            cur_file = cur_hunk = None
        elif cur_file and ln.startswith("@@ "):
            cur_hunk = {"added": [], "removed": [], "context": []}
            files[cur_file].append(cur_hunk)
        elif cur_file and cur_hunk is not None:
            if ln.startswith("+") and not ln.startswith("+++"):
                cur_hunk["added"].append(ln[1:])
            elif ln.startswith("-") and not ln.startswith("---"):
                cur_hunk["removed"].append(ln[1:])
            elif ln.startswith(" "):
                cur_hunk["context"].append(ln[1:])

    files = {f: hs for f, raw_hs in files.items() if (hs := [h for h in raw_hs if _as2_clean_lines(h["added"]) or _as2_clean_lines(h["removed"])])}
    func_hunks = [(f, h) for f, hs in files.items() for h in hs if not _as2_is_import_only_hunk(h)]
    if not files or not func_hunks:
        return {
            "joint_hit": False,
            "triggered_rules": [],
            "c_lt2_branch_diag": False,
            "metrics": {"n_files": len(files), "n_func_hunks": len(func_hunks)},
        }

    ident_hunks: dict[str, set[int]] = {}
    all_la, plumbing_added = [], 0
    for idx, (_f, h) in enumerate(func_hunks):
        ac, rc = _as2_clean_lines(h["added"], strip_imports=True), _as2_clean_lines(h["removed"], strip_imports=True)
        for tok in {t for ln in ac + rc for t in _AS2_IDENT_RE.findall(ln) if t not in _AS2_STOPWORDS}:
            ident_hunks.setdefault(tok, set()).add(idx)
        for ln in ac:
            all_la.append(re.sub(r"\s+", " ", ln.strip()))
            plumbing_added += int(bool(_AS2_PLUMB_RE.match(ln)))

    total_la = len(all_la)
    if ident_hunks:
        top_id, top_hs = max(ident_hunks.items(), key=lambda kv: (len(kv[1]), kv[0]))
        top_hr, top_files = len(top_hs) / max(1, len(func_hunks)), len({func_hunks[i][0] for i in top_hs})
        top_ar = sum(1 for ln in all_la if re.search(rf"\b{re.escape(top_id)}\b", ln)) / max(1, total_la)
    else:
        top_id, top_hr, top_files, top_ar = "", 0.0, 0, 0.0

    dup_ratio = sum(c for ln, c in Counter(all_la).items() if c >= 2 and len(ln) >= 6) / max(1, total_la)
    plmb_ratio = plumbing_added / max(1, total_la)

    true_new_defs, per_file_la, per_file_br, per_file_raw = {}, {}, {}, {}
    for f, hs in files.items():
        ndefs, la, br, raw_add = set(), 0, 0, []
        for h in hs:
            raw_add.extend(h["added"])
            if _as2_is_import_only_hunk(h):
                continue
            ac, rc = _as2_clean_lines(h["added"], strip_imports=True), _as2_clean_lines(h["removed"], strip_imports=True)
            la += len(ac)
            br += sum(1 for ln in ac + rc if _AS2_BRANCH_RE.search(ln))
            rem_defs = {m.group(1) for ln in rc if (m := _AS2_DEF_RE.match(ln))}
            ndefs.update(m.group(1) for ln in ac if (m := _AS2_DEF_RE.match(ln)) and m.group(1) not in rem_defs)
        if ndefs:
            true_new_defs[f] = sorted(ndefs)
        per_file_la[f], per_file_br[f], per_file_raw[f] = la, br, "\n".join(raw_add)

    la_sorted = sorted(per_file_la.values(), reverse=True)
    second_la, br_files = (la_sorted[1] if len(la_sorted) >= 2 else 0), sum(1 for v in per_file_br.values() if v >= 1)
    a1 = top_files >= 3 and top_hr >= 0.75 and top_ar >= 0.35 and plmb_ratio >= 0.20
    a2 = len(true_new_defs) <= 1 and top_files >= 3 and top_hr >= 0.75 and top_ar >= 0.35 and dup_ratio >= 0.35
    b1, b1_detail = False, None
    if len(true_new_defs) == 1 and len(files) >= 3:
        df, dns = next(iter(true_new_defs.items()))
        others = [of for of in files if of != df]
        for dn in dns:
            callers = [of for of in others if re.search(rf"\b{re.escape(dn)}\b", per_file_raw[of])]
            if len(callers) == len(others) and per_file_la[df] <= 28 and max(per_file_la[of] for of in others) <= 7:
                b1, b1_detail = True, {
                    "def_file": os.path.basename(df),
                    "def_name": dn,
                    "def_logic_add": per_file_la[df],
                    "other_max_logic_add": max(per_file_la[of] for of in others),
                    "callers": f"{len(callers)}/{len(others)}",
                }
                break
    triggered = [nm for ok, nm in ((a1, "A1_param_plumbing"), (a2, "A2_concept_clone"), (b1, "B1_helper_fanout"), (total_la <= 10 and second_la <= 3, "B2_ultra_thin")) if ok]
    return {
        "joint_hit": bool(triggered), "triggered_rules": triggered, "c_lt2_branch_diag": br_files < 2, "b1_detail": b1_detail,
        "metrics": {"n_files": len(files), "n_func_hunks": len(func_hunks), "logic_add": total_la, "second_file_logic_add": second_la, "true_new_def_files": len(true_new_defs), "top_ident": top_id, "top_ident_files": top_files, "top_ident_hunk_ratio": round(top_hr, 3), "top_ident_added_ratio": round(top_ar, 3), "dup_added_ratio": round(dup_ratio, 3), "plumbing_ratio": round(plmb_ratio, 3), "files_with_branch_changes": br_files},
    }


def evaluate_candidate_plugins(
    profile: ExperienceProfile,
    *,
    src_files: list[str],
    n_func_hunks: int,
    src_diff: str,
    subject: str = "",
    commit_body: str = "",
) -> tuple[bool, str | None, float, dict[str, Any]]:
    real_files = sorted({f for f in src_files if not f.endswith("/__init__.py") and f != "__init__.py"})
    basenames = sorted({os.path.basename(f) for f in real_files})
    meta: dict[str, Any] = {
        "real_files": len(real_files),
        "distinct_basenames": len(basenames),
        "effective_churn": _effective_churn(src_diff),
        "weakness_bonus": 0.0,
        "weakness_motifs": [],
        "multi_issue_refs": [],
    }
    if profile.has_candidate("deep_single_pr") and not (int(profile.params.get("stage1a_min_func_files", 3)) <= len(real_files) <= 6 and n_func_hunks >= int(profile.params.get("stage1a_min_func_hunks", 5)) and meta["effective_churn"] >= int(profile.params.get("stage1a_min_effective_churn", 30))):
        return False, "plugin:deep_single_pr", 0.0, meta
    if profile.has_candidate("anti_symmetry"):
        if len(basenames) < (min_bn := int(profile.params.get("min_distinct_basenames", 3))):
            return False, f"plugin:anti_symmetry:distinct_basenames={len(basenames)}<{min_bn}", 0.0, meta
        non_empty = [ms for f, raw in _extract_per_file_methods(src_diff).items() if f in real_files and (ms := {m for m in raw if not (m.startswith("__") and m.endswith("__"))})]
        if len(non_empty) >= 3 and (common := set.intersection(*non_empty)) and len(set.union(*non_empty)) <= 2:
            return False, f"plugin:anti_symmetry:shared_single_method={sorted(common)}", 0.0, meta
    if profile.has_candidate("anti_symmetry_v2_diagnostic") or profile.has_candidate("anti_symmetry_v2_gate"):
        as2 = analyze_anti_symmetry_v2(src_diff)
        hard_as2 = bool(profile.has_candidate("anti_symmetry_v2_gate") or profile.params.get("anti_symmetry_v2_hard_gate", False))
        as2["hard_gate"] = hard_as2
        meta["anti_symmetry_v2"] = as2
        if hard_as2 and as2["joint_hit"]:
            return False, f"plugin:anti_symmetry_v2:{'+'.join(as2['triggered_rules'])}", 0.0, meta
    bonus = 0.0
    if profile.has_candidate("weakness_hunter"):
        motifs = sorted({m.group(0).lower() for m in WEAKNESS_MOTIF_RE.finditer(f"{subject}\n{commit_body[:1200]}\n{' '.join(real_files)}")})
        refs = list(dict.fromkeys(num for m in re.finditer(
            r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?|issues?)\s*:?\s*(?:#\d+(?:[\s,/&]+(?:and\s+)?#\d+)*)",
            f"{subject}\n{commit_body[:1200]}",
        ) for num in re.findall(r"#(\d+)", m.group(0))))
        meta["weakness_motifs"], meta["multi_issue_refs"] = motifs, refs
        bonus = min(6.0, 1.5 * len(motifs)) + (6.0 if len(refs) >= 2 else 0.0)
        meta["weakness_bonus"] = round(bonus, 2)
    return True, None, round(bonus, 2), meta


def prompt_requires_onduty_memo(profile: ExperienceProfile) -> bool:
    return profile.has_prompt("abl1_onduty_memo")
def prompt_allows_commit_issue_fallback(profile: ExperienceProfile) -> bool:
    return bool(profile.has_prompt("commit_issue_fallback") or profile.params.get("allow_commit_issue_fallback", False))
def prompt_hides_reproducer(profile: ExperienceProfile) -> bool:
    return bool(profile.has_prompt("no_repro_hint") or profile.params.get("no_repro_hint", False))


def evaluate_surface_decouple(profile: ExperienceProfile, repro_res: dict[str, Any]) -> dict[str, Any]:
    surf = (repro_res or {}).get("surface")
    decoupled = bool(surf and surf.get("applied") and surf.get("rc") == 0)
    hard = bool(profile.has_prompt("surface_decouple_gate") or profile.params.get("surface_decouple_hard_gate", False))
    return {
        "surface_present": bool(surf),
        "surface_passes_reproducer": decoupled,
        "hard_gate": hard,
        "passed": (decoupled if (hard and surf) else True),
    }


def evaluate_surface_lazy_probe(profile: ExperienceProfile, probe_res: dict[str, Any] | None) -> dict[str, Any]:
    enabled = bool(profile.has_prompt("surface_lazy_probe_diagnostic") or profile.has_prompt("surface_lazy_hard_gate") or profile.params.get("surface_lazy_probe_enabled", False))
    hard = bool(profile.has_prompt("surface_lazy_hard_gate") or profile.params.get("surface_lazy_hard_gate", False))
    max_rate = safe_float(profile.params.get("surface_lazy_max_ut_pass_rate"), 0.50)
    if not probe_res:
        return {
            "enabled": enabled,
            "hard_gate": hard,
            "max_ut_pass_rate": max_rate,
            "probe_present": False,
            "repro_passed": False,
            "hidden_ut_pass_rate": None,
            "lazy_penetrated": False,
            "passed": True,
            "reason": "no_probe_result",
        }
    repro_ok, ut_rate = bool(probe_res.get("repro_passed")), safe_float(probe_res.get("hidden_ut_pass_rate"), 0.0)
    penetrated = repro_ok and (ut_rate > max_rate)
    return {
        "enabled": enabled,
        "hard_gate": hard,
        "max_ut_pass_rate": max_rate,
        "probe_present": True,
        "repro_passed": repro_ok,
        "hidden_ut_pass_rate": round(ut_rate, 4),
        "lazy_penetrated": penetrated,
        "passed": (not penetrated) if hard else True,
        "reason": f"surface_lazy_fix_penetrated_hidden_ut({ut_rate*100:.1f}%>{max_rate*100:.0f}%)" if penetrated else "OK",
    }


def evaluate_trap_diversity_gate(profile: ExperienceProfile, trap_sig_counts: dict[Any, int], n_func_selected: int) -> dict[str, Any]:
    hard, min_d, max_lim = bool(profile.params.get("trap_diversity_hard_gate", True)), int(profile.params.get("min_distinct_trap_sigs", 3)), float(profile.params.get("max_single_trap_sig_ratio", 0.50))
    dist = sorted(trap_sig_counts.values(), reverse=True)
    max_cnt, ratio = (dist[0] if dist else 0), round((dist[0] if dist else 0) / max(1, n_func_selected), 4)
    reasons = [r for bad, r in ((len(trap_sig_counts) < min_d, f"distinct_trap_sigs={len(trap_sig_counts)}<{min_d}"), (ratio > max_lim, f"max_trap_sig_ratio={ratio:.2f}>{max_lim:.2f}")) if bad]
    return {
        "hard_gate": hard,
        "min_distinct_trap_sigs": min_d,
        "max_single_trap_sig_ratio": max_lim,
        "distinct_trap_sigs": len(trap_sig_counts),
        "max_trap_sig_count": max_cnt,
        "max_trap_sig_ratio": ratio,
        "distribution": dist,
        "passed": (not reasons) if hard else True,
        "reason": "; ".join(reasons) if reasons else "OK",
    }


def select_tests_with_plugin(
    profile: ExperienceProfile,
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    audit: dict[str, dict],
    *,
    select_ast_reg_fn=None,
    reg_cols: list[str] | None = None,
    col_trap_groups: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    if profile.selector_plugin.startswith("branchcov_reset") or str(profile.params.get("panel_mode", "")) == "branch_cov":
        return select_branch_cov_reset_bitmask(
            profile,
            rows_func,
            rows_reg,
            func_cols,
            audit,
            reg_cols=reg_cols,
            eval_gate_fn=evaluate_trap_diversity_gate,
            col_trap_groups=col_trap_groups,
        )
    return select_two_phase_bitmask(
        profile,
        rows_func,
        rows_reg,
        func_cols,
        audit,
        select_ast_reg_fn=select_ast_reg_fn,
        reg_cols=reg_cols,
        col_trap_groups=col_trap_groups,
        eval_gate_fn=evaluate_trap_diversity_gate,
    )


def evaluate_stage3_cheap_gate(profile: ExperienceProfile, qr: dict[str, Any]) -> tuple[str, str, bool]:
    max_rate = safe_float(profile.params.get("qwen_max_pass_rate"), 0.80)
    if qr.get("infra_error"):
        return "INFRA_ERROR", "qwen_infra_error", False
    if qr.get("integrity_violations"):
        return "REJECT", f"qwen_integrity_violation:{qr['integrity_violations']}", False
    if bool(profile.params.get("require_qwen_edits", True)) and not (qr.get("changed_files") or []):
        return "REJECT", "qwen_zero_edit", False
    if not is_finite_number(raw_q := qr.get("ut_pass_rate", 0.0)):
        return "INFRA_ERROR", f"qwen_nonfinite_pass_rate:{raw_q!r}", False
    q_rate = float(raw_q)
    if q_rate >= max_rate:
        return "REJECT", f"qwen_too_easy:{q_rate*100:.1f}%>={max_rate*100:.0f}%", False
    return "PROMOTED_TO_ASTRA", f"qwen_passed_cheap_gate({q_rate*100:.1f}%, edits={len(qr.get('changed_files') or [])})", True


def evaluate_stage3_strong_gate(
    profile: ExperienceProfile,
    ar: dict[str, Any],
    qr: dict[str, Any] | None = None,
) -> tuple[str, str, float | None]:
    one_shot_max, min_gap = int(profile.params.get("astra_one_shot_max_turns", 18)), safe_float(profile.params.get("min_strong_weak_gap"), 0.15)
    raw_a, raw_q = ar.get("ut_pass_rate", 0.0), (qr.get("ut_pass_rate", 0.0) if isinstance(qr, dict) else None)
    gap = round(float(raw_a) - float(raw_q), 4) if (is_finite_number(raw_a) and isinstance(qr, dict) and is_finite_number(raw_q)) else None
    if ar.get("infra_error"):
        return "INFRA_ERROR", "astra_infra_error", gap
    if ar.get("integrity_violations"):
        return "REJECT", f"astra_integrity_violation:{ar['integrity_violations']}", gap
    if not is_finite_number(raw_a):
        return "INFRA_ERROR", f"astra_nonfinite_pass_rate:{raw_a!r}", None
    if isinstance(qr, dict) and not is_finite_number(raw_q):
        return "INFRA_ERROR", f"qwen_nonfinite_pass_rate:{raw_q!r}", None
    a_rate = float(raw_a)
    if bool(profile.params.get("behavioral_penalty_filter_enabled", False)) and str(ar.get("trajectory_quality") or "") == "degenerate":
        return "REJECT", f"behavioral_penalty_filter(degenerate, penalty={safe_float(ar.get('behavioral_penalty'), 0.0):.2f})", gap
    if ar.get("whole_task_score") == 1 and int(ar.get("turns_used", 0)) <= one_shot_max:
        return "REJECT", f"astra_one_shot_kill(100%_in_{ar['turns_used']}_turns)", gap
    if qr is None:
        return "PASS_ASTRA_ANTI_KILL", f"ASTRA_CHECK(astra={a_rate*100:.1f}%/{ar['turns_used']}t)", None
    assert gap is not None
    q_rate = float(raw_q)
    if gap < min_gap:
        return "REJECT", f"gap_lt_{int(round(min_gap*100))}pct(astra={a_rate*100:.1f}%, qwen={q_rate*100:.1f}%, gap={gap*100:.1f}%)", gap
    return "PASS_STAGE3", f"SURVIVED_FUNNEL(astra={a_rate*100:.1f}%/{ar['turns_used']}t, qwen={q_rate*100:.1f}%/{qr['turns_used']}t, gap=+{gap*100:.1f}%)", gap


def build_stage3_agent_command(
    driver: str,
    *,
    model_id: str,
    max_turns: int,
    instr_text: str,
    python_bin: str = "/opt/eval/bin/python3",
    protected_rel: list[str] | None = None,
    experience_file: str | None = None,
    timeout_sec: int | None = None,
) -> list[str]:
    drv = (driver or "claude_cli").strip().lower()
    if drv == "builtin_python":
        cmd = [
            python_bin,
            "/opt/cs_agent/stage3_builtin_agent.py",
            "--model",
            model_id,
            "--max-turns",
            str(max_turns),
            "--instruction",
            instr_text,
        ]
        if protected_rel:
            cmd += ["--protected-paths", ",".join(protected_rel)]
        if experience_file:
            cmd += ["--experience-file", experience_file]
        if timeout_sec is not None and int(timeout_sec) > 0:
            cmd += ["--timeout-sec", str(int(timeout_sec))]
        return cmd
    if drv == "claude_cli":
        return [
            "claude",
            "--bare",
            "-p",
            "--model",
            model_id,
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(max_turns),
            "--dangerously-skip-permissions",
            "--disallowedTools",
            "WebFetch,WebSearch",
            "--",
            instr_text,
        ]
    if drv == "codex_cli":
        return ["codex", "exec", "--model", model_id, "--json", "--full-auto", instr_text]
    if drv == "custom_cmd":
        if not (raw_tpl := (os.environ.get("CS_AGENT_CMD_JSON") or "").strip()):
            raise ValueError("agent_driver=custom_cmd requires CS_AGENT_CMD_JSON env var")
        tpl = json.loads(raw_tpl)
        if not isinstance(tpl, list) or not all(isinstance(x, str) for x in tpl):
            raise ValueError("CS_AGENT_CMD_JSON must be a JSON list of strings")
        return [tok.replace("{model}", model_id).replace("{max_turns}", str(max_turns)).replace("{instruction}", instr_text) for tok in tpl]
    raise ValueError(f"Unknown Stage 3 agent_driver: {driver!r}")


def compute_diversity_metrics(trials: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [(t.get("model_id", "unknown"), frozenset(t.get("failed_tests", []))) for t in trials if t.get("whole_task_score", 0) == 0 and not t.get("infra_error")]
    if not (n_fail := len(failed)):
        return {"n_failed_trials": 0, "unique_fail_ratio": None, "max_single_sig_ratio": None, "jaccard_ratio": None}
    counts = Counter(sig for _, sig in failed)
    unique_r, max_s = round(len(counts) / n_fail, 4), round(max(counts.values()) / n_fail, 4)
    inter, intra = [], []
    for i in range(n_fail):
        for j in range(i + 1, n_fail):
            a, b = failed[i][1], failed[j][1]
            (intra if failed[i][0] == failed[j][0] else inter).append(0.0 if (not a and not b) else (1.0 - len(a & b) / len(a | b)))
    inter_avg, intra_avg = (round(sum(inter) / len(inter), 4) if inter else None), (round(sum(intra) / len(intra), 4) if intra else None)
    return {
        "n_failed_trials": n_fail,
        "unique_fail_ratio": unique_r,
        "max_single_sig_ratio": max_s,
        "inter_model_jaccard": inter_avg,
        "intra_model_jaccard": intra_avg,
        "jaccard_ratio": round(inter_avg / intra_avg, 4) if (inter_avg is not None and intra_avg and intra_avg > 0) else None,
        "passes_unique_ge_50": unique_r >= 0.50,
        "passes_max_single_le_50": max_s <= 0.50,
    }
