"""Pluggable Experience Layer for cs_auto_pipeline (Pure Code Sense).

Separates universal pipeline kernel (compliance, container isolation, anti-leak redlines,
blind tracing, SIGALRM sandbox, Dual-Channel Patch-AST v3, 3x calibration) from toggleable
Code Sense domain/experience plugins across 4 standard hooks:
  1) Candidate plugins (Stage 1): deep_single_pr, anti_symmetry, weakness_hunter
  2) Prompt/Repro plugins (Stage 2): abl1_onduty_memo, surface_decouple_diagnostic, surface_decouple_gate
  3) Selector plugins (Stage 2): cs_k16_per_trap_cap (with trap_diversity_gate: distinct_trap_sigs>=3 & max_ratio<=0.50)
  4) Eval plugins (Stage 3): cheap_first_1plus1, formal_5x5_diversity

Any plugin can be enabled or disabled individually via CLI flags (--profile / --enable-plugin / --disable-plugin)
to support strict single-variable ablations without mutating pipeline core code.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ast_mutation_v3 import deduplicate_behavior_columns
from config import DEFAULT_BLIND_UT_K, DEFAULT_MAX_TURNS, PIPELINE_ROOT, REG_QUOTA_ALPHA

PROFILES_DIR = PIPELINE_ROOT / "profiles"

WEAKNESS_MOTIF_RE = re.compile(
    r"(?i)\b("
    r"lazy|pickle|serializ\w*|deserializ\w*|state[-_ ]?machine|lifecycle|cache|"
    r"cycle|circular|diamond|topolog\w*|dag|ancest\w*|descend\w*|"
    r"leak|close|cleanup|descriptor|fd|disconnect|abort|cancel|notify|"
    r"range|truncat\w*|bound\w*|zero|falsy|empty|null|nan|"
    r"duplicate|collision|ambig\w*|shadow|scope|context|reentr\w*|concurrent|race|"
    r"http2|stream\w*|chunk\w*|round[-_ ]?trip|idempoten\w*"
    r")\b"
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
}
KNOWN_SELECTOR_PLUGINS = {
    "cs_k16_per_trap_cap",
    "trap_diversity_gate",
    "branchcov_reset_k16",
    "branchcov_reset_k8",
}
KNOWN_EVAL_PLUGINS = {
    "cheap_first_1plus1",
    "tiered_1plus1",
    "formal_5x5_diversity",
    "rlvr_skip_screen",
    "reviewer_mill",
    "behavioral_penalty_filter",
}
ALL_KNOWN_PLUGINS = (
    KNOWN_CANDIDATE_PLUGINS
    | KNOWN_PROMPT_PLUGINS
    | KNOWN_SELECTOR_PLUGINS
    | KNOWN_EVAL_PLUGINS
)


@dataclass
class ExperienceProfile:
    name: str = "code_sense"
    description: str = ""
    candidate_plugins: list[str] = field(
        default_factory=lambda: [
            "deep_single_pr",
            "anti_symmetry",
            "anti_symmetry_v2_diagnostic",
            "weakness_hunter",
        ]
    )
    prompt_plugins: list[str] = field(default_factory=lambda: ["abl1_onduty_memo", "surface_decouple_diagnostic"])
    selector_plugin: str = "cs_k16_per_trap_cap"
    eval_plugin: str = "cheap_first_1plus1"
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "k": DEFAULT_BLIND_UT_K,
            "alpha": REG_QUOTA_ALPHA,
            "min_pair": 3,
            "per_trap_cap": 3,
            "strict_per_trap_cap": True,
            "min_distinct_trap_sigs": 3,
            "max_single_trap_sig_ratio": 0.50,
            "trap_diversity_hard_gate": True,
            "max_turns": DEFAULT_MAX_TURNS,
            "min_distinct_basenames": 3,
            "anti_symmetry_v2_hard_gate": False,
            "surface_decouple_hard_gate": False,
            "surface_lazy_probe_enabled": False,
            "surface_lazy_hard_gate": False,
            "surface_lazy_max_ut_pass_rate": 0.50,
            "issue_diff_precheck_enabled": True,
            "issue_diff_precheck_hard_gate": False,
            "issue_diff_precheck_min_confidence": 0.75,
            "dynamic_blind_stems_enabled": True,
            "allow_commit_issue_fallback": False,
            "panel_mode": "patch_ast_v3",
            "bucket_mode": "strict_reject",
            "base_env_profile": "minimal",
            "qwen_max_pass_rate": 0.80,
            "require_qwen_edits": True,
            "astra_one_shot_max_turns": 18,
            "min_strong_weak_gap": 0.15,
            "medium_min_gap": 0.05,
            "reviewer_mill_enabled": False,
            "behavioral_penalty_filter_enabled": False,
        }
    )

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
    profile_name: str = "code_sense",
    *,
    enable_plugins: list[str] | None = None,
    disable_plugins: list[str] | None = None,
    param_overrides: dict[str, Any] | None = None,
) -> ExperienceProfile:
    p_path = Path(profile_name)
    if not p_path.exists():
        p_path = PROFILES_DIR / f"{profile_name}.json"
    default_params = ExperienceProfile().params
    if p_path.exists():
        raw = json.loads(p_path.read_text(encoding="utf-8"))
        merged_params = {**default_params, **dict(raw.get("params", {}))}
        prof = ExperienceProfile(
            name=raw.get("name", p_path.stem),
            description=raw.get("description", ""),
            candidate_plugins=list(raw.get("candidate_plugins", [])),
            prompt_plugins=list(raw.get("prompt_plugins", [])),
            selector_plugin=raw.get("selector_plugin", "cs_k16_per_trap_cap"),
            eval_plugin=raw.get("eval_plugin", "cheap_first_1plus1"),
            params=merged_params,
        )
    elif profile_name == "code_sense":
        prof = ExperienceProfile()
    else:
        raise FileNotFoundError(f"Unknown experience profile: {profile_name}")

    orig_selector = prof.selector_plugin
    orig_eval = prof.eval_plugin
    orig_panel_mode = prof.params.get("panel_mode")
    orig_k = prof.params.get("k")

    for pl in enable_plugins or []:
        pl = pl.strip()
        if not pl:
            continue
        if pl in KNOWN_CANDIDATE_PLUGINS:
            if pl not in prof.candidate_plugins:
                prof.candidate_plugins.append(pl)
            if pl == "anti_symmetry_v2_gate":
                prof.params["anti_symmetry_v2_hard_gate"] = True
            elif pl == "issue_diff_precheck":
                prof.params["issue_diff_precheck_enabled"] = True
            elif pl == "issue_diff_precheck_gate":
                prof.params["issue_diff_precheck_enabled"] = True
                prof.params["issue_diff_precheck_hard_gate"] = True
            elif pl == "failure_pattern_targeting":
                prof.params["failure_pattern_targeting_enabled"] = True
        elif pl in KNOWN_PROMPT_PLUGINS:
            if pl not in prof.prompt_plugins:
                prof.prompt_plugins.append(pl)
            if pl == "surface_decouple_gate":
                prof.params["surface_decouple_hard_gate"] = True
            elif pl == "surface_lazy_probe_diagnostic":
                prof.params["surface_lazy_probe_enabled"] = True
            elif pl == "surface_lazy_hard_gate":
                prof.params["surface_lazy_probe_enabled"] = True
                prof.params["surface_lazy_hard_gate"] = True
            elif pl == "dynamic_blind_stems":
                prof.params["dynamic_blind_stems_enabled"] = True
            elif pl == "commit_issue_fallback":
                prof.params["allow_commit_issue_fallback"] = True
        elif pl == "trap_diversity_gate":
            prof.params["trap_diversity_hard_gate"] = True
        elif pl in KNOWN_SELECTOR_PLUGINS:
            prof.selector_plugin = pl
            if pl.startswith("branchcov_reset"):
                prof.params["panel_mode"] = "branch_cov"
                if pl == "branchcov_reset_k8":
                    prof.params["k"] = 8
                elif pl == "branchcov_reset_k16":
                    prof.params["k"] = 16
            elif pl == "cs_k16_per_trap_cap":
                prof.params["panel_mode"] = "patch_ast_v3"
        elif pl == "reviewer_mill":
            prof.params["reviewer_mill_enabled"] = True
        elif pl == "behavioral_penalty_filter":
            prof.params["behavioral_penalty_filter_enabled"] = True
        elif pl in KNOWN_EVAL_PLUGINS:
            prof.eval_plugin = pl
        else:
            print(f"[WARN] Unknown plugin in --enable-plugin: {pl!r}", file=sys.stderr)
            raise ValueError(f"Unknown plugin: {pl}")

    for pl in disable_plugins or []:
        pl = pl.strip()
        if not pl:
            continue
        if pl not in ALL_KNOWN_PLUGINS:
            print(f"[WARN] Unknown plugin in --disable-plugin (ignored): {pl!r}", file=sys.stderr)
            continue
        if pl in prof.candidate_plugins:
            prof.candidate_plugins.remove(pl)
        if pl == "anti_symmetry_v2_gate":
            prof.params["anti_symmetry_v2_hard_gate"] = False
        if pl == "issue_diff_precheck":
            prof.params["issue_diff_precheck_enabled"] = False
            prof.params["issue_diff_precheck_hard_gate"] = False
        if pl == "failure_pattern_targeting":
            prof.params["failure_pattern_targeting_enabled"] = False
        if pl == "reviewer_mill":
            prof.params["reviewer_mill_enabled"] = False
        if pl == "behavioral_penalty_filter":
            prof.params["behavioral_penalty_filter_enabled"] = False
        if pl == "issue_diff_precheck_gate":
            prof.params["issue_diff_precheck_hard_gate"] = False
        if pl in prof.prompt_plugins:
            prof.prompt_plugins.remove(pl)
        if pl == "surface_decouple_gate":
            prof.params["surface_decouple_hard_gate"] = False
        if pl == "surface_lazy_probe_diagnostic":
            prof.params["surface_lazy_probe_enabled"] = False
        if pl == "surface_lazy_hard_gate":
            prof.params["surface_lazy_hard_gate"] = False
        if pl == "dynamic_blind_stems":
            prof.params["dynamic_blind_stems_enabled"] = False
        if pl == "commit_issue_fallback":
            prof.params["allow_commit_issue_fallback"] = False
        if pl == "trap_diversity_gate":
            prof.params["trap_diversity_hard_gate"] = False
        if pl in KNOWN_EVAL_PLUGINS and pl == prof.eval_plugin:
            prof.eval_plugin = orig_eval if orig_eval != pl else "cheap_first_1plus1"
        if pl in KNOWN_SELECTOR_PLUGINS and pl == prof.selector_plugin:
            if orig_selector != pl:
                prof.selector_plugin = orig_selector
                if orig_panel_mode is not None:
                    prof.params["panel_mode"] = orig_panel_mode
                if orig_k is not None:
                    prof.params["k"] = orig_k
            else:
                prof.selector_plugin = "cs_k16_per_trap_cap"
                prof.params["panel_mode"] = "patch_ast_v3"

    if param_overrides:
        for k, v in param_overrides.items():
            if v is not None:
                prof.params[k] = v

    return prof


# ---------------------------------------------------------------------------
# Hook 1: Candidate Filters & Scoring Plugins (Stage 1A)
# ---------------------------------------------------------------------------

def _effective_churn(diff: str) -> int:
    return sum(
        1
        for line in diff.splitlines()
        if line.startswith(("+", "-"))
        and not line.startswith(("+++", "---"))
        and line[1:].strip()
        and not line[1:].lstrip().startswith("#")
    )


def _extract_per_file_methods(diff: str) -> dict[str, set[str]]:
    per_file: dict[str, set[str]] = {}
    cur: str | None = None
    for ln in diff.splitlines():
        if ln.startswith("+++ b/"):
            cur = ln[6:].strip()
            per_file.setdefault(cur, set())
        elif cur and ln.startswith("@@ "):
            m = re.search(r"(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", ln)
            if m:
                per_file[cur].add(m.group(1))
        elif cur and ln.startswith(("+", "-", " ")) and not ln.startswith(("+++", "---")):
            m = re.match(r"^[ +-]\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", ln)
            if m:
                per_file[cur].add(m.group(1))
    return per_file


_AS2_STOPWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
    "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    "self", "cls", "str", "int", "float", "bool", "list", "dict", "set", "tuple", "any", "Any", "Optional",
    "Union", "List", "Dict", "Set", "Tuple", "Type", "Callable", "Sequence", "Iterable", "Mapping",
    "typing", "len", "isinstance", "getattr", "setattr", "hasattr", "super", "object", "range",
    "enumerate", "zip", "map", "filter", "sorted", "min", "max", "sum", "all", "print", "format",
    "ValueError", "TypeError", "KeyError", "AttributeError", "RuntimeError", "NotImplementedError",
    "Exception", "Error", "args", "kwargs", "the", "this", "that", "have", "will", "when", "only",
    "into", "can", "use", "used", "using", "should", "must", "need", "check", "note", "value",
    "type", "name", "data", "item", "items", "result", "error", "default",
}
_AS2_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_AS2_BRANCH_RE = re.compile(r"\b(if|elif|for|while|try|except|raise|match|case|and|or)\b")
_AS2_IMPORT_RE = re.compile(r"^\s*(from\s+\S+\s+import\s+|import\s+)")
_AS2_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_AS2_KWARG_FWD_RE = re.compile(
    r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*(?:self\.)?[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?\s*,?\s*$"
)
_AS2_PARAM_DECL_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=]+(?:=\s*[^,]+)?,?\s*$")
_AS2_SELF_ASSIGN_RE = re.compile(r"^\s*self\.[A-Za-z_][A-Za-z0-9_]*\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*$")


def _as2_strip_docs_comments(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_triple: str | None = None
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if in_triple is not None:
            if in_triple in s:
                in_triple = None
            continue
        m = re.match(r"""^[rRbBuUfF]{0,2}('''|\"\"\")""", s)
        if m:
            q = m.group(1)
            if q not in s[m.end():]:
                in_triple = q
            continue
        out.append(raw)
    return out


def _as2_strip_imports(lines: list[str]) -> list[str]:
    out: list[str] = []
    in_paren = False
    for raw in lines:
        s = raw.strip()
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


def _as2_is_import_only_hunk(hunk: dict[str, list[str]]) -> bool:
    ctx_head = "\n".join(hunk["context"][:4])
    na = _as2_strip_imports(_as2_strip_docs_comments(hunk["added"]))
    nr = _as2_strip_imports(_as2_strip_docs_comments(hunk["removed"]))
    if not na and not nr:
        return True
    if ("import (" in ctx_head or _AS2_IMPORT_RE.search(ctx_head)) and all(
        re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*(\s+as\s+[A-Za-z_][A-Za-z0-9_]*)?,?\s*$", l)
        for l in na + nr
    ):
        return True
    return False


def analyze_anti_symmetry_v2(src_diff: str) -> dict[str, Any]:
    """Locked-threshold anti_symmetry v2 static analyzer (A1/A2/B1/B2 joint hit + C diagnostic).

    Sub-rules (any one triggers `joint_hit`, preserving all fired rules):
      - A1_param_plumbing: single non-stopword ident in >=3 files, >=75% func hunks, >=35% added logic lines, plumbing >=20%
      - A2_concept_clone: same single-ident coverage + duplicate added template lines >=35%, guarded by true_new_def_files <= 1
      - B1_helper_fanout: exactly 1 file defines truly new helper(s) (<=28 logic lines), 100% of other files reference it (<=7 logic lines each)
      - B2_ultra_thin: total added logic lines <=10 and second-largest file <=3
    Diagnostic only (never part of joint_hit or gating):
      - C_lt2_branch_diag: files with control-flow/branch changes < 2
    """
    from collections import Counter

    files: dict[str, list[dict[str, list[str]]]] = {}
    cur_file: str | None = None
    cur_hunk: dict[str, list[str]] | None = None
    for ln in src_diff.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].split("\t")[0].strip()
            norm = f"/{cur_file}"
            if (
                cur_file.endswith(".py")
                and not cur_file.endswith("__init__.py")
                and "/tests/" not in norm
                and "/test/" not in norm
                and not os.path.basename(cur_file).startswith("test_")
            ):
                files.setdefault(cur_file, [])
            else:
                cur_file = None
            cur_hunk = None
        elif ln.startswith("+++ "):
            cur_file = None
            cur_hunk = None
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

    files = {
        f: [h for h in hs if _as2_strip_docs_comments(h["added"]) or _as2_strip_docs_comments(h["removed"])]
        for f, hs in files.items()
    }
    files = {f: hs for f, hs in files.items() if hs}
    func_hunks = [(f, h) for f, hs in files.items() for h in hs if not _as2_is_import_only_hunk(h)]
    if not files or not func_hunks:
        return {
            "joint_hit": False,
            "triggered_rules": [],
            "c_lt2_branch_diag": False,
            "metrics": {"n_files": len(files), "n_func_hunks": len(func_hunks)},
        }

    ident_hunks: dict[str, set[int]] = {}
    all_logic_added: list[str] = []
    plumbing_added = 0
    for idx, (_f, h) in enumerate(func_hunks):
        ac = _as2_strip_imports(_as2_strip_docs_comments(h["added"]))
        rc = _as2_strip_imports(_as2_strip_docs_comments(h["removed"]))
        idents = {tok for ln in ac + rc for tok in _AS2_IDENT_RE.findall(ln) if tok not in _AS2_STOPWORDS}
        for tok in idents:
            ident_hunks.setdefault(tok, set()).add(idx)
        for ln in ac:
            all_logic_added.append(re.sub(r"\s+", " ", ln.strip()))
            if _AS2_KWARG_FWD_RE.match(ln) or _AS2_PARAM_DECL_RE.match(ln) or _AS2_SELF_ASSIGN_RE.match(ln):
                plumbing_added += 1

    total_la = len(all_logic_added)
    if ident_hunks:
        top_ident, top_hset = max(ident_hunks.items(), key=lambda kv: (len(kv[1]), kv[0]))
        top_id_hr = len(top_hset) / max(1, len(func_hunks))
        top_id_files = len({func_hunks[i][0] for i in top_hset})
        top_id_ar = sum(1 for ln in all_logic_added if re.search(rf"\b{re.escape(top_ident)}\b", ln)) / max(1, total_la)
    else:
        top_ident, top_id_hr, top_id_files, top_id_ar = "", 0.0, 0, 0.0

    dup_ratio = sum(c for ln, c in Counter(all_logic_added).items() if c >= 2 and len(ln) >= 6) / max(1, total_la)
    plmb_ratio = plumbing_added / max(1, total_la)

    true_new_defs: dict[str, list[str]] = {}
    per_file_la: dict[str, int] = {}
    per_file_br_chg: dict[str, int] = {}
    per_file_raw_add: dict[str, str] = {}
    for f, hs in files.items():
        ndefs: set[str] = set()
        la, br_chg = 0, 0
        raw_add: list[str] = []
        for h in hs:
            raw_add.extend(h["added"])
            if _as2_is_import_only_hunk(h):
                continue
            ac = _as2_strip_imports(_as2_strip_docs_comments(h["added"]))
            rc = _as2_strip_imports(_as2_strip_docs_comments(h["removed"]))
            la += len(ac)
            br_chg += sum(1 for ln in ac + rc if _AS2_BRANCH_RE.search(ln))
            rem_defs = {m.group(1) for ln in rc for m in [_AS2_DEF_RE.match(ln)] if m}
            for ln in ac:
                m = _AS2_DEF_RE.match(ln)
                if m and m.group(1) not in rem_defs:
                    ndefs.add(m.group(1))
        if ndefs:
            true_new_defs[f] = sorted(ndefs)
        per_file_la[f] = la
        per_file_br_chg[f] = br_chg
        per_file_raw_add[f] = "\n".join(raw_add)

    la_sorted = sorted(per_file_la.values(), reverse=True)
    second_la = la_sorted[1] if len(la_sorted) >= 2 else 0
    files_with_br_chg = sum(1 for v in per_file_br_chg.values() if v >= 1)

    a1 = top_id_files >= 3 and top_id_hr >= 0.75 and top_id_ar >= 0.35 and plmb_ratio >= 0.20
    a2 = (
        len(true_new_defs) <= 1
        and top_id_files >= 3
        and top_id_hr >= 0.75
        and top_id_ar >= 0.35
        and dup_ratio >= 0.35
    )
    b1 = False
    b1_detail = None
    if len(true_new_defs) == 1 and len(files) >= 3:
        def_file, def_names = next(iter(true_new_defs.items()))
        other_files = [of for of in files if of != def_file]
        for dn in def_names:
            callers = [of for of in other_files if re.search(rf"\b{re.escape(dn)}\b", per_file_raw_add[of])]
            if len(callers) == len(other_files):
                if per_file_la[def_file] <= 28 and max(per_file_la[of] for of in other_files) <= 7:
                    b1 = True
                    b1_detail = {
                        "def_file": os.path.basename(def_file),
                        "def_name": dn,
                        "def_logic_add": per_file_la[def_file],
                        "other_max_logic_add": max(per_file_la[of] for of in other_files),
                        "callers": f"{len(callers)}/{len(other_files)}",
                    }
                    break
    b2 = total_la <= 10 and second_la <= 3
    c_diag = files_with_br_chg < 2

    triggered: list[str] = []
    if a1:
        triggered.append("A1_param_plumbing")
    if a2:
        triggered.append("A2_concept_clone")
    if b1:
        triggered.append("B1_helper_fanout")
    if b2:
        triggered.append("B2_ultra_thin")

    return {
        "joint_hit": bool(triggered),
        "triggered_rules": triggered,
        "c_lt2_branch_diag": c_diag,
        "b1_detail": b1_detail,
        "metrics": {
            "n_files": len(files),
            "n_func_hunks": len(func_hunks),
            "logic_add": total_la,
            "second_file_logic_add": second_la,
            "true_new_def_files": len(true_new_defs),
            "top_ident": top_ident,
            "top_ident_files": top_id_files,
            "top_ident_hunk_ratio": round(top_id_hr, 3),
            "top_ident_added_ratio": round(top_id_ar, 3),
            "dup_added_ratio": round(dup_ratio, 3),
            "plumbing_ratio": round(plmb_ratio, 3),
            "files_with_branch_changes": files_with_br_chg,
        },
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
    """Run all active Stage 1 candidate plugins.
    Returns (passed, reject_reason, score_bonus, meta)."""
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

    if profile.has_candidate("deep_single_pr"):
        min_f = int(profile.params.get("stage1a_min_func_files", 3))
        min_h = int(profile.params.get("stage1a_min_func_hunks", 5))
        min_eff = int(profile.params.get("stage1a_min_effective_churn", 30))
        if not (min_f <= len(real_files) <= 6 and n_func_hunks >= min_h and meta["effective_churn"] >= min_eff):
            return False, "plugin:deep_single_pr", 0.0, meta

    if profile.has_candidate("anti_symmetry"):
        min_bn = int(profile.params.get("min_distinct_basenames", 3))
        if len(basenames) < min_bn:
            return False, f"plugin:anti_symmetry:distinct_basenames={len(basenames)}<{min_bn}", 0.0, meta
        # Also block parallel files all modifying the exact same single non-dunder method name
        per_file_methods = _extract_per_file_methods(src_diff)
        non_init_methods = [
            {m for m in ms if not (m.startswith("__") and m.endswith("__"))}
            for f, ms in per_file_methods.items()
            if f in real_files and ms
        ]
        non_empty = [ms for ms in non_init_methods if ms]
        if len(non_empty) >= 3:
            common = set.intersection(*non_empty)
            union_all = set.union(*non_empty)
            if common and len(union_all) <= 2:
                return False, f"plugin:anti_symmetry:shared_single_method={sorted(common)}", 0.0, meta

    if profile.has_candidate("anti_symmetry_v2_diagnostic") or profile.has_candidate("anti_symmetry_v2_gate"):
        as2 = analyze_anti_symmetry_v2(src_diff)
        hard_as2 = bool(
            profile.has_candidate("anti_symmetry_v2_gate")
            or profile.params.get("anti_symmetry_v2_hard_gate", False)
        )
        as2["hard_gate"] = hard_as2
        meta["anti_symmetry_v2"] = as2
        if hard_as2 and as2["joint_hit"]:
            return False, f"plugin:anti_symmetry_v2:{'+'.join(as2['triggered_rules'])}", 0.0, meta

    bonus = 0.0
    if profile.has_candidate("weakness_hunter"):
        text = f"{subject}\n{commit_body[:1200]}\n{' '.join(real_files)}"
        motifs = sorted({m.group(0).lower() for m in WEAKNESS_MOTIF_RE.finditer(text)})
        issue_refs: list[str] = []
        for m in re.finditer(
            r"(?i)(?:fix(?:es|ed)?|clos(?:es|ed)|resolv(?:es|ed)|refs?|issues?)\s*:?\s*(?:#\d+(?:[\s,/&]+(?:and\s+)?#\d+)*)",
            f"{subject}\n{commit_body[:1200]}",
        ):
            for num in re.findall(r"#(\d+)", m.group(0)):
                if num not in issue_refs:
                    issue_refs.append(num)
        meta["weakness_motifs"] = motifs
        meta["multi_issue_refs"] = issue_refs
        bonus += min(6.0, 1.5 * len(motifs))
        if len(issue_refs) >= 2:
            bonus += 6.0
        meta["weakness_bonus"] = round(bonus, 2)

    return True, None, round(bonus, 2), meta


# ---------------------------------------------------------------------------
# Hook 2: Prompt & Surface-Decoupling Helpers (Stage 2)
# ---------------------------------------------------------------------------

def prompt_requires_onduty_memo(profile: ExperienceProfile) -> bool:
    return profile.has_prompt("abl1_onduty_memo")


def prompt_allows_commit_issue_fallback(profile: ExperienceProfile) -> bool:
    return bool(
        profile.has_prompt("commit_issue_fallback")
        or profile.params.get("allow_commit_issue_fallback", False)
    )


def evaluate_surface_decouple(profile: ExperienceProfile, repro_res: dict[str, Any]) -> dict[str, Any]:
    """Check whether the surface partial fix passes the minimal reproducer (true two-layer bait-and-depth)."""
    surf = (repro_res or {}).get("surface")
    decoupled = bool(surf and surf.get("applied") and surf.get("rc") == 0)
    hard_gate = bool(
        profile.has_prompt("surface_decouple_gate")
        or profile.params.get("surface_decouple_hard_gate", False)
    )
    return {
        "surface_present": bool(surf),
        "surface_passes_reproducer": decoupled,
        "hard_gate": hard_gate,
        "passed": (decoupled if (hard_gate and surf) else True),
    }


def evaluate_surface_lazy_probe(profile: ExperienceProfile, probe_res: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate the Hook 2 blind surface-lazy-fix probe (optional plugin, default OFF).
    A task fails the hard gate if a minimal blind surface fix targeting only `reproduce_issue.py`
    already passes `reproduce_issue.py` AND exceeds `surface_lazy_max_ut_pass_rate` on the hidden suite."""
    enabled = bool(
        profile.has_prompt("surface_lazy_probe_diagnostic")
        or profile.has_prompt("surface_lazy_hard_gate")
        or profile.params.get("surface_lazy_probe_enabled", False)
    )
    hard_gate = bool(
        profile.has_prompt("surface_lazy_hard_gate")
        or profile.params.get("surface_lazy_hard_gate", False)
    )
    max_rate = float(profile.params.get("surface_lazy_max_ut_pass_rate", 0.50))
    if not probe_res:
        return {
            "enabled": enabled,
            "hard_gate": hard_gate,
            "max_ut_pass_rate": max_rate,
            "probe_present": False,
            "repro_passed": False,
            "hidden_ut_pass_rate": None,
            "lazy_penetrated": False,
            "passed": True,
            "reason": "no_probe_result",
        }
    repro_ok = bool(probe_res.get("repro_passed"))
    ut_rate = float(probe_res.get("hidden_ut_pass_rate", 0.0))
    penetrated = repro_ok and (ut_rate > max_rate)
    passed = (not penetrated) if hard_gate else True
    return {
        "enabled": enabled,
        "hard_gate": hard_gate,
        "max_ut_pass_rate": max_rate,
        "probe_present": True,
        "repro_passed": repro_ok,
        "hidden_ut_pass_rate": round(ut_rate, 4),
        "lazy_penetrated": penetrated,
        "passed": passed,
        "reason": (
            f"surface_lazy_fix_penetrated_hidden_ut({ut_rate*100:.1f}%>{max_rate*100:.0f}%)"
            if penetrated
            else "OK"
        ),
    }


# ---------------------------------------------------------------------------
# Hook 3: UT Selector Plugin (Stage 2 — Pure Code Sense with Trap Diversity Hard Gate)
# ---------------------------------------------------------------------------

def evaluate_trap_diversity_gate(
    profile: ExperienceProfile,
    trap_sig_counts: dict[frozenset[int], int],
    n_func_selected: int,
) -> dict[str, Any]:
    """Evaluate the Stage 2 trap-diversity hard gate:
    distinct_trap_sigs >= min_distinct_trap_sigs (default 3) AND
    max_single_trap_sig_ratio <= max_single_trap_sig_ratio (default 0.50)."""
    hard_gate = bool(profile.params.get("trap_diversity_hard_gate", True))
    min_distinct = int(profile.params.get("min_distinct_trap_sigs", 3))
    max_ratio_limit = float(profile.params.get("max_single_trap_sig_ratio", 0.50))
    distinct_sigs = len(trap_sig_counts)
    dist = sorted(trap_sig_counts.values(), reverse=True)
    max_cnt = dist[0] if dist else 0
    max_ratio = round(max_cnt / max(1, n_func_selected), 4)
    reasons: list[str] = []
    if distinct_sigs < min_distinct:
        reasons.append(f"distinct_trap_sigs={distinct_sigs}<{min_distinct}")
    if max_ratio > max_ratio_limit:
        reasons.append(f"max_trap_sig_ratio={max_ratio:.2f}>{max_ratio_limit:.2f}")
    passed = (not reasons) if hard_gate else True
    return {
        "hard_gate": hard_gate,
        "min_distinct_trap_sigs": min_distinct,
        "max_single_trap_sig_ratio": max_ratio_limit,
        "distinct_trap_sigs": distinct_sigs,
        "max_trap_sig_count": max_cnt,
        "max_trap_sig_ratio": max_ratio,
        "distribution": dist,
        "passed": passed,
        "reason": "; ".join(reasons) if reasons else "OK",
    }


def select_tests_with_plugin(
    profile: ExperienceProfile,
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    audit: dict[str, dict],
    *,
    select_ast_reg_fn,
    reg_cols: list[str] | None = None,
    col_trap_groups: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Run Code Sense `cs_k16_per_trap_cap` selector over behaviorally deduplicated Dual-Channel
    Patch-AST v3 columns, and evaluate the Stage 2 trap-diversity hard gate:
      - distinct_trap_sigs >= 3
      - max_trap_sig_ratio <= 0.50
    """
    plugin = profile.selector_plugin
    if plugin.startswith("branchcov_reset") or str(profile.params.get("panel_mode", "")) == "branch_cov":
        from branch_cov_panel import select_branchcov_reset

        return select_branchcov_reset(
            profile,
            rows_func,
            rows_reg,
            func_cols,
            audit,
            reg_cols=reg_cols,
            eval_gate_fn=evaluate_trap_diversity_gate,
            col_trap_groups=col_trap_groups,
        )
    k = int(profile.params.get("k", DEFAULT_BLIND_UT_K))
    alpha = float(profile.params.get("alpha", REG_QUOTA_ALPHA))
    min_pair = int(profile.params.get("min_pair", 3))
    per_trap_cap = int(profile.params.get("per_trap_cap", 3))
    strict_per_trap_cap = bool(profile.params.get("strict_per_trap_cap", True))
    stopped_by_per_trap_cap = False

    # Behavioral equivalence column deduplication on BOTH reg and func channels
    raw_reg_cols = list(reg_cols) if reg_cols is not None else [
        f"reg_{i}" for i in range(len(next(iter(rows_reg.values()), [])))
    ]
    dedup_reg_rows, dedup_reg_cols, reg_dedup_stats = deduplicate_behavior_columns(rows_reg, raw_reg_cols)
    valid_regs = sorted(rows_reg.keys())
    reg_ranked = select_ast_reg_fn(dedup_reg_rows, k) if dedup_reg_cols else []
    for r in valid_regs:
        if r not in reg_ranked:
            reg_ranked.append(r)

    n_reg = 0 if alpha <= 0 or not reg_ranked else min(len(reg_ranked), max(1, int(round(alpha * k))))
    reg_sel = reg_ranked[:n_reg]

    dedup_func_rows, dedup_func_cols, func_dedup_stats = deduplicate_behavior_columns(rows_func, func_cols)
    rows_nz = {t: r for t, r in dedup_func_rows.items() if any(r)}
    if not rows_nz:
        gate = evaluate_trap_diversity_gate(profile, {}, 0)
        return reg_sel, {
            "selector": plugin,
            "k_requested": k,
            "k_actual": len(reg_sel),
            "n_reg": len(reg_sel),
            "n_func": 0,
            "alpha": alpha,
            "phase1_core_count": 0,
            "distinct_trap_sigs": 0,
            "max_trap_sig_count": 0,
            "max_trap_sig_ratio": 1.0,
            "trap_sig_distribution": [],
            "trap_diversity_gate": gate,
            "func_dedup_stats": func_dedup_stats,
            "reg_dedup_stats": reg_dedup_stats,
        }

    k_func = min(len(rows_nz), max(1, k - len(reg_sel)))
    m = len(dedup_func_cols)
    # After behavioral deduplication, EVERY surviving Patch-AST v3 / fallback column represents
    # a distinct semantic failure vector. Priority columns highlight explicit hunk/cluster boundaries
    # if present, while trap signatures ALWAYS track the full deduplicated kill vector to prevent
    # artificial raw-hunk collapse.
    priority_cols = {
        i
        for i, c in enumerate(dedup_func_cols[:m])
        if c.startswith("func_hunk_") or c.startswith("func_cluster_")
    } or set(range(m))
    file_cols = {i for i, c in enumerate(dedup_func_cols[:m]) if "revert_file_" in c}
    sig = {t: {i for i, v in enumerate(r) if v} for t, r in rows_nz.items()}
    trap_sig = {t: frozenset(sig[t]) for t in rows_nz}
    all_coverable = set().union(*sig.values())

    cover = [0] * m
    covered: set[int] = set()
    sel_func: list[str] = []
    steps: list[dict[str, Any]] = []
    trap_sig_counts: dict[frozenset[int], int] = {}

    def _jaccard_max(t: str) -> float:
        s = sig[t]
        return max((len(s & sig[u]) / max(1, len(s | sig[u])) for u in sel_func), default=0.0)

    def _weighted_gain(t: str) -> float:
        return sum((2.0 if i in priority_cols else 1.0) / (1 + cover[i]) for i in sig[t])

    def _coupling_ratio(t: str) -> float:
        if not file_cols:
            return 0.0
        return len(sig[t] & file_cols) / len(file_cols)

    # Phase 1: Greedy full-coverage core (zero-escape invariant across all deduplicated Patch-AST traps)
    while len(sel_func) < k_func and covered != all_coverable:
        pool = sorted(set(sig.keys()) - set(sel_func))
        if not pool:
            break

        def p1_score(t: str):
            new_all = sig[t] - covered
            new_pri = len(new_all & priority_cols)
            return (
                len(new_all) > 0,
                new_pri,
                len(new_all),
                _weighted_gain(t) - 1.5 * _jaccard_max(t) - 0.4 * _coupling_ratio(t),
            )

        best = max(pool, key=p1_score)
        new_cols = sig[best] - covered
        if not new_cols:
            break
        sel_func.append(best)
        covered |= sig[best]
        for i in sig[best]:
            cover[i] += 1
        ts = trap_sig[best]
        trap_sig_counts[ts] = trap_sig_counts.get(ts, 0) + 1
        steps.append(
            {
                "test": best,
                "phase": "greedy_core",
                "group": audit.get(best, {}).get("group", "func"),
                "new_cols": len(new_cols),
            }
        )

    phase1_core_count = len(sel_func)

    # Phase 2: Orthogonal fill to K with strict per-trap cap (no over-cap backfill padding) & trap-signature balancing
    while len(sel_func) < k_func:
        pool = sorted(set(sig.keys()) - set(sel_func))
        if not pool:
            break
        if strict_per_trap_cap and per_trap_cap > 0:
            eligible_pool = [t for t in pool if trap_sig_counts.get(trap_sig[t], 0) < per_trap_cap]
            if not eligible_pool:
                stopped_by_per_trap_cap = True
                break
        else:
            eligible_pool = pool

        cur_pairs = sum(1 for t in sel_func if audit.get(t, {}).get("group") == "pair")
        need_pair = cur_pairs < min_pair
        pair_pool = [t for t in eligible_pool if audit.get(t, {}).get("group") == "pair"]
        active_pool = pair_pool if (need_pair and pair_pool) else eligible_pool

        # Prefer novel trap signatures first, then under-cap signatures (when strict_per_trap_cap=False)
        novel = [t for t in active_pool if trap_sig_counts.get(trap_sig[t], 0) == 0]
        if novel:
            active_pool = novel
        elif not strict_per_trap_cap and per_trap_cap > 0:
            under_cap = [t for t in active_pool if trap_sig_counts.get(trap_sig[t], 0) < per_trap_cap]
            if under_cap:
                active_pool = under_cap

        def p2_score(t: str):
            g = audit.get(t, {}).get("group", "single")
            ts = trap_sig[t]
            sig_cnt = trap_sig_counts.get(ts, 0)
            cap_pen = 2.0 * max(0, sig_cnt - per_trap_cap + 1) if per_trap_cap > 0 else 0.0
            deg_pen = len(sig[t]) / max(1, m)
            coup_pen = 1.2 * _coupling_ratio(t) if _coupling_ratio(t) >= 0.75 else 0.0
            min_cov = min((cover[i] for i in ts), default=0)
            balance_bonus = 1.5 / (1 + min_cov) if ts else 0.0
            return (
                _weighted_gain(t) + balance_bonus - 1.5 * _jaccard_max(t) - 0.5 * deg_pen - cap_pen - coup_pen,
                g == "pair",
            )

        best = max(active_pool, key=p2_score)
        sel_func.append(best)
        covered |= sig[best]
        for i in sig[best]:
            cover[i] += 1
        ts = trap_sig[best]
        trap_sig_counts[ts] = trap_sig_counts.get(ts, 0) + 1
        steps.append(
            {
                "test": best,
                "phase": "orthogonal_fill_capped",
                "group": audit.get(best, {}).get("group", "func"),
                "new_cols": 0,
            }
        )

    chosen = reg_sel + sel_func
    hunk_total = len(priority_cols)
    hunk_coverable = len(all_coverable & priority_cols)
    hunk_covered = len(covered & priority_cols)
    gate = evaluate_trap_diversity_gate(profile, trap_sig_counts, len(sel_func))
    trace = {
        "selector": plugin,
        "k_requested": k,
        "k_actual": len(chosen),
        "alpha": alpha,
        "per_trap_cap": per_trap_cap,
        "strict_per_trap_cap": strict_per_trap_cap,
        "stopped_by_per_trap_cap": stopped_by_per_trap_cap,
        "distinct_trap_sigs": gate["distinct_trap_sigs"],
        "max_trap_sig_count": gate["max_trap_sig_count"],
        "max_trap_sig_ratio": gate["max_trap_sig_ratio"],
        "trap_sig_distribution": gate["distribution"],
        "trap_diversity_gate": gate,
        "n_reg": len(reg_sel),
        "n_func": len(sel_func),
        "reg_active_columns": reg_dedup_stats["dedup_columns"],
        "phase1_core_count": phase1_core_count,
        "covered_cols": len(covered),
        "coverable_cols": len(all_coverable),
        "priority_hunk_covered": hunk_covered,
        "priority_hunk_coverable": hunk_coverable,
        "priority_hunk_total": hunk_total,
        "func_dedup_stats": func_dedup_stats,
        "reg_dedup_stats": reg_dedup_stats,
        "dedup_func_columns": dedup_func_cols,
        "dedup_reg_columns": dedup_reg_cols,
        "coverage": cover,
        "steps": [{"test": t, "phase": "reg_channel", "group": "reg"} for t in reg_sel] + steps,
    }
    return chosen, trace


# ---------------------------------------------------------------------------
# Hook 4: Stage 3 Evaluation & §3.6 Failure-Signature Diversity Helpers
# ---------------------------------------------------------------------------

def evaluate_stage3_cheap_gate(profile: ExperienceProfile, qr: dict[str, Any]) -> tuple[str, str, bool]:
    """Evaluate Stage 3A cheap-model screening gate using profile Hook 4 parameters.
    Returns `(status, reason, promoted_to_strong)`."""
    max_rate = float(profile.params.get("qwen_max_pass_rate", 0.80))
    req_edits = bool(profile.params.get("require_qwen_edits", True))
    if qr.get("infra_error"):
        return "INFRA_ERROR", "qwen_infra_error", False
    if qr.get("integrity_violations"):
        return "REJECT", f"qwen_integrity_violation:{qr['integrity_violations']}", False
    if req_edits and len(qr.get("changed_files") or []) == 0:
        return "REJECT", "qwen_zero_edit", False
    q_rate = float(qr.get("ut_pass_rate", 0.0))
    if q_rate >= max_rate:
        return "REJECT", f"qwen_too_easy:{q_rate*100:.1f}%>={max_rate*100:.0f}%", False
    return (
        "PROMOTED_TO_ASTRA",
        f"qwen_passed_cheap_gate({q_rate*100:.1f}%, edits={len(qr.get('changed_files') or [])})",
        True,
    )


def evaluate_stage3_strong_gate(
    profile: ExperienceProfile,
    ar: dict[str, Any],
    qr: dict[str, Any] | None = None,
) -> tuple[str, str, float | None]:
    """Evaluate Stage 3B strong-model screening gate using profile Hook 4 parameters.
    Returns `(status, reason, gap_or_none)`."""
    one_shot_max = int(profile.params.get("astra_one_shot_max_turns", 18))
    min_gap = float(profile.params.get("min_strong_weak_gap", 0.15))
    a_rate = float(ar.get("ut_pass_rate", 0.0))
    gap = round(a_rate - float(qr.get("ut_pass_rate", 0.0)), 4) if isinstance(qr, dict) else None

    if ar.get("infra_error"):
        return "INFRA_ERROR", "astra_infra_error", gap
    if ar.get("integrity_violations"):
        return "REJECT", f"astra_integrity_violation:{ar['integrity_violations']}", gap
    if bool(profile.params.get("behavioral_penalty_filter_enabled", False)) and str(ar.get("trajectory_quality") or "") == "degenerate":
        raw_bpen = ar.get("behavioral_penalty")
        try:
            bpen = 0.0 if (raw_bpen is None or isinstance(raw_bpen, bool)) else float(raw_bpen)
            if not math.isfinite(bpen):
                bpen = 0.0
        except (TypeError, ValueError):
            bpen = 0.0
        return "REJECT", f"behavioral_penalty_filter(degenerate, penalty={bpen:.2f})", gap
    if ar.get("whole_task_score") == 1 and int(ar.get("turns_used", 0)) <= one_shot_max:
        return "REJECT", f"astra_one_shot_kill(100%_in_{ar['turns_used']}_turns)", gap

    if qr is None:
        return "PASS_ASTRA_ANTI_KILL", f"ASTRA_CHECK(astra={a_rate*100:.1f}%/{ar['turns_used']}t)", None

    if gap is not None and gap < min_gap:
        return (
            "REJECT",
            f"gap_lt_{int(round(min_gap*100))}pct(astra={a_rate*100:.1f}%, qwen={qr['ut_pass_rate']*100:.1f}%, gap={gap*100:.1f}%)",
            gap,
        )
    return (
        "PASS_STAGE3",
        (
            f"SURVIVED_FUNNEL(astra={a_rate*100:.1f}%/{ar['turns_used']}t, "
            f"qwen={qr['ut_pass_rate']*100:.1f}%/{qr['turns_used']}t, gap=+{gap*100:.1f}%)"
        ),
        gap,
    )


def build_stage3_agent_command(
    driver: str,
    *,
    model_id: str,
    max_turns: int,
    instr_text: str,
    python_bin: str = "/opt/eval/bin/python3",
    protected_rel: list[str] | None = None,
    experience_file: str | None = None,
) -> list[str]:
    """Build container-side agent CLI invocation for pluggable Stage 3 AgentDrivers."""
    drv = (driver or "claude_cli").strip().lower()
    if drv == "builtin_python":
        cmd = [
            python_bin,
            "/opt/cs_agent/stage3_builtin_agent.py",
            "--model", model_id,
            "--max-turns", str(max_turns),
            "--instruction", instr_text,
        ]
        if protected_rel:
            cmd += ["--protected-paths", ",".join(protected_rel)]
        if experience_file:
            cmd += ["--experience-file", experience_file]
        return cmd
    if drv == "claude_cli":
        return [
            "claude", "--bare", "-p",
            "--model", model_id,
            "--output-format", "stream-json",
            "--verbose",
            "--max-turns", str(max_turns),
            "--dangerously-skip-permissions",
            "--disallowedTools", "WebFetch,WebSearch",
            "--",
            instr_text,
        ]
    if drv == "codex_cli":
        return [
            "codex", "exec",
            "--model", model_id,
            "--json",
            "--full-auto",
            instr_text,
        ]
    if drv == "custom_cmd":
        raw_tpl = (os.environ.get("CS_AGENT_CMD_JSON") or "").strip()
        if not raw_tpl:
            raise ValueError("agent_driver=custom_cmd requires CS_AGENT_CMD_JSON env var")
        tpl = json.loads(raw_tpl)
        if not isinstance(tpl, list) or not all(isinstance(x, str) for x in tpl):
            raise ValueError("CS_AGENT_CMD_JSON must be a JSON list of strings")
        return [
            tok.replace("{model}", model_id).replace("{max_turns}", str(max_turns)).replace("{instruction}", instr_text)
            for tok in tpl
        ]
    raise ValueError(f"Unknown Stage 3 agent_driver: {driver!r}")


def compute_diversity_metrics(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Code Sense §3.6 failure-signature diversity metrics over non-passing trials."""
    failed = [
        (t.get("model_id", "unknown"), frozenset(t.get("failed_tests", [])))
        for t in trials
        if t.get("whole_task_score", 0) == 0 and not t.get("infra_error")
    ]
    n_fail = len(failed)
    if n_fail == 0:
        return {"n_failed_trials": 0, "unique_fail_ratio": None, "max_single_sig_ratio": None, "jaccard_ratio": None}
    from collections import Counter

    counts = Counter(sig for _, sig in failed)
    unique_ratio = round(len(counts) / n_fail, 4)
    max_single_ratio = round(max(counts.values()) / n_fail, 4)

    def _jdist(a: frozenset, b: frozenset) -> float:
        if not a and not b:
            return 0.0
        return 1.0 - len(a & b) / len(a | b)

    inter, intra = [], []
    for i in range(n_fail):
        for j in range(i + 1, n_fail):
            d = _jdist(failed[i][1], failed[j][1])
            if failed[i][0] == failed[j][0]:
                intra.append(d)
            else:
                inter.append(d)
    inter_avg = round(sum(inter) / len(inter), 4) if inter else None
    intra_avg = round(sum(intra) / len(intra), 4) if intra else None
    j_ratio = round(inter_avg / intra_avg, 4) if (inter_avg is not None and intra_avg and intra_avg > 0) else None
    return {
        "n_failed_trials": n_fail,
        "unique_fail_ratio": unique_ratio,
        "max_single_sig_ratio": max_single_ratio,
        "inter_model_jaccard": inter_avg,
        "intra_model_jaccard": intra_avg,
        "jaccard_ratio": j_ratio,
        "passes_unique_ge_50": unique_ratio >= 0.50,
        "passes_max_single_le_50": max_single_ratio <= 0.50,
    }
