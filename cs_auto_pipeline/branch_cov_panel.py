"""Zero-mutant `BranchCov-Reset` UT selection panel and greedy-with-reset selector.

Replaces expensive 34-mutant Patch-AST v3 panels with a single isolated `golden.patch` run
collecting per-test branch arcs `(file, from_line, to_line)`:
  - `func` channel columns: branch arcs across files modified by `golden.patch`
    (+ optional hybrid real failed rollout columns when supplied).
  - `reg` channel columns: branch arcs in unchanged functions surrounding modified sites
    inside modified files (falling back to modified-file arcs if no unchanged functions exist).
  - Selection (`BranchCov-Reset`): greedy maximum uncovered branch-arc coverage with `reg` quota
    (`alpha=0.15`), resetting the covered set to empty whenever saturation occurs so the full
    budget `K` is filled without the early-stop PW penalty.

Uses `coverage.py` (`Coverage(branch=True)`) when installed in the container, with an automatic
zero-dependency Python stdlib `sys.settrace` arc-tracer fallback for legacy images.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from ast_mutation_v3 import deduplicate_behavior_columns
from docker_exec import normalize_pythonpath_rel, run_isolated_python_json


def parse_modified_py_lines(diff_text: str) -> dict[str, list[int]]:
    """Extract modified Python file paths and their new-file touched line numbers from unified diff."""
    out: dict[str, set[int]] = {}
    cur_file: str | None = None
    new_ln = 0
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            p = ln[6:].split("\t", 1)[0].strip()
            if p.endswith(".py"):
                cur_file = p
                out.setdefault(cur_file, set())
            else:
                cur_file = None
        elif ln.startswith("+++ "):
            cur_file = None
        elif cur_file and ln.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,(\d+))?", ln)
            if m:
                new_ln = int(m.group(1))
        elif cur_file:
            if ln.startswith("+") and not ln.startswith("+++"):
                out[cur_file].add(new_ln)
                new_ln += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                # Deletion affects the surrounding line at `new_ln`
                if new_ln > 0:
                    out[cur_file].add(new_ln)
            elif ln.startswith(" "):
                new_ln += 1
    return {f: sorted(ls) for f, ls in sorted(out.items())}


_BCOV_BOOT = r'''
import ast, json, os, shlex, signal, subprocess, sys, tempfile
from pathlib import Path

cfg = json.load(sys.stdin)
source = cfg["source"]
base = cfg["base"]
gold_patch = cfg["gold_patch"]
mod_lines_map = {k: set(v) for k, v in cfg["mod_lines"].items()}
target_rel_files = sorted(mod_lines_map.keys())
suites = cfg["suites"]
per_test_timeout = int(cfg.get("per_test_timeout", 15))
per_run_timeout = int(cfg.get("timeout", 120))

root = Path("/tmp/workrepo")
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)

with tempfile.TemporaryFile() as f:
    subprocess.run(["git", "-c", f"safe.directory={source}", "-C", source, "archive", base], check=True, stdout=f)
    f.seek(0)
    subprocess.run(["tar", "-xf", "-"], check=True, stdin=f)

subprocess.run(["git", "init", "-q"], check=True)
subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Verifier", "-c", "user.email=test@localhost", "commit", "--allow-empty", "-qm", "baseline"], check=True)

ap = subprocess.run(
    ["git", "-c", f"safe.directory={root}", "apply", "--whitespace=nowarn", "-"],
    input=(gold_patch.rstrip("\n") + "\n").encode("utf-8"),
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
if ap.returncode != 0:
    print(json.dumps({"applied": False, "error": ap.stderr.decode("utf-8", errors="ignore")[-400:]}))
    sys.exit(0)

# Identify unchanged vs modified functions in each modified Python file:
#   - `unchanged_func_lines`: lines inside unchanged functions (`reg` channel)
#   - `modified_func_lines` & `modified_func_spans`: lines/spans of functions touched by `golden.patch`
#     so `func` channel weights diff-touched arcs higher than unrelated file-level setup arcs.
unchanged_func_lines = {}
modified_func_lines = {}
modified_func_spans = {}
target_abs_to_rel = {}
for rel in target_rel_files:
    fp = (root / rel).resolve()
    if not fp.is_file():
        continue
    target_abs_to_rel[str(fp)] = rel
    mod_set = mod_lines_map.get(rel) or set()
    u_lines = set()
    m_lines = set(mod_set)
    m_spans = []
    try:
        tree = ast.parse(fp.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = getattr(node, "lineno", 0)
                end = getattr(node, "end_lineno", start)
                if start <= 0:
                    continue
                touched = any((start - 1) <= ln <= (end + 1) for ln in mod_set)
                if touched:
                    m_lines.update(range(start, end + 1))
                    m_spans.append([node.name, int(start), int(end)])
                else:
                    u_lines.update(range(start, end + 1))
    except Exception:
        pass
    unchanged_func_lines[rel] = sorted(u_lines)
    modified_func_lines[rel] = sorted(m_lines)
    modified_func_spans[rel] = m_spans

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
pp_rels = cfg.get("pythonpath_rel") or ["src", "lib", "."]
if isinstance(pp_rels, str):
    pp_rels = [pp_rels, "src", "lib", "."]
pp = []
for rel in list(pp_rels) + ["src", "lib", "."]:
    p = root if str(rel).strip().strip("/") in ("", ".") else (root / str(rel).strip().strip("/"))
    if p.exists() and str(p) not in pp:
        pp.append(str(p))
os.environ["PYTHONPATH"] = os.pathsep.join(pp)

plugin_code = r"""
import json, os, signal, sys
from pathlib import Path

_CFG = json.loads(Path(os.environ["CS_BCOV_CFG"]).read_text(encoding="utf-8"))
_TARGETS = {str(Path(k).resolve()): v for k, v in _CFG["abs_to_rel"].items()}
_PER_TEST_TIMEOUT = int(_CFG.get("per_test_timeout", 15))
_OUT_PATH = Path(os.environ["CS_BCOV_OUT"])

_USE_COV = False
_COV = None
try:
    import coverage as _cov_mod
    if _TARGETS:
        _COV = _cov_mod.Coverage(branch=True, include=list(_TARGETS.keys()), data_file=None)
        _COV.start()
        _USE_COV = True
except Exception:
    _USE_COV = False
    _COV = None

_FALLBACK_ARCS = {}
_CUR_TEST = None
_FRAME_PREV = {}

def _trace_fn(frame, event, arg):
    if _CUR_TEST is None:
        return None
    if event == "call":
        fn = frame.f_code.co_filename
        try:
            rp = str(Path(fn).resolve())
        except Exception:
            rp = fn
        rel = _TARGETS.get(rp)
        if rel is None:
            return None
        _FRAME_PREV[id(frame)] = (rel, -1)
        return _trace_fn
    if event == "line":
        info = _FRAME_PREV.get(id(frame))
        if info is not None:
            rel, prev_ln = info
            ln = frame.f_lineno
            _FALLBACK_ARCS.setdefault(_CUR_TEST, set()).add((rel, prev_ln, ln))
            _FRAME_PREV[id(frame)] = (rel, ln)
        return _trace_fn
    if event == "return":
        info = _FRAME_PREV.pop(id(frame), None)
        if info is not None:
            rel, prev_ln = info
            if prev_ln > 0:
                _FALLBACK_ARCS.setdefault(_CUR_TEST, set()).add((rel, prev_ln, -prev_ln))
        return None
    return _trace_fn

_TEST_RESULTS = {}

def pytest_runtest_makereport(item, call):
    if call.when == "call":
        tname = item.nodeid.split("::", 1)[-1]
        _TEST_RESULTS[tname] = "PASS" if call.excinfo is None else "FAIL"

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global _CUR_TEST
    tname = item.nodeid.split("::", 1)[-1]
    old_alarm = None
    if _PER_TEST_TIMEOUT > 0:
        def _alarm(signum, frame):
            raise TimeoutError(f"per-test timeout ({_PER_TEST_TIMEOUT}s)")
        old_alarm = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(_PER_TEST_TIMEOUT)
    if _USE_COV and _COV is not None:
        _COV.switch_context(tname)
    else:
        _CUR_TEST = tname
        _FRAME_PREV.clear()
        sys.settrace(_trace_fn)
    try:
        yield
    finally:
        if _USE_COV and _COV is not None:
            _COV.switch_context("")
        else:
            sys.settrace(None)
            _CUR_TEST = None
            _FRAME_PREV.clear()
        if _PER_TEST_TIMEOUT > 0:
            signal.alarm(0)
            if old_alarm is not None:
                signal.signal(signal.SIGALRM, old_alarm)

def pytest_sessionfinish(session, exitstatus):
    per_test = {}
    tracer_name = "coverage_branch" if _USE_COV else "sys_settrace_fallback"
    if _USE_COV and _COV is not None:
        _COV.stop()
        data = _COV.get_data()
        for ctx in data.measured_contexts():
            if not ctx:
                continue
            data.set_query_context(ctx)
            arcs_list = []
            for abs_f, rel in _TARGETS.items():
                arcs = data.arcs(abs_f) or []
                for a, b in arcs:
                    arcs_list.append([rel, int(a), int(b)])
            per_test[ctx] = arcs_list
    else:
        for tname, aset in _FALLBACK_ARCS.items():
            per_test[tname] = [[rel, int(a), int(b)] for (rel, a, b) in sorted(aset)]
    _OUT_PATH.write_text(
        json.dumps({"tracer": tracer_name, "tests": _TEST_RESULTS, "arcs": per_test}),
        encoding="utf-8",
    )
"""

out_channels = {}
tracer_used = "unknown"
with tempfile.TemporaryDirectory() as tmp:
    td = Path(tmp)
    (td / "cs_bcov_plug.py").write_text("import pytest\n" + plugin_code, encoding="utf-8")
    cfg_p = td / "bcov_cfg.json"
    cfg_p.write_text(json.dumps({"abs_to_rel": target_abs_to_rel, "per_test_timeout": per_test_timeout}), encoding="utf-8")
    os.environ["PYTHONPATH"] = str(td) + os.pathsep + os.environ["PYTHONPATH"]
    os.environ["CS_BCOV_CFG"] = str(cfg_p)

    for ch, code in suites.items():
        if not code.strip():
            out_channels[ch] = {"rc": 0, "tests": {}, "arcs": {}}
            continue
        sp = td / f"test_bcov_{ch}.py"
        sp.write_text(code, encoding="utf-8")
        out_p = td / f"bcov_out_{ch}.json"
        if out_p.exists():
            out_p.unlink()
        os.environ["CS_BCOV_OUT"] = str(out_p)
        cmd = shlex.split(cfg["cmd"]) + [
            "-p", "cs_bcov_plug",
            "-p", "no:cacheprovider",
            "-o", "addopts=",
            "-o", "filterwarnings=default",
            "-W", "ignore",
            str(sp),
        ]
        try:
            rc = subprocess.run(cmd, timeout=per_run_timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        if out_p.is_file():
            d = json.loads(out_p.read_text(encoding="utf-8"))
            tracer_used = d.get("tracer") or tracer_used
            out_channels[ch] = {"rc": rc, "tests": d.get("tests") or {}, "arcs": d.get("arcs") or {}}
        else:
            out_channels[ch] = {"rc": rc, "tests": {}, "arcs": {}}

print(json.dumps({
    "applied": True,
    "tracer": tracer_used,
    "target_files": sorted(target_abs_to_rel.values()),
    "unchanged_func_lines": unchanged_func_lines,
    "modified_func_lines": modified_func_lines,
    "modified_func_spans": modified_func_spans,
    "channels": out_channels,
}))
'''


def _classify_func_arc_col(
    rel: str,
    a: int,
    b: int,
    diff_line_lookup: dict[str, set[int]],
) -> str:
    d_lines = diff_line_lookup.get(rel)
    if d_lines and ((abs(int(a)) in d_lines) or (abs(int(b)) in d_lines)):
        return f"bcov_diff:{rel}:{a}->{b}"
    return f"bcov:{rel}:{a}->{b}"


def _arc_trap_group(
    rel: str,
    a: int,
    b: int,
    spans_by_rel: dict[str, list[list[Any]]],
) -> str | None:
    """Map a diff-touched arc `(rel, a, b)` to its enclosing modified function (or coarse hunk bucket)
    so trap-diversity signatures reflect distinct modified traps rather than incidental setup noise."""
    aa, bb = abs(int(a)), abs(int(b))
    for item in spans_by_rel.get(rel) or []:
        if len(item) >= 3:
            fn_name, start, end = str(item[0]), int(item[1]), int(item[2])
            if (start <= aa <= end) or (start <= bb <= end):
                return f"fn:{rel}:{fn_name}"
    ln = aa if aa > 0 else bb
    return f"hunk:{rel}:{ln // 15}" if ln > 0 else None


def build_branchcov_matrices_from_arcs(
    func_tests: list[str],
    reg_tests: list[str],
    func_arcs_by_test: dict[str, list[list[Any]]],
    reg_arcs_by_test: dict[str, list[list[Any]]],
    unchanged_func_lines: dict[str, list[int]],
    *,
    mod_lines: dict[str, list[int]] | None = None,
    modified_func_lines: dict[str, list[int]] | None = None,
    modified_func_spans: dict[str, list[list[Any]]] | None = None,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, list[str]], dict[str, Any]]:
    """Build dual-channel binary (test x branch_arc) matrices from raw per-test arcs:
      - `func`: branch arcs in files modified by `golden.patch`, tagging arcs touching modified
        lines/functions as `bcov_diff:*` (3x selection weight) vs same-file context `bcov:*` (1x).
      - `reg`: branch arcs inside unchanged functions of modified files (fallback to all
        modified-file arcs if no unchanged-function arcs are observed)."""
    diff_line_lookup: dict[str, set[int]] = {}
    for src_map in (mod_lines or {}, modified_func_lines or {}):
        for rel, lns in src_map.items():
            diff_line_lookup.setdefault(rel, set()).update(int(x) for x in (lns or []))
    spans_by_rel = dict(modified_func_spans or {})

    func_sets: dict[str, set[str]] = {}
    all_func_cols_set: set[str] = set()
    col_trap_groups: dict[str, str] = {}
    for t in func_tests:
        s: set[str] = set()
        for rel, a, b in (func_arcs_by_test.get(t) or []):
            cid = _classify_func_arc_col(rel, a, b, diff_line_lookup)
            s.add(cid)
            if cid.startswith("bcov_diff:") and cid not in col_trap_groups:
                grp = _arc_trap_group(rel, a, b, spans_by_rel)
                if grp:
                    col_trap_groups[cid] = grp
        func_sets[t] = s
        all_func_cols_set.update(s)
    func_cols = sorted(all_func_cols_set)
    func_rows = {t: [1 if c in func_sets[t] else 0 for c in func_cols] for t in func_tests}
    n_diff_arcs = sum(1 for c in func_cols if c.startswith("bcov_diff:"))

    unchanged_lookup = {rel: set(lns) for rel, lns in (unchanged_func_lines or {}).items()}
    reg_sets_unchanged: dict[str, set[str]] = {}
    reg_unchanged_cols_set: set[str] = set()
    reg_sets_all: dict[str, set[str]] = {}
    reg_all_cols_set: set[str] = set()
    for t in reg_tests:
        su: set[str] = set()
        sa: set[str] = set()
        for rel, a, b in (reg_arcs_by_test.get(t) or []):
            cid = f"reg_bcov:{rel}:{a}->{b}"
            sa.add(cid)
            u_lines = unchanged_lookup.get(rel) or set()
            if (abs(int(a)) in u_lines) or (abs(int(b)) in u_lines):
                su.add(cid)
        reg_sets_unchanged[t] = su
        reg_unchanged_cols_set.update(su)
        reg_sets_all[t] = sa
        reg_all_cols_set.update(sa)

    used_unchanged_scope = bool(reg_unchanged_cols_set)
    reg_cols = sorted(reg_unchanged_cols_set if used_unchanged_scope else reg_all_cols_set)
    reg_source = reg_sets_unchanged if used_unchanged_scope else reg_sets_all
    reg_rows = {t: [1 if c in reg_source[t] else 0 for c in reg_cols] for t in reg_tests}

    meta = {
        "func_raw_arcs": len(func_cols),
        "func_diff_arcs": n_diff_arcs,
        "func_ctx_arcs": len(func_cols) - n_diff_arcs,
        "reg_raw_arcs": len(reg_cols),
        "reg_used_unchanged_func_scope": used_unchanged_scope,
        "col_trap_groups": col_trap_groups,
    }
    return {"func": func_rows, "reg": reg_rows}, {"func": func_cols, "reg": reg_cols}, meta


def align_arcs_to_existing_columns(
    arcs_by_test: dict[str, list[list[Any]]],
    target_cols: list[str],
    *,
    channel: str = "func",
    mod_lines: dict[str, list[int]] | None = None,
    modified_func_lines: dict[str, list[int]] | None = None,
) -> dict[str, list[int]]:
    """Project per-test branch arcs onto an existing matrix column schema (`func_cols` or `reg_cols`)
    so newly augmented tests in co-evolution get real structural branch vectors instead of all-zero rows."""
    diff_line_lookup: dict[str, set[int]] = {}
    for src_map in (mod_lines or {}, modified_func_lines or {}):
        for rel, lns in src_map.items():
            diff_line_lookup.setdefault(rel, set()).update(int(x) for x in (lns or []))
    out: dict[str, list[int]] = {}
    for tname, raw_arcs in arcs_by_test.items():
        arc_ids: set[str] = set()
        for rel, a, b in (raw_arcs or []):
            if channel == "reg":
                arc_ids.add(f"reg_bcov:{rel}:{a}->{b}")
            else:
                arc_ids.add(f"bcov:{rel}:{a}->{b}")
                if _classify_func_arc_col(rel, a, b, diff_line_lookup).startswith("bcov_diff:"):
                    arc_ids.add(f"bcov_diff:{rel}:{a}->{b}")
        out[tname] = [1 if c in arc_ids else 0 for c in target_cols]
    return out


def collect_branch_cov_in_docker(
    runtime: dict[str, Any],
    gold_patch: str,
    *,
    func_tests: list[str],
    reg_tests: list[str],
    func_suite_code: str,
    reg_suite_code: str,
    per_run_timeout: int = 120,
    per_test_timeout: int = 15,
    extra_failed_rollouts: dict[str, str] | None = None,
    ast_batch_fn=None,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, list[str]], dict[str, Any]]:
    """Run ONE zero-network Docker container on `golden.patch` to collect per-test branch arcs,
    returning `(matrix, columns, panel_meta)` directly compatible with Stage 2 greedy selection."""
    t0 = time.time()
    img = runtime["docker_image"]
    base = runtime["base"]
    extra = runtime.get("pytest_args", [])
    host = runtime.get("host_repo")
    src = "/host_repo" if host else runtime["repo_dir"]

    mod_lines = parse_modified_py_lines(gold_patch)
    suites = {}
    if func_tests and func_suite_code.strip():
        suites["func"] = func_suite_code
    if reg_tests and reg_suite_code.strip():
        suites["reg"] = reg_suite_code

    cmd_str = shlex.join(shlex.split(runtime.get("test_cmd") or shlex.join([runtime["python_bin"], "-m", "pytest"])) + list(extra))
    payload = {
        "source": src,
        "base": base,
        "gold_patch": gold_patch,
        "mod_lines": mod_lines,
        "suites": suites,
        "timeout": per_run_timeout,
        "per_test_timeout": per_test_timeout,
        "pythonpath_rel": normalize_pythonpath_rel(runtime.get("pythonpath_rel")),
        "cmd": cmd_str,
    }
    mounts = [str(Path(host).resolve(strict=True)) + ":/host_repo:ro"] if host else []
    raw = run_isolated_python_json(
        img,
        script=_BCOV_BOOT,
        payload=payload,
        timeout_sec=120 + max(1, len(suites)) * per_run_timeout,
        name_prefix="bcov-ut",
        python_bin=runtime["python_bin"],
        mounts=mounts,
        workdir="/tmp",
        pull_never=True,
    )
    if not raw.get("applied"):
        raise RuntimeError(f"branchcov golden.patch apply failed: {raw.get('error')}")

    ch_data = raw.get("channels") or {}
    func_arcs = (ch_data.get("func") or {}).get("arcs") or {}
    reg_arcs = (ch_data.get("reg") or {}).get("arcs") or {}
    matrix, columns, m_meta = build_branchcov_matrices_from_arcs(
        func_tests=func_tests,
        reg_tests=reg_tests,
        func_arcs_by_test=func_arcs,
        reg_arcs_by_test=reg_arcs,
        unchanged_func_lines=raw.get("unchanged_func_lines") or {},
        mod_lines=mod_lines,
        modified_func_lines=raw.get("modified_func_lines") or {},
        modified_func_spans=raw.get("modified_func_spans") or {},
    )

    # Optional hybrid mode: append real failed rollout failure columns right onto `func` matrix
    rollout_cols_added: list[str] = []
    if extra_failed_rollouts and ast_batch_fn is not None and func_tests and func_suite_code.strip():
        clean_rollouts = {k: v for k, v in extra_failed_rollouts.items() if isinstance(v, str) and v.strip()}
        if clean_rollouts:
            r_res = ast_batch_fn(
                runtime,
                {"func": func_suite_code},
                clean_rollouts,
                per_run_timeout=45,
                per_test_timeout=per_test_timeout,
            )
            for rname in clean_rollouts:
                rr = (r_res.get(rname) or {}).get("func") or {}
                if not rr.get("applied") or rr.get("returncode") not in (0, 1):
                    continue
                tmap = rr.get("tests") or {}
                if set(tmap.keys()) != set(func_tests):
                    continue
                col_id = f"rollout_fail:{rname}"
                columns["func"].append(col_id)
                rollout_cols_added.append(col_id)
                for t in func_tests:
                    matrix["func"][t].append(1 if tmap.get(t) == "FAIL" else 0)

    panel_meta = {
        "mode": "branch_cov",
        "tracer": raw.get("tracer", "unknown"),
        "n_mutants": 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "target_files": raw.get("target_files") or list(mod_lines.keys()),
        "hybrid_rollout_cols": rollout_cols_added,
        **m_meta,
    }
    return matrix, columns, panel_meta


def _greedy_reset_select(
    rows_dedup: dict[str, list[int]],
    cols_dedup: list[str],
    budget: int,
    *,
    audit: dict[str, dict] | None = None,
    min_pair: int = 0,
    per_trap_cap: int = 0,
    col_trap_groups: dict[str, str] | None = None,
    diff_arc_weight: float = 3.0,
) -> tuple[list[str], dict[str, Any]]:
    """Core `BranchCov-Reset` greedy set-cover with counter reset on saturation.

    - Weights `rollout_fail:*` highest, modified-line/function arcs `bcov_diff:*` at `diff_arc_weight`
      (default 3.0x), and same-file context arcs `bcov:*` at 1.0x so diff-targeted tests beat
      incidental setup-heavy tests.
    - Computes trap signatures at modified-function/hunk granularity (when `bcov_diff:*` or
      `col_trap_groups` exist) so identical single-trap clones aren't over-counted as distinct traps.
    - Never early-stops when all coverable branches are covered; instead resets `covered = set()`
      and keeps selecting from remaining tests until `budget` is filled (preferring under-cap
      trap signatures during reset rounds).
    """
    rows_nz = {t: r for t, r in rows_dedup.items() if any(r)}
    if not rows_nz or budget <= 0:
        return [], {
            "selected_count": 0,
            "reset_rounds": 0,
            "phase1_core_count": 0,
            "covered_cols": 0,
            "coverable_cols": 0,
            "diff_cols_covered": 0,
            "diff_cols_coverable": 0,
            "coverage_counts": [0] * len(cols_dedup),
            "trap_sig_counts": {},
            "steps": [],
        }

    m = len(cols_dedup)
    k_eff = min(len(rows_nz), budget)
    rollout_cols = {i for i, c in enumerate(cols_dedup) if c.startswith("rollout_fail:")}
    diff_cols = {i for i, c in enumerate(cols_dedup) if c.startswith("bcov_diff:")}
    sig = {t: {i for i, v in enumerate(r) if v} for t, r in rows_nz.items()}
    grp_map = col_trap_groups or {}

    def _compute_trap_sig(t: str) -> frozenset[Any]:
        s = sig[t]
        if grp_map:
            grps = {grp_map[cols_dedup[i]] for i in s if cols_dedup[i] in grp_map}
            grps.update(cols_dedup[i] for i in (s & rollout_cols))
            if grps:
                return frozenset(grps)
        if diff_cols:
            focused = s & (diff_cols | rollout_cols)
            if focused:
                return frozenset(focused)
        return frozenset(s)

    trap_sig = {t: _compute_trap_sig(t) for t in rows_nz}
    all_coverable = set().union(*sig.values())
    all_diff_coverable = all_coverable & diff_cols

    selected: list[str] = []
    covered_round: set[int] = set()
    ever_covered: set[int] = set()
    cover_counts = [0] * m
    trap_sig_counts: dict[frozenset[Any], int] = {}
    reset_rounds = 0
    phase1_core_count = 0
    steps: list[dict[str, Any]] = []

    def _is_pair(t: str) -> bool:
        return bool(audit and audit.get(t, {}).get("group") == "pair")

    def _jaccard_max(t: str) -> float:
        s = sig[t]
        return max((len(s & sig[u]) / max(1, len(s | sig[u])) for u in selected), default=0.0)

    def _col_weight(i: int) -> float:
        if i in rollout_cols:
            return 4.0
        if i in diff_cols:
            return float(diff_arc_weight)
        return 1.0

    def _inv_weight_gain(t: str, target_set: set[int]) -> float:
        return sum(_col_weight(i) / (1.0 + cover_counts[i]) for i in target_set)

    while len(selected) < k_eff:
        remaining = sorted(set(sig.keys()) - set(selected))
        if not remaining:
            break

        # Enforce min_pair floor smoothly when remaining slots equal remaining needed pairs
        cur_pairs = sum(1 for t in selected if _is_pair(t))
        slots_left = k_eff - len(selected)
        need_pairs = max(0, min_pair - cur_pairs)
        pair_rem = [t for t in remaining if _is_pair(t)]
        if need_pairs > 0 and pair_rem and slots_left <= need_pairs:
            active_pool = pair_rem
        else:
            active_pool = remaining

        max_new = max(len(sig[t] - covered_round) for t in active_pool)
        did_reset = False
        if max_new == 0:
            # Saturated! Reset active covered set and continue greedy fill (NEVER early-stop!)
            if reset_rounds == 0 and phase1_core_count == 0:
                phase1_core_count = len(selected)
            covered_round = set()
            reset_rounds += 1
            did_reset = True

        # Soft per_trap_cap preference during reset rounds (never early-stops below K)
        if reset_rounds > 0 and per_trap_cap > 0:
            under_cap = [t for t in active_pool if trap_sig_counts.get(trap_sig[t], 0) < per_trap_cap]
            if under_cap:
                active_pool = under_cap

        def _score(t: str):
            new_s = sig[t] - covered_round
            new_rollout = len(new_s & rollout_cols)
            new_diff = len(new_s & diff_cols)
            weighted_new = sum(_col_weight(i) for i in new_s)
            ts_cnt = trap_sig_counts.get(trap_sig[t], 0)
            cap_pen = 1.5 * max(0, ts_cnt - per_trap_cap + 1) if (per_trap_cap > 0 and reset_rounds > 0) else 0.0
            return (
                1 if new_rollout > 0 else 0,
                new_rollout,
                1 if new_diff > 0 else 0,
                round(weighted_new, 4),
                round(_inv_weight_gain(t, new_s) - 0.5 * _jaccard_max(t) - cap_pen, 6),
                1 if (need_pairs > 0 and _is_pair(t)) else 0,
                len(sig[t]),
            )

        best = max(active_pool, key=_score)
        new_cols = sig[best] - covered_round
        selected.append(best)
        covered_round |= sig[best]
        ever_covered |= sig[best]
        for i in sig[best]:
            cover_counts[i] += 1
        ts = trap_sig[best]
        trap_sig_counts[ts] = trap_sig_counts.get(ts, 0) + 1
        steps.append({
            "test": best,
            "phase": f"branchcov_reset_r{reset_rounds}" if reset_rounds > 0 else "branchcov_core",
            "group": (audit or {}).get(best, {}).get("group", "func"),
            "new_cols": len(new_cols),
            "new_diff_cols": len(new_cols & diff_cols),
            "reset_triggered": did_reset,
        })

    if phase1_core_count == 0:
        phase1_core_count = len(selected)

    return selected, {
        "selected_count": len(selected),
        "reset_rounds": reset_rounds,
        "phase1_core_count": phase1_core_count,
        "covered_cols": len(ever_covered),
        "coverable_cols": len(all_coverable),
        "diff_cols_covered": len(ever_covered & diff_cols),
        "diff_cols_coverable": len(all_diff_coverable),
        "coverage_counts": cover_counts,
        "trap_sig_counts": trap_sig_counts,
        "steps": steps,
    }


def select_branchcov_reset(
    profile,
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    audit: dict[str, dict],
    *,
    reg_cols: list[str] | None = None,
    eval_gate_fn=None,
    col_trap_groups: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Slot-3 `BranchCov-Reset` selector:
      1) `reg` channel (`alpha` quota, default 15%) via greedy branch-arc coverage with Reset;
      2) `func` channel (remaining budget to `K`) via diff-weighted greedy branch-arc coverage
         with Reset (+ optional hybrid failed-rollout columns), never early-stopping on saturation."""
    k = int(profile.params.get("k", 16))
    alpha = float(profile.params.get("alpha", 0.15))
    min_pair = int(profile.params.get("min_pair", 3))
    per_trap_cap = int(profile.params.get("per_trap_cap", 3))
    diff_arc_weight = float(profile.params.get("branchcov_diff_arc_weight", 3.0))

    raw_reg_cols = list(reg_cols) if reg_cols is not None else [
        f"reg_{i}" for i in range(len(next(iter(rows_reg.values()), [])))
    ]
    dedup_reg_rows, dedup_reg_cols, reg_dedup_stats = deduplicate_behavior_columns(rows_reg, raw_reg_cols)
    valid_regs = sorted(rows_reg.keys())
    n_reg = 0 if alpha <= 0 or not valid_regs else min(len(valid_regs), max(1, int(round(alpha * k))))

    reg_sel, reg_meta = _greedy_reset_select(dedup_reg_rows, dedup_reg_cols, n_reg, audit=audit, min_pair=0)
    # If some valid reg tests had 0 branch hits in modified files, backfill remaining reg quota cleanly
    for r in valid_regs:
        if len(reg_sel) >= n_reg:
            break
        if r not in reg_sel:
            reg_sel.append(r)

    dedup_func_rows, dedup_func_cols, func_dedup_stats = deduplicate_behavior_columns(rows_func, func_cols)
    rows_nz = {t: r for t, r in dedup_func_rows.items() if any(r)}
    k_func = min(len(rows_nz), max(1, k - len(reg_sel))) if rows_nz else 0

    sel_func, func_meta = _greedy_reset_select(
        dedup_func_rows,
        dedup_func_cols,
        k_func,
        audit=audit,
        min_pair=min_pair,
        per_trap_cap=per_trap_cap,
        col_trap_groups=col_trap_groups,
        diff_arc_weight=diff_arc_weight,
    )

    chosen = reg_sel + sel_func
    trap_sig_counts = func_meta["trap_sig_counts"]
    if eval_gate_fn is not None:
        gate = eval_gate_fn(profile, trap_sig_counts, len(sel_func))
    else:
        dist = sorted(trap_sig_counts.values(), reverse=True)
        max_cnt = dist[0] if dist else 0
        gate = {
            "hard_gate": False,
            "distinct_trap_sigs": len(trap_sig_counts),
            "max_trap_sig_count": max_cnt,
            "max_trap_sig_ratio": round(max_cnt / max(1, len(sel_func)), 4),
            "distribution": dist,
            "passed": True,
            "reason": "OK",
        }

    trace = {
        "selector": profile.selector_plugin,
        "panel_mode": "branch_cov",
        "k_requested": k,
        "k_actual": len(chosen),
        "alpha": alpha,
        "diff_arc_weight": diff_arc_weight,
        "diff_cols_covered": func_meta.get("diff_cols_covered", 0),
        "diff_cols_coverable": func_meta.get("diff_cols_coverable", 0),
        "reset_rounds": func_meta["reset_rounds"],
        "reg_reset_rounds": reg_meta["reset_rounds"],
        "distinct_trap_sigs": gate["distinct_trap_sigs"],
        "max_trap_sig_count": gate["max_trap_sig_count"],
        "max_trap_sig_ratio": gate["max_trap_sig_ratio"],
        "trap_sig_distribution": gate["distribution"],
        "trap_diversity_gate": gate,
        "n_reg": len(reg_sel),
        "n_func": len(sel_func),
        "reg_active_columns": reg_dedup_stats["dedup_columns"],
        "phase1_core_count": func_meta["phase1_core_count"],
        "covered_cols": func_meta["covered_cols"],
        "coverable_cols": func_meta["coverable_cols"],
        "func_dedup_stats": func_dedup_stats,
        "reg_dedup_stats": reg_dedup_stats,
        "dedup_func_columns": dedup_func_cols,
        "dedup_reg_columns": dedup_reg_cols,
        "coverage": func_meta["coverage_counts"],
        "steps": [{"test": t, "phase": "reg_branchcov", "group": "reg"} for t in reg_sel] + func_meta["steps"],
    }
    return chosen, trace
