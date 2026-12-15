"""Zero-mutant `BranchCov-Reset` UT selection panel (delegates selection to `selector.py`)."""
from __future__ import annotations

import re
import shlex
import time
from pathlib import Path
from typing import Any

from docker_exec import normalize_pythonpath_rel, run_isolated_python_json
from selector import deduplicate_behavior_columns, greedy_reset_select as _greedy_reset_select, select_branch_cov_reset_bitmask as select_branchcov_reset


def parse_modified_py_lines(diff_text: str) -> dict[str, list[int]]:
    """Extract modified Python file paths and their new-file touched line numbers from unified diff."""
    out: dict[str, set[int]] = {}
    cur_file: str | None = None
    new_ln = 0
    for ln in (diff_text or "").splitlines():
        if ln.startswith("+++ b/"):
            p = ln[6:].split("\t", 1)[0].strip()
            cur_file = p if p.endswith(".py") else None
            if cur_file:
                out.setdefault(cur_file, set())
        elif ln.startswith("+++ "):
            cur_file = None
        elif cur_file and ln.startswith("@@ "):
            if (m := re.search(r"\+(\d+)(?:,(\d+))?", ln)):
                new_ln = int(m.group(1))
        elif cur_file:
            if ln.startswith("+") and not ln.startswith("+++"):
                out[cur_file].add(new_ln)
                new_ln += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                if new_ln > 0:
                    out[cur_file].add(new_ln)
            elif ln.startswith(" "):
                new_ln += 1
    return {f: sorted(ls) for f, ls in sorted(out.items())}


_BCOV_BOOT = r'''
import ast, json, os, shlex, subprocess, sys, tempfile
from pathlib import Path
cfg = json.load(sys.stdin)
source, base, gold_patch = cfg["source"], cfg["base"], cfg["gold_patch"]
mod_lines_map = {k: set(v) for k, v in cfg["mod_lines"].items()}
suites, ptt, sto = cfg["suites"], int(cfg.get("per_test_timeout", 15)), int(cfg.get("timeout", 120))
root = Path("/tmp/workrepo"); root.mkdir(parents=True, exist_ok=True); os.chdir(root)
with tempfile.TemporaryFile() as f:
    subprocess.run(["git", "-c", f"safe.directory={source}", "-C", source, "archive", base], check=True, stdout=f)
    f.seek(0); subprocess.run(["tar", "-xf", "-"], check=True, stdin=f)
subprocess.run(["git", "init", "-q"], check=True); subprocess.run(["git", "add", "-f", "."], check=True)
subprocess.run(["git", "-c", "user.name=Verifier", "-c", "user.email=test@localhost", "commit", "--allow-empty", "-qm", "baseline"], check=True)
ap = subprocess.run(["git", "-c", f"safe.directory={root}", "apply", "--whitespace=nowarn", "-"], input=(gold_patch.rstrip("\n") + "\n").encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
if ap.returncode != 0:
    print(json.dumps({"applied": False, "error": ap.stderr.decode("utf-8", errors="ignore")[-400:]})); sys.exit(0)
unchanged_func_lines, modified_func_lines, modified_func_spans, target_abs_to_rel = {}, {}, {}, {}
for rel in sorted(mod_lines_map.keys()):
    fp = (root / rel).resolve()
    if not fp.is_file(): continue
    target_abs_to_rel[str(fp)] = rel; mod_set = mod_lines_map.get(rel) or set(); u_lines, m_lines, m_spans = set(), set(mod_set), []
    try:
        for node in ast.walk(ast.parse(fp.read_text(encoding="utf-8", errors="replace"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                st, en = getattr(node, "lineno", 0), getattr(node, "end_lineno", 0)
                if st <= 0: continue
                en = en or st
                if any((st - 1) <= ln <= (en + 1) for ln in mod_set): m_lines.update(range(st, en + 1)); m_spans.append([node.name, int(st), int(en)])
                else: u_lines.update(range(st, en + 1))
    except Exception: pass
    unchanged_func_lines[rel], modified_func_lines[rel], modified_func_spans[rel] = sorted(u_lines), sorted(m_lines), m_spans
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
pp_rels = cfg.get("pythonpath_rel") or ["src", "lib", "."]
if isinstance(pp_rels, str): pp_rels = [pp_rels, "src", "lib", "."]
pp = [str(root if str(r).strip().strip("/") in ("", ".") else root / str(r).strip().strip("/")) for r in [*pp_rels, "src", "lib", "."]]
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in pp if Path(p).exists()))
plugin_code = r"""
import json, os, signal, sys, pytest
from pathlib import Path
_CFG = json.loads(Path(os.environ["CS_BCOV_CFG"]).read_text(encoding="utf-8"))
_TARGETS = {str(Path(k).resolve()): v for k, v in _CFG["abs_to_rel"].items()}
_PTT, _OUT, _USE_COV, _COV = int(_CFG.get("per_test_timeout", 15)), Path(os.environ["CS_BCOV_OUT"]), False, None
try:
    import coverage as _cm
    if _TARGETS: _COV = _cm.Coverage(branch=True, include=list(_TARGETS.keys()), data_file=None); _COV.start(); _USE_COV = True
except Exception: _USE_COV, _COV = False, None
_FB, _CUR, _PREV, _RES = {}, None, {}, {}
def _trace(frame, ev, arg):
    if _CUR is None: return None
    if ev == "call":
        fn = frame.f_code.co_filename
        try: rp = str(Path(fn).resolve())
        except Exception: rp = fn
        rel = _TARGETS.get(rp)
        if rel is None: return None
        _PREV[id(frame)] = (rel, -1); return _trace
    if ev == "line":
        info = _PREV.get(id(frame))
        if info is not None: _FB.setdefault(_CUR, set()).add((info[0], info[1], frame.f_lineno)); _PREV[id(frame)] = (info[0], frame.f_lineno)
        return _trace
    if ev == "return":
        info = _PREV.pop(id(frame), None)
        if info is not None and info[1] > 0: _FB.setdefault(_CUR, set()).add((info[0], info[1], -info[1]))
        return None
    return _trace
def pytest_runtest_makereport(item, call):
    if call.when == "call": _RES[item.nodeid.split("::", 1)[-1]] = "PASS" if call.excinfo is None else "FAIL"
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global _CUR
    tn, old = item.nodeid.split("::", 1)[-1], None
    if _PTT > 0:
        old = signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError(f"per-test timeout ({_PTT}s)"))); signal.alarm(_PTT)
    if _USE_COV and _COV is not None: _COV.switch_context(tn)
    else: _CUR = tn; _PREV.clear(); sys.settrace(_trace)
    try: yield
    finally:
        if _USE_COV and _COV is not None: _COV.switch_context("")
        else: sys.settrace(None); _CUR = None; _PREV.clear()
        if _PTT > 0:
            signal.alarm(0)
            if old is not None: signal.signal(signal.SIGALRM, old)
def pytest_sessionfinish(session, exitstatus):
    per_test = {}
    if _USE_COV and _COV is not None:
        _COV.stop(); data = _COV.get_data()
        for ctx in data.measured_contexts():
            if not ctx: continue
            data.set_query_context(ctx)
            per_test[ctx] = [[rel, int(a), int(b)] for af, rel in _TARGETS.items() for a, b in (data.arcs(af) or [])]
    else: per_test = {tn: [[rel, int(a), int(b)] for rel, a, b in sorted(aset)] for tn, aset in _FB.items()}
    _OUT.write_text(json.dumps({"tracer": "coverage_branch" if _USE_COV else "sys_settrace_fallback", "tests": _RES, "arcs": per_test}), encoding="utf-8")
"""
out_channels, tracer_used = {}, "unknown"
with tempfile.TemporaryDirectory() as tmp:
    td = Path(tmp); (td / "cs_bcov_plug.py").write_text(plugin_code, encoding="utf-8")
    cfg_p = td / "bcov_cfg.json"; cfg_p.write_text(json.dumps({"abs_to_rel": target_abs_to_rel, "per_test_timeout": ptt}), encoding="utf-8")
    os.environ["PYTHONPATH"] = str(td) + os.pathsep + os.environ["PYTHONPATH"]; os.environ["CS_BCOV_CFG"] = str(cfg_p)
    for ch, code in suites.items():
        if not code.strip(): out_channels[ch] = {"rc": 0, "tests": {}, "arcs": {}}; continue
        sp, out_p = td / f"test_bcov_{ch}.py", td / f"bcov_out_{ch}.json"; sp.write_text(code, encoding="utf-8")
        if out_p.exists(): out_p.unlink()
        os.environ["CS_BCOV_OUT"] = str(out_p)
        cmd = shlex.split(cfg["cmd"]) + ["-p", "cs_bcov_plug", "-p", "no:cacheprovider", "-o", "addopts=", "-o", "filterwarnings=default", "-W", "ignore", str(sp)]
        try: rc = subprocess.run(cmd, timeout=sto, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired: rc = 124
        if out_p.is_file():
            d = json.loads(out_p.read_text(encoding="utf-8")); tracer_used = d.get("tracer") or tracer_used
            out_channels[ch] = {"rc": rc, "tests": d.get("tests") or {}, "arcs": d.get("arcs") or {}}
        else: out_channels[ch] = {"rc": rc, "tests": {}, "arcs": {}}
print(json.dumps({"applied": True, "tracer": tracer_used, "target_files": sorted(target_abs_to_rel.values()), "unchanged_func_lines": unchanged_func_lines, "modified_func_lines": modified_func_lines, "modified_func_spans": modified_func_spans, "channels": out_channels}))
'''


def _diff_lookup(mod_lines: dict[str, list[int]] | None, mod_fn_lines: dict[str, list[int]] | None) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for src in (mod_lines or {}, mod_fn_lines or {}):
        for rel, lns in src.items():
            out.setdefault(rel, set()).update(int(x) for x in (lns or []))
    return out


def _classify_func_arc_col(rel: str, a: int, b: int, diff_line_lookup: dict[str, set[int]]) -> str:
    dl = diff_line_lookup.get(rel)
    return f"bcov_diff:{rel}:{a}->{b}" if (dl and (abs(int(a)) in dl or abs(int(b)) in dl)) else f"bcov:{rel}:{a}->{b}"


def _arc_trap_group(rel: str, a: int, b: int, spans_by_rel: dict[str, list[list[Any]]]) -> str | None:
    aa, bb = abs(int(a)), abs(int(b))
    for item in spans_by_rel.get(rel) or []:
        if len(item) >= 3 and (int(item[1]) <= aa <= int(item[2]) or int(item[1]) <= bb <= int(item[2])):
            return f"fn:{rel}:{item[0]}"
    return f"hunk:{rel}:{(aa or bb) // 15}" if (aa or bb) > 0 else None


def build_branchcov_matrices_from_arcs(
    func_tests: list[str], reg_tests: list[str], func_arcs_by_test: dict[str, list[list[Any]]],
    reg_arcs_by_test: dict[str, list[list[Any]]], unchanged_func_lines: dict[str, list[int]], *,
    mod_lines: dict[str, list[int]] | None = None, modified_func_lines: dict[str, list[int]] | None = None,
    modified_func_spans: dict[str, list[list[Any]]] | None = None,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, list[str]], dict[str, Any]]:
    """Build dual-channel binary `(test x branch_arc)` matrices from raw per-test branch arcs."""
    dl, spans = _diff_lookup(mod_lines, modified_func_lines), dict(modified_func_spans or {})
    func_sets, all_fc, col_tg = {}, set(), {}
    for t in func_tests:
        s: set[str] = set()
        for rel, a, b in (func_arcs_by_test.get(t) or []):
            cid = _classify_func_arc_col(rel, a, b, dl)
            s.add(cid)
            if cid.startswith("bcov_diff:") and cid not in col_tg and (grp := _arc_trap_group(rel, a, b, spans)):
                col_tg[cid] = grp
        func_sets[t] = s
        all_fc.update(s)
    func_cols = sorted(all_fc)
    func_rows = {t: [1 if c in func_sets[t] else 0 for c in func_cols] for t in func_tests}
    n_diff = sum(1 for c in func_cols if c.startswith("bcov_diff:"))

    ul = {rel: set(lns) for rel, lns in (unchanged_func_lines or {}).items()}
    reg_u, reg_a, u_cols, a_cols = {}, {}, set(), set()
    for t in reg_tests:
        su, sa = set(), set()
        for rel, a, b in (reg_arcs_by_test.get(t) or []):
            cid = f"reg_bcov:{rel}:{a}->{b}"
            sa.add(cid)
            if abs(int(a)) in (ul.get(rel) or ()) or abs(int(b)) in (ul.get(rel) or ()):
                su.add(cid)
        reg_u[t], reg_a[t] = su, sa
        u_cols.update(su)
        a_cols.update(sa)
    used_u = bool(u_cols)
    reg_cols, reg_src = sorted(u_cols if used_u else a_cols), (reg_u if used_u else reg_a)
    reg_rows = {t: [1 if c in reg_src[t] else 0 for c in reg_cols] for t in reg_tests}
    return {"func": func_rows, "reg": reg_rows}, {"func": func_cols, "reg": reg_cols}, {
        "func_raw_arcs": len(func_cols), "func_diff_arcs": n_diff, "func_ctx_arcs": len(func_cols) - n_diff,
        "reg_raw_arcs": len(reg_cols), "reg_used_unchanged_func_scope": used_u, "col_trap_groups": col_tg,
    }


def align_arcs_to_existing_columns(
    arcs_by_test: dict[str, list[list[Any]]], target_cols: list[str], *,
    channel: str = "func", mod_lines: dict[str, list[int]] | None = None, modified_func_lines: dict[str, list[int]] | None = None,
) -> dict[str, list[int]]:
    """Project per-test branch arcs onto an existing matrix column schema (`func_cols` or `reg_cols`)."""
    dl, out = _diff_lookup(mod_lines, modified_func_lines), {}
    for tname, raw_arcs in arcs_by_test.items():
        ids: set[str] = set()
        for rel, a, b in (raw_arcs or []):
            if channel == "reg":
                ids.add(f"reg_bcov:{rel}:{a}->{b}")
            else:
                ids.add(f"bcov:{rel}:{a}->{b}")
                if _classify_func_arc_col(rel, a, b, dl).startswith("bcov_diff:"):
                    ids.add(f"bcov_diff:{rel}:{a}->{b}")
        out[tname] = [1 if c in ids else 0 for c in target_cols]
    return out


def collect_branch_cov_in_docker(
    runtime: dict[str, Any], gold_patch: str, *, func_tests: list[str], reg_tests: list[str],
    func_suite_code: str, reg_suite_code: str, per_run_timeout: int = 120, per_test_timeout: int = 15,
    extra_failed_rollouts: dict[str, str] | None = None, ast_batch_fn=None,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, list[str]], dict[str, Any]]:
    """Run ONE zero-network Docker container on `golden.patch` to collect per-test branch arcs."""
    t0, host, mod_lines = time.time(), runtime.get("host_repo"), parse_modified_py_lines(gold_patch)
    suites = {k: v for k, v in (("func", func_suite_code if func_tests else ""), ("reg", reg_suite_code if reg_tests else "")) if v.strip()}
    cmd_str = shlex.join(shlex.split(runtime.get("test_cmd") or shlex.join([
        runtime["python_bin"],
        "-m",
        "pytest",
    ])) + list(runtime.get("pytest_args", [])))
    raw = run_isolated_python_json(
        runtime["docker_image"], script=_BCOV_BOOT,
        payload={
            "source": "/host_repo" if host else runtime["repo_dir"],
            "base": runtime["base"],
            "gold_patch": gold_patch,
            "mod_lines": mod_lines,
            "suites": suites,
            "timeout": per_run_timeout,
            "per_test_timeout": per_test_timeout,
            "pythonpath_rel": normalize_pythonpath_rel(runtime.get("pythonpath_rel")),
            "cmd": cmd_str,
        },
        timeout_sec=120 + max(1, len(suites)) * per_run_timeout, name_prefix="bcov-ut", python_bin=runtime["python_bin"],
        mounts=[f"{Path(host).resolve(strict=True)}:/host_repo:ro"] if host else [], workdir="/tmp", pull_never=True,
    )
    if not raw.get("applied"):
        raise RuntimeError(f"branchcov golden.patch apply failed: {raw.get('error')}")
    ch_data = raw.get("channels") or {}
    matrix, columns, m_meta = build_branchcov_matrices_from_arcs(
        func_tests=func_tests, reg_tests=reg_tests,
        func_arcs_by_test=(ch_data.get("func") or {}).get("arcs") or {},
        reg_arcs_by_test=(ch_data.get("reg") or {}).get("arcs") or {},
        unchanged_func_lines=raw.get("unchanged_func_lines") or {}, mod_lines=mod_lines,
        modified_func_lines=raw.get("modified_func_lines") or {}, modified_func_spans=raw.get("modified_func_spans") or {},
    )
    rollout_cols_added: list[str] = []
    if extra_failed_rollouts and ast_batch_fn is not None and func_tests and func_suite_code.strip():
        clean = {k: v for k, v in extra_failed_rollouts.items() if isinstance(v, str) and v.strip()}
        if clean:
            r_res = ast_batch_fn(runtime, {"func": func_suite_code}, clean, per_run_timeout=45, per_test_timeout=per_test_timeout)
            for rname in clean:
                rr = (r_res.get(rname) or {}).get("func") or {}
                tmap = rr.get("tests") or {}
                if rr.get("applied") and rr.get("returncode") in (0, 1) and set(tmap.keys()) == set(func_tests):
                    cid = f"rollout_fail:{rname}"
                    columns["func"].append(cid)
                    rollout_cols_added.append(cid)
                    for t in func_tests:
                        matrix["func"][t].append(1 if tmap.get(t) == "FAIL" else 0)
    return matrix, columns, {
        "mode": "branch_cov",
        "tracer": raw.get("tracer", "unknown"),
        "n_mutants": 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "target_files": raw.get("target_files") or list(mod_lines.keys()),
        "hybrid_rollout_cols": rollout_cols_added,
        **m_meta,
    }


__all__ = [
    "_BCOV_BOOT",
    "parse_modified_py_lines",
    "build_branchcov_matrices_from_arcs",
    "align_arcs_to_existing_columns",
    "collect_branch_cov_in_docker",
    "_greedy_reset_select",
    "select_branchcov_reset",
    "deduplicate_behavior_columns",
]
