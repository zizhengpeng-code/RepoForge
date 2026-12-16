#!/usr/bin/env python3
"""Verifier-Solver Co-Evolution Flywheel (`coevolution_flywheel.py`)."""
from __future__ import annotations

import argparse
import ast
import contextvars
import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any

from _container_runner import WarmDockerPool, run_python_in_container
from _ut_helpers import parse_group
from branch_cov_panel import _BCOV_BOOT, align_arcs_to_existing_columns, parse_modified_py_lines, select_branchcov_reset
from config import CONTAINER_PYTHON_BIN, PER_TEST_TIMEOUT_SEC, load_harness, normalize_prompt_lang, utc_now, write_json
from docker_exec import normalize_pythonpath_rel
from experience_plugins import ExperienceProfile, evaluate_trap_diversity_gate, load_profile
from llm_client import call_llm_unified, resolve_role_endpoint
from rules_registry import ALLOWED_ORACLE_SPLITS, HELD_OUT_SPLITS, PYTEST_SAFE_FLAGS, REWARD_BOUNDS, safe_float
from schemas import validate_task_manifest, validate_trial_result
from strict_contract import deidentify_issue_text, has_code_identifiers

GROUP_TO_LAYER = {"single": "L1", "pair": "L2", "reg": "L3"}
_ACTIVE_WARM_POOL: contextvars.ContextVar[WarmDockerPool | None] = contextvars.ContextVar("_ACTIVE_WARM_POOL", default=None)


def require_train_build_split(split: str) -> str:
    """Enforce strict Train/Build vs Held-out evaluation anti-leak wall."""
    s = (split or "").strip().lower()
    if s in HELD_OUT_SPLITS or s not in ALLOWED_ORACLE_SPLITS:
        raise PermissionError(f"Oracle-assisted co-evolution is strictly forbidden on split={split!r}. Only split='train_build' may inspect official test oracles.")
    return s


def extract_diff_py_paths(diff_text: str) -> list[str]:
    paths: list[str] = []
    for ln in (diff_text or "").splitlines():
        p = ln[6:].split("\t", 1)[0].strip() if ln.startswith("+++ b/") else (m.group(1).strip() if ln.startswith("diff --git ") and (m := re.search(r"\sb/(\S+)", ln)) else "")
        if p.endswith(".py") and p not in paths:
            paths.append(p)
    return paths


def classify_rollout_quadrant(comp_ut_passed: bool, oracle_passed: bool) -> str:
    if comp_ut_passed and oracle_passed:
        return "TP_CORRECT"
    if not comp_ut_passed and not oracle_passed:
        return "TN_CAUGHT"
    return "FP_BRITTLE_REJECTION" if oracle_passed else "FN_ESCAPED_DEFECT"


def compute_round_verifier_metrics(audited_rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"TP_CORRECT": 0, "TN_CAUGHT": 0, "FP_BRITTLE_REJECTION": 0, "FN_ESCAPED_DEFECT": 0}
    for r in audited_rollouts:
        if (q := str(r.get("quadrant") or "")) in counts:
            counts[q] += 1
    tp, tn, fp, fn = counts["TP_CORRECT"], counts["TN_CAUGHT"], counts["FP_BRITTLE_REJECTION"], counts["FN_ESCAPED_DEFECT"]
    vt, bt = tp + fp, tn + fn
    return {
        "counts": counts,
        "total_rollouts": len(audited_rollouts),
        "valid_rollouts": vt,
        "buggy_rollouts": bt,
        "false_rejection_rate": round(fp / vt, 4) if vt else 0.0,
        "escape_rate": round(fn / bt, 4) if bt else 0.0,
        "verifier_accuracy": round((tp + tn) / max(1, len(audited_rollouts)), 4),
    }


def _recompute_regraded_reward(rollout: dict[str, Any], re_passed: bool, re_rate: float) -> tuple[float, float, str]:
    """Recompute `(behavioral_penalty, shaped_reward, trajectory_quality)` matching `trajectory_telemetry` (fixes D-05)."""
    bm = rollout.get("behavioral_metrics") or {}
    if any(k in bm for k in ("invalid_tool_calls", "repeated_actions", "broad_scans", "protected_path_attempts", "long_no_edit_spin")):
        inv, rep, brd, prt, spin = int(bm.get("invalid_tool_calls") or 0), int(bm.get("repeated_actions") or 0), int(bm.get("broad_scans") or 0), int(bm.get("protected_path_attempts") or 0), bool(bm.get("long_no_edit_spin", False))
        raw_pen = 0.04 * inv + 0.05 * rep + 0.03 * brd + 0.15 * prt + (0.08 if spin else 0.0)
        is_degen = prt > 0 or inv >= 5 or rep >= 4 or brd >= 5 or spin or raw_pen >= 0.30
    else:
        raw_pen = max(0.0, safe_float(rollout.get("behavioral_penalty"), 0.0))
        is_degen = str(rollout.get("trajectory_quality") or "") == "degenerate" or raw_pen >= 0.30
    if re_passed:
        pen = round(min(max(raw_pen, 0.32) if is_degen else raw_pen, REWARD_BOUNDS["pass_penalty_cap"]), 4)
        rew = round(1.0 - pen, 4)
    else:
        pen = round(min(raw_pen, REWARD_BOUNDS["fail_penalty_cap"]), 4)
        rew = round(max(REWARD_BOUNDS["fail_floor"], max(0.0, min(1.0, safe_float(re_rate, 0.0))) * REWARD_BOUNDS["fail_ceiling"] - pen), 4)
    return pen, rew, ("degenerate" if is_degen else ("noisy" if pen >= 0.12 else "high"))


_ORACLE_BOOT = r'''
import json, os, subprocess, sys, xml.etree.ElementTree as ET
from pathlib import Path
cfg = json.load(sys.stdin); root = Path("/tmp/oracle_repo"); root.mkdir(parents=True, exist_ok=True)
subprocess.run(["cp", "-a", "/base_repo/.", str(root)], check=True); os.chdir(root)
for a in (["init", "-q"], ["add", "-f", "."], ["-c", "user.name=Oracle", "-c", "user.email=o@local", "commit", "--allow-empty", "-qm", "base"]): subprocess.run(["git", *a], check=True)
_STD = getattr(sys, "stdlib_module_names", set()) | {"types", "typing", "io", "re", "json", "os", "sys", "pytest", "pluggy"}
pp = [str(p) for rel in (cfg.get("pythonpath_rel") or ["src", "lib", "."]) if (p := (root if rel in ("", ".") else root / rel)).exists()]
for tf in cfg["test_targets"]:
    par = (root / tf).parent
    if par.exists() and str(par) not in pp and par.name not in _STD and not any((c.stem if c.is_file() else c.name) in _STD for c in par.iterdir() if (c.is_file() and c.suffix == ".py") or (c.is_dir() and (c / "__init__.py").exists())): pp.append(str(par))
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp)); os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
def _apply(d): return not d.strip() or subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=(d.rstrip("\n") + "\n").encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
py, to_s, safe_f, out = cfg.get("python_bin") or sys.executable, int(cfg.get("timeout_sec", 90)), cfg.get("safe_flags") or [], {}
for name, ptxt in cfg["patches"].items():
    subprocess.run(["git", "reset", "--hard", "HEAD"], check=True, stdout=subprocess.DEVNULL); subprocess.run(["git", "clean", "-fd"], check=True, stdout=subprocess.DEVNULL)
    if not (_apply(cfg["orig_test_patch"]) and _apply(ptxt)): out[name] = {"applied": False, "passed": False, "rc": -1, "passed_count": 0, "total_count": 0, "failed_tests": ["APPLY_FAILED"]}; continue
    xml_p = Path(f"/tmp/oracle_{name}.xml")
    if xml_p.exists(): xml_p.unlink()
    try:
        pr = subprocess.run([py, "-m", "pytest", *safe_f, "-q", "--tb=short", f"--junitxml={xml_p}", *[t for t in cfg["test_targets"] if (root / t).exists()]], timeout=to_s, capture_output=True, text=True)
        rc, tail = pr.returncode, ((pr.stdout or "") + "\n" + (pr.stderr or ""))[-2400:]
    except subprocess.TimeoutExpired: rc, tail = 124, f"TIMEOUT after {to_s}s"
    pc = tc_n = 0; failed = []
    if xml_p.is_file():
        try:
            for tc in ET.parse(str(xml_p)).iter("testcase"):
                tc_n += 1
                tn = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}"
                if (
                    tc.find("failure") is not None
                    or tc.find("error") is not None
                    or tc.find("skipped") is not None
                ):
                    failed.append(tn)
                else:
                    pc += 1
        except Exception:
            failed.append("XML_PARSE_ERROR")
    out[name] = {
        "applied": True,
        "passed": (rc == 0 and tc_n > 0 and pc == tc_n and not failed),
        "rc": rc,
        "passed_count": pc,
        "total_count": tc_n,
        "failed_tests": failed[:25],
        "tail": tail,
    }
print(json.dumps(out))
'''


def evaluate_rollouts_against_oracle_in_docker(
    task_dir: Path,
    rollout_patches: dict[str, str],
    *,
    split: str = "train_build",
    timeout_sec: int = 90,
) -> dict[str, dict[str, Any]]:
    """Run `solution/orig_test.patch` inside `--network none` Docker against each rollout patch."""
    require_train_build_split(split)
    task_dir = Path(task_dir).resolve()
    manifest = validate_task_manifest(json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8")))
    orig_test_patch = (task_dir / "solution" / "orig_test.patch").read_text(encoding="utf-8")
    if not (targets := extract_diff_py_paths(orig_test_patch)):
        raise ValueError("solution/orig_test.patch contains no Python test files")
    patches = {"golden": (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8"), **rollout_patches}
    return run_python_in_container(
        manifest["runner_image"],
        script=_ORACLE_BOOT,
        payload={
            "orig_test_patch": orig_test_patch,
            "test_targets": targets,
            "patches": patches,
            "timeout_sec": timeout_sec,
            "python_bin": CONTAINER_PYTHON_BIN,
            "pythonpath_rel": normalize_pythonpath_rel(manifest.get("pythonpath_rel")),
            "safe_flags": list(PYTEST_SAFE_FLAGS),
        },
        timeout_sec=90 + len(patches) * timeout_sec,
        name_prefix="coevo-oracle",
        python_bin=CONTAINER_PYTHON_BIN,
        mounts=[f"{(task_dir / 'workspace' / 'repo').resolve()}:/base_repo:ro"],
        pull_never=True,
    )


def audit_rollouts_against_oracle(
    rollouts: list[dict[str, Any]],
    oracle_results: dict[str, dict[str, Any]],
    *,
    split: str = "train_build",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require_train_build_split(split)
    audited = [{
        **r,
        "oracle_passed": (ok := bool((o := oracle_results.get(str(r["rollout_id"])) or {}).get("passed"))),
        "oracle_failed_tests": list(o.get("failed_tests") or []),
        "oracle_tail": str(o.get("tail") or ""),
        "quadrant": classify_rollout_quadrant(bool(r.get("comp_ut_passed")), ok),
    } for r in rollouts]
    return audited, compute_round_verifier_metrics(audited)


def prune_brittle_tests(
    audited_rollouts: list[dict[str, Any]],
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    audit: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[int]], dict[str, list[int]], list[str]]:
    brittle = {str(t).split("::", 1)[-1].strip() for r in audited_rollouts if r.get("quadrant") == "FP_BRITTLE_REJECTION" for t in (r.get("comp_ut_failed_tests") or []) if str(t).split("::", 1)[-1].strip()}
    pruned = sorted(t for t in brittle if t in rows_func or t in rows_reg or t in audit)
    for t in pruned:
        if t in audit:
            audit[t]["reason"] = "pruned_brittle_false_rejection"
    return {t: list(v) for t, v in rows_func.items() if t not in brittle}, {t: list(v) for t, v in rows_reg.items() if t not in brittle}, pruned


def _extract_self_contained_tests(raw: str, skip_names: set[str] | None = None) -> list[tuple[str, str]]:
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return []
    lines = raw.splitlines()
    indented = ["    " + il for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for il in lines[n.lineno - 1 : getattr(
        n,
        "end_lineno",
        n.lineno,
    )]]
    out: list[tuple[str, str]] = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_") and (not skip_names or n.name not in skip_names):
            fl = lines[n.lineno - 1 : getattr(n, "end_lineno", n.lineno)]
            fn_code = (fl[0] + "\n" + "\n".join(indented) + "\n" + "\n".join(fl[1:]) + "\n") if indented else ("\n".join(fl) + "\n")
            try:
                ast.parse(fn_code)
                out.append((n.name, fn_code))
            except SyntaxError:
                continue
    return out


def synthesize_targeted_gap_test(
    *,
    instruction_md: str,
    escaped_rollout: dict[str, Any],
    existing_test_names: list[str],
    target_layer: str,
    round_idx: int,
    idx: int,
    ask_fn,
    example_tests_code: str = "",
    reproduce_py: str = "",
    retry_feedback: str = "",
) -> list[tuple[str, str]]:
    if ask_fn is None:
        return []
    sys_prompt = (
        "You are an expert verification engineer hardening a Python pytest suite on a train/build split. "
        "A defective candidate patch escaped the current test suite (100% pass) but failed independent "
        "behavioral checks. Write 2 to 4 completely SELF-CONTAINED pytest functions (ALL imports MUST be "
        "placed inside each `def test_...():` function body; ZERO top-level imports or fixtures) whose names "
        f"start with `test_coevo_r{round_idx}_{idx}_`. Cover EVERY distinct failure mode in `escaped_oracle_failed_tests` "
        "(one concise test function per distinct edge case). Match the exact public-API import style from "
        "`example_suite_tests` and `reproduce_py`. Test ONLY public observable behavior (never private "
        "`_helpers` or mock call counts) so the correct implementation PASSES and the escaped defective "
        "patch FAILS. Return ONLY raw Python code."
    )
    payload = {
        "target_layer": target_layer, "task_brief": instruction_md[:1200], "reproduce_py": reproduce_py[:1200],
        "example_suite_tests": example_tests_code[:2200], "escaped_oracle_failed_tests": list(escaped_rollout.get("oracle_failed_tests") or [])[:12],
        "escaped_oracle_failure_tail": str(escaped_rollout.get("oracle_tail") or "")[-2200:],
        "escaped_candidate_patch_preview": str(escaped_rollout.get("patch") or "")[:2400], "avoid_duplicate_names": existing_test_names[:20],
        **({"previous_attempt_feedback": retry_feedback[:1200]} if retry_feedback else {}),
    }
    raw = re.sub(
        r"^```(?:python|py)?\s*|\s*```$",
        "",
        str(ask_fn(sys_prompt, json.dumps(payload, ensure_ascii=False)) or "").strip(),
    ).strip()
    return _extract_self_contained_tests(raw)[:5]


def extract_test_functions_map(paths: list[Path], *, comput_cache_dir: Path | None = None) -> dict[str, str]:
    code_map: dict[str, str] = {}
    if comput_cache_dir and Path(comput_cache_dir).is_dir():
        for g in ("single", "pair", "reg"):
            if (raw_p := Path(comput_cache_dir) / f"raw_{g}.py").is_file():
                try:
                    code_map.update(parse_group(raw_p.read_text(encoding="utf-8", errors="ignore"), g, {}))
                except Exception:
                    pass
    for p in paths:
        if p and Path(p).is_file():
            for nm, src in _extract_self_contained_tests(Path(p).read_text(encoding="utf-8", errors="ignore"), skip_names=set(code_map)):
                code_map[nm] = src
    return code_map


def assemble_evolved_suite(chosen_tests: list[str], code_map: dict[str, str]) -> str:
    chunks = [code_map[t].rstrip() + "\n" for t in chosen_tests if t in code_map]
    return "\n\n".join(chunks) + ("\n" if chunks else "")


def evaluate_suite_on_patches_in_docker(
    task_dir: Path,
    suite_code: str,
    patches: dict[str, str],
    *,
    timeout_sec: int = 90,
) -> dict[str, dict[str, Any]]:
    """Evaluate a standalone pytest suite across `patches` via `WarmDockerPool` (auto cold fallback)."""
    task_dir = Path(task_dir).resolve()
    manifest = validate_task_manifest(json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8")))
    base_repo = (task_dir / "workspace" / "repo").resolve()
    if (ap := _ACTIVE_WARM_POOL.get()) is not None and ap.image == manifest["runner_image"] and ap.base_repo == base_repo:
        return ap.evaluate_patches(suite_code, patches, timeout_sec=timeout_sec)
    with WarmDockerPool(
        manifest["runner_image"],
        base_repo,
        pythonpath_rel=manifest.get("pythonpath_rel"),
        python_bin=CONTAINER_PYTHON_BIN,
        pull_never=True,
    ) as pool:
        return pool.evaluate_patches(suite_code, patches, timeout_sec=timeout_sec)


def collect_augmented_branch_rows_in_docker(
    task_dir: Path,
    *,
    verified_specs: list[dict[str, Any]],
    verified_code: dict[str, str],
    func_cols: list[str],
    reg_cols: list[str],
    timeout_sec: int = 90,
) -> dict[str, list[int]]:
    if not (verified_specs and verified_code):
        return {}
    task_dir = Path(task_dir).resolve()
    man_p, gold_p, base_repo = task_dir / "version_manifest.json", task_dir / "solution" / "golden.patch", (task_dir / "workspace" / "repo").resolve()
    if not (man_p.is_file() and gold_p.is_file() and base_repo.is_dir()):
        return {}
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    runner_image = manifest.get("runner_image")
    gold_patch = gold_p.read_text(encoding="utf-8")
    mod_lines = parse_modified_py_lines(gold_patch)
    if not (runner_image and mod_lines):
        return {}
    fn_names = [s["name"] for s in verified_specs if str(s.get("layer") or "L2").upper() != "L3" and s["name"] in verified_code]
    rg_names = [s["name"] for s in verified_specs if str(s.get("layer") or "L2").upper() == "L3" and s["name"] in verified_code]
    suites = {k: "\n\n".join(verified_code[n].rstrip() + "\n" for n in ns) + "\n" for k, ns in (("func", fn_names), ("reg", rg_names)) if ns}
    if not suites:
        return {}
    boot = "import json,subprocess,sys\nfrom pathlib import Path\ncfg=json.load(sys.stdin);gs=Path('/tmp/coevo_git_src');gs.mkdir(parents=True,exist_ok=True);subprocess.run(['cp','-a','/base_repo/.',str(gs)],check=True)\nfor a in (['init','-q'],['add','-f','.'],['-c','user.name=B','-c','user.email=b@l','commit','--allow-empty','-qm','b']): subprocess.run(['git','-C',str(gs),*a],check=True)\ncfg['source'],cfg['base']=str(gs),subprocess.check_output(['git','-C',str(gs),'rev-parse','HEAD'],text=True).strip()\np=subprocess.run([sys.executable,'-c',cfg.pop('bcov_boot')],input=json.dumps(cfg),capture_output=True,text=True)\nif p.returncode!=0: sys.stderr.write(p.stderr or p.stdout);sys.exit(p.returncode)\nsys.stdout.write(p.stdout)\n"
    try:
        raw = run_python_in_container(
            runner_image,
            script=boot,
            payload={
                "bcov_boot": _BCOV_BOOT,
                "gold_patch": gold_patch,
                "mod_lines": mod_lines,
                "suites": suites,
                "timeout": timeout_sec,
                "per_test_timeout": PER_TEST_TIMEOUT_SEC,
                "pythonpath_rel": normalize_pythonpath_rel(manifest.get("pythonpath_rel")),
                "cmd": shlex.join([CONTAINER_PYTHON_BIN, "-m", "pytest", *PYTEST_SAFE_FLAGS]),
            },
            timeout_sec=120 + len(suites) * timeout_sec,
            name_prefix="coevo-bcov",
            python_bin=CONTAINER_PYTHON_BIN,
            mounts=[f"{base_repo}:/base_repo:ro"],
            pull_never=True,
        )
        if not raw.get("applied"):
            return {}
    except Exception:
        return {}
    ch_data, mod_fn_lines, out = raw.get("channels") or {}, raw.get("modified_func_lines") or {}, {}
    if fn_names and func_cols:
        out.update(align_arcs_to_existing_columns(
            (ch_data.get("func") or {}).get("arcs") or {},
            func_cols,
            channel="func",
            mod_lines=mod_lines,
            modified_func_lines=mod_fn_lines,
        ))
    if rg_names and reg_cols:
        out.update(align_arcs_to_existing_columns((ch_data.get("reg") or {}).get("arcs") or {}, reg_cols, channel="reg"))
    return out


def auto_augment_escaped_defects_in_docker(
    task_dir: Path,
    *,
    audited_rollouts: list[dict[str, Any]],
    instruction_md: str,
    existing_code_map: dict[str, str],
    round_idx: int,
    ask_fn,
    max_escaped: int = 3,
    split: str = "train_build",
    func_cols: list[str] | None = None,
    reg_cols: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    require_train_build_split(split)
    escaped = [r for r in audited_rollouts if r.get("quadrant") == "FN_ESCAPED_DEFECT"][:max_escaped]
    if not escaped or ask_fn is None:
        return [], {}
    golden_patch = (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8")
    repro_py = (task_dir / "reproduce_issue.py").read_text(encoding="utf-8", errors="ignore") if (task_dir / "reproduce_issue.py").is_file() else ""
    ex_code = "\n\n".join(list(existing_code_map.values())[:3])
    valid_rs = {str(r["rollout_id"]): str(r.get("patch") or "") for r in audited_rollouts if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()}
    v_specs: list[dict[str, Any]] = []
    v_code: dict[str, str] = {}
    fb = ""
    for att in range(2):
        cands: dict[str, tuple[str, str]] = {}
        for idx, er in enumerate(escaped, 1):
            for nm, cd in synthesize_targeted_gap_test(
                instruction_md=instruction_md,
                escaped_rollout=er,
                existing_test_names=[*existing_code_map, *v_code, *cands],
                target_layer="L2",
                round_idx=round_idx,
                idx=idx + att * 10,
                ask_fn=ask_fn,
                example_tests_code=ex_code,
                reproduce_py=repro_py,
                retry_feedback=fb,
            ):
                if nm not in existing_code_map and nm not in v_code and nm not in cands:
                    cands[nm] = (cd, str(er["rollout_id"]))
        if not cands:
            fb = "Previous output did not parse into valid self-contained `def test_...():` functions."
            continue
        ev = evaluate_suite_on_patches_in_docker(
            task_dir,
            "\n\n".join(c.rstrip() + "\n" for c, _ in cands.values()) + "\n",
            {
                "nop": "",
                "golden": golden_patch,
                **{f"esc:{er['rollout_id']}": str(er.get("patch") or "") for er in escaped},
                **{f"val:{v}": vp for v, vp in valid_rs.items()},
            },
        )
        gt, nt, notes = (ev.get("golden") or {}).get("tests") or {}, (ev.get("nop") or {}).get("tests") or {}, []
        for nm, (cd, srid) in cands.items():
            if gt.get(nm) != "PASS":
                notes.append(f"{nm}: golden={gt.get(nm)}")
                continue
            if (bv := [v for v in valid_rs if ((ev.get(f"val:{v}") or {}).get("tests") or {}).get(nm) != "PASS"]):
                notes.append(f"{nm}: falsely_failed_valid={bv}")
                continue
            if not (caught := [str(er["rollout_id"]) for er in escaped if ((ev.get(f"esc:{er['rollout_id']}") or {}).get("tests") or {}).get(nm) == "FAIL"]):
                notes.append(f"{nm}: did_not_fail_on_escaped_patch")
                continue
            if (nst := nt.get(nm)) not in ("PASS", "FAIL"):
                notes.append(f"{nm}: nop={nst}")
                continue
            v_specs.append({
                "name": nm,
                "layer": "L2" if nst == "FAIL" else "L3",
                "nop_status": nst,
                "golden_status": "PASS",
                "source_escaped_rollout": srid,
                "catches_rollouts": caught,
            })
            v_code[nm] = cd
        if v_specs:
            break
        gtail = str((ev.get("golden") or {}).get("tail") or "")[-600:]
        fb = "; ".join(notes[:6]) + (f"\ngolden_tail:\n{gtail}" if gtail else "")
    if v_specs and (func_cols or reg_cols):
        aug_rows = collect_augmented_branch_rows_in_docker(
            task_dir,
            verified_specs=v_specs,
            verified_code=v_code,
            func_cols=list(func_cols or []),
            reg_cols=list(reg_cols or []),
        )
        for spec in v_specs:
            if spec["name"] in aug_rows:
                spec["branch_row"] = aug_rows[spec["name"]]
    return v_specs, v_code


def evolve_verifier_pool_one_round(
    *,
    profile: ExperienceProfile,
    audited_rollouts: list[dict[str, Any]],
    rows_func: dict[str, list[int]],
    rows_reg: dict[str, list[int]],
    func_cols: list[str],
    reg_cols: list[str],
    audit: dict[str, dict[str, Any]],
    round_idx: int,
    augmented_tests: list[dict[str, Any]] | None = None,
    split: str = "train_build",
) -> dict[str, Any]:
    require_train_build_split(split)
    next_audit = {k: dict(v) for k, v in audit.items()}
    next_func, next_reg, pruned_brittle = prune_brittle_tests(audited_rollouts, rows_func, rows_reg, next_audit)
    next_fc, next_rc, added, aug_list = list(func_cols), list(reg_cols), [], list(augmented_tests or [])
    for item in aug_list:
        tn, layer = str(item["name"]), str(item.get("layer") or "L2").upper()
        grp = "reg" if layer == "L3" else "pair"
        tr, tc = (next_reg, next_rc) if grp == "reg" else (next_func, next_fc)
        tr[tn] = (list(item.get("branch_row") or []) + [0] * len(tc))[: len(tc)]
        next_audit[tn] = {
            "group": grp,
            "layer": layer,
            "added_in_round": round_idx,
            "source_escaped_rollout": item.get("source_escaped_rollout"),
            "reason": "augmented_gap_fill",
            "kills": [],
        }
        added.append(tn)
    hybrid_cols: list[str] = []
    for r in audited_rollouts:
        if r.get("quadrant") not in ("FN_ESCAPED_DEFECT", "TN_CAUGHT"):
            continue
        rid = str(r["rollout_id"])
        cid = f"rollout_fail:{rid}"
        fset = {str(t).split("::", 1)[-1].strip() for t in (r.get("comp_ut_failed_tests") or [])} | {str(it["name"]) for it in aug_list if rid in (it.get("catches_rollouts") or [])}
        for r_ch, c_ch in ((next_func, next_fc), (next_reg, next_rc)):
            if any(t in fset for t in r_ch):
                if cid not in c_ch:
                    c_ch.append(cid)
                    if cid not in hybrid_cols:
                        hybrid_cols.append(cid)
                    for t in r_ch:
                        r_ch[t].append(1 if t in fset else 0)
                else:
                    ci = c_ch.index(cid)
                    for t in r_ch:
                        if t in fset:
                            r_ch[t][ci] = 1
    chosen, trace = select_branchcov_reset(
        profile,
        next_func,
        next_reg,
        next_fc,
        next_audit,
        reg_cols=next_rc,
        eval_gate_fn=evaluate_trap_diversity_gate,
    )
    for t in chosen:
        if t in next_audit:
            next_audit[t]["reason"] = "selected"
    return {
        "round_idx": round_idx,
        "chosen_tests": chosen,
        "selection_trace": trace,
        "pruned_brittle_tests": pruned_brittle,
        "augmented_tests": added,
        "hybrid_rollout_cols_added": hybrid_cols,
        "rows_func": next_func,
        "rows_reg": next_reg,
        "func_cols": next_fc,
        "reg_cols": next_rc,
        "audit": next_audit,
    }


def _summarize_counterfactual_triplet(failed_rollout: dict[str, Any], valid_patch: str, primary_layer: str) -> dict[str, Any]:
    fp = str(failed_rollout.get("patch") or "")
    ff, vf = extract_diff_py_paths(fp), extract_diff_py_paths(valid_patch)
    def _st(d: str) -> tuple[int, int, int]:
        add = [ln[1:] for ln in d.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        j = "\n".join(add)
        return len(add), len(re.findall(r"\bis\s+None\b|\bis\s+not\s+None\b|\blen\(", j)), len(re.findall(r"\bisinstance\s*\(|\bissubclass\s*\(", j))
    fa, fn_, ft = _st(fp)
    va, vn_, vt = _st(valid_patch)
    sigs = []
    if len(vf) > len(ff) and len(vf) >= 2:
        sigs.append("under_scoped_file_coverage")
    if vn_ > fn_:
        sigs.append("missing_null_or_empty_boundary_guard")
    if vt > ft:
        sigs.append("missing_type_dispatch_symmetry")
    if primary_layer == "L3":
        sigs.append("sibling_interface_regression")
    elif primary_layer == "L2":
        sigs.append("compositional_edge_case_missed")
    if failed_rollout.get("quadrant") == "FN_ESCAPED_DEFECT" or failed_rollout.get("previously_escaped"):
        sigs.append("surface_fix_passed_weak_checks_failed_oracle")
    tail = str(failed_rollout.get("oracle_tail") or "")
    errs = sorted(set(re.findall(
        r"\b(?:AssertionError|TypeError|ValueError|KeyError|AttributeError|IndexError|RuntimeError|RecursionError|TimeoutError)\b",
        tail,
    )))[:4]
    return {
        "failed_layer": primary_layer,
        "quadrant": str(failed_rollout.get("quadrant") or ""),
        "failed_files_count": len(ff),
        "valid_files_count": len(vf),
        "failed_added_lines": fa,
        "valid_added_lines": va,
        "contrast_signals": sigs or ["incomplete_root_cause_fix"],
        "observed_error_classes": errs,
        "deidentified_failure_symptom": deidentify_issue_text(tail[-1200:], max_chars=240),
    }


_LAYER_DEFAULTS = {
    "L1": ("只修补复现脚本表面现象而未处理核心调用链根因", "核心功能契约在主流程输入下未满足", "先追踪完整调用链与状态入口，确认根因逻辑而非特判单条输入"),
    "L2": ("主路径通过但遗漏边界类型、空值、单元素或组合输入契约", "局部组合边界与类型不变式被破坏", "修复后针对空集合、单元素、嵌套类型与等价写法组合做对称核查"),
    "L3": ("修改共享工具或状态逻辑时无意破坏相邻兄弟接口既有行为", "周边未改动公开接口出现回归", "改动共享函数前先列出所有兄弟调用方，验证既有默认行为保持幂等与兼容"),
}

_LAYER_DEFAULTS_EN = {
    "L1": (
        "Patching only the surface symptom in the reproducer without addressing the underlying call-chain root cause",
        "Primary behavioral contract fails on core workflow inputs",
        "Trace the full call chain and state entry points before editing instead of special-casing one input",
    ),
    "L2": (
        "Fixing the happy path while missing empty, null, singleton, or compositional boundary contracts",
        "Compositional boundary and type invariants are violated",
        "Check empty collections, null values, singleton inputs, nested types, and equivalent call combinations symmetrically",
    ),
    "L3": (
        "Modifying shared utilities or state transitions in a way that breaks sibling public interfaces",
        "Unchanged neighboring public interfaces regressed",
        "Inspect all sibling callers before changing shared helpers and verify existing defaults remain compatible and idempotent",
    ),
}

_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _norm_fp_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


def _norm_fp_patch(patch: Any) -> str:
    return str(patch or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def experience_rule_fingerprint(rec: dict[str, Any]) -> str:
    """Deterministic content fingerprint for an experience rule (round/rollout-agnostic)."""
    if not isinstance(rec, dict):
        return ""
    layer = str(rec.get("layer") or "").strip().upper()
    anti = _norm_fp_text(rec.get("anti_pattern"))
    viol = _norm_fp_text(rec.get("violated_contract"))
    guard = _norm_fp_text(rec.get("guardrail_check"))
    if not (anti or viol or guard):
        return ""
    payload = json.dumps([layer, anti, viol, guard], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def hard_negative_pair_fingerprint(rec: dict[str, Any]) -> str:
    """Deterministic content fingerprint for a hard-negative preference pair (round/rollout-agnostic)."""
    if not isinstance(rec, dict):
        return ""
    chosen = _norm_fp_patch(rec.get("chosen_patch") or rec.get("chosen"))
    rejected = _norm_fp_patch(rec.get("rejected_patch") or rec.get("rejected"))
    if not (chosen and rejected):
        return ""
    task_id = str(rec.get("task_id") or "").strip()
    prompt = _norm_fp_text(rec.get("instruction") or rec.get("prompt"))
    payload = json.dumps([task_id, prompt, chosen, rejected], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def distill_counterfactual_experience(
    *,
    task_id: str,
    round_idx: int,
    audited_rollouts: list[dict[str, Any]],
    audit: dict[str, dict[str, Any]],
    instruction_md: str = "",
    golden_patch: str = "",
    ask_fn=None,
    lang: str | None = None,
) -> list[dict[str, Any]]:
    eff_lang = normalize_prompt_lang(lang)
    valid_rs = [
        r
        for r in audited_rollouts
        if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()
    ]
    ref_valid = str(valid_rs[0]["patch"]) if valid_rs else (golden_patch or "")
    rules: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    for r in audited_rollouts:
        if r.get("quadrant") not in ("TN_CAUGHT", "FN_ESCAPED_DEFECT"):
            continue
        ftests = list(r.get("comp_ut_failed_tests") or [])
        layers = (
            list(
                dict.fromkeys(
                    GROUP_TO_LAYER.get(
                        str((audit.get(str(t).split("::", 1)[-1].strip()) or {}).get("group") or "single"),
                        "L1",
                    )
                    for t in ftests
                )
            )
            or ["L1"]
        )
        primary = "L3" if "L3" in layers else ("L2" if "L2" in layers else "L1")
        triplet = _summarize_counterfactual_triplet(r, ref_valid, primary)
        rule_obj = None
        if ask_fn is not None:
            if eff_lang == "en":
                sys_p = (
                    "Given a de-identified software bugfix counterfactual triplet (task brief, structural contrast between failed patch and valid patch, failure layer L1/L2/L3, and de-identified failure symptom), "
                    'distill ONE concrete, general, repo-agnostic engineering avoidance rule in pure English JSON with exact keys: {"anti_pattern": str, "violated_contract": str, "guardrail_check": str, "domain_tags": [str]}. '
                    "STRICTLY FORBID raw diffs, file paths, or repo-specific class/function/variable identifiers."
                )
            else:
                sys_p = (
                    "Given a de-identified software bugfix counterfactual triplet (task brief, structural contrast between failed patch and valid patch, failure layer L1/L2/L3, and de-identified failure symptom), "
                    'distill ONE concrete, general, repo-agnostic engineering avoidance rule in pure Chinese JSON with exact keys: {"anti_pattern": str, "violated_contract": str, "guardrail_check": str, "domain_tags": [str]}. '
                    "STRICTLY FORBID raw diffs, file paths, or repo-specific English class/function/variable names."
                )
            usr_p = json.dumps(
                {
                    "layer": primary,
                    "task_brief": deidentify_issue_text(instruction_md, max_chars=300),
                    "n_failed_tests": len(ftests),
                    "quadrant": r.get("quadrant"),
                    "counterfactual_triplet": triplet,
                },
                ensure_ascii=False,
            )
            try:
                raw_resp = str(ask_fn(sys_p, usr_p) or "").strip()
                parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_resp).strip())
                if (
                    isinstance(parsed, dict)
                    and all(isinstance(parsed.get(k), str) and parsed[k].strip() for k in (
                        "anti_pattern",
                        "violated_contract",
                        "guardrail_check",
                    ))
                    and not has_code_identifiers(" ".join(parsed[k] for k in ("anti_pattern", "violated_contract", "guardrail_check")))
                ):
                    rule_obj = parsed
            except Exception:
                pass
        if rule_obj is None:
            if eff_lang == "en":
                anti_p, viol_c, guard_c = _LAYER_DEFAULTS_EN[primary]
                if "under_scoped_file_coverage" in triplet["contrast_signals"] and primary != "L3":
                    anti_p = "Applying a localized patch only in the entry module while missing symmetric cross-module call sites"
                    guard_c = "After fixing the entry point, trace the full call chain across sibling modules and keep state transitions consistent"
                elif "missing_null_or_empty_boundary_guard" in triplet["contrast_signals"]:
                    anti_p = "Fixing the main path while omitting boundary guards for null, empty, or default inputs"
                    guard_c = "Explicitly verify invariants for null values, empty containers, and default arguments across every edited branch"
            else:
                anti_p, viol_c, guard_c = _LAYER_DEFAULTS[primary]
                if "under_scoped_file_coverage" in triplet["contrast_signals"] and primary != "L3":
                    anti_p = "仅在入口单个模块局部修补而遗漏跨模块对称调用链"
                    guard_c = "完成入口修复后沿完整调用链逐层排查所有跨模块对称处理点并保持状态一致"
                elif "missing_null_or_empty_boundary_guard" in triplet["contrast_signals"]:
                    anti_p = "修复主路径时遗漏空值、空集合或默认缺省输入的边界守卫"
                    guard_c = "对新增或修改的分支显式核查空值、空容器与缺省参数下的行为不变式"
            rule_obj = {
                "anti_pattern": anti_p,
                "violated_contract": viol_c,
                "guardrail_check": guard_c,
                "domain_tags": [primary.lower(), *triplet["contrast_signals"][:2]],
            }
        rec = {
            "rule_id": f"exp_{task_id}_r{round_idx}_{r['rollout_id']}",
            "layer": primary,
            "lang": eff_lang,
            "source_task_id": task_id,
            "source_rollout_id": r["rollout_id"],
            "round_idx": round_idx,
            "anti_pattern": rule_obj["anti_pattern"],
            "violated_contract": rule_obj["violated_contract"],
            "guardrail_check": rule_obj["guardrail_check"],
            "domain_tags": list(rule_obj.get("domain_tags") or []),
            "contrast_signals": triplet["contrast_signals"],
            "created_at": utc_now(),
        }
        fp = experience_rule_fingerprint(rec)
        if fp:
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            rec["content_fingerprint"] = fp
        rules.append(rec)
    return rules


def format_experience_prompt_block(rules: list[dict[str, Any]], *, max_chars: int = 1800, lang: str | None = None) -> str:
    if lang is not None:
        eff_lang = normalize_prompt_lang(lang)
    else:
        rule_langs = {str(r.get("lang") or "").lower() for r in (rules or []) if isinstance(r, dict) and r.get("lang")}
        if rule_langs == {"en"}:
            eff_lang = "en"
        elif rule_langs == {"zh"}:
            eff_lang = "zh"
        else:
            joined = " ".join(f"{r.get('anti_pattern', '')} {r.get('guardrail_check', '')}" for r in (rules or []) if isinstance(r, dict))
            if joined.strip():
                eff_lang = "zh" if _HAS_CJK_RE.search(joined) else "en"
            else:
                eff_lang = normalize_prompt_lang(None)

    if eff_lang == "en":
        lines = ["## Cross-Task Engineering Checklist (distilled from prior failures, repo-agnostic)"]
    else:
        lines = ["## 跨任务工程自查清单（来自历史反事实蒸馏，通用原则非本题剧透）"]
    seen_fps: set[str] = set()
    kept_idx = 0
    for r in rules or []:
        if not isinstance(r, dict):
            continue
        anti = str(r.get("anti_pattern") or "").strip()
        guard = str(r.get("guardrail_check") or "").strip()
        layer = str(r.get("layer") or "L1").strip().upper()
        if anti and guard and "diff --git" not in f"{anti} {guard}" and not has_code_identifiers(f"{anti} {guard}"):
            fp = experience_rule_fingerprint(r)
            if fp and fp in seen_fps:
                continue
            if fp:
                seen_fps.add(fp)
            kept_idx += 1
            if eff_lang == "en":
                lines.append(f"{kept_idx}. [{layer}] Pitfall: {anti} | Check: {guard}")
            else:
                lines.append(f"{kept_idx}. [{layer}] 避坑：{anti}｜自查：{guard}")
    return "\n".join(lines)[:max_chars] if len(lines) > 1 else ""


def retrieve_experience_rules(bank_path: Path, query_text: str, *, top_k: int = 5) -> list[dict[str, Any]]:
    if not (bp := Path(bank_path)).is_file():
        return []
    q_tok, scored = set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}", (query_text or "").lower())), []
    for ln in bp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not (ln := ln.strip()):
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        txt = " ".join([str(rec.get(k) or "") for k in (
            "anti_pattern",
            "violated_contract",
            "guardrail_check",
        )] + [str(x) for x in (rec.get("domain_tags") or [])]).lower()
        scored.append((
            len(q_tok & set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}", txt))),
            2 if rec.get("layer") == "L3" else (1 if rec.get("layer") == "L2" else 0),
            rec,
        ))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    deduped: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    limit = max(0, int(top_k))
    for _, _, rec in scored:
        if len(deduped) >= limit:
            break
        fp = experience_rule_fingerprint(rec) or str(rec.get("content_fingerprint") or "").strip() or str(rec.get("rule_id") or "").strip()
        if fp and fp in seen_fps:
            continue
        if fp:
            seen_fps.add(fp)
        deduped.append(rec)
    return deduped


def export_hard_negative_pairs(
    *,
    task_id: str,
    repo: str,
    instruction_md: str,
    golden_patch: str,
    round_idx: int,
    audited_rollouts: list[dict[str, Any]],
    audit: dict[str, dict[str, Any]],
    newly_caught_escaped_ids: set[str] | None = None,
    issue_source: str = "github_independent_issue",
) -> list[dict[str, Any]]:
    """Layer-3 On-Policy Hard Negative Exporter enforcing `I6a` (`chosen != rejected`) & `I6b` (`chosen_reward > rejected_reward`)."""
    caught = newly_caught_escaped_ids or set()
    valid_rs = sorted(
        [r for r in audited_rollouts if r.get("quadrant") in ("TP_CORRECT", "FP_BRITTLE_REJECTION") and str(r.get("patch") or "").strip()],
        key=lambda r: (safe_float(r.get("behavioral_penalty"), 0.0), str(r.get("rollout_id") or "")),
    )
    clean_v = [r for r in valid_rs if str(r.get("trajectory_quality") or "high") != "degenerate"]
    best = clean_v[0] if clean_v else (valid_rs[0] if valid_rs else None)
    raw_chosen = str((best["patch"] if best else golden_patch) or "")
    chosen_patch = (raw_chosen.rstrip("\r\n") + "\n") if raw_chosen.strip() else ""
    chosen_rid = str(best.get("rollout_id") or "") if best else ""
    chosen_src = f"rollout:{chosen_rid}" if best else "golden_patch"
    chosen_rew = safe_float(
        best.get("shaped_reward"),
        1.0 - min(safe_float(best.get("behavioral_penalty"), 0.0), REWARD_BOUNDS["pass_penalty_cap"]),
    ) if best else 1.0
    sel_grp = {g: {t for t, a in audit.items() if a.get("group") == g and a.get("reason") == "selected"} for g in ("single", "pair", "reg")}
    pairs: list[dict[str, Any]] = []
    seen_fps: set[str] = set()

    def _mk(r: dict[str, Any], pid: str, ntype: str, flayer: str, ftests: list[str], rate_def: float, ptxt: str) -> dict[str, Any]:
        rec = {
            "pair_id": pid,
            "task_id": task_id,
            "repo": repo,
            "round_idx": round_idx,
            "issue_source": issue_source,
            "agent_driver": r.get("agent_driver"),
            "negative_type": ntype,
            "failed_layer": flayer,
            "failed_tests": ftests,
            "comp_ut_pass_rate": safe_float(r.get("comp_ut_pass_rate"), rate_def),
            "behavioral_penalty": safe_float(r.get("behavioral_penalty"), 0.0),
            "shaped_reward": r.get("shaped_reward"),
            "trajectory_quality": str(r.get("trajectory_quality") or "high"),
            "penalty_reasons": list((r.get("behavioral_metrics") or {}).get("penalty_reasons") or []),
            "instruction": instruction_md,
            "chosen_source": chosen_src,
            "chosen_patch": chosen_patch,
            "rejected_rollout_id": str(r["rollout_id"]),
            "rejected_patch": ptxt,
        }
        fp = hard_negative_pair_fingerprint(rec)
        if fp:
            rec["content_fingerprint"] = fp
        return rec

    def _append_unique(rec: dict[str, Any]) -> None:
        fp = str(rec.get("content_fingerprint") or "")
        if fp and fp in seen_fps:
            return
        if fp:
            seen_fps.add(fp)
        pairs.append(rec)

    for r in audited_rollouts:
        raw_ptxt = str(r.get("patch") or "")
        quad, ptxt, rid, s_rew = r.get("quadrant"), ((raw_ptxt.rstrip("\r\n") + "\n") if raw_ptxt.strip() else ""), str(r["rollout_id"]), r.get("shaped_reward")
        if not (ptxt and chosen_patch) or ptxt.strip() == chosen_patch.strip() or (chosen_rid and rid == chosen_rid) or f"rollout:{rid}" == chosen_src:
            continue
        if quad in ("TP_CORRECT", "FP_BRITTLE_REJECTION"):
            if str(r.get("trajectory_quality") or "high") == "degenerate" and (s_rew is None or safe_float(s_rew, 0.68) < chosen_rew):
                _append_unique(_mk(r, f"hn_{task_id}_r{round_idx}_{rid}_proc", "degenerate_process_negative", "process", [], 1.0, ptxt))
            continue
        if quad not in ("TN_CAUGHT", "FN_ESCAPED_DEFECT") or (s_rew is not None and safe_float(s_rew, 0.0) >= chosen_rew):
            continue
        fset = {str(t).split("::", 1)[-1].strip() for t in (r.get("comp_ut_failed_tests") or [])}
        l1f, l2f, l3f = bool(fset & sel_grp["single"]), bool(fset & sel_grp["pair"]), bool(fset & sel_grp["reg"])
        if quad == "FN_ESCAPED_DEFECT" or rid in caught:
            nt, fl = ("previously_escaped_newly_caught" if rid in caught else "escaped_reward_hack_negative"), ("L3" if l3f else ("L2" if l2f else ("L1" if l1f else "L2_or_L3")))
        elif not l1f and l3f:
            nt, fl = "L1_passed_L3_regressed", "L3"
        elif not l1f and l2f:
            nt, fl = "L1_passed_L2_boundary_missed", "L2"
        elif safe_float(r.get("comp_ut_pass_rate"), 0.0) >= 0.25:
            nt, fl = "partial_fix_hard_negative", "L1"
        else:
            continue
        _append_unique(_mk(r, f"hn_{task_id}_r{round_idx}_{rid}", nt, fl, sorted(fset), 0.0, ptxt))
    return pairs


def _append_jsonl(
    path: Path,
    records: list[dict[str, Any]],
    *,
    dedup_key: str | None = None,
    fingerprint_fn=None,
) -> int:
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    seen_keys: set[str] = set()
    seen_fps: set[str] = set()
    if (dedup_key or fingerprint_fn is not None) and path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if dedup_key and (v := obj.get(dedup_key)) is not None:
                kv = str(v).strip()
                if kv:
                    seen_keys.add(kv)
            if fingerprint_fn is not None:
                fp = str(fingerprint_fn(obj) or obj.get("content_fingerprint") or "").strip()
                if fp:
                    seen_fps.add(fp)
    written = 0
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            kv = str(rec.get(dedup_key) or "").strip() if dedup_key else ""
            fp = str(fingerprint_fn(rec) or rec.get("content_fingerprint") or "").strip() if fingerprint_fn is not None else ""
            if (kv and kv in seen_keys) or (fp and fp in seen_fps):
                continue
            if kv:
                seen_keys.add(kv)
            if fp:
                seen_fps.add(fp)
            out_rec = rec if (not fp or rec.get("content_fingerprint")) else {**rec, "content_fingerprint": fp}
            fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            written += 1
    return written


def regrade_rollouts_against_suite(
    task_dir: Path,
    suite_code: str,
    rollouts: list[dict[str, Any]],
    rollout_patches: dict[str, str],
    golden_patch: str,
    *,
    timeout_sec: int = 90,
) -> tuple[bool, list[dict[str, Any]]]:
    """Re-grade all rollouts + `golden` against `suite_code` and recompute shaped rewards (`D-05`)."""
    re_res = evaluate_suite_on_patches_in_docker(
        task_dir,
        suite_code,
        {"nop": "", "golden": golden_patch, **rollout_patches},
        timeout_sec=timeout_sec,
    )
    re_rollouts = []
    for r in rollouts:
        rr = re_res.get(str(r["rollout_id"])) or {}
        re_ok = bool(rr.get("passed", False))
        re_rate = round(int(rr.get("passed_count", 0)) / max(1, int(rr.get("total_count", 1))), 4)
        pen, rew, qual = _recompute_regraded_reward(r, re_ok, re_rate)
        re_rollouts.append({
            **r,
            "comp_ut_passed": re_ok,
            "comp_ut_pass_rate": re_rate,
            "comp_ut_failed_tests": list(rr.get("failed_tests") or []),
            "behavioral_penalty": pen,
            "shaped_reward": rew,
            "trajectory_quality": qual,
        })
    return bool((re_res.get("golden") or {}).get("passed", False)), re_rollouts


def run_coevolution_round(
    task_dir: Path,
    *,
    round_idx: int = 1,
    split: str = "train_build",
    profile: ExperienceProfile | None = None,
    oracle_results: dict[str, dict[str, Any]] | None = None,
    augmented_tests: list[dict[str, Any]] | None = None,
    auto_augment: bool = False,
    augment_ask_fn=None,
    regrade_in_docker: bool = False,
    apply_to_task: bool = False,
    experience_ask_fn=None,
    bank_dir: Path | None = None,
    seed_ablation_traps: bool = False,
) -> dict[str, Any]:
    """Run one full Verifier-Solver co-evolution round on a frozen task directory."""
    require_train_build_split(split)
    task_dir, prof = Path(task_dir).resolve(), profile or load_profile("general_tiered")
    manifest = json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8"))
    instr_md, golden_patch = (task_dir / "instruction.md").read_text(encoding="utf-8"), (task_dir / "solution" / "golden.patch").read_text(encoding="utf-8")
    repo_slug, issue_src = str(manifest.get("source_repository") or "").replace("https://github.com/", ""), str(manifest.get("issue_source") or "github_independent_issue")
    rollouts, rollout_patches = [], {}
    if (trials_root := task_dir / "model_trials").is_dir():
        for res_p in sorted(trials_root.glob("*/result.json")):
            res = validate_trial_result(json.loads(res_p.read_text(encoding="utf-8")))
            if res.get("infra_error"):
                continue
            rid = res_p.parent.name
            ptxt = (res_p.parent / "answer.patch").read_text(encoding="utf-8", errors="ignore") if (res_p.parent / "answer.patch").is_file() else ""
            rollout_patches[rid] = ptxt
            rollouts.append({
                "rollout_id": rid,
                "model_id": res.get("model_id"),
                "agent_driver": res.get("agent_driver"),
                "comp_ut_passed": bool(res.get("whole_task_score") == 1),
                "comp_ut_pass_rate": safe_float(res.get("ut_pass_rate"), 0.0),
                "comp_ut_failed_tests": list(res.get("failed_tests") or []),
                "behavioral_penalty": safe_float(res.get("behavioral_penalty"), 0.0),
                "shaped_reward": res.get("shaped_reward"),
                "trajectory_quality": res.get("trajectory_quality", "high"),
                "behavioral_metrics": res.get("behavioral_metrics") or {},
                "patch": ptxt,
            })

    if oracle_results is None:
        oracle_results = evaluate_rollouts_against_oracle_in_docker(task_dir, rollout_patches, split=split)
    prev_dir = task_dir / "coevolution" / f"round_{round_idx - 1}"
    active_suite_path = (prev_dir / "test_suite_evolved.py") if (round_idx > 1 and (prev_dir / "test_suite_evolved.py").is_file()) else (task_dir / "tests" / "test_suite.py")
    active_suite_code = active_suite_path.read_text(encoding="utf-8") if active_suite_path.is_file() else ""
    out_dir = task_dir / "coevolution" / f"round_{round_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    evolved_suite_path, bank_root = out_dir / "test_suite_evolved.py", Path(bank_dir) if bank_dir else (task_dir / "coevolution")

    def _mk_report(
        audited_rs,
        rm,
        *,
        converged,
        rolled_back,
        rb_reason,
        after_m,
        after_g,
        after_out,
        ev_path,
        applied,
        pruned,
        augs,
        hcols,
        chosen,
        r_rounds,
        n_exp,
        n_hn,
        seeded_traps=None,
    ):
        rep = {
            "task_id": manifest["task_id"],
            "round_idx": round_idx,
            "split": split,
            "generated_at": utc_now(),
            "converged": converged,
            "rolled_back": rolled_back,
            "rollback_reason": rb_reason,
            "oracle_golden_passed": bool((oracle_results.get("golden") or {}).get("passed", False)),
            "verifier_metrics": rm,
            "after_verifier_metrics": after_m,
            "after_golden_passed": after_g,
            "after_rollout_outcomes": after_out,
            "evolved_suite_path": ev_path,
            "applied_to_task": applied,
            "pruned_brittle_tests": pruned,
            "augmented_tests": augs,
            "hybrid_rollout_cols_added": hcols,
            "chosen_tests": chosen,
            "k_actual": len(chosen),
            "reset_rounds": r_rounds,
            "experience_rules_count": n_exp,
            "hard_negatives_count": n_hn,
            "seeded_ablation_traps": list(seeded_traps or []),
            "audited_rollouts": [{k: v for k, v in r.items() if k != "patch"} for r in audited_rs],
        }
        write_json(out_dir / "coevolution_report.json", rep)
        return rep

    need_docker = bool((regrade_in_docker or auto_augment) and manifest.get("runner_image") and (task_dir / "workspace" / "repo").is_dir())
    round_pool = WarmDockerPool(
        manifest["runner_image"],
        task_dir / "workspace" / "repo",
        pythonpath_rel=manifest.get("pythonpath_rel"),
        python_bin=CONTAINER_PYTHON_BIN,
        pull_never=True,
    ) if need_docker else None
    tok = _ACTIVE_WARM_POOL.set(round_pool) if round_pool is not None else None
    try:
        if active_suite_code.strip() and rollout_patches and (regrade_in_docker or (round_idx > 1 and auto_augment)):
            live_pre = evaluate_suite_on_patches_in_docker(task_dir, active_suite_code, rollout_patches)
            for r in rollouts:
                if (lr := live_pre.get(str(r["rollout_id"])) or {}).get("applied"):
                    r["comp_ut_passed"] = bool(lr.get("passed", False))
                    r["comp_ut_pass_rate"] = round(int(lr.get("passed_count", 0)) / max(1, int(lr.get("total_count", 1))), 4)
                    r["comp_ut_failed_tests"] = list(lr.get("failed_tests") or [])
        audited, round_metrics = audit_rollouts_against_oracle(rollouts, oracle_results, split=split)
        aug_pool_path = task_dir / "coevolution" / "augmented_pool.py"
        code_map = extract_test_functions_map(
            [
                active_suite_path,
                aug_pool_path,
                task_dir / "tests" / "test_suite.py",
                task_dir / "comput_run" / "structured_comp_matched.py",
            ],
            comput_cache_dir=task_dir / "comput_cache",
        )
        mat_data = json.loads(((prev_dir / "matrix.json") if (round_idx > 1 and (prev_dir / "matrix.json").is_file()) else (task_dir / "comput_run" / "matrix.json")).read_text(encoding="utf-8"))
        audit_data = json.loads(((prev_dir / "audit.json") if (round_idx > 1 and (prev_dir / "audit.json").is_file()) else (task_dir / "comput_run" / "audit.json")).read_text(encoding="utf-8"))
        n_fn, n_fp = round_metrics["counts"]["FN_ESCAPED_DEFECT"], round_metrics["counts"]["FP_BRITTLE_REJECTION"]

        if n_fn == 0 and n_fp == 0 and not augmented_tests and active_suite_code.strip():
            evolved_suite_path.write_text(active_suite_code, encoding="utf-8")
            write_json(out_dir / "matrix.json", mat_data)
            write_json(out_dir / "audit.json", audit_data)
            prev_trace = json.loads((prev_dir / "selection_trace.json").read_text(encoding="utf-8")) if (prev_dir / "selection_trace.json").is_file() else {"reset_rounds": 0}
            write_json(out_dir / "selection_trace.json", prev_trace)
            chosen_ex = [n.name for n in ast.parse(active_suite_code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]
            c_rules, c_hns = [], []
            n_exp_written = n_hn_written = 0
            if round_idx == 1 and any(r.get("quadrant") == "TN_CAUGHT" for r in audited):
                c_rules = distill_counterfactual_experience(
                    task_id=manifest["task_id"],
                    round_idx=round_idx,
                    audited_rollouts=audited,
                    audit=audit_data,
                    instruction_md=instr_md,
                    golden_patch=golden_patch,
                    ask_fn=experience_ask_fn,
                    lang=prof.params.get("prompt_lang"),
                )
                c_hns = export_hard_negative_pairs(
                    task_id=manifest["task_id"],
                    repo=repo_slug,
                    instruction_md=instr_md,
                    golden_patch=golden_patch,
                    round_idx=round_idx,
                    audited_rollouts=audited,
                    audit=audit_data,
                    issue_source=issue_src,
                )
                n_exp_written = _append_jsonl(
                    bank_root / "experience_bank.jsonl",
                    c_rules,
                    dedup_key="rule_id",
                    fingerprint_fn=experience_rule_fingerprint,
                )
                n_hn_written = _append_jsonl(
                    bank_root / "hard_negatives.jsonl",
                    c_hns,
                    dedup_key="pair_id",
                    fingerprint_fn=hard_negative_pair_fingerprint,
                )
            from reviewer_mill import export_rollouts_to_proof_artifacts, seed_ablation_traps as _seed_ablation_traps
            export_rollouts_to_proof_artifacts(task_dir, audited)
            seeded_traps = _seed_ablation_traps(task_dir) if seed_ablation_traps else []
            return _mk_report(
                audited,
                round_metrics,
                converged=True,
                rolled_back=False,
                rb_reason=None,
                after_m=round_metrics,
                after_g=True,
                after_out=[{k: x[k] for k in (
                    "rollout_id",
                    "quadrant",
                    "comp_ut_passed",
                    "comp_ut_pass_rate",
                    "comp_ut_failed_tests",
                )} for x in audited],
                ev_path=str(evolved_suite_path),
                applied=False,
                pruned=[],
                augs=[],
                hcols=[],
                chosen=chosen_ex,
                r_rounds=prev_trace.get("reset_rounds", 0),
                n_exp=n_exp_written,
                n_hn=n_hn_written,
                seeded_traps=seeded_traps,
            )

        eff_aug = list(augmented_tests or [])
        if auto_augment and n_fn > 0:
            ask_cb = augment_ask_fn
            if ask_cb is None:
                ep = resolve_role_endpoint("verifier_func", api_key=load_harness().load_sub2api_astra_key())
                ask_cb = lambda sp, up: call_llm_unified(
                    sp,
                    up,
                    base_url=ep["base_url"],
                    api_key=ep["api_key"],
                    model=ep["model"],
                    api_mode=ep["api_mode"],
                    bypass_proxy=ep["bypass_proxy"],
                    max_tokens=4096,
                    timeout=180,
                )[0]
            auto_specs, auto_code = auto_augment_escaped_defects_in_docker(
                task_dir,
                audited_rollouts=audited,
                instruction_md=instr_md,
                existing_code_map=code_map,
                round_idx=round_idx,
                ask_fn=ask_cb,
                split=split,
                func_cols=(mat_data.get("columns") or {}).get("func") or [],
                reg_cols=(mat_data.get("columns") or {}).get("reg") or [],
            )
            eff_aug.extend(auto_specs)
            code_map.update(auto_code)
            if auto_code:
                aug_pool_path.parent.mkdir(parents=True, exist_ok=True)
                ex_p = aug_pool_path.read_text(encoding="utf-8") if aug_pool_path.is_file() else ""
                if (add_c := [c.rstrip() + "\n" for nm, c in auto_code.items() if f"def {nm}(" not in ex_p]):
                    aug_pool_path.write_text((ex_p.rstrip() + "\n\n" if ex_p.strip() else "") + "\n\n".join(add_c) + "\n", encoding="utf-8")

        evolved = evolve_verifier_pool_one_round(
            profile=prof,
            audited_rollouts=audited,
            rows_func=(mat_data.get("rows") or {}).get("func") or {},
            rows_reg=(mat_data.get("rows") or {}).get("reg") or {},
            func_cols=(mat_data.get("columns") or {}).get("func") or [],
            reg_cols=(mat_data.get("columns") or {}).get("reg") or [],
            audit=audit_data,
            round_idx=round_idx,
            augmented_tests=eff_aug,
            split=split,
        )
        ev_code = assemble_evolved_suite(evolved["chosen_tests"], code_map)
        if ev_code.strip():
            evolved_suite_path.write_text(ev_code, encoding="utf-8")
        after_m = after_g = after_out = re_audited = rb_reason = None
        rolled_back = False
        if regrade_in_docker and ev_code.strip():
            after_g, re_rollouts = regrade_rollouts_against_suite(task_dir, ev_code, rollouts, rollout_patches, golden_patch)
            re_audited, after_m = audit_rollouts_against_oracle(re_rollouts, oracle_results, split=split)
            after_out = [{k: x[k] for k in (
                "rollout_id",
                "quadrant",
                "comp_ut_passed",
                "comp_ut_pass_rate",
                "comp_ut_failed_tests",
            )} for x in re_audited]
            if not after_g:
                rolled_back, rb_reason = True, "evolved_suite_failed_golden"
            elif after_m["false_rejection_rate"] > round_metrics["false_rejection_rate"]:
                rolled_back, rb_reason = True, f"false_rejection_regressed({round_metrics['false_rejection_rate']}->{after_m['false_rejection_rate']})"
            elif after_m["verifier_accuracy"] < round_metrics["verifier_accuracy"]:
                rolled_back, rb_reason = True, f"accuracy_regressed({round_metrics['verifier_accuracy']}->{after_m['verifier_accuracy']})"
            if rolled_back and active_suite_code.strip():
                evolved_suite_path.write_text(active_suite_code, encoding="utf-8")
                write_json(out_dir / "matrix.json", mat_data)
                write_json(out_dir / "audit.json", audit_data)
            elif apply_to_task and after_g:
                (task_dir / "tests" / "test_suite.py").write_text(ev_code, encoding="utf-8")

        newly_caught = {str(rid) for it in eff_aug for rid in (it.get("catches_rollouts") or [])}
        pre_esc = {str(r["rollout_id"]) for r in audited if r.get("quadrant") == "FN_ESCAPED_DEFECT"}
        distill_audit = audit_data if rolled_back else evolved["audit"]
        distill_rs = audited if rolled_back else ([{**r, "previously_escaped": str(r["rollout_id"]) in pre_esc} for r in re_audited] if re_audited is not None else [{
            **r,
            "comp_ut_failed_tests": sorted(set(list(r.get("comp_ut_failed_tests") or []) + [str(it["name"]) for it in eff_aug if str(r["rollout_id"]) in (it.get("catches_rollouts") or [])])),
            "previously_escaped": str(r["rollout_id"]) in pre_esc,
        } for r in audited])
        exp_rules = distill_counterfactual_experience(
            task_id=manifest["task_id"],
            round_idx=round_idx,
            audited_rollouts=distill_rs,
            audit=distill_audit,
            instruction_md=instr_md,
            golden_patch=golden_patch,
            ask_fn=experience_ask_fn,
            lang=prof.params.get("prompt_lang"),
        )
        hard_negs = export_hard_negative_pairs(
            task_id=manifest["task_id"],
            repo=repo_slug,
            instruction_md=instr_md,
            golden_patch=golden_patch,
            round_idx=round_idx,
            audited_rollouts=distill_rs,
            audit=distill_audit,
            newly_caught_escaped_ids=newly_caught,
            issue_source=issue_src,
        )
        if not rolled_back:
            write_json(
                out_dir / "matrix.json",
                {
                    "rows": {"func": evolved["rows_func"], "reg": evolved["rows_reg"]},
                    "columns": {"func": evolved["func_cols"], "reg": evolved["reg_cols"]},
                },
            )
            write_json(out_dir / "audit.json", evolved["audit"])
        write_json(out_dir / "selection_trace.json", evolved["selection_trace"])
        n_exp_written = _append_jsonl(
            bank_root / "experience_bank.jsonl",
            exp_rules,
            dedup_key="rule_id",
            fingerprint_fn=experience_rule_fingerprint,
        )
        n_hn_written = _append_jsonl(
            bank_root / "hard_negatives.jsonl",
            hard_negs,
            dedup_key="pair_id",
            fingerprint_fn=hard_negative_pair_fingerprint,
        )
        from reviewer_mill import export_rollouts_to_proof_artifacts, seed_ablation_traps as _seed_ablation_traps
        export_rollouts_to_proof_artifacts(task_dir, distill_rs)
        seeded_traps = _seed_ablation_traps(task_dir) if seed_ablation_traps else []
        return _mk_report(
            audited,
            round_metrics,
            converged=False,
            rolled_back=rolled_back,
            rb_reason=rb_reason,
            after_m=after_m,
            after_g=after_g,
            after_out=after_out,
            ev_path=str(evolved_suite_path) if ev_code.strip() else None,
            applied=bool(apply_to_task and after_g and not rolled_back),
            pruned=evolved["pruned_brittle_tests"],
            augs=evolved["augmented_tests"],
            hcols=evolved["hybrid_rollout_cols_added"],
            chosen=evolved["chosen_tests"],
            r_rounds=evolved["selection_trace"].get("reset_rounds", 0),
            n_exp=n_exp_written,
            n_hn=n_hn_written,
            seeded_traps=seeded_traps,
        )
    finally:
        if tok is not None:
            _ACTIVE_WARM_POOL.reset(tok)
        if round_pool is not None:
            round_pool.close()


def run_coevolution_loop(
    task_dir: Path,
    *,
    max_rounds: int = 3,
    split: str = "train_build",
    profile: ExperienceProfile | None = None,
    auto_augment: bool = False,
    regrade_in_docker: bool = False,
    apply_to_task: bool = False,
    oracle_results: dict[str, dict[str, Any]] | None = None,
    augment_ask_fn=None,
    experience_ask_fn=None,
    bank_dir: Path | None = None,
    seed_ablation_traps: bool = False,
) -> dict[str, Any]:
    require_train_build_split(split)
    rounds: list[dict[str, Any]] = []
    for r_idx in range(1, max(1, int(max_rounds)) + 1):
        rep = run_coevolution_round(
            task_dir,
            round_idx=r_idx,
            split=split,
            profile=profile,
            oracle_results=oracle_results,
            auto_augment=auto_augment,
            augment_ask_fn=augment_ask_fn,
            regrade_in_docker=regrade_in_docker,
            apply_to_task=apply_to_task,
            experience_ask_fn=experience_ask_fn,
            bank_dir=bank_dir,
            seed_ablation_traps=seed_ablation_traps,
        )
        rounds.append(rep)
        if rep.get("converged") or rep.get("rolled_back"):
            break
    first, last = (rounds[0] if rounds else {}), (rounds[-1] if rounds else {})
    summary = {
        "task_id": first.get("task_id"),
        "split": split,
        "rounds_executed": len(rounds),
        "converged": bool(last.get("converged")),
        "rolled_back": bool(last.get("rolled_back")),
        "initial_verifier_metrics": first.get("verifier_metrics"),
        "final_verifier_metrics": last.get("after_verifier_metrics") or last.get("verifier_metrics"),
        "total_pruned": sum(len(r.get("pruned_brittle_tests") or []) for r in rounds),
        "total_augmented": sum(len(r.get("augmented_tests") or []) for r in rounds),
        "total_experience_rules": sum(int(r.get("experience_rules_count") or 0) for r in rounds),
        "total_hard_negatives": sum(int(r.get("hard_negatives_count") or 0) for r in rounds),
        "seeded_ablation_traps": sorted({t for r in rounds for t in (r.get("seeded_ablation_traps") or [])}),
        "evolved_suite_path": last.get("evolved_suite_path"),
        "applied_to_task": any(bool(r.get("applied_to_task")) for r in rounds),
        "rounds": rounds,
    }
    write_json(Path(task_dir).resolve() / "coevolution" / "coevolution_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Verifier-Solver Co-Evolution Flywheel Round(s) on a frozen task.")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=0, help="If >0, run multi-round convergence loop 1..max_rounds")
    ap.add_argument("--split", choices=("train_build", "held_out_eval"), default="train_build")
    ap.add_argument("--profile", default="general_tiered")
    ap.add_argument("--prompt-lang", choices=("zh", "en"), default=None, help="Language for distilled experience rules (zh | en)")
    ap.add_argument(
        "--auto-augment",
        action="store_true",
        help="Synthesize & Docker-verify targeted gap tests for FN_ESCAPED_DEFECT rollouts",
    )
    ap.add_argument(
        "--regrade",
        action="store_true",
        help="Re-grade all rollouts + golden on evolved test suite in Docker for before/after metrics",
    )
    ap.add_argument(
        "--apply-to-task",
        action="store_true",
        help="Replace task tests/test_suite.py with evolved suite when golden passes 100%%",
    )
    ap.add_argument(
        "--seed-ablation-traps",
        action="store_true",
        help="When traps/ is empty, seed Stage 2 surface_partial and single_file_reverts patches for Mechanical Gate verification",
    )
    ap.add_argument("--bank-dir", default=None)
    a = ap.parse_args()
    prof = load_profile(a.profile, param_overrides={"prompt_lang": a.prompt_lang} if a.prompt_lang else None)
    do_regrade = bool(a.regrade or a.auto_augment or a.apply_to_task)
    bank = Path(a.bank_dir) if a.bank_dir else None
    if a.max_rounds > 0:
        s = run_coevolution_loop(
            Path(a.task_dir),
            max_rounds=a.max_rounds,
            split=a.split,
            profile=prof,
            auto_augment=a.auto_augment,
            regrade_in_docker=do_regrade,
            apply_to_task=a.apply_to_task,
            bank_dir=bank,
            seed_ablation_traps=a.seed_ablation_traps,
        )
        print(json.dumps({k: v for k, v in s.items() if k != "rounds"}, ensure_ascii=False, indent=2))
        return
    rep = run_coevolution_round(
        Path(a.task_dir),
        round_idx=a.round,
        split=a.split,
        profile=prof,
        auto_augment=a.auto_augment,
        regrade_in_docker=do_regrade,
        apply_to_task=a.apply_to_task,
        bank_dir=bank,
        seed_ablation_traps=a.seed_ablation_traps,
    )
    print(json.dumps(
        {k: rep[src] for k, src in (("task_id", "task_id"), ("round", "round_idx"), ("oracle_golden_passed", "oracle_golden_passed"), ("before_verifier_metrics", "verifier_metrics"), ("after_verifier_metrics", "after_verifier_metrics"), ("after_golden_passed", "after_golden_passed"), ("pruned", "pruned_brittle_tests"), ("augmented", "augmented_tests"), ("hybrid_cols", "hybrid_rollout_cols_added"), ("k_actual", "k_actual"), ("evolved_suite_path", "evolved_suite_path"), ("applied_to_task", "applied_to_task"), ("seeded_ablation_traps", "seeded_ablation_traps"))},
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
