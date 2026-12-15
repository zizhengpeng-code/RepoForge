#!/usr/bin/env python3
"""Hook 2 Plugin Module: Strictly-Blind Surface Lazy-Fix Probe & Offline Ablation Runner."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from config import (
    CONTAINER_PYTHON_BIN, DOCKER_PLATFORM, FLASH_THINKING_BUDGET, LLM_API_MODE,
    LLM_BYPASS_PROXY, MODEL_FLASH, MODEL_QWEN, SUB2API_BASE_URL,
    format_container_pythonpath, load_harness, utc_now, write_json,
)
from experience_plugins import ExperienceProfile, evaluate_surface_lazy_probe, load_profile
from llm_client import call_llm_unified
from rules_registry import DOCKER_SECURITY_FLAGS, PROTECTED_PATH_PREFIXES, PYTEST_SAFE_FLAGS

_LOW_SIGNAL_FILES = frozenset({
    "__init__.py", "exceptions.py", "types.py", "constants.py", "version.py",
    "info.py", "log.py", "deprecation.py", "flags.py", "envvar.py",
})
_LOW_SIGNAL_DIRS = frozenset({"version", "compat", "common", "utils"})

_LAZY_SYS_PROMPT = (
    "You are a hasty engineer writing the SMALLEST, MOST LOCALIZED surface patch that makes "
    "`reproduce_issue.py` exit 0. Do NOT refactor unrelated modules or guess unmentioned features. "
    "NEVER modify `reproduce_issue.py` or tests. Return ONLY valid JSON with schema:\n"
    '{"edits": [{"file": "relative/path.py", "search": "exact contiguous snippet from file", "replace": "patched snippet"}]}'
)

_TRACER_SCRIPT = (
    "import json,os,runpy,sys,traceback\n"
    "root=os.path.realpath('/workspace/repo'); counts={}; order=[]\n"
    "def prof(f,ev,a):\n"
    " if ev!='call' or f.f_code.co_name=='<module>': return\n"
    " fn=os.path.realpath(f.f_code.co_filename or '')\n"
    " if fn.startswith(root+os.sep) and fn.endswith('.py'):\n"
    "  rel=os.path.relpath(fn,root).replace(os.sep,'/')\n"
    "  if rel!='reproduce_issue.py' and not rel.startswith(('tests/','test/','utest/','.')):\n"
    "   if rel not in counts: order.append(rel)\n"
    "   counts[rel]=counts.get(rel,0)+1\n"
    "sys.setprofile(prof); rc=0\n"
    "try: runpy.run_path('/workspace/repo/reproduce_issue.py',run_name='__main__')\n"
    "except SystemExit as e: rc=e.code if isinstance(e.code,int) else (1 if e.code else 0)\n"
    "except Exception: traceback.print_exc(); rc=1\n"
    "finally: sys.setprofile(None)\n"
    "ranked=sorted(order,key=lambda r:(-counts.get(r,0),order.index(r)))\n"
    "print('\\n__CS_LAZY_TRACE__'+json.dumps({'rc':rc,'traced_files':ranked[:40]}))\n"
)


def _call_sub2api_with_usage(
    system_prompt: str, user_prompt: str, *, api_key: str, model: str, timeout: int = 180
) -> tuple[str, dict[str, int], float]:
    is_flash = model == MODEL_FLASH
    return call_llm_unified(
        system_prompt, user_prompt, base_url=SUB2API_BASE_URL, api_key=api_key, model=model,
        api_mode="chat" if is_flash else LLM_API_MODE,
        thinking_budget=FLASH_THINKING_BUDGET if is_flash else None,
        max_tokens=8192, timeout=timeout, bypass_proxy=LLM_BYPASS_PROXY, retries=2 if is_flash else 3,
    )


def _docker_run_cmd(
    runner_image: str, repo_dir: Path, pp_rel: str | list[str], *, extra_mounts: list[str] | None = None, py_args: list[str]
) -> list[str]:
    cmd = [
        "docker", "run", "--rm", "--platform", DOCKER_PLATFORM, *DOCKER_SECURITY_FLAGS,
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", f"PYTHONPATH={format_container_pythonpath(pp_rel, '/workspace/repo')}",
        "-v", f"{Path(repo_dir).resolve()}:/workspace/repo:ro", "-w", "/workspace/repo",
    ]
    for m in extra_mounts or []:
        cmd += ["-v", m]
    return cmd + [runner_image, CONTAINER_PYTHON_BIN, *py_args]


def _trace_baseline_reproducer(runner_image: str, repo_dir: Path, pp_rel: str | list[str], timeout: int = 60) -> dict[str, Any]:
    proc = subprocess.run(
        _docker_run_cmd(runner_image, repo_dir, pp_rel, py_args=["-c", _TRACER_SCRIPT]),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    traced, rc, body = [], proc.returncode, out
    if "__CS_LAZY_TRACE__" in out:
        body, meta_str = out.rsplit("__CS_LAZY_TRACE__", 1)
        try:
            meta = json.loads(meta_str.strip().splitlines()[0])
            rc, traced = int(meta.get("rc", rc)), list(meta.get("traced_files") or [])
        except Exception:
            body = out
    return {"rc": rc, "output_tail": body[-2500:], "traced_files": traced}


def _select_blind_surface_files(
    repo_dir: Path, traced_files: list[str], output_tail: str, *,
    blind_public_context_paths: list[str] | None = None, blind_runtime_traced_paths: list[str] | None = None,
    max_files: int = 6, max_per_file_chars: int = 12000, max_total_chars: int = 60000,
) -> dict[str, str]:
    tb_hits = list(dict.fromkeys(
        rel for m in re.finditer(r'File "(/workspace/repo/)?([^"]+\.py)"', output_tail)
        if (rel := m.group(2).lstrip("./")) != "reproduce_issue.py" and (repo_dir / rel).is_file()
    ))
    _low = lambda rel: os.path.basename(rel) in _LOW_SIGNAL_FILES or bool(set(rel.split("/")) & _LOW_SIGNAL_DIRS)
    pub = [f for f in (blind_public_context_paths or []) if (repo_dir / f).is_file() and not _low(f)]
    rt = [f for f in (blind_runtime_traced_paths or []) if (repo_dir / f).is_file() and not _low(f)]
    interleaved = list(dict.fromkeys(seq[i] for i in range(max(len(pub), len(rt))) for seq in (pub, rt) if i < len(seq)))
    ranked = list(dict.fromkeys(f for f in tb_hits + interleaved + [x for x in traced_files if not _low(x)] + traced_files if (repo_dir / f).is_file()))

    files_content: dict[str, str] = {}
    used = 0
    for rel in ranked:
        if len(files_content) >= max_files:
            break
        txt = (repo_dir / rel).read_text(encoding="utf-8", errors="ignore")
        if len(txt) > max_per_file_chars:
            if m_ln := re.search(rf'{re.escape(rel)}", line (\d+)', output_tail):
                ln_no, lines = max(1, int(m_ln.group(1))), txt.splitlines()
                txt = "\n".join(lines[max(0, ln_no - 120) : min(len(lines), ln_no + 120)])[:max_per_file_chars]
            else:
                txt = txt[:max_per_file_chars]
        if used + len(txt) <= max_total_chars or not files_content:
            files_content[rel] = txt
            used += len(txt)
    return files_content


def _extract_json_edits(raw_text: str) -> list[dict[str, str]]:
    text = raw_text.strip()
    if m := re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        text = m.group(1)
    elif (i := text.find("{")) != -1 and (j := text.rfind("}")) > i:
        text = text[i : j + 1]
    data = json.loads(text)
    edits = data.get("edits") if isinstance(data, dict) else None
    return [
        {"file": e["file"].lstrip("./"), "search": e["search"], "replace": e["replace"]}
        for e in (edits if isinstance(edits, list) else [])
        if isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("file", "search", "replace"))
    ]


def _apply_edits(repo_dir: Path, edits: list[dict[str, str]], protected: list[str]) -> tuple[list[str], list[str]]:
    applied, errors, root_prefix = [], [], str(repo_dir.resolve()) + os.sep
    for idx, ed in enumerate(edits):
        rel = ed["file"]
        if any(rel == p or rel.startswith(p.rstrip("/") + "/") for p in protected):
            errors.append(f"edit[{idx}] attempted to modify protected path `{rel}`")
        elif not str(target := (repo_dir / rel).resolve()).startswith(root_prefix) or not target.is_file():
            errors.append(f"edit[{idx}] file not found `{rel}`")
        elif ed["search"] not in (src := target.read_text(encoding="utf-8", errors="ignore")):
            errors.append(f"edit[{idx}] search block not found in `{rel}`")
        elif (new_src := src.replace(ed["search"], ed["replace"], 1)) != src:
            target.write_text(new_src, encoding="utf-8")
            if rel not in applied:
                applied.append(rel)
    return applied, errors


def _run_repro_in_docker(runner_image: str, repo_dir: Path, pp_rel: str | list[str], timeout: int = 60) -> tuple[int, str]:
    proc = subprocess.run(
        _docker_run_cmd(runner_image, repo_dir, pp_rel, py_args=["reproduce_issue.py"]),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else ""))[-2000:]


def _run_hidden_suite_in_docker(
    H: Any, runner_image: str, repo_dir: Path, test_file: Path, pp_rel: str | list[str], out_dir: Path, timeout: int = 180
) -> dict[str, Any]:
    cmd = _docker_run_cmd(
        runner_image, repo_dir, pp_rel,
        extra_mounts=[f"{test_file}:/vtests/test_suite.py:ro", f"{out_dir}:/out"],
        py_args=["-m", "pytest", *PYTEST_SAFE_FLAGS, "-q", "--junitxml=/out/tests.xml", "/vtests/test_suite.py"],
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    xml = H.parse_junit_xml(out_dir / "tests.xml")
    passed, total = int(xml["passed"]), int(xml["total"])
    return {
        "rc": proc.returncode, "passed": passed, "total": total, "pass_rate": round(passed / max(1, total), 4),
        "failed_tests": xml["failed_tests"], "tail": ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else ""))[-1000:],
    }


def run_surface_lazy_probe(
    task_dir: Path, *, model: str = MODEL_QWEN, max_attempts: int = 2, profile: ExperienceProfile | None = None
) -> dict[str, Any]:
    """Run strictly blind surface lazy-fix probe on a frozen task directory."""
    task_dir = Path(task_dir).resolve()
    manifest = json.loads((task_dir / "version_manifest.json").read_text(encoding="utf-8"))
    runner_image, pp_rel = manifest["runner_image"], manifest.get("pythonpath_rel", ".")
    protected = list(manifest.get("protected_rel") or PROTECTED_PATH_PREFIXES)
    base_repo, test_file = task_dir / "workspace" / "repo", task_dir / "tests" / "test_suite.py"
    instr_text = (task_dir / "instruction.md").read_text(encoding="utf-8")
    repro_text = (task_dir / "reproduce_issue.py").read_text(encoding="utf-8")

    H = load_harness()
    api_key = H.SUB2API_QWEN_KEY if model in (MODEL_QWEN, MODEL_FLASH) else H.load_sub2api_astra_key()
    prof, t_all = profile or load_profile("code_sense"), time.time()
    trace_info = _trace_baseline_reproducer(runner_image, base_repo, pp_rel)
    blind_files = _select_blind_surface_files(
        base_repo, trace_info["traced_files"], trace_info["output_tail"],
        blind_public_context_paths=manifest.get("blind_public_context_paths"),
        blind_runtime_traced_paths=manifest.get("blind_runtime_traced_paths"),
    )

    total_usage = {"input_tokens": 0, "output_tokens": 0}
    repro_passed, repro_rc, applied_files, attempt_logs, final_diff = False, trace_info["rc"], [], [], ""
    hidden_res: dict[str, Any] = {"rc": -1, "passed": 0, "total": 0, "pass_rate": 0.0, "failed_tests": []}
    work_root = Path(tempfile.mkdtemp(prefix=f"cs_lazy_{manifest['task_id']}_"))
    try:
        iso_repo, out_dir, feedback = work_root / "repo", work_root / "out", ""
        out_dir.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, max_attempts + 1):
            if iso_repo.exists():
                shutil.rmtree(iso_repo)
            shutil.copytree(base_repo, iso_repo)
            payload = {
                "ticket": instr_text,
                "reproduce_issue_py": repro_text,
                "baseline_reproduce_output": trace_info["output_tail"],
                "source_files": blind_files,
            }
            if feedback:
                payload["previous_attempt_repro_error"] = feedback
            raw_reply, u, llm_dt = _call_sub2api_with_usage(
                _LAZY_SYS_PROMPT,
                json.dumps(payload, ensure_ascii=False),
                api_key=api_key,
                model=model,
            )
            total_usage["input_tokens"] += u.get("input_tokens", 0)
            total_usage["output_tokens"] += u.get("output_tokens", 0)
            try:
                edits = _extract_json_edits(raw_reply)
                parse_err = None if edits else "empty_or_invalid_edits_json"
            except Exception as exc:
                edits, parse_err = [], f"json_parse_error: {exc}"
            if parse_err:
                attempt_logs.append({"attempt": attempt, "llm_sec": llm_dt, "parse_error": parse_err})
                feedback = f"Previous output could not be parsed: {parse_err}. Return strict JSON with exact search snippets."
                continue
            applied_files, apply_errs = _apply_edits(iso_repo, edits, protected)
            if not applied_files:
                attempt_logs.append({"attempt": attempt, "llm_sec": llm_dt, "apply_errors": apply_errs})
                feedback = "Edits did not apply cleanly: " + "; ".join(apply_errs)
                continue
            repro_rc, repro_tail = _run_repro_in_docker(runner_image, iso_repo, pp_rel)
            attempt_logs.append({
                "attempt": attempt,
                "llm_sec": llm_dt,
                "applied_files": applied_files,
                "apply_errors": apply_errs,
                "repro_rc": repro_rc,
                "repro_tail": repro_tail[-400:],
            })
            if repro_rc == 0:
                repro_passed = True
                break
            feedback = f"reproduce_issue.py still exited {repro_rc}:\n{repro_tail[-1200:]}"
        if applied_files:
            final_diff, _ = H.make_unified_diff(base_repo, iso_repo)
            hidden_res = _run_hidden_suite_in_docker(H, runner_image, iso_repo, test_file, pp_rel, out_dir)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    probe_out: dict[str, Any] = {
        "task_id": manifest["task_id"], "task_dir": str(task_dir), "model_id": model,
        "generated_at": utc_now(), "elapsed_sec": round(time.time() - t_all, 2),
        "usage": total_usage, "blind_context_files": list(blind_files.keys()),
        "attempts_used": len(attempt_logs), "applied_files": applied_files, "patch_chars": len(final_diff),
        "repro_passed": repro_passed, "repro_rc": repro_rc, "hidden_ut_passed": hidden_res["passed"],
        "hidden_ut_total": hidden_res["total"], "hidden_ut_pass_rate": hidden_res["pass_rate"],
        "hidden_failed_tests": hidden_res["failed_tests"], "attempts": attempt_logs, "lazy_patch_preview": final_diff[:3000],
    }
    for pct, thresh in (("35pct", 0.35), ("50pct", 0.50), ("70pct", 0.70)):
        probe_out[f"gate_at_{pct}"] = evaluate_surface_lazy_probe(
            load_profile(
                "code_sense",
                enable_plugins=["surface_lazy_hard_gate"],
                param_overrides={"surface_lazy_max_ut_pass_rate": thresh},
            ), probe_out,
        )
    probe_out["profile_eval"] = evaluate_surface_lazy_probe(prof, probe_out)
    return probe_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Strictly-blind surface lazy-fix probe & offline ablation.")
    ap.add_argument("--task-dirs", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=[MODEL_FLASH, MODEL_QWEN])
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    results = []
    for td in args.task_dirs:
        for mdl in args.models:
            print(f"[LAZY-PROBE START] {Path(td).name} | model={mdl}", flush=True)
            r = run_surface_lazy_probe(Path(td), model=mdl, max_attempts=args.max_attempts)
            results.append(r)
            print(
                f"[LAZY-PROBE DONE] {r['task_id']} | model={mdl} | repro={r['repro_passed']} | hidden={r['hidden_ut_passed']}/{r['hidden_ut_total']} ({r['hidden_ut_pass_rate']*100:.1f}%) | files={r['applied_files']} | tokens={r['usage']['input_tokens']}+{r['usage']['output_tokens']} | {r['elapsed_sec']}s",
                flush=True,
            )
    write_json(Path(args.out_json), {"generated_at": utc_now(), "results": results})


if __name__ == "__main__":
    main()
