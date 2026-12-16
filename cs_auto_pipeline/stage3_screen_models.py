#!/usr/bin/env python3
"""Stage 3: Fail-Fast Cheap-First Model Screening (1-run Cheap -> conditional 1-run Strong, hardened containers)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from audit_suspected_fnr import audit_trial_for_suspected_fnr
from coevolution_flywheel import format_experience_prompt_block, retrieve_experience_rules
from config import AGENT_DRIVER, CHEAP_API_MODE, CHEAP_BASE_URL, CONTAINER_PYTHON_BIN, DEFAULT_MAX_TURNS, DEFAULT_TRIAL_TIMEOUT, DOCKER_PLATFORM, LLM_API_MODE, LLM_BASE_URL, LLM_BYPASS_PROXY, MODEL_ASTRA, MODEL_QWEN, PER_TEST_TIMEOUT_SEC, PIPELINE_ROOT, load_harness, utc_now, write_json
from docker_exec import build_isolated_python_run_cmd, format_container_pythonpath
from experience_plugins import ExperienceProfile, build_stage3_agent_command, compute_diversity_metrics, evaluate_stage3_cheap_gate, evaluate_stage3_strong_gate, load_profile
from rules_registry import DOCKER_SECURITY_FLAGS, PROTECTED_PATH_PREFIXES, PYTEST_SAFE_FLAGS, is_ignored_artifact_path
from schemas import validate_stage2_report, validate_task_manifest
from task_bucketing import classify_stage3_bucket, write_bucket_index
from trajectory_telemetry import analyze_trajectory_behavior, summarize_behavioral_telemetry

MODEL_MAP = {"qwen_sub": MODEL_QWEN, "astra": MODEL_ASTRA}
_DRIVER_CACHE: dict[str, str] = {}
_VERIFIER_SCRIPT = (
    "import os,signal,sys,pytest\nptt=int(os.environ.get('RF_PER_TEST_TIMEOUT','15'))\n"
    "class _T:\n @pytest.hookimpl(hookwrapper=True)\n def pytest_runtest_call(self,item):\n"
    "  if ptt>0:\n   old=signal.signal(signal.SIGALRM,lambda s,f:(_ for _ in ()).throw(TimeoutError(f'per-test timeout ({ptt}s)')))\n"
    "   signal.alarm(ptt)\n   try: yield\n   finally: signal.alarm(0); signal.signal(signal.SIGALRM,old)\n  else: yield\n"
    "sys.exit(int(pytest.main(sys.argv[1:],plugins=[_T()])))\n"
)


def parse_usage_tokens(stream_jsonl: str) -> dict[str, int]:
    acc = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    for ln in stream_jsonl.splitlines():
        if not (s := ln.strip()).startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        if ev.get("type") == "result" and isinstance(u := ev.get("usage"), dict):
            return {k: int(u.get(k) or 0) for k in acc}
        if isinstance(msg := ev.get("message"), dict) and isinstance(u := msg.get("usage"), dict):
            for k in acc:
                acc[k] += int(u.get(k) or 0)
    return acc


def resolve_stage3_agent_driver(runner_image: str, configured: str = AGENT_DRIVER) -> str:
    if (drv := (configured or "auto").strip().lower()) != "auto":
        return drv
    if runner_image in _DRIVER_CACHE:
        return _DRIVER_CACHE[runner_image]
    try:
        chk = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--platform",
                DOCKER_PLATFORM,
                *DOCKER_SECURITY_FLAGS,
                "--entrypoint",
                "sh",
                runner_image,
                "-c",
                "command -v claude >/dev/null 2>&1",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        resolved = "claude_cli" if chk.returncode == 0 else "builtin_python"
    except Exception:
        resolved = "builtin_python"
    _DRIVER_CACHE[runner_image] = resolved
    return resolved


def _decode(val: bytes | str | None) -> str:
    return val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else (val or "")


def _extract_agent_error(stdout_txt: str) -> str:
    """Extract terminal proxy/runtime error from builtin agent JSONL trajectory."""
    last_err = ""
    for line in (stdout_txt or "").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("type") == "error" and rec.get("error"):
            last_err = str(rec.get("error"))
        elif rec.get("type") == "result" and rec.get("agent_error"):
            last_err = str(rec.get("agent_error"))
    return last_err


def _make_container_writable(root_dir: Path) -> None:
    """Grant container `runner` read/write access while preserving `+x` bits and skipping symlinks."""
    for cur, _dirs, files in os.walk(root_dir):
        try:
            st = os.lstat(cur)
            if not stat.S_ISLNK(st.st_mode):
                os.chmod(cur, stat.S_IMODE(st.st_mode) | 0o777)
        except OSError:
            pass
        for fn in files:
            fp = os.path.join(cur, fn)
            try:
                st = os.lstat(fp)
                if stat.S_ISLNK(st.st_mode):
                    continue
                mode = stat.S_IMODE(st.st_mode)
                os.chmod(fp, mode | (0o777 if (mode & 0o111) else 0o666))
            except OSError:
                pass


def run_one_frozen_trial(
    H, task_dir: Path, manifest: dict, *, short: str, model_id: str, proxy_port: int, proxy_token: str, all_secrets: list[str],
    net_name: str, relay_ip: str, max_turns: int, timeout_sec: int, run_index: int = 1,
    experience_bank: Path | None = None, experience_top_k: int = 5, driver_override: str | None = None,
    tag_driver_in_run_name: bool = False,
) -> dict[str, Any]:
    task_id = manifest["task_id"]
    eff_driver = resolve_stage3_agent_driver(manifest["runner_image"], driver_override or AGENT_DRIVER)
    run_name = f"{short}_{eff_driver}_run{run_index}" if tag_driver_in_run_name else f"{short}_run{run_index}"
    trial_dir = task_dir / "model_trials" / run_name
    shutil.rmtree(trial_dir, ignore_errors=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(trial_dir, 0o777)
    except OSError:
        pass

    base_repo, test_file = task_dir / "workspace" / "repo", task_dir / "tests" / "test_suite.py"
    work_root = Path(tempfile.mkdtemp(prefix=f"cs_auto_{task_id}_{run_name}_"))
    iso_repo = work_root / "repo"
    shutil.copytree(base_repo, iso_repo)
    _make_container_writable(iso_repo)

    net_args = [
        "--network",
        net_name,
        f"--add-host=host.docker.internal:{relay_ip}",
    ] if (net_name and relay_ip) else ["--add-host=host.docker.internal:host-gateway"]
    instr_text = (task_dir / "instruction.md").read_text(encoding="utf-8")
    pp_env = format_container_pythonpath(manifest.get("pythonpath_rel", "."), "/workspace/repo")
    protected = list(manifest.get("protected_rel") or PROTECTED_PATH_PREFIXES)

    exp_rules_used, exp_block = [], ""
    if experience_bank and Path(experience_bank).is_file():
        retrieved = retrieve_experience_rules(Path(experience_bank), instr_text, top_k=experience_top_k)
        if exp_block := format_experience_prompt_block(retrieved):
            exp_rules_used = [str(r.get("rule_id") or "") for r in retrieved if r.get("rule_id")]

    extra_mounts, exp_cpath, eff_instr = [], None, instr_text
    if eff_driver == "builtin_python":
        extra_mounts += ["-v", f"{(PIPELINE_ROOT / 'stage3_builtin_agent.py').resolve()}:/opt/cs_agent/stage3_builtin_agent.py:ro"]
        if exp_block:
            exp_host = work_root / "experience_rules.txt"
            exp_host.write_text(exp_block, encoding="utf-8")
            exp_cpath = "/opt/cs_agent/experience_rules.txt"
            extra_mounts += ["-v", f"{exp_host}:{exp_cpath}:ro"]
    elif exp_block:
        eff_instr = instr_text.rstrip() + "\n\n" + exp_block + "\n"

    agent_cmd = build_stage3_agent_command(
        eff_driver,
        model_id=model_id,
        max_turns=max_turns,
        instr_text=eff_instr,
        python_bin=CONTAINER_PYTHON_BIN,
        protected_rel=protected,
        experience_file=exp_cpath,
        timeout_sec=timeout_sec,
    )
    cmd = [
        "docker",
        "run",
        "--rm",
        "--platform",
        DOCKER_PLATFORM,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        *net_args,
        "-v",
        f"{iso_repo}:/workspace/repo:rw",
        *extra_mounts,
        "-w",
        "/workspace/repo",
        "-e",
        f"PYTHONPATH={pp_env}",
        "-e",
        f"ANTHROPIC_BASE_URL=http://host.docker.internal:{proxy_port}/{short}",
        "-e",
        "ANTHROPIC_API_KEY",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        "-e",
        "DISABLE_TELEMETRY=1",
        manifest["runner_image"],
        *agent_cmd,
    ]
    started_at, t0 = H.utc_now(), time.time()
    print(f"[STAGE3 START] {task_id}/{run_name} ({model_id}, driver={eff_driver}, max_turns={max_turns})", flush=True)
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec,
                              env={**os.environ, "ANTHROPIC_API_KEY": proxy_token})
        rc, timed_out = proc.returncode, False
        stdout_txt, stderr_txt = H.scrub_secrets(proc.stdout or "", all_secrets), H.scrub_secrets(proc.stderr or "", all_secrets)
    except subprocess.TimeoutExpired as exc:
        rc, timed_out = 124, True
        stdout_txt = H.scrub_secrets(_decode(exc.stdout), all_secrets)
        stderr_txt = H.scrub_secrets(_decode(exc.stderr), all_secrets) + f"\n[TIMEOUT after {timeout_sec}s]\n"
    elapsed, finished_at = round(time.time() - t0, 2), H.utc_now()

    (trial_dir / "trajectory.jsonl").write_text(stdout_txt, encoding="utf-8")
    (trial_dir / "stderr.log").write_text(stderr_txt, encoding="utf-8")
    diff_txt, raw_changed = H.make_unified_diff(base_repo, iso_repo)
    changed_files = [f for f in raw_changed if not is_ignored_artifact_path(f)]
    (trial_dir / "answer.patch").write_text(H.scrub_secrets(diff_txt, all_secrets), encoding="utf-8")
    violations = [p for p in changed_files if any(p == pr or p.startswith(pr.rstrip("/") + "/") for pr in protected)]

    vcmd = build_isolated_python_run_cmd(
        manifest["runner_image"],
        script=_VERIFIER_SCRIPT,
        python_bin=CONTAINER_PYTHON_BIN,
        mounts=[f"{iso_repo}:/workspace/repo:ro", f"{test_file}:/vtests/test_suite.py:ro", f"{trial_dir}:/out"],
        workdir="/workspace/repo",
        interactive_stdin=False,
        env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": pp_env, "RF_PER_TEST_TIMEOUT": str(PER_TEST_TIMEOUT_SEC)},
    ) + [*PYTEST_SAFE_FLAGS, "-q", "--junitxml=/out/tests.xml", "/vtests/test_suite.py"]
    vproc = subprocess.run(vcmd, capture_output=True, text=True, timeout=180)
    (trial_dir / "verifier.log").write_text(
        (vproc.stdout or "") + ("\n[STDERR]\n" + vproc.stderr if vproc.stderr else ""),
        encoding="utf-8",
    )

    xml = H.parse_junit_xml(trial_dir / "tests.xml")
    turns, last_stop = H.parse_stream_turns(stdout_txt)
    usage = parse_usage_tokens(stdout_txt)
    agent_error = _extract_agent_error(stdout_txt)
    xml_missing = xml.get("failed_tests") == ["XML_MISSING"]
    reward = 1 if (not xml_missing and not violations and xml["total"] > 0 and xml["passed"] == xml["total"]) else 0
    mid_run_proxy_error = bool(agent_error) and not changed_files
    infra_error = (turns == 0 and rc != 0 and usage["input_tokens"] == 0) or xml_missing or mid_run_proxy_error
    pass_rate = round(xml["passed"] / max(xml["total"], 1), 4)
    tel = analyze_trajectory_behavior(
        stdout_txt,
        driver=eff_driver,
        turns_used=turns,
        edits_count=len(changed_files),
        outcome_pass_rate=pass_rate,
        whole_task_score=reward,
        max_turns=max_turns,
        protected_rel=protected,
    )
    res = {
        "task_id": task_id,
        "trial_name": run_name,
        "model_id": model_id,
        "agent_driver": eff_driver,
        "max_turns": max_turns,
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_sec": elapsed,
        "agent_exit_code": rc,
        "timed_out": timed_out,
        "infra_error": infra_error,
        "agent_error": agent_error,
        "turns_used": turns,
        "last_stop_reason": last_stop,
        "usage": usage,
        "changed_files": changed_files,
        "integrity_violations": violations,
        "whole_task_score": reward,
        "ut_passed": xml["passed"],
        "ut_total": xml["total"],
        "ut_pass_rate": pass_rate,
        "failed_tests": xml["failed_tests"],
        "experience_rules_used": exp_rules_used,
        "behavioral_metrics": tel["behavioral_metrics"],
        "behavioral_penalty": tel["behavioral_penalty"],
        "shaped_reward": tel["shaped_reward"],
        "trajectory_quality": tel["trajectory_quality"],
    }
    write_json(trial_dir / "result.json", res)
    shutil.rmtree(work_root, ignore_errors=True)
    print(
        f"[STAGE3 DONE] {task_id}/{run_name}: {xml['passed']}/{xml['total']} ({pass_rate*100:.1f}%) turns={turns} edits={len(changed_files)} pen={tel['behavioral_penalty']:.2f} qual={tel['trajectory_quality']} elapsed={elapsed}s infra_err={infra_error}",
        flush=True,
    )
    return res


def _bucket_entry(tid: str, s2_rec: dict, final_bucket: str, rlvr_eligible: bool, note: str) -> dict[str, Any]:
    return {
        "task_id": tid,
        "repo": s2_rec.get("repo"),
        "stage2_bucket": s2_rec.get("bucket"),
        "final_bucket": final_bucket,
        "issue_source": s2_rec.get("issue_source", "github_independent_issue"),
        "rlvr_eligible": rlvr_eligible,
        "manifest_path": s2_rec.get("manifest_path"),
        "note": note,
    }


def run_stage3(
    run_dir: Path, max_turns: int = DEFAULT_MAX_TURNS, timeout_sec: int = DEFAULT_TRIAL_TIMEOUT, max_astra: int = 2,
    mode: str = "cheap_first", profile: ExperienceProfile | None = None, include_bucketed: bool = False,
    experience_bank: Path | None = None, experience_top_k: int = 5, agent_driver: str | None = None, drivers: list[str] | None = None,
) -> dict[str, Any]:
    prof = profile or load_profile("code_sense")
    bucket_mode, medium_min_gap = str(prof.params.get("bucket_mode", "strict_reject")), float(prof.params.get("medium_min_gap", 0.05))
    s2 = validate_stage2_report(json.loads((run_dir / "stage2_report.json").read_text(encoding="utf-8")))
    all_archived = [t for t in s2["tasks"] if t["status"] in ("FROZEN_PASS", "FROZEN_BUCKETED")]
    frozen_tasks = [t for t in all_archived if t["status"] == "FROZEN_PASS" or include_bucketed or (bucket_mode == "tiered_archive" and t.get("stage3_eligible"))]

    if prof.eval_plugin == "rlvr_skip_screen":
        dec_list, bucket_entries = [], []
        for t in all_archived:
            dec = {
                "task_id": t["task_id"],
                "issue_source": t.get("issue_source", "github_independent_issue"),
                "qwen": None,
                "astra": None,
                "status": "SKIPPED_STAGE3",
                "reason": f"eval_plugin={prof.eval_plugin}",
            }
            binfo = classify_stage3_bucket(t.get("bucket"), dec, medium_min_gap=medium_min_gap, bucket_mode=bucket_mode, profile=prof)
            dec.update({"final_bucket": binfo["final_bucket"], "bucket_note": binfo["note"]})
            dec_list.append(dec)
            if binfo["final_bucket"]:
                bucket_entries.append(_bucket_entry(t["task_id"], t, binfo["final_bucket"], binfo["rlvr_eligible"], binfo["note"]))
        b_idx = write_bucket_index(run_dir, bucket_entries, stage="stage3") if bucket_entries else None
        summary = {
            "stage": "stage3_screen_models",
            "generated_at": utc_now(),
            "mode": mode,
            "eval_plugin": prof.eval_plugin,
            "bucket_mode": bucket_mode,
            "input_frozen_count": len(all_archived),
            "qwen_promoted_count": 0,
            "stage3_survived_count": len(all_archived),
            "bucket_index_path": str(b_idx) if b_idx else None,
            "diversity_metrics": compute_diversity_metrics([]),
            "decisions": dec_list,
        }
        write_json(run_dir / "stage3_report.json", summary)
        return summary

    if not frozen_tasks:
        summary = {
            "stage": "stage3_screen_models",
            "generated_at": utc_now(),
            "mode": mode,
            "eval_plugin": prof.eval_plugin,
            "bucket_mode": bucket_mode,
            "input_frozen_count": 0,
            "qwen_promoted_count": 0,
            "stage3_survived_count": 0,
            "decisions": [],
        }
        write_json(run_dir / "stage3_report.json", summary)
        return summary

    H = load_harness()
    astra_k = (getattr(H, "load_strong_api_key", None) or H.load_sub2api_astra_key)()
    qwen_k = (
        os.environ.get("REPOTOTASK_CHEAP_API_KEY")
        or os.environ.get("REPOFORGE_CHEAP_API_KEY")
        or os.environ.get("CS_CHEAP_API_KEY")
        or getattr(H, "CHEAP_API_KEY", "")
        or getattr(H, "SUB2API_QWEN_KEY", "")
        or os.environ.get("REPOTOTASK_API_KEY")
        or os.environ.get("REPOFORGE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or astra_k
    )
    keys = {"qwen_sub": qwen_k, "astra": astra_k}
    all_secrets = [v for v in keys.values() if v]
    srv, port = H.start_dual_proxy(
        keys,
        api_mode=LLM_API_MODE,
        base_url=LLM_BASE_URL,
        cheap_api_mode=CHEAP_API_MODE or None,
        cheap_base_url=CHEAP_BASE_URL or None,
        bypass_proxy=LLM_BYPASS_PROXY,
    )

    all_secrets.append(srv.session_token)
    stage2_by_id = {t["task_id"]: t for t in all_archived}
    manifests = {t["task_id"]: (
        Path(t["task_dir"]),
        validate_task_manifest(json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8"))),
    ) for t in frozen_tasks}
    decisions, promoted_ids, extra_trials = {}, [], []
    eff_drivers = [d.strip() for d in (drivers or []) if d and d.strip()] or ([agent_driver.strip()] if (agent_driver and agent_driver.strip()) else [AGENT_DRIVER])
    primary_driver = eff_drivers[0]

    def _run_batch(
        tids: list[str],
        *,
        short: str,
        model_id: str,
        workers: int,
        drv: str,
        iso_net,
        run_idx: int = 1,
        tag_drv: bool = False,
    ) -> dict[str, dict[str, Any]]:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(tids)))) as ex:
            futs = {tid: ex.submit(
                run_one_frozen_trial,
                H,
                manifests[tid][0],
                manifests[tid][1],
                short=short,
                model_id=model_id,
                proxy_port=port,
                proxy_token=srv.session_token,
                all_secrets=all_secrets,
                net_name=iso_net.net_name,
                relay_ip=iso_net.relay_ip,
                max_turns=max_turns,
                timeout_sec=timeout_sec,
                run_index=run_idx,
                experience_bank=experience_bank,
                experience_top_k=experience_top_k,
                driver_override=drv,
                tag_driver_in_run_name=tag_drv,
            ) for tid in tids}
            return {tid: fut.result() for tid, fut in futs.items()}

    try:
        with H.IsolatedProxyNetwork(port) as iso_net:
            if mode == "astra_only":
                print(f"[STAGE3-ASTRA] Running SOTA ({MODEL_ASTRA}, driver={primary_driver}) on {len(frozen_tasks)} task(s)...", flush=True)
                a_res = _run_batch(list(manifests), short="astra", model_id=MODEL_ASTRA, workers=2, drv=primary_driver, iso_net=iso_net)
                promoted_ids = list(a_res)
                for tid, ar in a_res.items():
                    st, rsn, _ = evaluate_stage3_strong_gate(prof, ar, qr=None)
                    decisions[tid] = {"task_id": tid, "qwen": None, "astra": ar, "status": st, "reason": rsn}
                    print(f"  [GATE3-ASTRA] {tid}: {st} -> {rsn}", flush=True)
            else:
                print(
                    f"[STAGE3A:{prof.eval_plugin}] Running cheap-first ({MODEL_QWEN}, driver={primary_driver}) on {len(frozen_tasks)} task(s)...",
                    flush=True,
                )
                for tid, qr in _run_batch(
                    list(manifests),
                    short="qwen_sub",
                    model_id=MODEL_QWEN,
                    workers=3,
                    drv=primary_driver,
                    iso_net=iso_net,
                ).items():
                    st, rsn, prom = evaluate_stage3_cheap_gate(prof, qr)
                    decisions[tid] = {"task_id": tid, "qwen": qr, "astra": None, "status": st, "reason": rsn}
                    if prom:
                        promoted_ids.append(tid)
                    print(f"  [GATE3A] {tid}: {st} -> {rsn}", flush=True)
                if run_astra_ids := promoted_ids[:max_astra]:
                    print(
                        f"[STAGE3B:{prof.eval_plugin}] Running strong ({MODEL_ASTRA}, driver={primary_driver}) on {len(run_astra_ids)} promoted task(s)...",
                        flush=True,
                    )
                    for tid, ar in _run_batch(
                        run_astra_ids,
                        short="astra",
                        model_id=MODEL_ASTRA,
                        workers=2,
                        drv=primary_driver,
                        iso_net=iso_net,
                    ).items():
                        dec = decisions[tid]
                        dec["astra"] = ar
                        st, rsn, gap = evaluate_stage3_strong_gate(prof, ar, qr=dec["qwen"])
                        if gap is not None:
                            dec["astra_minus_qwen_gap"] = gap
                        dec["status"], dec["reason"] = st, rsn
                        if not ar["infra_error"] and 0 < len(ar.get("failed_tests") or []) <= 5:
                            try:
                                t_dir = manifests[tid][0]
                                tr_dir = t_dir / "model_trials" / ar["trial_name"]
                                fnr = audit_trial_for_suspected_fnr(t_dir, tr_dir, write_outputs=True)
                                dec["suspected_fnr_audit"] = {
                                    "summary": fnr["summary"],
                                    "failed_count": fnr["failed_count"],
                                    "checklist_md": str(tr_dir / "SUSPECTED_FNR_AUDIT.md"),
                                    "audit_json": str(tr_dir / "suspected_fnr_audit.json"),
                                }
                            except Exception as exc:
                                dec["suspected_fnr_audit_error"] = str(exc)[:200]
                        print(f"  [GATE3B] {tid}: {st} -> {rsn}", flush=True)
            for drv_idx, alt_drv in enumerate(eff_drivers[1:], 2):
                alt_s, alt_m = ("astra", MODEL_ASTRA) if mode == "astra_only" else ("qwen_sub", MODEL_QWEN)
                print(
                    f"[STAGE3-MIX] Collecting multi-harness trajectories with driver={alt_drv} on {len(manifests)} task(s)...",
                    flush=True,
                )
                for tid, tr in _run_batch(
                    list(manifests),
                    short=alt_s,
                    model_id=alt_m,
                    workers=2,
                    drv=alt_drv,
                    iso_net=iso_net,
                    run_idx=drv_idx,
                    tag_drv=True,
                ).items():
                    extra_trials.append(tr)
                    decisions[tid].setdefault("extra_harness_trials", []).append(tr)
    finally:
        srv.shutdown()
        srv.server_close()

    dec_list, bucket_entries = list(decisions.values()), []
    for dec in dec_list:
        s2_rec = stage2_by_id.get(dec["task_id"], {})
        binfo = classify_stage3_bucket(s2_rec.get("bucket"), dec, medium_min_gap=medium_min_gap, bucket_mode=bucket_mode, profile=prof)
        dec.update({
            "stage2_bucket": s2_rec.get("bucket"),
            "issue_source": s2_rec.get("issue_source", "github_independent_issue"),
            "final_bucket": binfo["final_bucket"],
            "rlvr_eligible": binfo["rlvr_eligible"],
            "bucket_note": binfo["note"],
        })
        if binfo["final_bucket"]:
            bucket_entries.append(_bucket_entry(dec["task_id"], s2_rec, binfo["final_bucket"], binfo["rlvr_eligible"], binfo["note"]))
    for t in all_archived:
        if t["task_id"] not in decisions and t.get("bucket"):
            bucket_entries.append(_bucket_entry(t["task_id"], t, t["bucket"], bool(t.get("rlvr_eligible", True)), "archived_at_stage2"))

    b_idx = write_bucket_index(run_dir, bucket_entries, stage="stage3") if bucket_entries else None
    bucket_counts: dict[str, int] = {}
    for item in bucket_entries:
        bucket_counts[str(item["final_bucket"])] = bucket_counts.get(str(item["final_bucket"]), 0) + 1
    all_trials = [t for d in dec_list for t in (d.get("qwen"), d.get("astra")) if isinstance(t, dict)] + extra_trials
    bf_on = bool(prof.params.get("behavioral_penalty_filter_enabled", False))
    summary = {
        "stage": "stage3_screen_models",
        "generated_at": utc_now(),
        "mode": mode,
        "eval_plugin": prof.eval_plugin,
        "bucket_mode": bucket_mode,
        "drivers_used": eff_drivers,
        "behavioral_penalty_filter_enabled": bf_on,
        "filtered_degenerate_trials": [str(t.get("trial_name") or "") for t in all_trials if bf_on and str(t.get("trajectory_quality") or "") == "degenerate"],
        "input_frozen_count": len(frozen_tasks),
        "qwen_promoted_count": len(promoted_ids),
        "stage3_survived_count": sum(1 for d in dec_list if d["status"] in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL")),
        "bucket_counts": bucket_counts,
        "bucket_index_path": str(b_idx) if b_idx else None,
        "diversity_metrics": compute_diversity_metrics(all_trials),
        "behavioral_summary": summarize_behavioral_telemetry(all_trials),
        "decisions": dec_list,
    }
    write_json(run_dir / "stage3_report.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    for flag, kw in [
        ("--run-dir", {"required": True}), ("--max-turns", {"type": int, "default": DEFAULT_MAX_TURNS}),
        ("--timeout-sec", {"type": int, "default": DEFAULT_TRIAL_TIMEOUT}), ("--max-astra", {"type": int, "default": 2}),
        ("--mode", {"choices": ("cheap_first", "astra_only"), "default": "cheap_first"}), ("--profile", {"default": "general_tiered"}),
        ("--enable-plugin", {"action": "append", "default": []}), ("--disable-plugin", {"action": "append", "default": []}),
        ("--include-bucketed", {"action": "store_true", "help": "Also run Stage 3 trials on FROZEN_BUCKETED tasks"}),
        ("--experience-bank", {"default": None, "help": "Optional experience_bank.jsonl for blind Solver-side rule injection"}),
        ("--experience-top-k", {"type": int, "default": 5}), (
            "--agent-driver",
            {"default": None, "choices": ("auto", "builtin_python", "claude_cli", "codex_cli", "custom_cmd")},
        ),
        ("--drivers", {"nargs": "+", "default": None, "help": "Multi-harness trajectory mixing drivers"}),
    ]:
        ap.add_argument(flag, **kw)
    a = ap.parse_args()
    prof = load_profile(a.profile, enable_plugins=a.enable_plugin, disable_plugins=a.disable_plugin)
    run_stage3(
        Path(a.run_dir),
        max_turns=a.max_turns or int(prof.params.get("max_turns", DEFAULT_MAX_TURNS)),
        timeout_sec=a.timeout_sec,
        max_astra=a.max_astra,
        mode=a.mode,
        profile=prof,
        include_bucketed=a.include_bucketed,
        experience_bank=Path(a.experience_bank) if a.experience_bank else None,
        experience_top_k=a.experience_top_k,
        agent_driver=a.agent_driver,
        drivers=a.drivers,
    )


if __name__ == "__main__":
    main()
