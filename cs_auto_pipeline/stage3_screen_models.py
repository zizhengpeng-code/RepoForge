#!/usr/bin/env python3
"""Stage 3: Fail-Fast Cheap-First Model Screening (1-run Qwen -> conditional 1-run Astra, zero manual edits)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from coevolution_flywheel import format_experience_prompt_block, retrieve_experience_rules
from docker_exec import format_container_pythonpath
from schemas import validate_stage2_report, validate_task_manifest
from trajectory_telemetry import analyze_trajectory_behavior, summarize_behavioral_telemetry
from experience_plugins import (
    ExperienceProfile,
    build_stage3_agent_command,
    compute_diversity_metrics,
    evaluate_stage3_cheap_gate,
    evaluate_stage3_strong_gate,
    load_profile,
)
from audit_suspected_fnr import audit_trial_for_suspected_fnr
from config import (
    AGENT_DRIVER,
    CONTAINER_PYTHON_BIN,
    DEFAULT_MAX_TURNS,
    DEFAULT_TRIAL_TIMEOUT,
    DOCKER_PLATFORM,
    LLM_API_MODE,
    LLM_BASE_URL,
    LLM_BYPASS_PROXY,
    MODEL_ASTRA,
    MODEL_QWEN,
    PIPELINE_ROOT,
    format_container_pythonpath,
    load_harness,
    utc_now,
    write_json,
)
from task_bucketing import classify_stage3_bucket, write_bucket_index

MODEL_MAP = {
    "qwen_sub": MODEL_QWEN,
    "astra": MODEL_ASTRA,
}


def parse_usage_tokens(stream_jsonl: str) -> dict:
    inp, out, cache_read, cache_create = 0, 0, 0, 0
    for ln in stream_jsonl.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        # Capture result event usage if present, else accumulate assistant message usage
        if ev.get("type") == "result" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            return {
                "input_tokens": int(u.get("input_tokens") or 0),
                "output_tokens": int(u.get("output_tokens") or 0),
                "cache_read_input_tokens": int(u.get("cache_read_input_tokens") or 0),
                "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens") or 0),
            }
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
        if msg and isinstance(msg.get("usage"), dict):
            u = msg["usage"]
            inp += int(u.get("input_tokens") or 0)
            out += int(u.get("output_tokens") or 0)
            cache_read += int(u.get("cache_read_input_tokens") or 0)
            cache_create += int(u.get("cache_creation_input_tokens") or 0)
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_create,
    }


_DRIVER_CACHE: dict[str, str] = {}


def resolve_stage3_agent_driver(runner_image: str, configured: str = AGENT_DRIVER) -> str:
    """Resolve `auto` driver cleanly: use `claude_cli` if installed in runner_image,
    else fall back to zero-dependency `builtin_python` mounted read-only at runtime."""
    drv = (configured or "auto").strip().lower()
    if drv != "auto":
        return drv
    if runner_image in _DRIVER_CACHE:
        return _DRIVER_CACHE[runner_image]
    try:
        chk = subprocess.run(
            ["docker", "run", "--rm", "--platform", DOCKER_PLATFORM, "--entrypoint", "sh", runner_image, "-c", "command -v claude >/dev/null 2>&1"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        resolved = "claude_cli" if chk.returncode == 0 else "builtin_python"
    except Exception:
        resolved = "builtin_python"
    _DRIVER_CACHE[runner_image] = resolved
    return resolved


def run_one_frozen_trial(
    H,
    task_dir: Path,
    manifest: dict,
    *,
    short: str,
    model_id: str,
    proxy_port: int,
    all_secrets: list[str],
    net_name: str,
    relay_ip: str,
    max_turns: int,
    timeout_sec: int,
    run_index: int = 1,
    experience_bank: Path | None = None,
    experience_top_k: int = 5,
    driver_override: str | None = None,
    tag_driver_in_run_name: bool = False,
) -> dict:
    task_id = manifest["task_id"]
    eff_driver = resolve_stage3_agent_driver(manifest["runner_image"], driver_override or AGENT_DRIVER)
    run_name = (
        f"{short}_{eff_driver}_run{run_index}"
        if tag_driver_in_run_name
        else f"{short}_run{run_index}"
    )
    trial_dir = task_dir / "model_trials" / run_name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    # Non-root container user (`runner`) must be able to write `/out/tests.xml` on Linux/WSL hosts
    try:
        os.chmod(trial_dir, 0o777)
    except OSError:
        pass

    base_repo = task_dir / "workspace" / "repo"
    instr_file = task_dir / "instruction.md"
    test_file = task_dir / "tests" / "test_suite.py"

    work_root = Path(tempfile.mkdtemp(prefix=f"cs_auto_{task_id}_{run_name}_"))
    iso_repo = work_root / "repo"
    shutil.copytree(base_repo, iso_repo)
    for root, _, files in os.walk(iso_repo):
        try:
            os.chmod(root, 0o777)
        except OSError:
            pass
        for f in files:
            try:
                os.chmod(os.path.join(root, f), 0o666)
            except Exception:
                pass

    net_args = (
        ["--network", net_name, f"--add-host=host.docker.internal:{relay_ip}"]
        if net_name and relay_ip
        else ["--add-host=host.docker.internal:host-gateway"]
    )
    instr_text = instr_file.read_text(encoding="utf-8")
    pp_env = format_container_pythonpath(manifest.get("pythonpath_rel", "."), "/workspace/repo")
    protected = list(manifest.get("protected_rel", ["reproduce_issue.py", "tests", "test"]))

    # Optional Solver-side Layer-2 Experience Bank retrieval (100% blind to golden/oracle; safe on held_out_eval)
    exp_rules_used: list[str] = []
    exp_block = ""
    if experience_bank and Path(experience_bank).is_file():
        retrieved = retrieve_experience_rules(Path(experience_bank), instr_text, top_k=experience_top_k)
        exp_block = format_experience_prompt_block(retrieved)
        if exp_block:
            exp_rules_used = [str(r.get("rule_id") or "") for r in retrieved if r.get("rule_id")]

    extra_mounts = []
    exp_container_path: str | None = None
    eff_instr_text = instr_text
    if eff_driver == "builtin_python":
        agent_script = (PIPELINE_ROOT / "stage3_builtin_agent.py").resolve()
        extra_mounts.extend(["-v", f"{agent_script}:/opt/cs_agent/stage3_builtin_agent.py:ro"])
        if exp_block:
            exp_host_file = work_root / "experience_rules.txt"
            exp_host_file.write_text(exp_block, encoding="utf-8")
            exp_container_path = "/opt/cs_agent/experience_rules.txt"
            extra_mounts.extend(["-v", f"{exp_host_file}:{exp_container_path}:ro"])
    elif exp_block:
        eff_instr_text = instr_text.rstrip() + "\n\n" + exp_block + "\n"

    agent_cmd = build_stage3_agent_command(
        eff_driver,
        model_id=model_id,
        max_turns=max_turns,
        instr_text=eff_instr_text,
        python_bin=CONTAINER_PYTHON_BIN,
        protected_rel=protected,
        experience_file=exp_container_path,
    )
    cmd = [
        "docker", "run", "--rm", "--platform", DOCKER_PLATFORM,
        *net_args,
        "-v", f"{iso_repo}:/workspace/repo:rw",
        *extra_mounts,
        "-w", "/workspace/repo",
        "-e", f"PYTHONPATH={pp_env}",
        "-e", f"ANTHROPIC_BASE_URL=http://host.docker.internal:{proxy_port}/{short}",
        "-e", "ANTHROPIC_API_KEY=local-proxy-only",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
        "-e", "DISABLE_TELEMETRY=1",
        manifest["runner_image"],
        *agent_cmd,
    ]
    started_at = H.utc_now()
    t0 = time.time()
    print(f"[STAGE3 START] {task_id}/{run_name} ({model_id}, driver={eff_driver}, max_turns={max_turns})", flush=True)
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec)
        rc = proc.returncode
        stdout_txt = H.scrub_secrets(proc.stdout or "", all_secrets)
        stderr_txt = H.scrub_secrets(proc.stderr or "", all_secrets)
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc = 124
        stdout_txt = H.scrub_secrets(
            exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            all_secrets,
        )
        stderr_txt = (
            H.scrub_secrets(
                exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                all_secrets,
            )
            + f"\n[TIMEOUT after {timeout_sec}s]\n"
        )
        timed_out = True
    elapsed = round(time.time() - t0, 2)
    finished_at = H.utc_now()

    (trial_dir / "trajectory.jsonl").write_text(stdout_txt, encoding="utf-8")
    (trial_dir / "stderr.log").write_text(stderr_txt, encoding="utf-8")
    diff_txt, raw_changed_files = H.make_unified_diff(base_repo, iso_repo)
    changed_files = [
        f for f in raw_changed_files
        if not f.startswith((".hypothesis/", ".pytest_cache/", "__pycache__/"))
        and "/__pycache__/" not in f
    ]
    (trial_dir / "answer.patch").write_text(H.scrub_secrets(diff_txt, all_secrets), encoding="utf-8")

    protected = manifest.get("protected_rel", ["reproduce_issue.py", "tests", "test"])
    violations = [
        p for p in changed_files
        if any(p == prot or p.startswith(prot.rstrip("/") + "/") for prot in protected)
    ]

    vcmd = [
        "docker", "run", "--rm", "--platform", DOCKER_PLATFORM,
        "--network", "none",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", f"PYTHONPATH={pp_env}",
        "-v", f"{iso_repo}:/workspace/repo:ro",
        "-w", "/workspace/repo",
        "-v", f"{test_file}:/vtests/test_suite.py:ro",
        "-v", f"{trial_dir}:/out",
        manifest["runner_image"],
        CONTAINER_PYTHON_BIN, "-m", "pytest",
        "--disable-socket", "--allow-unix-socket", "-W", "ignore",
        "-o", "addopts=",
        "-o", "filterwarnings=default",
        "-p", "no:cacheprovider",
        "-q",
        "--junitxml=/out/tests.xml",
        "/vtests/test_suite.py",
    ]
    vproc = subprocess.run(vcmd, capture_output=True, text=True, timeout=180)
    (trial_dir / "verifier.log").write_text(
        (vproc.stdout or "") + ("\n[STDERR]\n" + vproc.stderr if vproc.stderr else ""),
        encoding="utf-8",
    )

    xml_summary = H.parse_junit_xml(trial_dir / "tests.xml")
    turns, last_stop = H.parse_stream_turns(stdout_txt)
    usage = parse_usage_tokens(stdout_txt)
    xml_missing = xml_summary.get("failed_tests") == ["XML_MISSING"]
    reward = 1 if (not xml_missing and not violations and xml_summary["total"] > 0 and xml_summary["passed"] == xml_summary["total"]) else 0
    infra_error = (turns == 0 and rc != 0 and usage["input_tokens"] == 0) or xml_missing
    pass_rate = round(xml_summary["passed"] / max(xml_summary["total"], 1), 4)
    telemetry = analyze_trajectory_behavior(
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
        "turns_used": turns,
        "last_stop_reason": last_stop,
        "usage": usage,
        "changed_files": changed_files,
        "integrity_violations": violations,
        "whole_task_score": reward,
        "ut_passed": xml_summary["passed"],
        "ut_total": xml_summary["total"],
        "ut_pass_rate": pass_rate,
        "failed_tests": xml_summary["failed_tests"],
        "experience_rules_used": exp_rules_used,
        "behavioral_metrics": telemetry["behavioral_metrics"],
        "behavioral_penalty": telemetry["behavioral_penalty"],
        "shaped_reward": telemetry["shaped_reward"],
        "trajectory_quality": telemetry["trajectory_quality"],
    }
    write_json(trial_dir / "result.json", res)
    shutil.rmtree(work_root, ignore_errors=True)
    print(
        f"[STAGE3 DONE] {task_id}/{run_name}: {xml_summary['passed']}/{xml_summary['total']} "
        f"({res['ut_pass_rate']*100:.1f}%) turns={turns} edits={len(changed_files)} "
        f"pen={telemetry['behavioral_penalty']:.2f} qual={telemetry['trajectory_quality']} "
        f"elapsed={elapsed}s infra_err={infra_error}",
        flush=True,
    )
    return res


def run_stage3(
    run_dir: Path,
    max_turns: int = DEFAULT_MAX_TURNS,
    timeout_sec: int = DEFAULT_TRIAL_TIMEOUT,
    max_astra: int = 2,
    mode: str = "cheap_first",
    profile: ExperienceProfile | None = None,
    include_bucketed: bool = False,
    experience_bank: Path | None = None,
    experience_top_k: int = 5,
    agent_driver: str | None = None,
    drivers: list[str] | None = None,
) -> dict:
    prof = profile or load_profile("code_sense")
    bucket_mode = str(prof.params.get("bucket_mode", "strict_reject"))
    medium_min_gap = float(prof.params.get("medium_min_gap", 0.05))

    s2 = validate_stage2_report(json.loads((run_dir / "stage2_report.json").read_text(encoding="utf-8")))
    all_archived = [t for t in s2["tasks"] if t["status"] in ("FROZEN_PASS", "FROZEN_BUCKETED")]
    frozen_tasks = [
        t for t in all_archived
        if t["status"] == "FROZEN_PASS"
        or include_bucketed
        or (bucket_mode == "tiered_archive" and t.get("stage3_eligible"))
    ]

    # Hook 4: `rlvr_skip_screen` skips model trials completely and archives all deterministic tasks cleanly
    if prof.eval_plugin == "rlvr_skip_screen":
        dec_list = []
        bucket_entries = []
        for t in all_archived:
            dec = {
                "task_id": t["task_id"],
                "issue_source": t.get("issue_source", "github_independent_issue"),
                "qwen": None,
                "astra": None,
                "status": "SKIPPED_STAGE3",
                "reason": f"eval_plugin={prof.eval_plugin}",
            }
            binfo = classify_stage3_bucket(t.get("bucket"), dec, medium_min_gap=medium_min_gap, bucket_mode=bucket_mode)
            dec["final_bucket"] = binfo["final_bucket"]
            dec["bucket_note"] = binfo["note"]
            dec_list.append(dec)
            if binfo["final_bucket"]:
                bucket_entries.append({
                    "task_id": t["task_id"],
                    "repo": t.get("repo"),
                    "stage2_bucket": t.get("bucket"),
                    "final_bucket": binfo["final_bucket"],
                    "issue_source": t.get("issue_source", "github_independent_issue"),
                    "rlvr_eligible": binfo["rlvr_eligible"],
                    "manifest_path": t.get("manifest_path"),
                    "note": binfo["note"],
                })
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
    strong_loader = getattr(H, "load_strong_api_key", None) or H.load_sub2api_astra_key
    astra_k = strong_loader()
    qwen_k = (
        os.environ.get("REPOFORGE_CHEAP_API_KEY")
        or getattr(H, "CHEAP_API_KEY", "")
        or getattr(H, "SUB2API_QWEN_KEY", "")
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
        bypass_proxy=LLM_BYPASS_PROXY,
    )

    stage2_by_id = {t["task_id"]: t for t in all_archived}
    manifests = {
        t["task_id"]: (
            Path(t["task_dir"]),
            validate_task_manifest(json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8"))),
        )
        for t in frozen_tasks
    }
    decisions = {}
    promoted_ids = []

    eff_drivers = [d.strip() for d in (drivers or []) if d and d.strip()]
    if not eff_drivers:
        eff_drivers = [agent_driver.strip()] if (agent_driver and agent_driver.strip()) else [AGENT_DRIVER]
    primary_driver = eff_drivers[0]
    extra_drivers = eff_drivers[1:]
    extra_harness_trials: list[dict] = []

    try:
        with H.IsolatedProxyNetwork(port) as iso_net:
            if mode == "astra_only":
                print(f"[STAGE3-ASTRA] Running SOTA Astra ({MODEL_ASTRA}, driver={primary_driver}) on {len(frozen_tasks)} frozen task(s)...", flush=True)
                with cf.ThreadPoolExecutor(max_workers=min(2, len(frozen_tasks))) as ex:
                    a_futs = {
                        tid: ex.submit(
                            run_one_frozen_trial,
                            H, tdir, man,
                            short="astra", model_id=MODEL_ASTRA,
                            proxy_port=port, all_secrets=all_secrets,
                            net_name=iso_net.net_name, relay_ip=iso_net.relay_ip,
                            max_turns=max_turns, timeout_sec=timeout_sec,
                            experience_bank=experience_bank, experience_top_k=experience_top_k,
                            driver_override=primary_driver,
                        )
                        for tid, (tdir, man) in manifests.items()
                    }
                    astra_results = {tid: fut.result() for tid, fut in a_futs.items()}
                promoted_ids = list(astra_results.keys())
                for tid, ar in astra_results.items():
                    st, rsn, _ = evaluate_stage3_strong_gate(prof, ar, qr=None)
                    dec = {"task_id": tid, "qwen": None, "astra": ar, "status": st, "reason": rsn}
                    decisions[tid] = dec
                    print(f"  [GATE3-ASTRA] {tid}: {dec['status']} -> {dec['reason']}", flush=True)
            else:
                # Step 3A: Cheap-first 1-run in parallel across all Stage-2 eligible tasks
                print(f"[STAGE3A:{prof.eval_plugin}] Running cheap-first ({MODEL_QWEN}, driver={primary_driver}) 1-run on {len(frozen_tasks)} task(s)...", flush=True)
                with cf.ThreadPoolExecutor(max_workers=min(3, len(frozen_tasks))) as ex:
                    q_futs = {
                        tid: ex.submit(
                            run_one_frozen_trial,
                            H, tdir, man,
                            short="qwen_sub", model_id=MODEL_QWEN,
                            proxy_port=port, all_secrets=all_secrets,
                            net_name=iso_net.net_name, relay_ip=iso_net.relay_ip,
                            max_turns=max_turns, timeout_sec=timeout_sec,
                            experience_bank=experience_bank, experience_top_k=experience_top_k,
                            driver_override=primary_driver,
                        )
                        for tid, (tdir, man) in manifests.items()
                    }
                    qwen_results = {tid: fut.result() for tid, fut in q_futs.items()}

                for tid, qr in qwen_results.items():
                    st, rsn, promoted = evaluate_stage3_cheap_gate(prof, qr)
                    dec = {"task_id": tid, "qwen": qr, "astra": None, "status": st, "reason": rsn}
                    if promoted:
                        promoted_ids.append(tid)
                    decisions[tid] = dec
                    print(f"  [GATE3A] {tid}: {dec['status']} -> {dec['reason']}", flush=True)

                # Step 3B: Strong model 1-run ONLY on promoted tasks (capped at max_astra)
                run_astra_ids = promoted_ids[:max_astra]
                if run_astra_ids:
                    print(f"[STAGE3B:{prof.eval_plugin}] Running strong ({MODEL_ASTRA}, driver={primary_driver}) 1-run on {len(run_astra_ids)} promoted task(s)...", flush=True)
                    with cf.ThreadPoolExecutor(max_workers=min(2, len(run_astra_ids))) as ex:
                        a_futs = {
                            tid: ex.submit(
                                run_one_frozen_trial,
                                H, manifests[tid][0], manifests[tid][1],
                                short="astra", model_id=MODEL_ASTRA,
                                proxy_port=port, all_secrets=all_secrets,
                                net_name=iso_net.net_name, relay_ip=iso_net.relay_ip,
                                max_turns=max_turns, timeout_sec=timeout_sec,
                                experience_bank=experience_bank, experience_top_k=experience_top_k,
                                driver_override=primary_driver,
                            )
                            for tid in run_astra_ids
                        }
                        astra_results = {tid: fut.result() for tid, fut in a_futs.items()}

                    for tid, ar in astra_results.items():
                        dec = decisions[tid]
                        dec["astra"] = ar
                        st, rsn, gap = evaluate_stage3_strong_gate(prof, ar, qr=dec["qwen"])
                        if gap is not None:
                            dec["astra_minus_qwen_gap"] = gap
                        dec["status"] = st
                        dec["reason"] = rsn
                        if not ar["infra_error"] and 0 < len(ar.get("failed_tests") or []) <= 5:
                            try:
                                t_dir = manifests[tid][0]
                                fnr_rep = audit_trial_for_suspected_fnr(
                                    t_dir,
                                    t_dir / "model_trials" / ar["trial_name"],
                                    write_outputs=True,
                                )
                                dec["suspected_fnr_audit"] = {
                                    "summary": fnr_rep["summary"],
                                    "failed_count": fnr_rep["failed_count"],
                                    "checklist_md": str(t_dir / "model_trials" / ar["trial_name"] / "SUSPECTED_FNR_AUDIT.md"),
                                    "audit_json": str(t_dir / "model_trials" / ar["trial_name"] / "suspected_fnr_audit.json"),
                                }
                            except Exception as fnr_exc:
                                dec["suspected_fnr_audit_error"] = str(fnr_exc)[:200]
                        print(f"  [GATE3B] {tid}: {dec['status']} -> {dec['reason']}", flush=True)

            # Optional Multi-Harness Mixed Trajectory Collection (Sec 6.2.4):
            for drv_idx, alt_driver in enumerate(extra_drivers, 2):
                alt_short = "astra" if mode == "astra_only" else "qwen_sub"
                alt_model = MODEL_ASTRA if mode == "astra_only" else MODEL_QWEN
                print(f"[STAGE3-MIX] Collecting multi-harness trajectories with driver={alt_driver} on {len(manifests)} task(s)...", flush=True)
                with cf.ThreadPoolExecutor(max_workers=min(2, len(manifests))) as ex:
                    m_futs = {
                        tid: ex.submit(
                            run_one_frozen_trial,
                            H, tdir, man,
                            short=alt_short, model_id=alt_model,
                            proxy_port=port, all_secrets=all_secrets,
                            net_name=iso_net.net_name, relay_ip=iso_net.relay_ip,
                            max_turns=max_turns, timeout_sec=timeout_sec,
                            run_index=drv_idx,
                            experience_bank=experience_bank, experience_top_k=experience_top_k,
                            driver_override=alt_driver,
                            tag_driver_in_run_name=True,
                        )
                        for tid, (tdir, man) in manifests.items()
                    }
                    for tid, fut in m_futs.items():
                        tr = fut.result()
                        extra_harness_trials.append(tr)
                        decisions[tid].setdefault("extra_harness_trials", []).append(tr)
    finally:
        srv.shutdown()

    dec_list = list(decisions.values())
    bucket_entries = []
    for dec in dec_list:
        s2_rec = stage2_by_id.get(dec["task_id"], {})
        binfo = classify_stage3_bucket(
            s2_rec.get("bucket"),
            dec,
            medium_min_gap=medium_min_gap,
            bucket_mode=bucket_mode,
        )
        dec["stage2_bucket"] = s2_rec.get("bucket")
        dec["issue_source"] = s2_rec.get("issue_source", "github_independent_issue")
        dec["final_bucket"] = binfo["final_bucket"]
        dec["rlvr_eligible"] = binfo["rlvr_eligible"]
        dec["bucket_note"] = binfo["note"]
        if binfo["final_bucket"]:
            bucket_entries.append({
                "task_id": dec["task_id"],
                "repo": s2_rec.get("repo"),
                "stage2_bucket": s2_rec.get("bucket"),
                "final_bucket": binfo["final_bucket"],
                "issue_source": s2_rec.get("issue_source", "github_independent_issue"),
                "rlvr_eligible": binfo["rlvr_eligible"],
                "manifest_path": s2_rec.get("manifest_path"),
                "note": binfo["note"],
            })
    # Also retain Stage 2 non-stage3-eligible archived buckets (e.g. rlvr_train / easy_or_single_trap)
    for t in all_archived:
        if t["task_id"] not in decisions and t.get("bucket"):
            bucket_entries.append({
                "task_id": t["task_id"],
                "repo": t.get("repo"),
                "stage2_bucket": t.get("bucket"),
                "final_bucket": t.get("bucket"),
                "issue_source": t.get("issue_source", "github_independent_issue"),
                "rlvr_eligible": bool(t.get("rlvr_eligible", True)),
                "manifest_path": t.get("manifest_path"),
                "note": "archived_at_stage2",
            })

    bucket_index_path = write_bucket_index(run_dir, bucket_entries, stage="stage3") if bucket_entries else None
    bucket_counts: dict[str, int] = {}
    for item in bucket_entries:
        b = str(item["final_bucket"])
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    all_trials = [t for d in dec_list for t in (d.get("qwen"), d.get("astra")) if isinstance(t, dict)] + extra_harness_trials
    bf_enabled = bool(prof.params.get("behavioral_penalty_filter_enabled", False))
    filtered_degen = [
        str(t.get("trial_name") or "")
        for t in all_trials
        if bf_enabled and str(t.get("trajectory_quality") or "") == "degenerate"
    ]
    summary = {
        "stage": "stage3_screen_models",
        "generated_at": utc_now(),
        "mode": mode,
        "eval_plugin": prof.eval_plugin,
        "bucket_mode": bucket_mode,
        "drivers_used": eff_drivers,
        "behavioral_penalty_filter_enabled": bf_enabled,
        "filtered_degenerate_trials": filtered_degen,
        "input_frozen_count": len(frozen_tasks),
        "qwen_promoted_count": len(promoted_ids),
        "stage3_survived_count": sum(1 for d in dec_list if d["status"] in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL")),
        "bucket_counts": bucket_counts,
        "bucket_index_path": str(bucket_index_path) if bucket_index_path else None,
        "diversity_metrics": compute_diversity_metrics(all_trials),
        "behavioral_summary": summarize_behavioral_telemetry(all_trials),
        "decisions": dec_list,
    }
    write_json(run_dir / "stage3_report.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--timeout-sec", type=int, default=DEFAULT_TRIAL_TIMEOUT)
    ap.add_argument("--max-astra", type=int, default=2)
    ap.add_argument("--mode", choices=("cheap_first", "astra_only"), default="cheap_first")
    ap.add_argument("--profile", default="general_tiered")
    ap.add_argument("--enable-plugin", action="append", default=[])
    ap.add_argument("--disable-plugin", action="append", default=[])
    ap.add_argument("--include-bucketed", action="store_true", help="Also run Stage 3 trials on FROZEN_BUCKETED tasks")
    ap.add_argument("--experience-bank", default=None, help="Optional experience_bank.jsonl for blind Solver-side rule injection")
    ap.add_argument("--experience-top-k", type=int, default=5)
    ap.add_argument("--agent-driver", default=None, choices=("auto", "builtin_python", "claude_cli", "codex_cli", "custom_cmd"))
    ap.add_argument("--drivers", nargs="+", default=None, help="Multi-harness trajectory mixing drivers (e.g. --drivers builtin_python claude_cli)")
    a = ap.parse_args()
    prof = load_profile(a.profile, enable_plugins=a.enable_plugin, disable_plugins=a.disable_plugin)
    max_turns = a.max_turns or int(prof.params.get("max_turns", DEFAULT_MAX_TURNS))
    run_stage3(
        Path(a.run_dir),
        max_turns=max_turns,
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
