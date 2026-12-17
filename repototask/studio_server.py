#!/usr/bin/env python3
"""Zero-dependency local HTTP + SSE server for RepoToTask Studio (`repototask ui`)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_ROOT / "cs_auto_pipeline"
UI_DIST_INDEX = Path(__file__).resolve().parent / "ui_dist" / "index.html"
WEB_DIST_INDEX = REPO_ROOT / "web" / "dist" / "index.html"

_HARBOR_META_RE = re.compile(
    r"^(task_id|difficulty|source_repository|commit_sha|bucket|reward_mode|"
    r"exported_at|proof_traps_count|proof_alternatives_count|allow_internet)\s*="
)
_ISSUE_RE = re.compile(r"#(\d+)")
_SAFE_PROFILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PLACEHOLDER_PREFIXES = ("your_", "<your", "replace_", "change_me", "placeholder", "todo_", "sk-your-", "sk-xxx", "ghp_xxx")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    except (OSError, json.JSONDecodeError):
        return []
    return rows


def _norm_text(val: str) -> str:
    return re.sub(r"\s+", " ", (val or "").strip()).lower()


def _hash_fields(fields: list[Any]) -> str:
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and any(
        (path / name).is_file()
        for name in ("stage0_report.json", "stage1_report.json", "stage2_report.json", "stage3_report.json")
    )


def discover_run_dirs(base_dir: Path) -> list[dict[str, str]]:
    """Discover valid run directories under base_dir (with unique readable IDs)."""
    base = base_dir.expanduser().resolve()
    found: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _add(label: str, path: Path) -> None:
        rp = path.resolve()
        if rp in seen_paths:
            return
        seen_paths.add(rp)
        found.append((label, rp))

    if _is_run_dir(base):
        _add(base.name, base)
    scan_roots = [base]
    if _is_run_dir(base) and base.parent.is_dir():
        scan_roots.append(base.parent)
    for root in scan_roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and _is_run_dir(child):
                _add(child.name, child)
            elif child.is_dir() and (child / "runs").is_dir():
                for nested in sorted((child / "runs").iterdir()):
                    if _is_run_dir(nested):
                        _add(f"{child.name}/{nested.name}", nested)
    return [{"id": label, "name": label, "path": str(p)} for label, p in found]


def _extract_trial(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    total = int(raw.get("ut_total") or 0)
    passed = int(raw.get("ut_passed") or 0)
    if total <= 0:
        return None
    return {
        "passed": passed,
        "total": total,
        "seconds": round(float(raw.get("elapsed_sec") or 0.0), 1),
        "turns": int(raw.get("turns_used") or 0),
        "timedOut": bool(raw.get("timed_out", False)),
    }


def _extract_harbor(run_dir: Path, task_id: str) -> dict[str, str] | None:
    candidates = [
        (run_dir / "harbor_formal" / task_id / "task.toml", "task.toml"),
        (run_dir / "harbor_evolved_preview" / f"{task_id}.preview" / "task.preview.toml", "task.preview.toml"),
        (run_dir / "harbor_preview" / f"{task_id}.preview" / "task.preview.toml", "task.preview.toml"),
    ]
    for fp, fname in candidates:
        if fp.is_file():
            try:
                lines = [
                    ln for ln in fp.read_text(encoding="utf-8").splitlines()
                    if _HARBOR_META_RE.match(ln.strip())
                ]
                return {"file": fname, "metadata": "\n".join(lines)}
            except OSError:
                continue
    return None


def _read_text_truncated(path: Path, max_chars: int = 32000) -> str | None:
    if not path.is_file():
        return None
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > max_chars:
            return txt[:max_chars] + f"\n\n... (已截断，总长 {len(txt)} 字符)"
        return txt
    except OSError:
        return None


def build_task_detail(run_dir: Path, task_id: str) -> dict[str, Any]:
    """Read real per-task artifacts (instruction, UT, Oracle, mechanical gate, next step)."""
    if not task_id or "/" in task_id or "\\" in task_id or ".." in task_id:
        raise ValueError("Invalid task_id")
    tdir = run_dir / "tasks" / task_id
    if not tdir.is_dir():
        return {"taskId": task_id, "exists": False}

    instruction = _read_text_truncated(tdir / "instruction.md", 16000) or ""
    repro = _read_text_truncated(tdir / "reproduce_issue.py", 12000) or ""

    # Generated UT: prefer latest evolved suite if present, else frozen tests/test_suite.py
    ut_file = "tests/test_suite.py"
    ut_code = _read_text_truncated(tdir / "tests" / "test_suite.py", 32000) or ""
    coevo_suites = sorted((tdir / "coevolution").glob("round_*/test_suite_evolved.py")) if (tdir / "coevolution").is_dir() else []
    if coevo_suites:
        latest = coevo_suites[-1]
        ut_file = latest.relative_to(tdir).as_posix()
        ut_code = _read_text_truncated(latest, 32000) or ut_code

    oracle_patch = _read_text_truncated(tdir / "solution" / "orig_test.patch", 24000) or ""
    golden_patch = _read_text_truncated(tdir / "solution" / "golden.patch", 24000) or ""

    traps = sorted(p.name for p in (tdir / "traps").glob("*.patch")) if (tdir / "traps").is_dir() else []
    alts = sorted(p.name for p in (tdir / "alternatives").glob("*.patch")) if (tdir / "alternatives").is_dir() else []
    review = _read_json(tdir / "review_report.json") or {}

    return {
        "taskId": task_id,
        "exists": True,
        "instruction": instruction,
        "reproduceScript": repro,
        "ut": {"file": ut_file, "code": ut_code, "testCount": ut_code.count("def test_")},
        "oracle": {"origTestPatch": oracle_patch, "goldenPatch": golden_patch},
        "mechanicalGate": {
            "traps": traps,
            "alternatives": alts,
            "millState": review.get("mill_state") or "unknown",
            "millVerdict": review.get("mill_verdict") or "",
            "promoteToRlPool": bool(review.get("promote_to_rl_pool", False)),
            "recommendedActions": review.get("recommended_actions") or [],
            "rules": [
                "空提交（Baseline）必须在离线 Docker 容器中触发真实测试失败（base = 0）",
                "人类参考解（golden.patch）必须连续 2 次全部通过（solve = 1），杜绝偶发误杀",
                "traps/*.patch 中所有已知缺陷/逃逸补丁必须 100% 被拦截（整题判 0）",
                "alternatives/*.patch 中所有独立等价解必须 100% 放行，防止过约束写死实现",
            ],
        },
    }


def build_run_snapshot(run_dir: Path) -> dict[str, Any]:
    """Build a sanitized, frontend-compatible snapshot dict from a pipeline run directory."""
    s0 = _read_json(run_dir / "stage0_report.json") or {}
    s1 = _read_json(run_dir / "stage1_report.json") or {}
    s2 = _read_json(run_dir / "stage2_report.json") or {}
    s3 = _read_json(run_dir / "stage3_report.json") or {}
    s3_weak = _read_json(run_dir / "stage3_report_qwen.json") or {}
    bucket_idx = _read_json(run_dir / "bucket_index.json") or {}

    final_bucket_by_tid: dict[str, dict[str, Any]] = {}
    for bname, items in (bucket_idx.get("buckets") or {}).items():
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and item.get("task_id"):
                final_bucket_by_tid[str(item["task_id"])] = {
                    "finalBucket": str(item.get("final_bucket") or bname),
                    "rlvrEligible": bool(item.get("rlvr_eligible", bname == "rlvr_train")),
                }

    exec_by_cid = {
        str(r.get("candidate_id")): r
        for r in (s1.get("exec_results") or [])
        if isinstance(r, dict) and r.get("candidate_id")
    }
    strong_by_tid = {
        str(d.get("task_id")): d
        for d in (s3.get("decisions") or [])
        if isinstance(d, dict) and d.get("task_id")
    }
    weak_by_tid = {
        str(d.get("task_id")): d
        for d in (s3_weak.get("decisions") or [])
        if isinstance(d, dict) and d.get("task_id")
    }

    tasks: list[dict[str, Any]] = []
    for idx, t in enumerate(s2.get("tasks") or [], start=1):
        if not isinstance(t, dict):
            continue
        task_id = str(t.get("task_id") or f"TASK-{idx}")
        cid = str(t.get("candidate_id") or "")
        cand = exec_by_cid.get(cid, {})
        ablation = []
        for k, row in (cand.get("ablation_summary") or {}).items():
            if not isinstance(row, dict):
                continue
            ablation.append({
                "key": str(k),
                "file": str(row.get("target") or ""),
                "passed": int(row.get("passed_f2p_count") or 0),
                "failed": int(row.get("failed_f2p_count") or 0),
            })
        subject = str(t.get("subject") or "")
        m = _ISSUE_RE.search(subject)
        issue = m.group(1) if m else str(idx)
        status = str(t.get("status") or "UNKNOWN")

        strong_dec = strong_by_tid.get(task_id, {})
        weak_dec = weak_by_tid.get(task_id, {})
        strong_trial = _extract_trial(strong_dec.get("astra") or strong_dec.get("strong"))
        weak_trial = _extract_trial(weak_dec.get("qwen") or strong_dec.get("qwen") or weak_dec.get("weak"))

        tests_payload = None
        if status != "REJECT" and strong_trial and weak_trial:
            tests_payload = {
                "strong": strong_trial,
                "weak": weak_trial,
                "pairs": int(t.get("n_pair_uts") or 0),
                "bucket": str(t.get("bucket") or "default"),
            }
        harbor = _extract_harbor(run_dir, task_id) if status != "REJECT" else None
        fb = final_bucket_by_tid.get(task_id, {})
        review_summary = None
        rep_path = run_dir / "tasks" / task_id / "review_report.json"
        if rep_path.is_file():
            rr = _read_json(rep_path) or {}
            mg = rr.get("mechanical_gate") or {}
            review_summary = {
                "millVerdict": str(rr.get("mill_verdict") or ""),
                "promoteToRlPool": bool(rr.get("promote_to_rl_pool", False)),
                "passed": bool(mg.get("passed", False)),
                "nopFailed": bool(mg.get("nop_failed", False)),
                "goldenAllPassed": bool(mg.get("golden_all_passed", False)),
                "trapsTotal": int(mg.get("traps_total") or 0),
                "trapsRejected": int(mg.get("traps_rejected") or 0),
                "alternativesTotal": int(mg.get("alternatives_total") or 0),
                "alternativesAccepted": int(mg.get("alternatives_accepted") or 0),
                "missingProofs": [str(x) for x in (mg.get("missing_proofs") or [])],
            }
        rlvr_eligible = bool(fb.get("rlvrEligible", False)) or bool(
            review_summary and review_summary.get("promoteToRlPool")
        )
        tasks.append({
            "repo": str(t.get("repo") or ""),
            "issue": issue,
            "id": task_id,
            "status": status,
            "rejectReason": str(t.get("reject_reason") or ""),
            "finalBucket": "rlvr_train" if rlvr_eligible else (fb.get("finalBucket") or (str(t.get("bucket") or "") if status != "REJECT" else "rejected")),
            "rlvrEligible": rlvr_eligible,
            "reviewSummary": review_summary,
            "ablation": ablation,
            "tests": tests_payload,
            "harbor": harbor,
        })

    # Stage 4 coevolution rounds (pick first task that has coevolution round reports)
    rounds: list[dict[str, Any]] = []
    round_reports: list[dict[str, Any]] = []
    tasks_root = run_dir / "tasks"
    if tasks_root.is_dir():
        for tdir in sorted(tasks_root.iterdir()):
            coevo_dir = tdir / "coevolution"
            if not coevo_dir.is_dir():
                continue
            rfiles = sorted(coevo_dir.glob("round_*/coevolution_report.json"))
            if not rfiles:
                continue
            loaded = [r for fp in rfiles if (r := _read_json(fp)) is not None]
            if loaded:
                round_reports = loaded
                metrics_seq = [loaded[0].get("verifier_metrics") or {}] + [
                    r.get("after_verifier_metrics") or {} for r in loaded
                ]
                for m in metrics_seq:
                    counts = m.get("counts") if isinstance(m.get("counts"), dict) else {}
                    rounds.append({
                        "escape": round(float(m.get("escape_rate") or 0.0) * 100, 1),
                        "accuracy": round(float(m.get("verifier_accuracy") or 0.0) * 100, 1),
                        "rejection": round(float(m.get("false_rejection_rate") or 0.0) * 100, 1),
                        "caught": int(counts.get("TN_CAUGHT") or 0),
                        "total": int(m.get("buggy_rollouts") or 0),
                    })
                break

    # Experience bank & hard negatives (strictly redacted: no patches or paths)
    raw_rules = _read_jsonl(run_dir / "coevolution" / "experience_bank.jsonl")
    rules = []
    rule_hashes = set()
    for r in raw_rules:
        layer = str(r.get("layer") or "L1")
        anti = str(r.get("anti_pattern") or "").strip()
        contract = str(r.get("violated_contract") or "").strip()
        guard = str(r.get("guardrail_check") or "").strip()
        if not (anti or contract or guard):
            continue
        rules.append({
            "layer": layer,
            "anti_pattern": anti,
            "violated_contract": contract,
            "guardrail_check": guard,
        })
        rule_hashes.add(_hash_fields([layer, _norm_text(anti), _norm_text(contract), _norm_text(guard)]))

    raw_pairs = _read_jsonl(run_dir / "coevolution" / "hard_negatives.jsonl")
    pair_hashes = set()
    for p in raw_pairs:
        pair_hashes.add(_hash_fields([
            str(p.get("task_id") or ""),
            _norm_text(str(p.get("instruction") or "")),
            str(p.get("chosen_patch") or "").replace("\r\n", "\n").strip(),
            str(p.get("rejected_patch") or "").replace("\r\n", "\n").strip(),
        ]))

    static_reports = s1.get("static_reports") or []
    commits_scanned = sum(
        int((x.get("funnel") or {}).get("commits_scanned") or 0)
        for x in static_reports if isinstance(x, dict)
    )
    static_passed = sum(
        int((x.get("funnel") or {}).get("static_passed") or 0)
        for x in static_reports if isinstance(x, dict)
    )
    funnel = [
        commits_scanned,
        static_passed,
        int(s1.get("probed_count") or 0),
        int(s1.get("passed_stage1_count") or 0),
    ]
    repos = [str(r.get("repo") or "") for r in (s0.get("repos") or []) if isinstance(r, dict) and r.get("repo")]
    static_by_repo = {
        str(sr.get("repo")): sr
        for sr in static_reports
        if isinstance(sr, dict) and sr.get("repo")
    }
    docker_builds = s1.get("docker_builds") if isinstance(s1.get("docker_builds"), dict) else {}
    exec_list = [r for r in (s1.get("exec_results") or []) if isinstance(r, dict)]
    tasks_by_repo: dict[str, list[dict[str, Any]]] = {}
    for tk in tasks:
        tasks_by_repo.setdefault(tk["repo"], []).append({
            "id": tk["id"],
            "issue": tk["issue"],
            "status": tk["status"],
            "finalBucket": tk.get("finalBucket") or "",
            "rlvrEligible": bool(tk.get("rlvrEligible", False)),
        })

    repo_details: list[dict[str, Any]] = []
    for r0 in (s0.get("repos") or []):
        if not isinstance(r0, dict) or not r0.get("repo"):
            continue
        rname = str(r0["repo"])
        sr = static_by_repo.get(rname, {})
        db = docker_builds.get(rname) if isinstance(docker_builds.get(rname), dict) else {}
        cands = [
            {
                "candidateId": str(c.get("candidate_id") or ""),
                "commitSha": str(c.get("commit_sha") or "")[:10],
                "subject": str(c.get("subject") or ""),
                "status": str(c.get("status") or ""),
                "rejectReason": str(c.get("reject_reason") or ""),
                "f2pCount": len(c.get("f2p_tests") or []),
            }
            for c in exec_list
            if str(c.get("repo") or "") == rname
        ]
        repo_details.append({
            "repo": rname,
            "status": str(r0.get("status") or "UNKNOWN"),
            "rejectReason": str(r0.get("reject_reason") or ""),
            "license": str(r0.get("license") or "Unknown"),
            "totalPy": int(r0.get("total_py") or 0),
            "corePy": int(r0.get("core_py") or 0),
            "headSha": str(r0.get("head_sha") or "")[:10],
            "stage0ElapsedSec": round(float(r0.get("elapsed_sec") or 0.0), 2),
            "docker": {
                "image": str(db.get("image") or ""),
                "note": str(db.get("note") or ""),
                "depRepairAttempts": int(db.get("dep_repair_attempts") or 0),
            },
            "funnel": sr.get("funnel") if isinstance(sr.get("funnel"), dict) else {},
            "candidates": cands,
            "tasks": tasks_by_repo.get(rname, []),
        })

    times = []
    for rep in [s0, s1, s2, s3, *round_reports]:
        ts = str(rep.get("generated_at") or "")
        if len(ts) >= 19:
            times.append(ts[11:19])

    return {
        "runName": run_dir.name,
        "repos": repos,
        "repoDetails": repo_details,
        "funnel": funnel,
        "times": times,
        "tasks": tasks,
        "rounds": rounds,
        "rules": rules,
        "uniqueRules": len(rule_hashes),
        "pairs": len(raw_pairs),
        "uniquePairs": len(pair_hashes),
    }


def list_profiles() -> list[dict[str, str]]:
    """List available pipeline profiles from cs_auto_pipeline/profiles."""
    prof_dir = PIPELINE_DIR / "profiles"
    out: list[dict[str, str]] = []
    if not prof_dir.is_dir():
        return out
    for fp in sorted(prof_dir.glob("*.json")):
        data = _read_json(fp) or {}
        out.append({
            "name": fp.stem,
            "description": str(data.get("description") or fp.stem),
        })
    return out


def _secret_configured(env: dict[str, str], keys: tuple[str, ...]) -> bool:
    for k in keys:
        val = (env.get(k) or "").strip()
        if not val:
            continue
        low = val.lower()
        if any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES):
            continue
        return True
    return False


def collect_doctor_status() -> dict[str, Any]:
    """Return redacted local environment diagnostics (never exposes secret values)."""
    docker_bin = shutil.which("docker")
    base_image_ok = False
    if docker_bin:
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", "repototask-base:v1"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            base_image_ok = proc.returncode == 0
            if not base_image_ok:
                proc2 = subprocess.run(
                    ["docker", "image", "inspect", "repoforge-base:v1"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                base_image_ok = proc2.returncode == 0
        except (OSError, subprocess.SubprocessError):
            base_image_ok = False

    env = dict(os.environ)
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        try:
            for raw in env_file.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            pass

    gh_ok = _secret_configured(env, ("GITHUB_TOKEN", "GH_TOKEN"))
    llm_ok = _secret_configured(
        env,
        ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "REPOTOTASK_API_KEY", "LLM_API_KEY"),
    )
    return {
        "python": {
            "ok": sys.version_info >= (3, 10),
            "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        },
        "docker": {
            "ok": bool(docker_bin),
            "baseImageReady": base_image_ok,
        },
        "githubToken": {"configured": gh_ok},
        "llmGateway": {
            "configured": llm_ok,
            "baseUrl": (env.get("REPOTOTASK_LLM_BASE_URL") or env.get("LLM_BASE_URL") or "").strip(),
        },
        "profiles": list_profiles(),
    }


def _detect_local_proxy() -> str:
    """Best-effort detection of macOS local HTTPS proxy port for GitHub access."""
    if sys.platform != "darwin" or not shutil.which("scutil"):
        return ""
    try:
        out = subprocess.check_output(["scutil", "--proxy"], text=True, timeout=2)
        for line in out.splitlines():
            if "HTTPSPort" in line:
                parts = line.split(":")
                if len(parts) == 2 and parts[1].strip().isdigit():
                    return f"http://127.0.0.1:{parts[1].strip()}"
    except (OSError, subprocess.SubprocessError):
        return ""
    return ""


def _read_dotenv_map(env_file: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not env_file.is_file():
        return data
    try:
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            data[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        return {}
    return data


def read_env_settings() -> dict[str, Any]:
    """Return non-secret .env settings and redacted booleans for secret keys."""
    env_file = REPO_ROOT / ".env"
    file_map = _read_dotenv_map(env_file)
    merged = dict(os.environ)
    merged.update(file_map)
    return {
        "envPath": ".env",
        "llmBaseUrl": (merged.get("REPOTOTASK_LLM_BASE_URL") or merged.get("LLM_BASE_URL") or "").strip(),
        "llmApiMode": (merged.get("REPOTOTASK_LLM_API_MODE") or "chat").strip() or "chat",
        "modelStrong": (merged.get("REPOTOTASK_MODEL_STRONG") or "").strip(),
        "modelCheap": (merged.get("REPOTOTASK_MODEL_CHEAP") or "").strip(),
        "modelFlash": (merged.get("REPOTOTASK_MODEL_FLASH") or "").strip(),
        "cheapBaseUrl": (merged.get("REPOTOTASK_CHEAP_BASE_URL") or merged.get("REPOFORGE_CHEAP_BASE_URL") or "").strip(),
        "cheapApiMode": (merged.get("REPOTOTASK_CHEAP_API_MODE") or merged.get("REPOFORGE_CHEAP_API_MODE") or "chat").strip() or "chat",
        "githubProxy": (merged.get("CS_GITHUB_PROXY") or merged.get("HTTPS_PROXY") or "").strip(),
        "bypassLlmProxy": (merged.get("REPOFORGE_LLM_BYPASS_PROXY") or "").strip() in ("1", "true", "TRUE", "yes"),
        "llmKeyConfigured": _secret_configured(
            merged, ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "REPOTOTASK_API_KEY", "LLM_API_KEY")
        ),
        "cheapKeyConfigured": _secret_configured(
            merged, ("REPOTOTASK_CHEAP_API_KEY", "REPOFORGE_CHEAP_API_KEY", "CS_CHEAP_API_KEY")
        ),
        "githubTokenConfigured": _secret_configured(merged, ("GITHUB_TOKEN", "GH_TOKEN")),
        "detectedProxy": _detect_local_proxy(),
    }


def save_env_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Safely update whitelisted keys in RepoForge/.env with 0600 permissions (never returns secrets)."""
    env_file = REPO_ROOT / ".env"
    updates: dict[str, str] = {}

    def _clean(val: Any) -> str:
        s = str(val or "").strip()
        if any(ch in s for ch in ("\n", "\r")):
            raise ValueError("配置值不能包含换行符")
        return s

    if "llmBaseUrl" in payload:
        updates["REPOTOTASK_LLM_BASE_URL"] = _clean(payload.get("llmBaseUrl"))
    if "llmApiMode" in payload:
        mode = _clean(payload.get("llmApiMode")) or "chat"
        if mode not in ("chat", "responses"):
            raise ValueError("Invalid llmApiMode")
        updates["REPOTOTASK_LLM_API_MODE"] = mode
    if "modelStrong" in payload:
        updates["REPOTOTASK_MODEL_STRONG"] = _clean(payload.get("modelStrong"))
    if "modelCheap" in payload:
        updates["REPOTOTASK_MODEL_CHEAP"] = _clean(payload.get("modelCheap"))
    if "modelFlash" in payload:
        updates["REPOTOTASK_MODEL_FLASH"] = _clean(payload.get("modelFlash"))
    if "cheapBaseUrl" in payload:
        updates["REPOTOTASK_CHEAP_BASE_URL"] = _clean(payload.get("cheapBaseUrl"))
    if "cheapApiMode" in payload:
        cmode = _clean(payload.get("cheapApiMode"))
        if cmode and cmode not in ("chat", "responses"):
            raise ValueError("Invalid cheapApiMode")
        updates["REPOTOTASK_CHEAP_API_MODE"] = cmode
    if "githubProxy" in payload:
        updates["CS_GITHUB_PROXY"] = _clean(payload.get("githubProxy"))
    if "bypassLlmProxy" in payload:
        updates["REPOFORGE_LLM_BYPASS_PROXY"] = "1" if payload.get("bypassLlmProxy") else "0"

    # Secrets: only overwrite when user explicitly typed a non-empty new value
    new_llm_key = _clean(payload.get("llmApiKey"))
    if new_llm_key:
        updates["OPENAI_API_KEY"] = new_llm_key
    new_cheap_key = _clean(payload.get("cheapApiKey"))
    if new_cheap_key:
        updates["REPOTOTASK_CHEAP_API_KEY"] = new_cheap_key
    new_gh_token = _clean(payload.get("githubToken"))
    if new_gh_token:
        updates["GITHUB_TOKEN"] = new_gh_token

    existing_lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.is_file() else []
    seen: set[str] = set()
    out_lines: list[str] = []
    for raw in existing_lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.partition("=")[0].strip()
            if k in updates:
                if updates[k]:
                    out_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        out_lines.append(raw)
    for k, v in updates.items():
        if k not in seen and v:
            out_lines.append(f"{k}={v}")

    env_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(env_file, 0o600)
    except OSError:
        pass
    return read_env_settings()


def fetch_available_models(payload: dict[str, Any]) -> dict[str, Any]:
    """Query an OpenAI-compatible /models endpoint using stdlib urllib (never returns secrets)."""
    base_url = str(payload.get("llmBaseUrl") or "").strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("请先填写有效的接口地址（http:// 或 https://）")
    api_key = str(payload.get("llmApiKey") or "").strip()
    key_scope = str(payload.get("keyScope") or "strong").strip()
    if not api_key:
        file_map = _read_dotenv_map(REPO_ROOT / ".env")
        key_names = (
            ("REPOTOTASK_CHEAP_API_KEY", "REPOFORGE_CHEAP_API_KEY", "CS_CHEAP_API_KEY", "OPENAI_API_KEY")
            if key_scope == "cheap"
            else ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "REPOTOTASK_API_KEY", "LLM_API_KEY")
        )
        for k in key_names:
            val = (file_map.get(k) or os.environ.get(k) or "").strip()
            if val and not any(val.lower().startswith(p) for p in _PLACEHOLDER_PREFIXES):
                api_key = val
                break
    bypass = bool(payload.get("bypassLlmProxy", False))
    models_url = base_url if base_url.endswith("/models") else f"{base_url}/models"
    req = urllib.request.Request(models_url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if bypass
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=8) as resp:
            raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"拉取模型列表失败：{exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("接口返回的不是有效 JSON") from exc
    items = parsed.get("data") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    ids: list[str] = []
    seen: set[str] = set()
    if isinstance(items, list):
        for item in items:
            mid = str(item.get("id") or item.get("name") or "").strip() if isinstance(item, dict) else str(item).strip()
            if mid and mid not in seen:
                seen.add(mid)
                ids.append(mid)
    ids.sort()
    return {"models": ids, "count": len(ids)}


def _infer_stage_from_line(line: str, current: str) -> str:
    low = line.lower()
    if any(k in low for k in ("harbor", "export", "task.toml")):
        return "OUT"
    if any(k in low for k in ("stage 4", "stage4", "coevolution", "mechanical gate", "evolve", "review")):
        return "S4"
    if any(k in low for k in ("stage 3", "stage3", "model_trials", "strong", "weak", "screen")):
        return "S3"
    if any(k in low for k in ("stage 2", "stage2", "freeze", "frozen", "blind", "branchcov", "calibration")):
        return "S2"
    if any(k in low for k in ("stage 1", "stage1", "ablation", "f2p", "mine", "candidate", "docker build")):
        return "S1"
    if any(k in low for k in ("stage 0", "stage0", "repo_gate", "license", "clone")):
        return "S0"
    return current


class JobManager:
    """Manage background `repototask` subprocesses with unbuffered SSE log broadcasting."""

    def __init__(self, default_runs_dir: Path) -> None:
        self.default_runs_dir = default_runs_dir
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            out = []
            for j in reversed(list(self._jobs.values())):
                elapsed = round(
                    (j.get("endedTs") or now) - float(j.get("startedTs") or now),
                    1,
                )
                raw_lines = j["logs"]
                # Prefer latest non-command output line so user sees actual progress rather than the CLI invocation
                meaningful = next(
                    (ln for ln in reversed(raw_lines) if ln.strip() and not ln.startswith("$ ")),
                    raw_lines[-1] if raw_lines else "",
                )
                out.append({
                    "id": j["id"],
                    "action": j.get("action", "mine"),
                    "repo": j["repo"],
                    "taskId": j.get("taskId", ""),
                    "profile": j["profile"],
                    "status": j["status"],
                    "currentStage": j.get("currentStage", "S0"),
                    "latestLine": meaningful,
                    "elapsedSec": max(0.0, elapsed),
                    "returncode": j["returncode"],
                    "startedAt": j["startedAt"],
                    "command": j["command"],
                    "logCount": len(raw_lines),
                })
            return out

    def start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action") or "mine").strip()
        if action not in ("mine", "eval", "evolve", "review", "export", "snapshot"):
            raise ValueError("Invalid action")

        profile = str(payload.get("profile") or "general_tiered").strip()
        if not _SAFE_PROFILE_RE.match(profile):
            raise ValueError("Invalid profile name")

        lang = str(payload.get("promptLang") or "zh").strip()
        if lang not in ("zh", "en"):
            lang = "zh"

        run_name = str(payload.get("runName") or "").strip()
        task_id = str(payload.get("taskId") or "").strip()
        repo = str(payload.get("repo") or "").strip()

        def _resolve_run_dir() -> Path:
            target_run = self.default_runs_dir
            if run_name:
                for item in discover_run_dirs(self.default_runs_dir):
                    if item["id"] == run_name:
                        target_run = Path(item["path"])
                        break
            if not target_run.is_dir():
                raise ValueError(f"Run directory not found: {run_name or target_run.name}")
            return target_run

        def _resolve_task_dir() -> Path:
            if not task_id or "/" in task_id or "\\" in task_id or ".." in task_id:
                raise ValueError("Invalid taskId")
            target_run = _resolve_run_dir()
            tdir = target_run / "tasks" / task_id
            if not tdir.is_dir():
                raise ValueError(f"Task directory not found: {task_id}")
            return tdir

        if action == "mine":
            if not repo or any(ch in repo for ch in ("\n", "\r", ";", "|", "&", "`", "$")):
                raise ValueError("Invalid repository argument")
            depth = max(1, min(1000, int(payload.get("depth") or 200)))
            skip_eval = bool(payload.get("skipEval", False))
            coevo_rounds = max(0, min(5, int(payload.get("coevolutionRounds") or 0)))
            max_tasks = max(1, min(50, int(payload.get("maxTasks") or 2)))
            out_runs_dir = self.default_runs_dir.parent if _is_run_dir(self.default_runs_dir) else self.default_runs_dir
            cmd = [
                sys.executable, "-u", "-m", "repototask", "mine", repo,
                "--profile", profile,
                "--depth", str(depth),
                "--max-tasks", str(max_tasks),
                "--prompt-lang", lang,
                "--runs-dir", str(out_runs_dir),
            ]
            if skip_eval:
                cmd.append("--skip-eval")
            if coevo_rounds > 0:
                cmd.extend(["--coevolution-rounds", str(coevo_rounds)])
        elif action == "eval":
            rdir = _resolve_run_dir()
            driver = str(payload.get("driver") or "auto").strip()
            if driver not in ("auto", "builtin_python", "claude_cli", "codex_cli"):
                raise ValueError("Invalid driver")
            max_turns = max(5, min(120, int(payload.get("maxTurns") or 55)))
            cmd = [
                sys.executable, "-u", "-m", "repototask", "eval",
                "--run-dir", str(rdir),
                "--profile", profile,
                "--max-turns", str(max_turns),
            ]
            if driver != "auto":
                cmd.extend(["--driver", driver])
            if bool(payload.get("includeBucketed", True)):
                cmd.append("--include-bucketed")
            if bool(payload.get("useExperienceBank", True)):
                bank_path = rdir / "experience_bank.jsonl"
                if bank_path.is_file():
                    cmd.extend(["--experience-bank", str(bank_path)])
            if not repo:
                repo = run_name or rdir.name
        elif action == "evolve":
            tdir = _resolve_task_dir()
            rounds = max(1, min(5, int(payload.get("coevolutionRounds") or 2)))
            cmd = [
                sys.executable, "-u", "-m", "repototask", "evolve",
                "--task-dir", str(tdir),
                "--max-rounds", str(rounds),
                "--profile", profile,
                "--prompt-lang", lang,
            ]
        elif action == "review":
            tdir = _resolve_task_dir()
            cmd = [
                sys.executable, "-u", "-m", "repototask", "review",
                "--task-dir", str(tdir),
                "--run-mechanical-gate",
            ]
        elif action == "snapshot":
            if not repo or any(ch in repo for ch in ("\n", "\r", ";", "|", "&", "`", "$")):
                raise ValueError("请填写有效的本地 Git 仓库路径")
            base_ref = str(payload.get("baseRef") or "HEAD").strip() or "HEAD"
            fix_ref = str(payload.get("fixRef") or "").strip()
            query = str(payload.get("query") or "").strip()
            if not query:
                raise ValueError("请填写一句话 Bug 问题描述")
            out_base = self.default_runs_dir.parent if _is_run_dir(self.default_runs_dir) else self.default_runs_dir
            snap_out = out_base / "snapshots"
            cmd = [
                sys.executable, "-u", "-m", "repototask", "snapshot", repo,
                "--base-ref", base_ref,
                "--out-dir", str(snap_out),
                "--query", query,
            ]
            if fix_ref:
                cmd.extend(["--fix-ref", fix_ref])
            if bool(payload.get("deidentify", True)):
                cmd.append("--deidentify-query")
        else:
            tdir = _resolve_task_dir()
            out_dir = tdir.parent.parent / "harbor_exports"
            cmd = [
                sys.executable, "-u", "-m", "repototask", "export",
                "--format", "harbor",
                "--task-dir", str(tdir),
                "--out", str(out_dir),
            ]

        initial_stage = {
            "mine": "S0",
            "eval": "S3",
            "evolve": "S4",
            "review": "S4",
            "export": "OUT",
            "snapshot": "S2",
        }.get(action, "S0")
        display_args = cmd[4:]
        job_id = uuid.uuid4().hex[:10]
        cond = threading.Condition()
        started_at = time.strftime("%H:%M:%S")
        job: dict[str, Any] = {
            "id": job_id,
            "action": action,
            "repo": repo or task_id,
            "taskId": task_id,
            "profile": profile,
            "status": "running",
            "currentStage": initial_stage,
            "returncode": None,
            "startedAt": started_at,
            "startedTs": time.time(),
            "endedTs": None,
            "command": " ".join(["repototask", *display_args]),
            "logs": [
                f"[{started_at}] 正在执行 {action}（{repo or task_id}），等待子进程实时输出...",
                f"$ repototask {' '.join(display_args)}",
            ],
            "cond": cond,
            "proc": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _runner() -> None:
            try:
                child_env = dict(os.environ)
                child_env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                )
                job["proc"] = proc
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line = raw.rstrip("\r\n")
                    with cond:
                        job["logs"].append(line)
                        job["currentStage"] = _infer_stage_from_line(line, job["currentStage"])
                        cond.notify_all()
                rc = proc.wait()
                with cond:
                    if job["status"] != "stopped":
                        job["status"] = "completed" if rc == 0 else "failed"
                    job["returncode"] = rc
                    job["endedTs"] = time.time()
                    job["logs"].append(f"[{time.strftime('%H:%M:%S')}] 任务结束，退出码: {rc}")
                    cond.notify_all()
            except Exception as exc:  # pragma: no cover
                with cond:
                    job["status"] = "failed"
                    job["returncode"] = -1
                    job["logs"].append(f"[error] {exc}")
                    cond.notify_all()

        threading.Thread(target=_runner, daemon=True).start()
        return {
            "id": job_id,
            "status": "running",
            "currentStage": initial_stage,
            "command": job["command"],
        }

    def _terminate_proc(self, proc: Any) -> None:
        if not proc or proc.poll() is not None:
            return
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, 15)
            else:
                proc.terminate()
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass

    def stop_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            return False
        proc = job.get("proc")
        cond: threading.Condition = job["cond"]
        with cond:
            job["status"] = "stopped"
            job["endedTs"] = time.time()
            job["logs"].append("[stopped by user]")
            cond.notify_all()
        self._terminate_proc(proc)
        return True

    def stop_all(self) -> int:
        """Terminate all running child jobs cleanly on server restart/shutdown."""
        with self._lock:
            running = [j for j in self._jobs.values() if j.get("status") == "running"]
        for job in running:
            cond: threading.Condition = job["cond"]
            with cond:
                job["status"] = "stopped"
                job["endedTs"] = time.time()
                job["logs"].append("[stopped on server restart]")
                cond.notify_all()
            self._terminate_proc(job.get("proc"))
        return len(running)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._jobs.get(job_id)


def _locate_ui_html() -> Path | None:
    if UI_DIST_INDEX.is_file():
        return UI_DIST_INDEX
    if WEB_DIST_INDEX.is_file():
        return WEB_DIST_INDEX
    return None


def make_handler(runs_dir: Path, jobs: JobManager) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP handler bound to the given runs_dir and JobManager."""
    resolved_runs = runs_dir.expanduser().resolve()

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_bytes: bytes, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def _resolve_target_run(self, query: dict[str, list[str]]) -> Path | None:
            run_id = (query.get("run") or [""])[0].strip()
            available = discover_run_dirs(resolved_runs)
            if run_id:
                for item in available:
                    if item["id"] == run_id:
                        return Path(item["path"])
            if available:
                return Path(available[0]["path"])
            return resolved_runs if _is_run_dir(resolved_runs) else None

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                ui_fp = _locate_ui_html()
                if ui_fp is None:
                    msg = (
                        "<!doctype html><html><body style='font-family:sans-serif;padding:32px'>"
                        "<h2>RepoToTask Studio UI 未编译</h2>"
                        "<p>请先在 <code>web/</code> 目录执行 <code>npm install &amp;&amp; npm run build</code>。</p>"
                        "</body></html>"
                    ).encode("utf-8")
                    self._send_html(msg, HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_html(ui_fp.read_bytes())
                return

            if path == "/api/health":
                self._send_json({"ok": True, "runsDir": str(resolved_runs)})
                return

            if path == "/api/runs":
                self._send_json({"runs": discover_run_dirs(resolved_runs)})
                return

            if path == "/api/snapshot":
                target = self._resolve_target_run(query)
                if target is None:
                    self._send_json({"error": "No valid run directory found", "runs": []}, HTTPStatus.NOT_FOUND)
                    return
                snap = build_run_snapshot(target)
                snap["availableRuns"] = [r["id"] for r in discover_run_dirs(resolved_runs)]
                self._send_json(snap)
                return

            if path == "/api/task-detail":
                target = self._resolve_target_run(query)
                task_id = (query.get("task_id") or [""])[0].strip()
                if target is None or not task_id:
                    self._send_json({"error": "Missing run or task_id"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self._send_json(build_task_detail(target, task_id))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/doctor":
                self._send_json(collect_doctor_status())
                return

            if path == "/api/env":
                self._send_json(read_env_settings())
                return

            if path == "/api/profiles":
                self._send_json({"profiles": list_profiles()})
                return

            if path == "/api/jobs":
                self._send_json({"jobs": jobs.list_jobs()})
                return

            if path.startswith("/api/jobs/") and path.endswith("/stream"):
                job_id = path.split("/")[3]
                job = jobs.get_job(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                cond: threading.Condition = job["cond"]
                idx = 0
                try:
                    while True:
                        with cond:
                            while idx >= len(job["logs"]) and job["status"] == "running":
                                cond.wait(timeout=1.0)
                            batch = job["logs"][idx:]
                            idx = len(job["logs"])
                            status = job["status"]
                        for line in batch:
                            event = json.dumps({"line": line, "status": status}, ensure_ascii=False)
                            self.wfile.write(f"data: {event}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        if status != "running":
                            done = json.dumps({"done": True, "status": status, "returncode": job["returncode"]})
                            self.wfile.write(f"event: done\ndata: {done}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            break
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/jobs":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                    res = jobs.start_job(payload)
                    self._send_json(res, HTTPStatus.CREATED)
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path.startswith("/api/jobs/") and path.endswith("/stop"):
                job_id = path.split("/")[3]
                ok = jobs.stop_job(job_id)
                self._send_json({"stopped": ok}, HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND)
                return

            if path == "/api/env":
                client_ip = self.client_address[0] if self.client_address else ""
                if client_ip not in ("127.0.0.1", "::1"):
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                    res = save_env_settings(payload)
                    self._send_json({"ok": True, "env": res, "doctor": collect_doctor_status()})
                except (ValueError, json.JSONDecodeError, OSError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/env/models":
                client_ip = self.client_address[0] if self.client_address else ""
                if client_ip not in ("127.0.0.1", "::1"):
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                    self._send_json(fetch_available_models(payload))
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/shutdown":
                client_ip = self.client_address[0] if self.client_address else ""
                if client_ip not in ("127.0.0.1", "::1"):
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                stopped_count = jobs.stop_all()
                self._send_json({"stopping": True, "stoppedJobs": stopped_count})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return StudioHandler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve_studio(
    runs_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    """Start the local RepoToTask Studio HTTP server."""
    jobs = JobManager(default_runs_dir=runs_dir.expanduser().resolve())
    handler = make_handler(runs_dir, jobs)
    server = _ReusableThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"RepoToTask Studio running at {url}")
    print(f"  runs-dir : {runs_dir.expanduser().resolve()}")
    print("  press Ctrl+C to stop")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping RepoToTask Studio...")
    finally:
        jobs.stop_all()
        server.server_close()
    return 0
