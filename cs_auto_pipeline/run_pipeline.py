#!/usr/bin/env python3
"""End-to-End Orchestrator & Markdown Funnel Report Generator for RepoToTask."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from coevolution_flywheel import require_train_build_split, run_coevolution_loop
from config import DEFAULT_CANDIDATE_REPOS, PIPELINE_ROOT, utc_now, write_json
from experience_plugins import load_profile
from stage0_repo_gate import run_stage0
from stage1_mine_candidates import run_stage1
from stage2_package_and_calibrate import run_stage2
from stage3_screen_models import run_stage3


def _read_json_if(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _is_code_edit(rel: str) -> bool:
    norm = str(rel).replace("\\", "/")
    if norm.startswith((".hypothesis/", ".pytest_cache/", "__pycache__/", ".git/")):
        return False
    return "/__pycache__/" not in norm and "/.pytest_cache/" not in norm and not norm.endswith(".pyc")


def _fmt_trial(tr: dict[str, Any] | None, fallback: str) -> str:
    if not tr:
        return fallback
    code_edits = [f for f in (tr.get("changed_files") or []) if _is_code_edit(f)]
    u = tr.get("usage")
    tok = f"in={u.get('input_tokens', 0)/1000:.1f}k/out={u.get('output_tokens', 0)/1000:.1f}k" if isinstance(u, dict) else "-"
    return f"{tr['ut_passed']}/{tr['ut_total']} ({tr['ut_pass_rate']*100:.1f}%) / {tr['turns_used']}t / {len(code_edits)}f / {tok}"


def _fmt_s2_row(t: dict[str, Any]) -> str:
    mc = t.get("cluster_members_caught_by_blind_ut")
    mc_lbl = f"{len(mc)} PR" if mc is not None else "单PR"
    return (
        f"| `{t['task_id']}` | `{t['repo']}` | {t['status']} | {t.get('n_blind_uts', 0)} ({t.get('n_pair_uts', 0)}) | "
        f"{len(t.get('multi_file_caught_by_blind_ut', []))}f / {mc_lbl} / {t.get('surface_partial_caught')} | "
        f"{t.get('reject_reason') or '3x 0-FNR FROZEN'} |"
    )


def _fmt_decision_row(d: dict[str, Any]) -> str:
    q_s = _fmt_trial(d.get("qwen"), "未运行（单跑强模型或跳过模式）")
    a_s = _fmt_trial(d.get("astra"), "未运行（已被前置门禁或Profile跳过）")
    gap_s = f"{d['astra_minus_qwen_gap']*100:+.1f}%" if "astra_minus_qwen_gap" in d else "-"
    b_tag = f" | bucket=`{d['final_bucket']}`" if d.get("final_bucket") else ""
    return f"| `{d['task_id']}` | {q_s} | {a_s} | {gap_s} | **{d['status']}** ({d['reason']}){b_tag} |"


def write_markdown_report(run_dir: Path, wall_sec: float) -> Path:
    s0, s1, s2, s3 = (_read_json_if(run_dir / f"stage{i}_report.json") for i in range(4))
    commits_scanned = sum(r["funnel"]["commits_scanned"] for r in s1.get("static_reports", []))
    static_passed = sum(r["funnel"]["static_passed"] for r in s1.get("static_reports", []))
    is_cluster = any(r.get("is_cluster") for r in s1.get("exec_results", []))
    s1a_desc = "同子系统2–3条Bugfix自动PR簇合成+零泄题基线" if is_cluster else "深层单PR(≥3非init文件/≥5功能hunk/≥30净逻辑行)+禁新API+不变量评分"
    s1b_desc = "断网 pytest + 成员PR独立因果消融(每成员均独立F2P)" if is_cluster else "断网 pytest + 全文件/全hunk(≤10)消融证明多陷阱"
    s3_mode = s3.get("mode", "cheap_first")
    s3a_line = (
        "| **Stage 3A 廉价初筛 (55t)** | 跳过（单跑强模型模式） | - | - | - | 0 |"
        if s3_mode == "astra_only"
        else f"| **Stage 3A 廉价初筛 (55t)** | `edited>0` 且 `<80%` 才晋级 | {s3.get('input_frozen_count', 0)} 冻结题 | {s3.get('qwen_promoted_count', 0)} 晋级 | {s3.get('input_frozen_count', 0) - s3.get('qwen_promoted_count', 0)} | Cheap 1轮/题 |"
    )

    lines = [
        "# Code Sense 自动化挖题 Pipeline 实测漏斗报告", "",
        f"- **运行目录**：`{run_dir}`",
        f"- **生成时间**：{utc_now()}",
        f"- **总耗时**：{wall_sec:.1f}s",
        "- **人工改题次数**：`0`（全程零人工点名 PR、零人工改题面/改测试）", "",
        "## 1. 四阶段总漏斗账单", "",
        "| 阶段 | 核心机制 | 输入 | 通过 | 淘汰 | 大模型开销 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        f"| **Stage 0 仓级四筛** | 去重/许可/规模/元数据 | {s0.get('input_count', 0)} 仓 | {s0.get('passed_count', 0)} 仓 | {s0.get('rejected_count', 0)} 仓 | 0 |",
        f"| **Stage 1A 静态历史挖掘** | {s1a_desc} | {commits_scanned} commits | {static_passed} 候选 | {commits_scanned - static_passed} | 0 |",
        f"| **Stage 1B 容器复现+敏感度矩阵** | {s1b_desc} | {s1.get('probed_count', 0)} 候选 | {s1.get('passed_stage1_count', 0)} 候选 | {s1.get('probed_count', 0) - s1.get('passed_stage1_count', 0)} | 0 |",
        f"| **Stage 2 自动打包+盲造Comp-UT+3x冻结** | 极简题面反泄题Lint + 盲造Comp-UT + 3x零误杀 | {s2.get('attempted_count', 0)} 候选 | {s2.get('frozen_count', 0)} 冻结题 | {s2.get('rejected_count', 0)} | 仅存活者制题 |",
        s3a_line,
        f"| **Stage 3B 强模型 SOTA 复筛 (55t)** | 禁≤18轮秒杀 | {s3.get('qwen_promoted_count', 0)} 题 | **{s3.get('stage3_survived_count', 0)} 存活** | {s3.get('qwen_promoted_count', 0) - s3.get('stage3_survived_count', 0)} | Strong 1轮/题 |", "",
        "## 2. Stage 0 仓级筛选明细", "",
        "| 仓库 | 结果 | 许可证 | `.py` 总数/核心 | 备注 |",
        "| :--- | :---: | :--- | ---: | :--- |",
        *[f"| `{r['repo']}` | {r['status']} | {r.get('license') or '-'} | {r.get('total_py', 0)}/{r.get('core_py', 0)} | {r.get('reject_reason') or 'OK'} |" for r in s0.get("repos", [])],
        "", "## 3. Stage 1B 零大模型成本多陷阱实测明细", "",
        "| 候选 | 仓库 | 状态 | F2P测试 | 可观测文件/Hunk/独立签名 | 淘汰或通过说明 |",
        "| :--- | :--- | :---: | ---: | :---: | :--- |",
        *[
            f"| `{r['candidate_id']}` | `{r['repo']}` | {r['status']} | {len(r.get('f2p_tests', []))} | "
            f"{len(r.get('observable_files', []))}/{len(r.get('observable_hunks', []))}/{r.get('unique_fail_signatures', 0)} | "
            f"{' '.join((r.get('reject_reason') or r.get('subject', '')).splitlines())[:90].replace('|', '/')} |"
            for r in s1.get("exec_results", [])
        ],
        "", "## 4. Stage 2 自动打包、盲造 Comp-UT 与 3x 零误杀冻结", "",
        "| 题目 ID | 来源仓 | 状态 | 盲造UT(含Pair) | 捕获文件 / 集群PR / 拦截浅修 | 备注 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
        *[_fmt_s2_row(t) for t in s2.get("tasks", [])],
        "", "## 5. Stage 3 廉价优先模型漏斗实测（55轮隔离容器）", "",
        "| 题目 ID | Cheap Solver (通过/轮/改文件) | Strong Solver (通过/轮/改文件) | 强弱差 | 最终判定 |",
        "| :--- | :--- | :--- | ---: | :--- |",
        *[_fmt_decision_row(d) for d in s3.get("decisions", [])],
    ]

    if bdata := _read_json_if(run_dir / "bucket_index.json"):
        lines += [
            "", "## 6. 分级分桶归档汇总 (`bucket_index.json`)", "",
            f"- **归档阶段**：`{bdata.get('stage')}` | **总归档题数**：`{bdata.get('total_archived', 0)}`", "",
            "| 题库桶 | 数量 |", "| :--- | ---: |",
            *[f"| `{bname}` | {cnt} |" for bname, cnt in sorted((bdata.get("bucket_counts") or {}).items())],
        ]

    if s4 := _read_json_if(run_dir / "stage4_coevolution_report.json"):
        lines += [
            "", "## 7. Stage 4 Verifier–Solver 双向协同飞轮汇总 (`stage4_coevolution_report.json`)", "",
            f"- **数据集划分**：`{s4.get('split')}` | **处理任务数**：`{s4.get('tasks_processed', 0)}` | **共享经验库**：`{s4.get('bank_dir')}`", "",
            "| 题目 ID | 轮次 | 收敛 | Prune | Augment | 蒸馏规则 | 难负例 | 准确率 (前→后) |",
            "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |",
            *[
                f"| `{t.get('task_id')}` | {t.get('rounds_executed', 0)} | {t.get('converged')} | "
                f"{t.get('total_pruned', 0)} | {t.get('total_augmented', 0)} | {t.get('total_experience_rules', 0)} | {t.get('total_hard_negatives', 0)} | "
                f"{(t.get('initial_verifier_metrics') or {}).get('verifier_accuracy', 0)*100:.1f}% → {(t.get('final_verifier_metrics') or {}).get('verifier_accuracy', 0)*100:.1f}% |"
                for t in (s4.get("tasks") or [])
            ],
        ]

    if rm := _read_json_if(run_dir / "reviewer_mill_report.json"):
        lines += [
            "", "## 8. Reviewer Mill 独立对抗审计汇总 (`reviewer_mill_report.json`)", "",
            f"- **审查任务数**：`{rm.get('tasks_reviewed', 0)}` | **准入 RL 池**：`{rm.get('promoted_count', 0)}` | **待验证**：`{rm.get('pending_count', 0)}` | **争议/不可解**：`{rm.get('disputed_count', 0)}` / `{rm.get('unsolvable_count', 0)}`", "",
        ]

    out_md = run_dir / "PIPELINE_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def _resolve_task_dir(raw_tdir: str, run_dir: Path) -> Path:
    cand = Path(str(raw_tdir))
    if cand.is_absolute():
        return cand
    for base in (run_dir, PIPELINE_ROOT):
        if (resolved := (base / cand).resolve()).is_dir():
            return resolved
    return cand


def run_reviewer_mill_stage(run_dir: Path, profile, *, use_llm: bool = False, run_mechanical_gate: bool = False) -> dict | None:
    """Run context-isolated Reviewer Mill across Stage 2 tasks when `reviewer_mill` plugin is enabled."""
    if not bool(profile.params.get("reviewer_mill_enabled", False)):
        return None
    s2_rep = _read_json_if(run_dir / "stage2_report.json")
    if not s2_rep:
        return None
    from reviewer_mill import review_task_and_rollouts

    reviews: list[dict[str, Any]] = []
    for t in s2_rep.get("tasks") or []:
        if not isinstance(t, dict) or not t.get("task_dir"):
            continue
        tdir = _resolve_task_dir(str(t["task_dir"]), run_dir)
        if not tdir.is_dir():
            continue
        try:
            rep = review_task_and_rollouts(tdir, use_llm=use_llm, run_mechanical_gate=run_mechanical_gate)
            reviews.append({
                "task_id": rep.get("task_id", t.get("task_id")),
                "task_dir": str(tdir),
                "mill_state": rep.get("mill_state"),
                "mill_verdict": rep.get("mill_verdict"),
                "promote_to_rl_pool": bool(rep.get("promote_to_rl_pool")),
                "taxonomy_hits": rep.get("taxonomy_hits", []),
            })
        except Exception as exc:
            print(f"[WARN] Reviewer Mill skipped {tdir}: {exc}", file=sys.stderr)
            reviews.append({
                "task_id": t.get("task_id", tdir.name),
                "task_dir": str(tdir),
                "mill_state": "error",
                "mill_verdict": "REVIEW_ERROR",
                "promote_to_rl_pool": False,
                "taxonomy_hits": [],
                "error": str(exc)[:300],
            })
    summary = {
        "stage": "reviewer_mill",
        "generated_at": utc_now(),
        "tasks_reviewed": len(reviews),
        "promoted_count": sum(1 for r in reviews if r["promote_to_rl_pool"]),
        **{f"{st}_count": sum(1 for r in reviews if r["mill_state"] == st) for st in (
            "clean",
            "usable",
            "pending",
            "disputed",
            "unsolvable",
            "error",
        )},
        "tasks": reviews,
    }
    write_json(run_dir / "reviewer_mill_report.json", summary)
    return summary


def apply_behavioral_penalty_filter(run_dir: Path, profile) -> dict | None:
    """Apply `behavioral_penalty_filter` to `stage3_report.json` and sync `bucket_index.json` accurately."""
    if not bool(profile.params.get("behavioral_penalty_filter_enabled", False)):
        return None
    s3_path = run_dir / "stage3_report.json"
    if not s3_path.is_file():
        return None
    s3 = json.loads(s3_path.read_text(encoding="utf-8"))
    filtered_tasks: list[str] = []
    filtered_set: set[str] = set()
    decisions = s3.get("decisions") or []

    for dec in decisions:
        if not isinstance(dec, dict):
            continue
        tid = str(dec.get("task_id") or "")
        astra = dec.get("astra")
        already_bf = dec.get("status") == "REJECT" and str(dec.get("reason") or "").startswith("behavioral_penalty_filter(")
        degen_pass = isinstance(astra, dict) and str(astra.get("trajectory_quality") or "") == "degenerate" and dec.get("status") in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL")
        if degen_pass:
            bpen = _safe_float(astra.get("behavioral_penalty"), 0.0)
            dec["status"] = "REJECT"
            dec["reason"] = f"behavioral_penalty_filter(degenerate, penalty={bpen:.2f})"
        if degen_pass or already_bf:
            dec["rlvr_eligible"] = False
            dec["final_bucket"] = None
            if tid and tid not in filtered_set:
                filtered_set.add(tid)
                filtered_tasks.append(tid)

    # Sync bucket_index.json (real `buckets` dict schema from task_bucketing.py, plus flat `tasks` fallback)
    bidx_path = run_dir / "bucket_index.json"
    if bidx_path.is_file():
        try:
            bidx = json.loads(bidx_path.read_text(encoding="utf-8"))
            if isinstance(bidx, dict) and isinstance(bidx.get("buckets"), dict):
                new_buckets: dict[str, list[dict[str, Any]]] = {}
                source_counts: dict[str, int] = {}
                for bname, items in bidx["buckets"].items():
                    if not isinstance(items, list):
                        continue
                    kept = [it for it in items if isinstance(it, dict) and str(it.get("task_id") or "") not in filtered_set]
                    if kept:
                        new_buckets[str(bname)] = kept
                        for it in kept:
                            src = str(it.get("issue_source") or "github_independent_issue")
                            source_counts[src] = source_counts.get(src, 0) + 1
                new_counts = {b: len(v) for b, v in sorted(new_buckets.items())}
                bidx["buckets"] = new_buckets
                bidx["bucket_counts"] = new_counts
                bidx["total_archived"] = sum(new_counts.values())
                bidx["issue_source_counts"] = source_counts
                write_json(bidx_path, bidx)
                s3["bucket_counts"] = new_counts
                buckets_root = run_dir / "buckets"
                if buckets_root.is_dir():
                    for bsub in buckets_root.iterdir():
                        idx_f = bsub / "index.json"
                        if bsub.is_dir() and idx_f.is_file():
                            kept_b = new_buckets.get(bsub.name, [])
                            write_json(
                                idx_f,
                                {
                                    "bucket": bsub.name,
                                    "stage": bidx.get("stage", "stage3"),
                                    "generated_at": utc_now(),
                                    "count": len(kept_b),
                                    "tasks": kept_b,
                                },
                            )
            elif isinstance(bidx, dict) and isinstance(bidx.get("tasks"), list):
                new_counts = {}
                for item in bidx["tasks"]:
                    if not isinstance(item, dict):
                        continue
                    if str(item.get("task_id") or "") in filtered_set:
                        item["final_bucket"] = None
                        item["rlvr_eligible"] = False
                        item["note"] = "filtered_by_behavioral_penalty_filter"
                    elif fb := item.get("final_bucket"):
                        new_counts[str(fb)] = new_counts.get(str(fb), 0) + 1
                bidx["bucket_counts"] = new_counts
                bidx["total_archived"] = sum(new_counts.values())
                write_json(bidx_path, bidx)
                s3["bucket_counts"] = new_counts
        except (OSError, json.JSONDecodeError):
            pass
    elif isinstance(s3.get("bucket_counts"), dict):
        recomputed: dict[str, int] = {}
        for dec in decisions:
            if isinstance(dec, dict) and (fb := dec.get("final_bucket")):
                recomputed[str(fb)] = recomputed.get(str(fb), 0) + 1
        s3["bucket_counts"] = recomputed

    s3["behavioral_penalty_filter_applied"] = True
    s3["filtered_degenerate_tasks"] = filtered_tasks
    s3["stage3_survived_count"] = sum(1 for d in decisions if isinstance(d, dict) and d.get("status") in ("PASS_STAGE3", "PASS_ASTRA_ANTI_KILL"))
    write_json(s3_path, s3)
    return {
        "behavioral_penalty_filter_applied": True,
        "filtered_degenerate_tasks": filtered_tasks,
        "stage3_survived_count": s3["stage3_survived_count"],
    }


def resolve_runs_root(cli_runs_dir: str | None = None) -> Path:
    """Resolve output root for pipeline runs without writing into site-packages."""
    if cli_runs_dir:
        return Path(cli_runs_dir).expanduser().resolve()
    if env_dir := (os.environ.get("REPOTOTASK_RUNS_DIR") or os.environ.get("REPOFORGE_RUNS_DIR") or "").strip():
        return Path(env_dir).expanduser().resolve()
    parts = {p.lower() for p in PIPELINE_ROOT.parts}
    in_site_packages = bool(parts & {"site-packages", "dist-packages"})
    is_source_checkout = (PIPELINE_ROOT.parent / "pyproject.toml").is_file() and not in_site_packages
    if is_source_checkout and os.access(PIPELINE_ROOT, os.W_OK):
        return PIPELINE_ROOT / "runs"
    caller_cwd = (os.environ.get("REPOTOTASK_CALLER_CWD") or os.environ.get("REPOFORGE_CALLER_CWD") or "").strip()
    base = Path(caller_cwd).expanduser().resolve() if caller_cwd else Path.cwd().resolve()
    return base / "repototask_runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=time.strftime("pilot_%Y%m%d_%H%M%S"))
    ap.add_argument(
        "--runs-dir",
        default=None,
        help="Parent directory for run outputs (defaults to ./repototask_runs when installed in site-packages, or cs_auto_pipeline/runs in a source checkout)",
    )
    ap.add_argument("--repos", nargs="+", default=DEFAULT_CANDIDATE_REPOS)
    ap.add_argument("--depth", type=int, default=350)
    ap.add_argument("--max-commits", type=int, default=300)
    ap.add_argument("--top-per-repo", type=int, default=4)
    ap.add_argument("--max-repos-exec", type=int, default=5)
    ap.add_argument("--max-stage2", type=int, default=3)
    ap.add_argument("--min-files-caught", type=int, default=3)
    ap.add_argument("--max-astra", type=int, default=1)
    ap.add_argument("--cluster", action="store_true", default=False)
    ap.add_argument("--mining-mode", choices=("deep_single", "cluster", "hybrid"), default="deep_single")
    ap.add_argument("--cluster-size", choices=(2, 3), type=int, default=2)
    ap.add_argument("--anchor-sha", default=None)
    ap.add_argument("--stage3-mode", choices=("cheap_first", "astra_only"), default="cheap_first")
    ap.add_argument("--max-turns", type=int, default=None, help="Override Stage 3 max turns (defaults to CS_DEFAULT_MAX_TURNS or profile)")
    ap.add_argument("--profile", default="general_tiered")
    ap.add_argument("--bucket-mode", choices=("strict_reject", "tiered_archive"), default=None)
    ap.add_argument("--target-frozen", type=int, default=0)
    ap.add_argument("--base-env-profile", choices=("minimal", "web_async", "scientific", "legacy_21"), default=None)
    ap.add_argument(
        "--prompt-lang",
        choices=("zh", "en"),
        default=None,
        help="Language for generated instructions and experience rules (zh | en)",
    )
    ap.add_argument("--enable-plugin", action="append", default=[])
    ap.add_argument("--disable-plugin", action="append", default=[])
    ap.add_argument("--github-token-file", default=None)
    ap.add_argument("--allow-reused-repos", action="store_true", help="Allow re-running repos seen in prior runs")
    ap.add_argument(
        "--exclude-benchmark-repos",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exclude SWE-bench 12 and historical benchmark repos in Stage 0 (overrides profile)",
    )
    ap.add_argument(
        "--skip-license-audit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip Stage 0 open-source license enforcement (useful for private repositories)",
    )
    ap.add_argument("--stage2-workers", type=int, default=1, help="Concurrent candidate workers in Stage 2 (1=serial)")
    ap.add_argument("--experience-bank", default=None, help="Optional experience_bank.jsonl injected blindly into Stage 3 Solver")
    ap.add_argument("--failure-cards", action="append", default=[], help="Optional failure-card JSONL fed back into Stage 1A")
    ap.add_argument("--experience-top-k", type=int, default=5)
    ap.add_argument("--split", choices=("train_build", "held_out_eval"), default="train_build")
    ap.add_argument("--coevolution-rounds", type=int, default=0, help="If >0 on split=train_build, run Stage 4 coevolution loop")
    ap.add_argument("--coevolution-auto-augment", action="store_true")
    ap.add_argument("--coevolution-apply-to-task", action="store_true")
    ap.add_argument("--coevolution-seed-ablation-traps", action="store_true")
    ap.add_argument("--skip-stage3", action="store_true")
    a = ap.parse_args()
    if a.github_token_file:
        os.environ["CS_GITHUB_TOKEN_FILE"] = a.github_token_file
    if a.coevolution_rounds > 0:
        require_train_build_split(a.split)

    overrides = {
        k: v
        for k, v in (
            ("bucket_mode", a.bucket_mode),
            ("base_env_profile", a.base_env_profile),
            ("prompt_lang", a.prompt_lang),
        )
        if v is not None
    }
    if a.exclude_benchmark_repos is not None:
        overrides["stage0_exclude_benchmark_repos"] = a.exclude_benchmark_repos
    if a.skip_license_audit is not None:
        overrides["stage0_skip_license_audit"] = a.skip_license_audit
    prof = load_profile(a.profile, enable_plugins=a.enable_plugin, disable_plugins=a.disable_plugin, param_overrides=overrides or None)
    run_dir = resolve_runs_root(a.runs_dir) / a.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()

    run_stage0(
        run_dir,
        a.repos,
        depth=a.depth,
        exclude_benchmark_repos=prof.params.get("stage0_exclude_benchmark_repos"),
        skip_license_audit=prof.params.get("stage0_skip_license_audit"),
        dedup_previous_runs=not a.allow_reused_repos,
        require_base_smoke=prof.params.get("stage0_require_base_smoke"),
    )
    run_stage1(
        run_dir,
        max_commits=a.max_commits,
        top_per_repo=a.top_per_repo,
        max_repos_exec=a.max_repos_exec,
        cluster_mode=a.cluster,
        cluster_size=a.cluster_size,
        anchor_sha=a.anchor_sha,
        mining_mode=a.mining_mode,
        profile=prof,
        failure_cards_paths=a.failure_cards or None,
    )
    run_stage2(
        run_dir,
        max_tasks=a.max_stage2,
        min_files_caught=a.min_files_caught,
        profile=prof,
        target_frozen=a.target_frozen,
        bucket_mode=a.bucket_mode,
        max_workers=a.stage2_workers,
    )
    if not a.skip_stage3:
        env_mt = (os.environ.get("CS_DEFAULT_MAX_TURNS") or "").strip()
        eff_max_turns = int(a.max_turns) if a.max_turns else (int(env_mt) if env_mt.isdigit() else int(prof.params.get("max_turns", 55)))
        run_stage3(
            run_dir,
            max_turns=eff_max_turns,
            max_astra=a.max_astra,
            mode=a.stage3_mode,
            profile=prof,
            experience_bank=Path(a.experience_bank) if a.experience_bank else None,
            experience_top_k=a.experience_top_k,
        )
        apply_behavioral_penalty_filter(run_dir, prof)
    if a.coevolution_rounds > 0 and not a.skip_stage3:
        bank_dir = run_dir / "coevolution"
        s2_rep = _read_json_if(run_dir / "stage2_report.json")
        coevo_tasks = []
        for t in s2_rep.get("tasks") or []:
            tdir = _resolve_task_dir(str(t["task_dir"]), run_dir) if isinstance(t, dict) and t.get("task_dir") else None
            if not tdir or not (tdir / "version_manifest.json").is_file() or not (tdir / "model_trials").is_dir():
                continue
            print(f"[STAGE4-COEVO] Evolving {t['task_id']} (max_rounds={a.coevolution_rounds}, split={a.split})...", flush=True)
            coevo_tasks.append(run_coevolution_loop(
                tdir,
                max_rounds=a.coevolution_rounds,
                split=a.split,
                profile=prof,
                auto_augment=a.coevolution_auto_augment,
                regrade_in_docker=True,
                apply_to_task=a.coevolution_apply_to_task,
                bank_dir=bank_dir,
                seed_ablation_traps=a.coevolution_seed_ablation_traps,
            ))
        write_json(
            run_dir / "stage4_coevolution_report.json",
            {
                "stage": "stage4_coevolution_flywheel",
                "generated_at": utc_now(),
                "split": a.split,
                "max_rounds": a.coevolution_rounds,
                "bank_dir": str(bank_dir),
                "tasks_processed": len(coevo_tasks),
                "tasks": [{k: v for k, v in x.items() if k != "rounds"} for x in coevo_tasks],
            },
        )
    run_reviewer_mill_stage(run_dir, prof, run_mechanical_gate=True)
    wall = round(time.time() - t0, 2)
    md = write_markdown_report(run_dir, wall)
    print(f"\n[COMPLETE] Pipeline finished in {wall}s -> {md}", flush=True)


if __name__ == "__main__":
    main()
