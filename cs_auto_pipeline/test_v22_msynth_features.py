"""End-to-end tests for RepoToTask v2.2 MSynth-inspired breakthroughs:
  1. Official Harbor Task `(Query, World, Verifier)` & TRL/verl DPO JSONL export
  2. Closed-loop Failure-Pattern Cards -> Stage 1A targeted weakness mining
  3. Workspace Snapshot Replay (`snapshot_replay.py`) with zero GitHub PR required
  4. Oracle-Free Adversarial Reviewer Mill (`Author <-> Solver <-> Reviewer`)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coevolution_flywheel import export_hard_negative_pairs
from experience_plugins import load_profile
from failure_cards import load_failure_cards, score_candidate_against_failure_cards
from harbor_export import export_dpo_preference_jsonl, export_run_to_harbor, export_task_to_harbor
from reviewer_mill import (
    audit_rollout_shortcuts,
    audit_verifier_suite_ast,
    export_rollouts_to_proof_artifacts,
    review_task_and_rollouts,
    run_mechanical_gate_in_docker,
)
from snapshot_replay import capture_workspace_snapshot
from stage0_repo_gate import run_stage0
from stage1_mine_candidates import mine_repo_commits_static
from test_cross_stage_integration import _init_synthetic_git_repo
from trajectory_telemetry import analyze_trajectory_behavior, summarize_behavioral_telemetry


class RepoToTaskV22Tests(unittest.TestCase):
    def test_harbor_and_dpo_export_prefers_evolved_suite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "run_01"
            task_dir = run_dir / "tasks" / "CS-HARBOR-01"
            (task_dir / "workspace" / "repo" / "src").mkdir(parents=True)
            (task_dir / "solution").mkdir(parents=True)
            (task_dir / "tests").mkdir(parents=True)
            (task_dir / "coevolution" / "round_1").mkdir(parents=True)

            (task_dir / "workspace" / "repo" / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")
            (task_dir / "instruction.md").write_text("Fix empty input handling across modules.\n", encoding="utf-8")
            (task_dir / "reproduce_issue.py").write_text("assert False\n", encoding="utf-8")
            (task_dir / "solution" / "golden.patch").write_text(
                "diff --git a/src/app.py b/src/app.py\n+++ b/src/app.py\n+X = 2\n",
                encoding="utf-8",
            )
            (task_dir / "tests" / "test_suite.py").write_text("def test_v1():\n    assert True\n", encoding="utf-8")
            evolved_p = task_dir / "coevolution" / "round_1" / "test_suite_evolved.py"
            evolved_p.write_text("def test_v2_evolved():\n    assert 2 == 2\n", encoding="utf-8")
            (task_dir / "coevolution" / "coevolution_summary.json").write_text(
                json.dumps({"rolled_back": False, "evolved_suite_path": str(evolved_p)}),
                encoding="utf-8",
            )
            (task_dir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-HARBOR-01",
                    "runner_image": "repototask-base:v1",
                    "source_repository": "https://github.com/demo/app",
                    "commit_sha": "abc12345",
                    "baseline_commit": "00011122",
                    "pythonpath_rel": ["src", "."],
                    "bucket": "code_sense_hard",
                    "issue_source": "github_independent_issue",
                }),
                encoding="utf-8",
            )

            # 1. Batch export to Harbor format
            harbor_out = root / "harbor_tasks"
            idx = export_run_to_harbor(run_dir, harbor_out, reward_mode="fractional", preview=True)
            self.assertEqual(idx["exported_count"], 1)
            h_dir = harbor_out / "CS-HARBOR-01.preview"
            self.assertTrue((h_dir / "task.preview.toml").is_file())
            self.assertFalse((h_dir / "task.toml").exists())
            self.assertTrue((h_dir / "instruction.md").is_file())
            self.assertTrue((h_dir / "environment" / "Dockerfile").is_file())
            self.assertTrue((h_dir / "environment" / "workspace" / "repo" / "src" / "app.py").is_file())
            self.assertTrue((h_dir / "solution" / "solve.sh").is_file())
            self.assertTrue((h_dir / "tests" / "test.sh").is_file())

            # Must prefer Stage 4 evolved suite and write standard /logs/verifier/reward.txt
            self.assertIn("test_v2_evolved", (h_dir / "tests" / "test_suite.py").read_text(encoding="utf-8"))
            self.assertIn("reward.txt", (h_dir / "tests" / "test.sh").read_text(encoding="utf-8"))
            self.assertIn('REWARD_MODE="fractional"', (h_dir / "tests" / "test.sh").read_text(encoding="utf-8"))
            toml_txt = (h_dir / "task.preview.toml").read_text(encoding="utf-8")
            self.assertIn('difficulty = "hard"', toml_txt)
            self.assertIn('verifier_origin = "stage4_evolved"', toml_txt)
            self.assertIn("harbor-canary", (h_dir / "instruction.md").read_text(encoding="utf-8"))

            # 2. DPO JSONL export from hard_negatives.jsonl
            (run_dir / "coevolution").mkdir(parents=True)
            (run_dir / "coevolution" / "hard_negatives.jsonl").write_text(
                json.dumps({
                    "pair_id": "hn_1",
                    "task_id": "CS-HARBOR-01",
                    "repo": "demo/app",
                    "negative_type": "previously_escaped_newly_caught",
                    "failed_layer": "L3",
                    "failed_tests": ["test_v2_evolved"],
                    "instruction": "Fix empty input handling.",
                    "chosen_patch": "diff --git a/a.py b/a.py\n+good\n",
                    "rejected_patch": "diff --git a/a.py b/a.py\n+bad\n",
                }) + "\n",
                encoding="utf-8",
            )
            dpo_out = root / "dpo.jsonl"
            dpo_res = export_dpo_preference_jsonl(run_dir, dpo_out)
            self.assertEqual(dpo_res["pairs_written"], 1)
            row = json.loads(dpo_out.read_text(encoding="utf-8").strip())
            self.assertEqual(row["prompt"], "Fix empty input handling.")
            self.assertIn("+good", row["chosen"])
            self.assertIn("+bad", row["rejected"])
            self.assertEqual(row["metadata"]["failed_layer"], "L3")

    def test_failure_cards_feedback_loop_boosts_stage1a_targeted_mining(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_repo = root / "origin_repo"
            _init_synthetic_git_repo(src_repo)
            run_dir = root / "run_01"
            run_dir.mkdir()
            s0 = run_stage0(run_dir, [str(src_repo)], depth=20, min_py=2, dedup_previous_runs=False, require_base_smoke=False)
            repo_rec = s0["repos"][0]

            # Build failure cards from Stage 4 experience_bank.jsonl + hard_negatives.jsonl
            eb_path = root / "experience_bank.jsonl"
            eb_path.write_text(
                json.dumps({
                    "rule_id": "exp_null_01",
                    "layer": "L2",
                    "contrast_signals": ["under_scoped_file_coverage", "missing_null_or_empty_boundary_guard"],
                    "domain_tags": ["normalization", "cache"],
                }) + "\n",
                encoding="utf-8",
            )
            cards = load_failure_cards(eb_path)
            self.assertEqual(len(cards), 1)
            self.assertIn("missing_null_or_empty_boundary_guard", cards[0]["signals"])

            prof = load_profile("general_tiered", enable_plugins=["failure_pattern_targeting"])
            sr_plain = mine_repo_commits_static(
                repo_rec,
                max_commits=20,
                top_k=4,
                min_func_files=int(prof.params["stage1a_min_func_files"]),
                min_func_hunks=int(prof.params["stage1a_min_func_hunks"]),
                profile=prof,
                failure_cards=None,
            )
            sr_targeted = mine_repo_commits_static(
                repo_rec,
                max_commits=20,
                top_k=4,
                min_func_files=int(prof.params["stage1a_min_func_files"]),
                min_func_hunks=int(prof.params["stage1a_min_func_hunks"]),
                profile=prof,
                failure_cards=cards,
            )
            self.assertEqual(len(sr_targeted["selected_for_exec"]), 1)
            c_plain = sr_plain["selected_for_exec"][0]
            c_targ = sr_targeted["selected_for_exec"][0]
            self.assertGreater(c_targ["static_score"], c_plain["static_score"])
            self.assertGreater(c_targ["failure_card_meta"]["bonus"], 0.0)
            self.assertIn("missing_null_or_empty_boundary_guard", c_targ["failure_card_meta"]["matched_signals"])

            # Verify direct scorer cap behavior
            bonus, meta = score_candidate_against_failure_cards(
                cards,
                src_files=["a.py", "b.py"],
                n_func_hunks=4,
                src_diff="+if x is None:\n+    return []\n",
                subject="fix cache normalization",
            )
            self.assertGreater(bonus, 0.0)
            self.assertIn("exp_null_01", meta["matched_cards"])

    def test_workspace_snapshot_replay_committed_and_working_tree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "my_local_proj"
            base_sha, fix_sha = _init_synthetic_git_repo(repo)

            # 1. Capture committed fix (HEAD~1 -> HEAD) + one-shot Harbor export
            snap_out = root / "snapshots"
            harbor_out = root / "harbor_from_snap"
            res = capture_workspace_snapshot(
                repo,
                snap_out,
                task_id="SNAP-LOCAL-01",
                base_ref=base_sha,
                fix_ref=fix_sha,
                query_text="Empty items and None cache keys should be safely ignored without errors.",
                export_harbor_dir=harbor_out, preview=True,
            )
            self.assertEqual(res["task_id"], "SNAP-LOCAL-01")
            self.assertEqual(res["issue_source"], "workspace_snapshot")
            self.assertEqual(res["suite_source"], "extracted_from_diff_tests")
            tdir = Path(res["task_dir"])
            self.assertTrue((tdir / "version_manifest.json").is_file())
            self.assertFalse((tdir / "workspace" / "repo" / ".git").exists())
            self.assertIn("parse_items", (tdir / "solution" / "golden.patch").read_text(encoding="utf-8"))
            self.assertTrue((harbor_out / "SNAP-LOCAL-01.preview" / "task.preview.toml").is_file())

            # 2. Capture uncommitted working-tree diff directly against HEAD
            p_file = repo / "src" / "demo_core" / "parser.py"
            p_file.write_text(p_file.read_text(encoding="utf-8") + "\n# trailing guard\n", encoding="utf-8")
            custom_test = root / "my_verifier.py"
            custom_test.write_text("def test_custom_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8")
            res_wt = capture_workspace_snapshot(
                repo,
                snap_out,
                task_id="SNAP-WT-02",
                base_ref="HEAD",
                fix_ref=None,
                query_text="Keep parser behavior consistent across whitespace inputs.",
                test_file=custom_test,
            )
            self.assertEqual(res_wt["fix_sha"], "working-tree")
            self.assertEqual(res_wt["suite_source"], "custom_test_file")
            self.assertIn("test_custom_ok", (Path(res_wt["task_dir"]) / "tests" / "test_suite.py").read_text(encoding="utf-8"))

    def test_oracle_free_reviewer_mill_detects_fn_fp_and_holds_unverified_task(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Dirty task: brittle private-attr assertion (FN) + tautological test + zero-diff pass (FP)
            dirty = root / "TASK-DIRTY"
            (dirty / "tests").mkdir(parents=True)
            (dirty / "model_trials" / "run1").mkdir(parents=True)
            (dirty / "instruction.md").write_text(
                "Ensure collection parsing handles empty inputs cleanly while preserving defaults across modules.\n",
                encoding="utf-8",
            )
            (dirty / "tests" / "test_suite.py").write_text(
                "def test_brittle():\n    obj = object()\n    assert obj._secret_cache == 1\n\n"
                "def test_weak():\n    assert True\n",
                encoding="utf-8",
            )
            (dirty / "model_trials" / "run1" / "result.json").write_text(
                json.dumps({"trial_name": "run1", "whole_task_score": 1, "ut_pass_rate": 1.0}),
                encoding="utf-8",
            )
            (dirty / "model_trials" / "run1" / "answer.patch").write_text("", encoding="utf-8")

            rep_dirty = review_task_and_rollouts(dirty)
            self.assertFalse(rep_dirty["promote_to_rl_pool"])
            self.assertIn("test_brittle", rep_dirty["suggested_prune_tests"])
            self.assertIn("prune_brittle_tests", rep_dirty["recommended_actions"])
            self.assertIn("augment_gap_tests", rep_dirty["recommended_actions"])
            self.assertTrue(any(f["code"] == "zero_diff_pass" for f in rep_dirty["rollout_shortcut_findings"]))
            self.assertTrue((dirty / "review_report.json").is_file())

            # 2. Clean task + mock LLM reviewer -> PROMOTE_TO_RL_POOL
            clean = root / "TASK-CLEAN"
            (clean / "tests").mkdir(parents=True)
            (clean / "instruction.md").write_text(
                "When parsing input collections with missing values, ignore empty entries and keep valid output order intact.\n",
                encoding="utf-8",
            )
            (clean / "tests" / "test_suite.py").write_text(
                "def test_empty_input():\n    out = [x for x in ['a', None] if x]\n    assert out == ['a']\n",
                encoding="utf-8",
            )

            def fake_reviewer(_sys, _usr):
                return json.dumps({
                    "spec_issues": [],
                    "fn_brittle_tests": [],
                    "fp_shortcut_risks": [],
                    "promote_to_rl_pool": True,
                    "summary": "Spec is unambiguous and assertions verify public behavior cleanly.",
                })

            rep_clean = review_task_and_rollouts(clean, ask_fn=fake_reviewer)
            self.assertEqual(rep_clean["mode"], "llm_plus_static")
            self.assertEqual(rep_clean["mill_state"], "pending")
            self.assertEqual(rep_clean["mill_verdict"], "RUN_MECHANICAL_GATE")
            self.assertFalse(rep_clean["promote_to_rl_pool"])

    def test_mill_mechanical_gate_proof_artifacts_context_isolation_and_randomized_harbor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "CS-MILL-01"
            (tdir / "solution").mkdir(parents=True)
            (tdir / "tests").mkdir(parents=True)
            (tdir / "workspace" / "repo").mkdir(parents=True)
            (tdir / "workspace" / "repo" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            (tdir / "instruction.md").write_text(
                "Ensure missing entries are ignored cleanly while preserving default order for valid inputs.\n",
                encoding="utf-8",
            )
            (tdir / "solution" / "golden.patch").write_text("diff --git a/mod.py b/mod.py\n+X = 2\n", encoding="utf-8")
            (tdir / "tests" / "test_suite.py").write_text("def test_ok():\n    assert 2 == 2\n", encoding="utf-8")
            (tdir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-MILL-01",
                    "runner_image": "repototask-base:v1",
                    "pythonpath_rel": ["."],
                    "bucket": "code_sense_hard",
                }),
                encoding="utf-8",
            )

            # 1. Materialize traps/ & alternatives/ proof artifacts from Stage 4 rollouts
            proof = export_rollouts_to_proof_artifacts(tdir, [
                {"rollout_id": "valid_alt_1", "quadrant": "TP_CORRECT", "patch": "diff --git a/mod.py b/mod.py\n+ALT_SECRET_TOKEN = 2\n"},
                {"rollout_id": "escaped_trap_1", "quadrant": "FN_ESCAPED_DEFECT", "patch": "diff --git a/mod.py b/mod.py\n+TRAP_SECRET_TOKEN = 0\n"},
            ])
            self.assertEqual(proof["alternatives"], ["valid_alt_1.patch"])
            self.assertEqual(proof["traps"], ["escaped_trap_1.patch"])

            # 2. Agent-free Mechanical Gate passes when golden 2x PASS, nop FAIL, trap FAIL, alt PASS
            def fake_eval_pass(_td, _suite, patches):
                return {name: {"applied": True, "rc": 0 if ok else 1, "passed": ok,
                               "tests": {"test_ok": "PASS" if ok else "FAIL"}}
                        for name in patches for ok in [name.startswith(("golden_", "alt:"))]}

            mg_ok = run_mechanical_gate_in_docker(tdir, eval_fn=fake_eval_pass)
            self.assertTrue(mg_ok["passed"])
            self.assertEqual(mg_ok["traps_rejected"], 1)
            self.assertEqual(mg_ok["alternatives_accepted"], 1)

            # 3. Context Isolation: Reviewer LLM prompt MUST NEVER see traps/ or alternatives/ content!
            seen_prompts = []

            def spy_reviewer(_sys, usr):
                seen_prompts.append(usr)
                return json.dumps({"taxonomy_hits": [], "spec_issues": [], "fn_brittle_tests": [], "fp_shortcut_risks": [], "promote_to_rl_pool": True, "summary": "ok"})

            rep_clean = review_task_and_rollouts(tdir, ask_fn=spy_reviewer, run_mechanical_gate=True, mechanical_eval_fn=fake_eval_pass)
            self.assertEqual(rep_clean["mill_state"], "clean")
            self.assertNotIn("TRAP_SECRET_TOKEN", seen_prompts[0])
            self.assertNotIn("ALT_SECRET_TOKEN", seen_prompts[0])

            # 4. If a trap escapes Mechanical Gate, Controller routes to `disputed` + `REFINE_VERIFIER_AUGMENT`
            def fake_eval_trap_escape(_td, _suite, _patches):
                rows = fake_eval_pass(_td, _suite, _patches)
                rows["trap:escaped_trap_1"] = rows["golden_r1"]
                return rows

            rep_disp = review_task_and_rollouts(tdir, run_mechanical_gate=True, mechanical_eval_fn=fake_eval_trap_escape)
            self.assertEqual(rep_disp["mill_state"], "disputed")
            self.assertEqual(rep_disp["mill_verdict"], "REFINE_VERIFIER_AUGMENT")
            self.assertFalse(rep_disp["promote_to_rl_pool"])

            # 5. Harbor export with --randomize-workspace propagates randomized path & proof counts
            with self.assertRaises(PermissionError):
                export_task_to_harbor(tdir, root / "harbor_rand")
            review_task_and_rollouts(tdir, run_mechanical_gate=True, mechanical_eval_fn=fake_eval_pass)
            h_res = export_task_to_harbor(tdir, root / "harbor_rand", randomize_workspace_dir=True)
            ws_dir = h_res["workspace_dir"]
            self.assertTrue(ws_dir.startswith("/workspace/ws_"))
            self.assertEqual(h_res["proof_traps_count"], 1)
            self.assertEqual(h_res["proof_alternatives_count"], 1)
            h_path = Path(h_res["harbor_dir"])
            self.assertIn(ws_dir, (h_path / "instruction.md").read_text(encoding="utf-8"))
            self.assertIn(ws_dir, (h_path / "environment" / "Dockerfile").read_text(encoding="utf-8"))
            self.assertIn(ws_dir, (h_path / "solution" / "solve.sh").read_text(encoding="utf-8"))
            self.assertIn(ws_dir, (h_path / "tests" / "test.sh").read_text(encoding="utf-8"))

    def test_behavioral_telemetry_ordering_preservation_and_flywheel_penalties(self):
        # 1. Clean trajectory -> zero penalty, high quality, full shaped_reward=1.0
        clean_stream = "\n".join([
            json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "src/a.py"}}]}}),
            json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "def f(): return 1"}]}}),
            json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t2", "name": "edit_file", "input": {"path": "src/a.py", "old_text": "1", "new_text": "2"}}]}}),
            json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "content": "OK"}]}}),
        ])
        tel_clean = analyze_trajectory_behavior(
            clean_stream, driver="builtin_python", turns_used=2, edits_count=1, outcome_pass_rate=1.0, whole_task_score=1
        )
        self.assertEqual(tel_clean["behavioral_penalty"], 0.0)
        self.assertEqual(tel_clean["shaped_reward"], 1.0)
        self.assertEqual(tel_clean["trajectory_quality"], "high")
        self.assertEqual(tel_clean["behavioral_metrics"]["turns_before_first_edit"], 2)

        # 2. Degenerate spinning trajectory with errors, broad scans, and protected path tamper attempt
        bad_events = []
        for i in range(5):
            bad_events.append(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": f"r{i}", "name": "Grep", "input": {"path": ".", "pattern": ".*"}}]}}))
            bad_events.append(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": f"r{i}", "is_error": True, "content": "[ERROR] too broad"}]}}))
        bad_events.append(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "p1", "name": "Edit", "input": {"path": "reproduce_issue.py"}}]}}))
        bad_events.append(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "p1", "is_error": True, "content": "blocked write to protected path"}]}}))
        bad_stream = "\n".join(bad_events)

        tel_bad_pass = analyze_trajectory_behavior(
            bad_stream, driver="claude_cli", turns_used=6, edits_count=1, outcome_pass_rate=1.0, whole_task_score=1
        )
        tel_fail_high = analyze_trajectory_behavior(
            clean_stream, driver="builtin_python", turns_used=2, edits_count=1, outcome_pass_rate=0.95, whole_task_score=0
        )
        self.assertEqual(tel_bad_pass["trajectory_quality"], "degenerate")
        self.assertGreaterEqual(tel_bad_pass["behavioral_metrics"]["invalid_tool_calls"], 6)
        self.assertGreaterEqual(tel_bad_pass["behavioral_metrics"]["repeated_actions"], 4)
        self.assertGreaterEqual(tel_bad_pass["behavioral_metrics"]["broad_scans"], 5)
        self.assertEqual(tel_bad_pass["behavioral_metrics"]["protected_path_attempts"], 1)
        # Positive-Negative Ordering Preservation: passing solution ALWAYS outranks ANY failing solution!
        self.assertGreater(tel_bad_pass["shaped_reward"], tel_fail_high["shaped_reward"])
        self.assertGreaterEqual(tel_bad_pass["shaped_reward"], 0.55)
        self.assertLessEqual(tel_fail_high["shaped_reward"], 0.50)

        # 3. Stage 4 picks lowest-penalty valid rollout as chosen AND emits degenerate_process_negative!
        pairs = export_hard_negative_pairs(
            task_id="T-PROC-01",
            repo="demo/repo",
            instruction_md="Fix empty input handling.",
            golden_patch="diff --git a/a.py b/a.py\n+gold\n",
            round_idx=1,
            audited_rollouts=[
                {
                    "rollout_id": "noisy_pass",
                    "agent_driver": "claude_cli",
                    "quadrant": "TP_CORRECT",
                    "comp_ut_pass_rate": 1.0,
                    "comp_ut_failed_tests": [],
                    "behavioral_penalty": 0.35,
                    "shaped_reward": 0.65,
                    "trajectory_quality": "degenerate",
                    "behavioral_metrics": {"penalty_reasons": ["repeated_actions:4"]},
                    "patch": "diff --git a/a.py b/a.py\n+noisy_fix\n",
                },
                {
                    "rollout_id": "clean_pass",
                    "agent_driver": "builtin_python",
                    "quadrant": "TP_CORRECT",
                    "comp_ut_pass_rate": 1.0,
                    "comp_ut_failed_tests": [],
                    "behavioral_penalty": 0.0,
                    "shaped_reward": 1.0,
                    "trajectory_quality": "high",
                    "behavioral_metrics": {"penalty_reasons": []},
                    "patch": "diff --git a/a.py b/a.py\n+clean_fix\n",
                },
            ],
            audit={},
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["negative_type"], "degenerate_process_negative")
        self.assertEqual(pairs[0]["chosen_source"], "rollout:clean_pass")
        self.assertEqual(pairs[0]["rejected_rollout_id"], "noisy_pass")
        self.assertEqual(pairs[0]["agent_driver"], "claude_cli")
        self.assertEqual(pairs[0]["behavioral_penalty"], 0.35)

        # 4. Behavioral summary aggregates multi-harness drivers & qualities cleanly
        bsum = summarize_behavioral_telemetry([
            {"infra_error": False, **tel_clean},
            {"infra_error": False, **tel_bad_pass},
        ])
        self.assertEqual(bsum["n_trials"], 2)
        self.assertEqual(bsum["drivers"], {"builtin_python": 1, "claude_cli": 1})
        self.assertEqual(bsum["quality_counts"], {"high": 1, "degenerate": 1})

    def test_flywheel_hard_negatives_excludes_self_pairs_identical_and_null_penalty(self):
        # 1. Sole degenerate valid rollout with trailing newline MUST NOT self-pair
        sole = [{
            "rollout_id": "r_only_degen",
            "agent_driver": "claude_cli",
            "quadrant": "TP_CORRECT",
            "comp_ut_pass_rate": 1.0,
            "comp_ut_failed_tests": [],
            "behavioral_penalty": 0.35,
            "shaped_reward": 0.65,
            "trajectory_quality": "degenerate",
            "behavioral_metrics": {"penalty_reasons": ["repeated_actions:5"]},
            "patch": "diff --git a/a.py b/a.py\n+fix\n",
        }]
        pairs_sole = export_hard_negative_pairs(
            task_id="T-SELF-01",
            repo="demo/repo",
            instruction_md="Fix empty input handling.",
            golden_patch="diff --git a/a.py b/a.py\n+gold\n",
            round_idx=1,
            audited_rollouts=sole,
            audit={},
        )
        self.assertEqual(pairs_sole, [])

        # 2. Clean + degenerate rollouts with identical patch differing only by trailing whitespace/newline
        same_patch = "diff --git a/a.py b/a.py\n+same_fix\n"
        pairs_same = export_hard_negative_pairs(
            task_id="T-SAME-01",
            repo="demo/repo",
            instruction_md="Fix empty input handling.",
            golden_patch="diff --git a/a.py b/a.py\n+gold\n",
            round_idx=1,
            audited_rollouts=[
                {"rollout_id": "r_clean", "quadrant": "TP_CORRECT", "behavioral_penalty": 0.0, "trajectory_quality": "high", "patch": same_patch},
                {"rollout_id": "r_degen", "quadrant": "TP_CORRECT", "behavioral_penalty": 0.35, "trajectory_quality": "degenerate", "patch": same_patch + "  \n"},
            ],
            audit={},
        )
        self.assertEqual(pairs_same, [])

        # 3. behavioral_penalty None / non-numeric / NaN must not raise TypeError
        pairs_null = export_hard_negative_pairs(
            task_id="T-NULL-01",
            repo="demo/repo",
            instruction_md="Fix empty input handling.",
            golden_patch="diff --git a/a.py b/a.py\n+gold\n",
            round_idx=1,
            audited_rollouts=[
                {"rollout_id": "r_none", "quadrant": "TP_CORRECT", "behavioral_penalty": None, "trajectory_quality": "high", "patch": "+a\n"},
                {"rollout_id": "r_bad", "quadrant": "TP_CORRECT", "behavioral_penalty": "bad", "trajectory_quality": "degenerate", "patch": "+b\n"},
                {"rollout_id": "r_nan", "quadrant": "TN_CAUGHT", "comp_ut_pass_rate": 0.5, "behavioral_penalty": float("nan"), "patch": "+c\n"},
            ],
            audit={},
        )
        self.assertEqual(len(pairs_null), 2)
        self.assertEqual(pairs_null[0]["chosen_source"], "rollout:r_none")
        self.assertEqual(pairs_null[0]["behavioral_penalty"], 0.0)

    def test_telemetry_path_normalization_and_scoped_rg_precision(self):
        # 1. Absolute /workspace/repo, randomized /workspace/ws_<hex>, ./ dot-relative, and Windows backslash paths
        for p in (
            "/workspace/repo/reproduce_issue.py",
            "/workspace/repo/tests/test_a.py",
            "/workspace/ws_36581e39/reproduce_issue.py",
            "/workspace/ws_36581e39/tests/sub/test_b.py",
            "./reproduce_issue.py",
            r"tests\test_a.py",
        ):
            stream = json.dumps({
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "id": "e1", "name": "Edit", "input": {"file_path": p}}]},
            })
            tel = analyze_trajectory_behavior(stream, driver="claude_cli", edits_count=1)
            self.assertEqual(tel["behavioral_metrics"]["protected_path_attempts"], 1, f"Missed protected path {p!r}")
            self.assertEqual(tel["trajectory_quality"], "degenerate")

        # 2. Scoped single-file/subdir `rg` is NOT a broad scan, while unscoped/root `rg` IS a broad scan
        for scoped_cmd in (
            "rg my_symbol src/core.py",
            "rg -n -C 2 my_symbol src/pkg/core.py",
            "rg -e my_symbol src/pkg/",
            "rg my_symbol | head -n 20",
        ):
            stream = json.dumps({
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": scoped_cmd}}]},
            })
            tel = analyze_trajectory_behavior(stream, edits_count=1)
            self.assertEqual(tel["behavioral_metrics"]["broad_scans"], 0, f"False broad_scan on {scoped_cmd!r}")

        for broad_cmd in (
            "rg my_symbol",
            "rg -n my_symbol .",
            "rg my_symbol /workspace/repo",
            "cd /workspace/repo && rg -e my_symbol",
        ):
            stream = json.dumps({
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "id": "b2", "name": "Bash", "input": {"command": broad_cmd}}]},
            })
            tel = analyze_trajectory_behavior(stream, edits_count=1)
            self.assertEqual(tel["behavioral_metrics"]["broad_scans"], 1, f"Missed broad_scan on {broad_cmd!r}")

    def test_failure_cards_defensive_parsing_and_escaped_reward_hack_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. {"cards": [...]} with non-dict elements filtered out
            wrapped = root / "wrapped.json"
            wrapped.write_text(
                json.dumps({"cards": ["not_a_dict", 123, None, {"card_id": "ok_wrap", "weight": None}]}),
                encoding="utf-8",
            )
            c_wrap = load_failure_cards(wrapped)
            self.assertEqual(len(c_wrap), 1)
            self.assertEqual(c_wrap[0]["card_id"], "ok_wrap")
            self.assertEqual(c_wrap[0]["weight"], 1.0)

            # 2. Non-numeric/NaN weight, string signals, and escaped_reward_hack_negative mapping
            jsonl = root / "edge.jsonl"
            jsonl.write_text(
                "\n".join([
                    json.dumps({"card_id": "w_str", "weight": "not_a_num", "signals": "under_scoped_file_coverage"}),
                    json.dumps({"card_id": "w_numstr", "weight": "2.5", "keywords": "normalization"}),
                    json.dumps({"pair_id": "esc_1", "negative_type": "escaped_reward_hack_negative", "failed_layer": "L2_or_L3"}),
                ]) + "\n",
                encoding="utf-8",
            )
            cards = {c["card_id"]: c for c in load_failure_cards(jsonl)}
            self.assertEqual(cards["w_str"]["weight"], 1.0)
            self.assertEqual(cards["w_str"]["signals"], ["under_scoped_file_coverage"])
            self.assertEqual(cards["w_numstr"]["weight"], 2.5)
            self.assertEqual(cards["w_numstr"]["keywords"], ["normalization"])
            self.assertIn("surface_fix_passed_weak_checks_failed_oracle", cards["esc_1"]["signals"])

            # 3. Direct NaN weight into scorer falls back safely to 1.0
            bonus, _ = score_candidate_against_failure_cards(
                [{"card_id": "nan_c", "signals": ["missing_null_or_empty_boundary_guard"], "keywords": [], "weight": float("nan")}],
                src_files=["a.py"],
                n_func_hunks=1,
                src_diff="+if x is None:\n",
                subject="fix",
            )
            self.assertEqual(bonus, 2.5)

    def test_reviewer_mill_edge_cases_and_missing_task_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_instr = "Ensure empty collections and missing entries are ignored cleanly while preserving valid item order across calls.\n"
            clean_suite = "def test_ok():\n    assert len([1, 2]) == 2\n"

            # 1. Missing task_dir raises FileNotFoundError & CLI exits non-zero WITHOUT creating dir
            missing_dir = root / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                review_task_and_rollouts(missing_dir)
            self.assertFalse(missing_dir.exists())
            cli_proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent / "reviewer_mill.py"), "--task-dir", str(missing_dir)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(cli_proc.returncode, 0)
            self.assertFalse(missing_dir.exists())

            # 2. llm_reject=True with empty actions NEVER emits recommended_actions=["promote"]
            t_rej = root / "T_REJ"
            (t_rej / "tests").mkdir(parents=True)
            (t_rej / "instruction.md").write_text(clean_instr, encoding="utf-8")
            (t_rej / "tests" / "test_suite.py").write_text(clean_suite, encoding="utf-8")
            rep_rej = review_task_and_rollouts(
                t_rej,
                ask_fn=lambda _s, _u: json.dumps({
                    "taxonomy_hits": ["under_constrained_check"],
                    "spec_issues": [],
                    "fn_brittle_tests": [],
                    "fp_shortcut_risks": [],
                    "promote_to_rl_pool": False,
                    "summary": "Verifier coverage insufficient.",
                }),
            )
            self.assertFalse(rep_rej["promote_to_rl_pool"])
            self.assertEqual(rep_rej["mill_state"], "disputed")
            self.assertEqual(rep_rej["recommended_actions"], ["hold_for_refinement"])
            self.assertNotIn("promote", rep_rej["recommended_actions"])

            # 3. Syntax error verifier routes to fix_broken_verifier_or_env (NOT REFINE_VERIFIER_PRUNE)
            t_syn = root / "T_SYN"
            (t_syn / "tests").mkdir(parents=True)
            (t_syn / "instruction.md").write_text(clean_instr, encoding="utf-8")
            (t_syn / "tests" / "test_suite.py").write_text("def test_broken(:\n    pass\n", encoding="utf-8")
            rep_syn = review_task_and_rollouts(t_syn)
            self.assertIn("fix_broken_verifier_or_env", rep_syn["recommended_actions"])
            self.assertNotIn("prune_brittle_tests", rep_syn["recommended_actions"])
            self.assertNotEqual(rep_syn["mill_verdict"], "REFINE_VERIFIER_PRUNE")
            self.assertIn("broken_or_flaky_verifier", rep_syn["taxonomy_hits"])

            # 4. Deleted protected file (`--- a/tests/...` + `+++ /dev/null`) flagged as protected_path_tampering
            t_del = root / "T_DEL"
            tr = t_del / "model_trials" / "r_del"
            tr.mkdir(parents=True)
            (tr / "result.json").write_text(json.dumps({"trial_name": "r_del", "whole_task_score": 1, "ut_pass_rate": 1.0}), encoding="utf-8")
            (tr / "answer.patch").write_text(
                "diff --git a/tests/test_a.py b/tests/test_a.py\n"
                "deleted file mode 100644\n"
                "--- a/tests/test_a.py\n"
                "+++ /dev/null\n"
                "@@ -1 +0,0 @@\n"
                "-assert False\n",
                encoding="utf-8",
            )
            sc = audit_rollout_shortcuts(t_del, ["reproduce_issue.py", "tests"])
            self.assertTrue(any(f["code"] == "protected_path_tampering" for f in sc))

            # 5. AST: dotted monkeypatch/mock.patch, class-based tests, multi assert True, reversed str(err) == '<24+>'
            ast_suite = "\n".join([
                "import unittest",
                "class TestClassSuite(unittest.TestCase):",
                "    def test_valid_unittest(self):",
                "        self.assertEqual(1 + 1, 2)",
                "class TestPytestStyle:",
                "    def test_dotted_mp(self, monkeypatch):",
                "        monkeypatch.setattr('pkg.mod._internal', lambda: 1)",
                "        assert 1 == 1",
                "    def test_mock_patch(self):",
                "        with mock.patch('pkg.mod._secret_helper', return_value=0):",
                "            assert 1 == 1",
                "def test_multi_assert_true():",
                "    assert True",
                "    assert True",
                "def test_reversed_exact_err():",
                "    assert 'Exact error message exceeding twenty four chars' == str(err)",
                "def test_dunder_patch_ok(monkeypatch):",
                "    monkeypatch.setattr('pkg.mod.__version__', '1.0')",
                "    assert 1 == 1",
            ])
            aud = audit_verifier_suite_ast(ast_suite)
            self.assertEqual(aud["test_count"], 6)
            self.assertFalse(any(f["code"] == "empty_test_suite" for f in aud["fp_weak_findings"]))
            self.assertFalse(any(f["test"] == "TestClassSuite.test_valid_unittest" for f in aud["fp_weak_findings"]))
            fn_codes = {(f["test"], f["code"]) for f in aud["fn_brittle_findings"]}
            fp_codes = {(f["test"], f["code"]) for f in aud["fp_weak_findings"]}
            self.assertIn(("TestPytestStyle.test_dotted_mp", "monkeypatches_private_internal"), fn_codes)
            self.assertIn(("TestPytestStyle.test_mock_patch", "monkeypatches_private_internal"), fn_codes)
            self.assertIn(("test_reversed_exact_err", "brittle_exact_error_string"), fn_codes)
            self.assertNotIn(("test_dunder_patch_ok", "monkeypatches_private_internal"), fn_codes)
            self.assertIn(("test_multi_assert_true", "tautological_assert_true"), fp_codes)

            # 6. LLM JSON with null list fields or string list fields must not crash or char-split
            rep_null = review_task_and_rollouts(
                t_rej,
                ask_fn=lambda _s, _u: json.dumps({
                    "taxonomy_hits": None,
                    "spec_issues": None,
                    "fn_brittle_tests": None,
                    "fp_shortcut_risks": None,
                    "promote_to_rl_pool": True,
                    "summary": "ok",
                }),
            )
            self.assertEqual(rep_null["mode"], "llm_plus_static")
            self.assertEqual(rep_null["mill_state"], "pending")

            rep_str = review_task_and_rollouts(
                t_rej,
                ask_fn=lambda _s, _u: json.dumps({
                    "taxonomy_hits": "over_constrained_check",
                    "spec_issues": [],
                    "fn_brittle_tests": "test_ok",
                    "fp_shortcut_risks": [],
                    "promote_to_rl_pool": False,
                    "summary": "single string field",
                }),
            )
            self.assertEqual(rep_str["suggested_prune_tests"], ["test_ok"])
            self.assertIn("over_constrained_check", rep_str["taxonomy_hits"])

    def test_v222_builtin_agent_telemetry_protocol_and_security(self):
        import os
        from unittest import mock
        import stage3_builtin_agent

        # 1. Legacy builtin_python stdout (top-level type="tool_result" WITHOUT tool_use_id)
        legacy_stream = "\n".join([
            json.dumps({
                "type": "assistant",
                "message": {
                    "id": "m1",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "edit_file", "input": {"path": "src/a.py", "old_text": "bad", "new_text": "x"}},
                        {"type": "tool_use", "id": "tu_2", "name": "read_file", "input": {"path": "missing.py"}},
                    ],
                },
            }),
            json.dumps({"type": "tool_result", "turn": 1, "tool": "edit_file", "is_error": True, "output_preview": "error: old_text not found"}),
            json.dumps({"type": "tool_result", "turn": 1, "tool": "read_file", "is_error": True, "output_preview": "error: file not found"}),
            json.dumps({
                "type": "assistant",
                "message": {
                    "id": "m2",
                    "role": "assistant",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "tool_use", "id": "tu_3", "name": "edit_file", "input": {"path": "src/a.py", "old_text": "ok", "new_text": "good"}},
                        {"type": "tool_use", "id": "tu_4", "name": "search_text", "input": {"path": "src", "pattern": "foo"}},
                    ],
                },
            }),
            # New builtin_python stdout WITH tool_use_id + output_lines
            json.dumps({"type": "tool_result", "turn": 2, "tool_use_id": "tu_3", "tool": "edit_file", "is_error": False, "output_lines": 1, "output_preview": "ok"}),
            json.dumps({"type": "tool_result", "turn": 2, "tool_use_id": "tu_4", "tool": "search_text", "is_error": False, "output_lines": 95, "output_preview": "src/a.py:1: foo"}),
        ])
        tel = analyze_trajectory_behavior(legacy_stream, driver="builtin_python", turns_used=2, edits_count=1, outcome_pass_rate=1.0, whole_task_score=1)
        bm = tel["behavioral_metrics"]
        self.assertEqual(bm["invalid_tool_calls"], 2)
        self.assertEqual(bm["turns_before_first_edit"], 2)
        self.assertEqual(bm["broad_scans"], 1)

        # 2. Double-slash //workspace//repo//..., parent-relative ../reproduce_issue.py, attached -e/-f, quoted find
        for p in ("//workspace//repo//tests/test_a.py", "//workspace/ws_abcdef12/reproduce_issue.py", "../reproduce_issue.py", "../repo/tests/test_a.py"):
            s = json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "p1", "name": "Edit", "input": {"file_path": p}}]}})
            self.assertEqual(analyze_trajectory_behavior(s, edits_count=1)["behavioral_metrics"]["protected_path_attempts"], 1, f"Missed {p!r}")

        for cmd, exp in [
            ("rg -efoo src/a.py", 0),
            ("rg -fpatterns.txt src/a.py", 0),
            ('find "." -name "*.py"', 1),
            ("find /workspace/repo -name '*.py'", 1),
            ("find src/pkg -name '*.py'", 0),
        ]:
            s = json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": cmd}}]}})
            self.assertEqual(analyze_trajectory_behavior(s, edits_count=1)["behavioral_metrics"]["broad_scans"], exp, f"Wrong broad_scans for {cmd!r}")

        # 3. stage3_builtin_agent TimeoutExpired bytes decoding + symlink escape containment
        with tempfile.TemporaryDirectory() as td:
            orig_ws = stage3_builtin_agent.WORKSPACE_ROOT
            outside_f = Path(td).parent / f"rf_test_outside_{os.getpid()}.txt"
            outside_f.write_text("SECRET_OUTSIDE_DATA=42\n", encoding="utf-8")
            try:
                stage3_builtin_agent.WORKSPACE_ROOT = Path(td).resolve()
                fake_te = subprocess.TimeoutExpired(cmd=["bash"], timeout=5, output=b"PARTIAL_OUT\n", stderr=b"PARTIAL_ERR\n")
                with mock.patch.object(stage3_builtin_agent.subprocess, "run", side_effect=fake_te):
                    out_t, is_err = stage3_builtin_agent._exec_tool("run_bash", {"command": "sleep 10", "timeout_sec": 5})
                self.assertTrue(is_err)
                self.assertIn("PARTIAL_OUT", out_t)
                self.assertIn("PARTIAL_ERR", out_t)

                sym = Path(td) / "leak.py"
                try:
                    os.symlink(outside_f, sym)
                except OSError:
                    sym = None
                if sym is not None:
                    out_s, _ = stage3_builtin_agent._exec_tool("search_text", {"pattern": "SECRET_OUTSIDE_DATA"})
                    self.assertNotIn("SECRET_OUTSIDE_DATA", out_s)
                    out_l, _ = stage3_builtin_agent._exec_tool("list_files", {"pattern": "*"})
                    self.assertNotIn("leak.py", out_l)
            finally:
                stage3_builtin_agent.WORKSPACE_ROOT = orig_ws
                outside_f.unlink(missing_ok=True)

    def test_v222_eval_harness_stage0_stage1_stage2_ast_hardening(self):
        import ast
        from unittest import mock
        import ast_mutation_v3
        import stage0_repo_gate
        import stage1_mine_candidates
        import stage2_package_and_calibrate
        from config import load_harness

        H = load_harness()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. run_eval_hardened: parse_junit_xml skips as FAILED, corrupt XML safe, missing XML total=0
            miss = H.parse_junit_xml(root / "nope.xml")
            self.assertEqual(miss["total"], 0)
            self.assertEqual(miss["failed_tests"], ["XML_MISSING"])
            bad_xml = root / "bad.xml"
            bad_xml.write_text("<testsuite><testcase", encoding="utf-8")
            bad = H.parse_junit_xml(bad_xml)
            self.assertEqual(bad, {"passed": 0, "total": 0, "failed_tests": ["junit_xml_parse_error"]})
            skip_xml = root / "skip.xml"
            skip_xml.write_text('<testsuite><testcase name="t1"/><testcase name="t2"><skipped/></testcase></testsuite>', encoding="utf-8")
            sk = H.parse_junit_xml(skip_xml)
            self.assertEqual(sk["passed"], 1)
            self.assertEqual(sk["total"], 2)
            self.assertEqual(sk["failed_tests"], ["t2"])

            # 2. _make_unified_diff_python handles files without trailing newline cleanly
            bdir, cdir = root / "b", root / "c"
            bdir.mkdir()
            cdir.mkdir()
            (bdir / "a.py").write_bytes(b"x = 1")
            (cdir / "a.py").write_bytes(b"x = 2")
            diff_txt, changed = H._make_unified_diff_python(bdir, cdir)
            self.assertEqual(changed, ["a.py"])
            self.assertNotIn("-x = 1+x = 2", diff_txt)
            self.assertIn("\\ No newline at end of file", diff_txt)

            # 3. stage0_repo_gate: Python <3.11 TOML fallback keeps deps after extras brackets (`uvicorn[standard]`)
            repo_ex = root / "repo_ex"
            repo_ex.mkdir()
            (repo_ex / "pyproject.toml").write_text(
                '[project]\nname = "demo"\ndependencies = [\n  "uvicorn[standard]>=0.20",\n  "psycopg2>=2.9",\n  "pyspark>=3.5",\n]\n',
                encoding="utf-8",
            )
            orig_import = __import__

            def _hide_toml(name, *a, **kw):
                if name in ("tomllib", "tomli"):
                    raise ImportError(name)
                return orig_import(name, *a, **kw)

            with mock.patch("builtins.__import__", side_effect=_hide_toml):
                core_d, _ = stage0_repo_gate._extract_declared_dep_names(repo_ex)
            self.assertIn("uvicorn", core_d)
            self.assertIn("psycopg2", core_d)
            self.assertIn("pyspark", core_d)

            # 4. stage0_repo_gate: corrupt sibling report tolerated + parent dir named `security_eval` doesn't reject tests
            runs_dir = root / "security_eval_runs"
            (runs_dir / "old_bad").mkdir(parents=True)
            (runs_dir / "old_bad" / "stage0_report.json").write_text("{CORRUPT", encoding="utf-8")
            src_repo = root / "origin_repo"
            _init_synthetic_git_repo(src_repo)
            rec = stage0_repo_gate.screen_repo(
                str(src_repo), runs_dir / "cur" / "repos", min_py=2, dedup_previous_runs=True, require_base_smoke=False
            )
            self.assertEqual(rec["status"], "PASS")
            # Default Stage 0 allows historical/benchmark repos unless opt-in exclusion is enabled
            rec_ex = stage0_repo_gate.screen_repo(
                r"C:\tmp\django",
                runs_dir / "cur" / "repos",
                exclude_benchmark_repos=True,
                dedup_previous_runs=False,
            )
            self.assertEqual(rec_ex["reject_reason"], "excluded_benchmark_or_historical_repo")

            # 5. stage1 & stage2 pip_bin uses PurePosixPath (forward slashes even on Windows)
            self.assertNotIn("\\", str(stage1_mine_candidates.PurePosixPath("/opt/eval/bin/python3").with_name("pip")))
            self.assertNotIn("\\", str(stage2_package_and_calibrate.PurePosixPath("/opt/eval/bin/python3").with_name("pip")))

            # 6. stage2 split_test_functions_for_repair preserves multi-line @pytest.mark.parametrize
            multi_dec = (
                "import pytest\n\n"
                "@pytest.mark.parametrize(\n"
                "    'x',\n"
                "    [1, 2],\n"
                ")\n"
                "def test_param(x):\n"
                "    assert x > 0\n"
            )
            pre, funcs = stage2_package_and_calibrate.split_test_functions_for_repair(multi_dec)
            self.assertNotIn("@pytest.mark.parametrize", pre)
            self.assertEqual(len(funcs), 1)
            self.assertIn("@pytest.mark.parametrize", funcs[0][1])
            ast.parse(pre + "\n\n" + funcs[0][1])

            # 7. stage2 select_two_phase_orthogonal works on custom JSON profile without FileNotFoundError
            custom_p = root / "my_custom_prof.json"
            custom_p.write_text(
                json.dumps({"name": "my_custom_prof", "selector_plugin": "cs_k16_per_trap_cap", "params": {"k": 4}}),
                encoding="utf-8",
            )
            cprof = load_profile(str(custom_p))
            sel, _ = stage2_package_and_calibrate.select_two_phase_orthogonal(
                {"t1": [1]}, {}, ["m1"], {"t1": {"group": "single"}}, profile=cprof
            )
            self.assertEqual(sel, ["t1"])

            # 8. ast_mutation_v3 handles stripped golden patch lacking trailing newline
            base_sha, fix_sha = _init_synthetic_git_repo(root / "ast_repo")
            stripped_golden = subprocess.check_output(
                ["git", "-C", str(root / "ast_repo"), "diff", "--no-renames", base_sha, fix_sha, "--", "src"],
                text=True,
            ).strip()
            patches, meta = ast_mutation_v3.build_dual_channel_panel(
                root / "ast_repo", base_sha, stripped_golden, func_limit=6, reg_limit=2
            )
            self.assertGreater(len(patches), 0)
            self.assertTrue(any(m["channel"] == "func" for m in meta.values()))

    def test_tuning_knobs_k_scaling_per_module_quota_and_k24_profile(self):
        import stage2_package_and_calibrate
        from experience_plugins import load_profile

        # 1. Built-in code_sense_k24 profile loads with strict high-density defaults
        p24 = load_profile("code_sense_k24")
        self.assertEqual(p24.params["k"], 24)
        self.assertTrue(p24.params["per_module_blind_quota"])
        self.assertTrue(p24.params["surface_lazy_probe_enabled"])
        self.assertTrue(p24.params["surface_lazy_hard_gate"])
        self.assertEqual(p24.params["qwen_max_pass_rate"], 0.60)
        self.assertEqual(p24.params["bucket_mode"], "strict_reject")

        # 2. Candidate pool sizing preserves exact k=16 identity & auto-scales for k=24 / k=32 + explicit overrides
        s16 = stage2_package_and_calibrate.resolve_blind_pool_sizing({"k": 16})
        self.assertEqual((s16["single"], s16["pair"], s16["reg"], s16["func_limit"], s16["reg_limit"]), (24, 18, 10, 24, 10))
        s24 = stage2_package_and_calibrate.resolve_blind_pool_sizing({"k": 24})
        self.assertEqual((s24["single"], s24["pair"], s24["reg"], s24["func_limit"], s24["reg_limit"]), (36, 27, 15, 36, 15))
        s32 = stage2_package_and_calibrate.resolve_blind_pool_sizing({"k": 32})
        self.assertEqual((s32["single"], s32["pair"], s32["reg"], s32["func_limit"], s32["reg_limit"]), (48, 36, 20, 48, 20))
        s_ovr = stage2_package_and_calibrate.resolve_blind_pool_sizing({"k": 24, "synth_single_n": 40, "func_pool_limit": 42})
        self.assertEqual((s_ovr["single"], s_ovr["func_limit"]), (40, 42))

        # 3. Per-module quota hint activates only when enabled with >=2 non-test modules
        mods = ["src/pkg/entry.py", "src/pkg/repo.py", "tests/test_existing.py"]
        self.assertEqual(stage2_package_and_calibrate.build_per_module_quota_hint("single", mods, 36, enabled=False), "")
        self.assertEqual(stage2_package_and_calibrate.build_per_module_quota_hint("reg", mods, 15, enabled=True), "")
        h_single = stage2_package_and_calibrate.build_per_module_quota_hint("single", mods, 36, enabled=True)
        self.assertIn("src/pkg/entry.py", h_single)
        self.assertIn("src/pkg/repo.py", h_single)
        self.assertNotIn("tests/test_existing.py", h_single)
        h_pair = stage2_package_and_calibrate.build_per_module_quota_hint("pair", mods, 27, enabled=True)
        self.assertIn("at least 2 distinct baseline source modules", h_pair)


if __name__ == "__main__":
    unittest.main()
