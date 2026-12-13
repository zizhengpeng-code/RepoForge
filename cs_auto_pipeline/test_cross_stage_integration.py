"""Cross-Stage File-Handoff Integration Tests (`test_cross_stage_integration.py`).

Tests the ACTUAL disk artifacts passed between stages (Stage 0 -> Stage 1A -> Stage 1A.5 ->
Stage 2 frozen manifest/buckets -> Stage 3 model screening & experience injection -> Stage 4
co-evolution loop -> Markdown funnel report), plus `docker_exec` and `schemas` invariants.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from coevolution_flywheel import run_coevolution_loop
from docker_exec import (
    build_isolated_python_run_cmd,
    format_container_pythonpath,
    normalize_pythonpath_rel,
)
from experience_plugins import load_profile
from run_pipeline import write_markdown_report
from schemas import (
    SchemaValidationError,
    validate_stage1_candidate,
    validate_stage2_report,
    validate_task_manifest,
    validate_trial_result,
)
from stage0_repo_gate import run_stage0
from stage1_mine_candidates import (
    collect_previously_archived_commits,
    mine_repo_commits_static,
    precheck_candidate_before_docker,
)
from stage2_package_and_calibrate import recompute_trap_diversity_after_prune
from stage3_screen_models import run_stage3
from task_bucketing import write_bucket_index


def _init_synthetic_git_repo(repo_dir: Path) -> tuple[str, str]:
    """Create a real local git repository with MIT license, pyproject.toml (`utest` pythonpath),
    and a genuine multi-file bugfix commit so Stage 0 and Stage 1A execute end-to-end without mocks."""
    (repo_dir / "src" / "demo_core").mkdir(parents=True)
    (repo_dir / "utest").mkdir(parents=True)
    (repo_dir / "LICENSE").write_text(
        "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy.\n",
        encoding="utf-8",
    )
    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo_core"\nversion = "0.1.0"\n'
        '[tool.pytest.ini_options]\npythonpath = ["src", "utest"]\ntestpaths = ["utest"]\n',
        encoding="utf-8",
    )
    (repo_dir / "src" / "demo_core" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "demo_core" / "parser.py").write_text(
        "def parse_items(items):\n"
        "    out = []\n"
        "    for x in items:\n"
        "        out.append(str(x).strip())\n"
        "    return out\n\n"
        "def _pad_helper_a(v):\n"
        "    return v\n\n"
        "def _pad_helper_b(v):\n"
        "    return v\n\n"
        "def _pad_helper_c(v):\n"
        "    return v\n\n"
        "def parse_header(val):\n"
        "    return val.lower()\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "demo_core" / "cache.py").write_text(
        "class StateCache:\n"
        "    def __init__(self):\n"
        "        self._store = {}\n\n"
        "    def put(self, key, val):\n"
        "        self._store[key] = val\n\n"
        "    def keys(self):\n"
        "        return list(self._store.keys())\n\n"
        "    def clear(self):\n"
        "        self._store.clear()\n\n"
        "    def size(self):\n"
        "        return len(self._store)\n\n"
        "    def get(self, key, default=None):\n"
        "        return self._store.get(key, default)\n",
        encoding="utf-8",
    )
    (repo_dir / "utest" / "test_demo_core.py").write_text(
        "from demo_core.parser import parse_items\n"
        "def test_basic():\n"
        "    assert parse_items(['a']) == ['a']\n",
        encoding="utf-8",
    )

    def _git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo_dir), *args], text=True).strip()

    _git("init", "-q")
    _git("config", "user.email", "ci@example.com")
    _git("config", "user.name", "CI")
    _git("add", ".")
    _git("commit", "-qm", "initial commit")
    base_sha = _git("rev-parse", "HEAD")

    # Apply a multi-file, multi-hunk bugfix commit touching >=2 files, >=3 hunks, >=12 churn
    (repo_dir / "src" / "demo_core" / "parser.py").write_text(
        "def parse_items(items):\n"
        "    if items is None:\n"
        "        return []\n"
        "    out = []\n"
        "    for x in items:\n"
        "        if x is None:\n"
        "            continue\n"
        "        cleaned = str(x).strip()\n"
        "        if cleaned:\n"
        "            out.append(cleaned)\n"
        "    return out\n\n"
        "def _pad_helper_a(v):\n"
        "    return v\n\n"
        "def _pad_helper_b(v):\n"
        "    return v\n\n"
        "def _pad_helper_c(v):\n"
        "    return v\n\n"
        "def parse_header(val):\n"
        "    if not val:\n"
        "        return ''\n"
        "    return str(val).strip().lower()\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "demo_core" / "cache.py").write_text(
        "class StateCache:\n"
        "    def __init__(self):\n"
        "        self._store = {}\n\n"
        "    def put(self, key, val):\n"
        "        if key is None:\n"
        "            return\n"
        "        norm_key = str(key).strip().lower()\n"
        "        if not norm_key:\n"
        "            return\n"
        "        self._store[norm_key] = val\n\n"
        "    def keys(self):\n"
        "        return list(self._store.keys())\n\n"
        "    def clear(self):\n"
        "        self._store.clear()\n\n"
        "    def size(self):\n"
        "        return len(self._store)\n\n"
        "    def get(self, key, default=None):\n"
        "        if key is None:\n"
        "            return default\n"
        "        norm_key = str(key).strip().lower()\n"
        "        return self._store.get(norm_key, default)\n",
        encoding="utf-8",
    )
    (repo_dir / "utest" / "test_demo_core.py").write_text(
        "from demo_core.parser import parse_items, parse_header\n"
        "from demo_core.cache import StateCache\n\n"
        "def test_basic():\n"
        "    assert parse_items(['a']) == ['a']\n\n"
        "def test_none_and_empty_items():\n"
        "    assert parse_items(None) == []\n"
        "    assert parse_items([' a ', None, '']) == ['a']\n"
        "    assert parse_header(None) == ''\n\n"
        "def test_cache_normalization():\n"
        "    c = StateCache()\n"
        "    c.put(' Key ', 42)\n"
        "    c.put(None, 99)\n"
        "    assert c.get('key') == 42\n"
        "    assert c.get(None, -1) == -1\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git(
        "commit",
        "-qm",
        "fix: preserve empty state normalization in parser and cache\n\n"
        "Fixes missing null handling when parsing empty items and normalizing cache keys across modules.",
    )
    fix_sha = _git("rev-parse", "HEAD")
    return base_sha, fix_sha


class CrossStageIntegrationTests(unittest.TestCase):
    def test_docker_exec_and_schemas_contracts(self):
        # 1. Single-source PYTHONPATH & hardened Docker command invariants
        self.assertEqual(normalize_pythonpath_rel(["src", "utest"]), ["src", "utest", "lib", "."])
        self.assertEqual(normalize_pythonpath_rel("src"), ["src", "lib", "."])
        self.assertEqual(
            format_container_pythonpath(["src", "utest", "."], "/workspace/repo"),
            "/workspace/repo/src:/workspace/repo/utest:/workspace/repo",
        )
        cmd = build_isolated_python_run_cmd(
            "demo:v1",
            script="print(1)",
            mounts=["/host:/repo:ro"],
            name="unit-iso",
            pull_never=True,
        )
        self.assertIn("--platform", cmd)
        self.assertIn(config.DOCKER_PLATFORM, cmd)
        self.assertIn("--network", cmd)
        self.assertIn("none", cmd)
        self.assertIn("--cap-drop", cmd)
        self.assertIn("ALL", cmd)
        self.assertIn("--security-opt", cmd)
        self.assertIn("no-new-privileges", cmd)
        self.assertIn("--pull=never", cmd)

        # 2. Schema validators normalize valid payloads and loudly reject drifted ones
        man = validate_task_manifest({
            "task_id": "CS-INT-01",
            "runner_image": "demo:v1",
            "pythonpath_rel": "src",
            "bucket": "code_sense_hard",
            "issue_source": "commit_deidentified",
            "files_sha256": {"instruction.md": "abc"},
        }, strict_files=True)
        self.assertEqual(man["pythonpath_rel"], ["src", "lib", "."])

        with self.assertRaises(SchemaValidationError):
            validate_task_manifest({"task_id": "", "runner_image": "demo:v1"})
        with self.assertRaises(SchemaValidationError):
            validate_task_manifest({"task_id": "T1", "runner_image": "demo:v1", "bucket": "made_up_bucket"})
        with self.assertRaises(SchemaValidationError):
            validate_task_manifest({"task_id": "T1", "runner_image": "demo:v1", "pythonpath_rel": 123})
        with self.assertRaises(SchemaValidationError):
            validate_stage2_report({"tasks": "not_a_list"})
        with self.assertRaises(SchemaValidationError):
            validate_trial_result({"model_id": "m"})

    def test_end_to_end_stage0_through_stage4_file_handoff(self):
        """Exercise real Stage 0 -> Stage 1A -> Stage 1A.5 -> Stage 2 artifacts -> Stage 3 ->
        Stage 4 Co-Evolution Loop -> Markdown Funnel Report on disk with zero schema drift."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_repo = root / "origin_demo_repo"
            base_sha, fix_sha = _init_synthetic_git_repo(src_repo)

            runs_root = root / "runs"
            run_dir = runs_root / "int_run_01"
            run_dir.mkdir(parents=True)
            prof = load_profile("general_tiered")

            # --- Stage 0: real local git clone & license/metadata/runtime screening ---
            s0 = run_stage0(
                run_dir,
                [str(src_repo)],
                depth=20,
                min_py=2,
                dedup_previous_runs=False,
                require_base_smoke=False,
            )
            self.assertEqual(s0["passed_count"], 1, s0)
            repo_rec = s0["repos"][0]
            self.assertEqual(repo_rec["status"], "PASS")
            self.assertEqual(repo_rec["license"], "MIT")

            # --- Stage 1A: real static commit mining under general_tiered profile ---
            sr = mine_repo_commits_static(
                repo_rec,
                max_commits=20,
                top_k=4,
                min_func_files=int(prof.params["stage1a_min_func_files"]),
                min_func_hunks=int(prof.params["stage1a_min_func_hunks"]),
                profile=prof,
            )
            self.assertGreaterEqual(len(sr["selected_for_exec"]), 1, sr["funnel"])
            cand = validate_stage1_candidate(sr["selected_for_exec"][0])
            self.assertEqual(cand["commit_sha"], fix_sha)
            self.assertEqual(cand["base_sha"], base_sha)

            # --- Stage 1A.5: read-only precheck using de-identified commit fallback ---
            with mock.patch("stage1_mine_candidates.fetch_independent_issues", return_value=[]):
                ok_pre, pre_v = precheck_candidate_before_docker(cand, prof, llm_ask=None)
            self.assertTrue(ok_pre, pre_v)
            self.assertTrue(pre_v["aligned"])
            self.assertEqual(cand["precheck_verdict"], pre_v)

            # --- Stage 2 artifacts: write real frozen task dir, manifest, matrix, panel, and stage2_report.json ---
            task_id = "CS-AUTO-01-democore-" + fix_sha[:6]
            task_dir = run_dir / "tasks" / task_id
            (task_dir / "solution").mkdir(parents=True)
            (task_dir / "tests").mkdir(parents=True)
            (task_dir / "comput_run").mkdir(parents=True)
            (task_dir / "workspace" / "repo").mkdir(parents=True)

            (task_dir / "instruction.md").write_text(
                "# 用户故障报告\n空值输入下解析与缓存规范化状态不一致。\n",
                encoding="utf-8",
            )
            (task_dir / "reproduce_issue.py").write_text("assert False\n", encoding="utf-8")
            (task_dir / "solution" / "golden.patch").write_text(cand["golden_patch"], encoding="utf-8")
            (task_dir / "solution" / "orig_test.patch").write_text(cand["test_patch"], encoding="utf-8")
            (task_dir / "tests" / "test_suite.py").write_text(
                "def test_single_001():\n    assert True\n\ndef test_reg_001():\n    assert True\n",
                encoding="utf-8",
            )
            (task_dir / "comput_run" / "matrix.json").write_text(
                json.dumps({
                    "rows": {"func": {"test_single_001": [1, 1], "test_pair_001": [1, 0]}, "reg": {"test_reg_001": [1]}},
                    "columns": {"func": ["bcov_diff:src/demo_core/parser.py:2->3", "bcov:src/demo_core/parser.py:10->11"], "reg": ["reg_bcov:src/demo_core/cache.py:4->5"]},
                }),
                encoding="utf-8",
            )
            (task_dir / "comput_run" / "panel.json").write_text(
                json.dumps({"mode": "branch_cov", "col_trap_groups": {"bcov_diff:src/demo_core/parser.py:2->3": "fn:src/demo_core/parser.py:parse_items"}}),
                encoding="utf-8",
            )
            (task_dir / "comput_run" / "audit.json").write_text(
                json.dumps({
                    "test_single_001": {"group": "single", "reason": "selected"},
                    "test_pair_001": {"group": "pair", "reason": "not selected"},
                    "test_reg_001": {"group": "reg", "reason": "selected"},
                }),
                encoding="utf-8",
            )
            # Confirm post-prune diversity check aligns with panel.json col_trap_groups
            post_div = recompute_trap_diversity_after_prune(prof, task_dir / "comput_run", ["test_single_001", "test_pair_001"])
            self.assertIsNotNone(post_div)
            self.assertEqual(post_div["distinct_trap_sigs"], 1)

            manifest = validate_task_manifest({
                "task_id": task_id,
                "version": "1.1.0-auto",
                "runner_image": "cs-general-base:v1",
                "source_repository": str(src_repo),
                "commit_sha": fix_sha,
                "baseline_commit": base_sha,
                "pythonpath_rel": ["src", "utest", "."],
                "protected_rel": ["reproduce_issue.py", "tests", "test", "utest"],
                "bucket": "code_sense_medium",
                "issue_source": "commit_deidentified",
                "files_sha256": {"instruction.md": "abc123"},
            }, strict_files=True)
            manifest_path = task_dir / "version_manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

            s2_report = validate_stage2_report({
                "stage": "stage2_package_and_calibrate",
                "attempted_count": 1,
                "frozen_count": 0,
                "bucketed_count": 1,
                "rejected_count": 0,
                "tasks": [{
                    "task_id": task_id,
                    "repo": repo_rec["repo"],
                    "commit_sha": fix_sha,
                    "status": "FROZEN_BUCKETED",
                    "bucket": "code_sense_medium",
                    "issue_source": "commit_deidentified",
                    "stage3_eligible": True,
                    "rlvr_eligible": True,
                    "task_dir": str(task_dir),
                    "manifest_path": str(manifest_path),
                    "n_blind_uts": 2,
                    "n_pair_uts": 0,
                    "multi_file_caught_by_blind_ut": ["src/demo_core/parser.py", "src/demo_core/cache.py"],
                    "surface_partial_caught": True,
                }],
            })
            (run_dir / "stage2_report.json").write_text(json.dumps(s2_report, ensure_ascii=False, indent=2), encoding="utf-8")
            write_bucket_index(run_dir, s2_report["tasks"], stage="stage2")

            # Verify commit-level cross-run dedup discovers the frozen commit from run_dir when a NEW run checks runs_root
            archived = collect_previously_archived_commits(runs_root, current_run_dir=runs_root / "int_run_02")
            self.assertIn((repo_rec["repo"].lower(), fix_sha[:12].lower()), archived)

            # --- Stage 3: consume real Stage 2 artifacts via rlvr_skip_screen AND simulate model_trials for Stage 4 ---
            s3 = run_stage3(run_dir, profile=load_profile("data_factory_tiered"))
            self.assertEqual(s3["decisions"][0]["final_bucket"], "code_sense_medium")
            self.assertTrue((run_dir / "bucket_index.json").is_file())

            # Write a validated Stage 3 trial artifact on disk for Stage 4 ingestion
            trial_dir = task_dir / "model_trials" / "qwen_sub_sub2api_run1"
            trial_dir.mkdir(parents=True)
            trial_res = validate_trial_result({
                "task_id": task_id,
                "trial_name": "qwen_sub_sub2api_run1",
                "model_id": "qwen4-max",
                "infra_error": False,
                "whole_task_score": 0,
                "ut_pass_rate": 0.5,
                "failed_tests": ["test_reg_001"],
            })
            (trial_dir / "result.json").write_text(json.dumps(trial_res), encoding="utf-8")
            (trial_dir / "answer.patch").write_text(
                "diff --git a/src/demo_core/parser.py b/src/demo_core/parser.py\n+++ b/src/demo_core/parser.py\n+x=1\n",
                encoding="utf-8",
            )

            # --- Stage 4: run co-evolution loop consuming real Stage 2 + Stage 3 files on disk ---
            bank_dir = run_dir / "coevolution"
            coevo = run_coevolution_loop(
                task_dir,
                max_rounds=1,
                split="train_build",
                profile=prof,
                oracle_results={
                    "golden": {"passed": True},
                    "qwen_sub_sub2api_run1": {"passed": False, "failed_tests": ["test_cache_normalization"], "tail": "AssertionError"},
                },
                bank_dir=bank_dir,
            )
            self.assertEqual(coevo["rounds_executed"], 1)
            self.assertEqual(coevo["total_experience_rules"], 1)
            self.assertEqual(coevo["total_hard_negatives"], 1)
            self.assertTrue((bank_dir / "experience_bank.jsonl").is_file())
            self.assertTrue((bank_dir / "hard_negatives.jsonl").is_file())

            (run_dir / "stage4_coevolution_report.json").write_text(
                json.dumps({
                    "stage": "stage4_coevolution_flywheel",
                    "split": "train_build",
                    "bank_dir": str(bank_dir),
                    "tasks_processed": 1,
                    "tasks": [{k: v for k, v in coevo.items() if k != "rounds"}],
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # --- Final report rendering across all 4 stages ---
            md_path = write_markdown_report(run_dir, wall_sec=12.3)
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("Stage 0", md_txt)
            self.assertIn("bucket_index.json", md_txt)
            self.assertIn("Stage 4 Verifier–Solver 双向协同飞轮汇总", md_txt)
            self.assertIn(task_id, md_txt)

    def test_load_harness_syncs_runtime_settings_into_proxy_network(self):
        with (
            mock.patch.object(config, "BASE_RUNNER_IMAGE", "cs-general-base:test-v9"),
            mock.patch.object(config, "SUB2API_BASE_URL", "http://127.0.0.1:9999/v1"),
            mock.patch.object(config, "LLM_API_MODE", "chat"),
            mock.patch.object(config, "DOCKER_PLATFORM", "linux/arm64"),
            mock.patch.object(config, "CONTAINER_PYTHON_BIN", "/opt/custom/bin/python3"),
        ):
            H = config.load_harness()
            self.assertEqual(H.RUNNER_IMAGE, "cs-general-base:test-v9")
            self.assertEqual(H.SUB2API_BASE, "http://127.0.0.1:9999/v1")
            self.assertEqual(H.LLM_API_MODE, "chat")
            self.assertEqual(H.DOCKER_PLATFORM, "linux/arm64")
            self.assertEqual(H.CONTAINER_PYTHON_BIN, "/opt/custom/bin/python3")
            iso = H.IsolatedProxyNetwork(18080)
            self.assertEqual(iso.relay_image, "cs-general-base:test-v9")
            self.assertEqual(iso.platform, "linux/arm64")
            self.assertEqual(iso.python_bin, "/opt/custom/bin/python3")

    def test_coevolution_newly_caught_escaped_defect_attributes_l3_layer(self):
        from coevolution_flywheel import run_coevolution_round

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task_dir = root / "CS-AUTO-L3-ATTR"
            (task_dir / "solution").mkdir(parents=True)
            (task_dir / "tests").mkdir(parents=True)
            (task_dir / "comput_run").mkdir(parents=True)
            (task_dir / "model_trials" / "qwen_sub_run1").mkdir(parents=True)

            (task_dir / "instruction.md").write_text("# Brief\n保持非可编辑依赖默认行为不变。\n", encoding="utf-8")
            (task_dir / "solution" / "golden.patch").write_text(
                "diff --git a/pkg/a.py b/pkg/a.py\n+++ b/pkg/a.py\n+if editable:\n+    update()\n",
                encoding="utf-8",
            )
            (task_dir / "tests" / "test_suite.py").write_text(
                "def test_single_001():\n    assert True\n\ndef test_reg_001():\n    assert True\n",
                encoding="utf-8",
            )
            (task_dir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-AUTO-L3-ATTR",
                    "runner_image": "cs-general-base:v1",
                    "source_repository": "https://github.com/demo/repo",
                    "pythonpath_rel": ["src", "."],
                    "issue_source": "github_independent_issue",
                }),
                encoding="utf-8",
            )
            (task_dir / "comput_run" / "matrix.json").write_text(
                json.dumps({
                    "rows": {"func": {"test_single_001": [1]}, "reg": {"test_reg_001": [1]}},
                    "columns": {"func": ["bcov_diff:pkg/a.py:1->2"], "reg": ["reg_bcov:pkg/a.py:10->11"]},
                }),
                encoding="utf-8",
            )
            (task_dir / "comput_run" / "audit.json").write_text(
                json.dumps({
                    "test_single_001": {"group": "single", "reason": "selected"},
                    "test_reg_001": {"group": "reg", "reason": "selected"},
                }),
                encoding="utf-8",
            )
            (task_dir / "model_trials" / "qwen_sub_run1" / "result.json").write_text(
                json.dumps({
                    "task_id": "CS-AUTO-L3-ATTR",
                    "trial_name": "qwen_sub_run1",
                    "model_id": "qwen4-max",
                    "infra_error": False,
                    "whole_task_score": 1,
                    "ut_pass_rate": 1.0,
                    "failed_tests": [],
                }),
                encoding="utf-8",
            )
            (task_dir / "model_trials" / "qwen_sub_run1" / "answer.patch").write_text(
                "diff --git a/pkg/a.py b/pkg/a.py\n+++ b/pkg/a.py\n+update()\n",
                encoding="utf-8",
            )
            bank_dir = root / "bank"
            rep = run_coevolution_round(
                task_dir,
                round_idx=1,
                split="train_build",
                profile=load_profile("general_tiered", param_overrides={"k": 2}),
                oracle_results={
                    "golden": {"passed": True},
                    "qwen_sub_run1": {"passed": False, "failed_tests": ["test_non_editable"], "tail": "AssertionError"},
                },
                augmented_tests=[{
                    "name": "test_coevo_r1_ignore_non_editable",
                    "layer": "L3",
                    "branch_row": [1],
                    "source_escaped_rollout": "qwen_sub_run1",
                    "catches_rollouts": ["qwen_sub_run1"],
                }],
                bank_dir=bank_dir,
            )
            self.assertEqual(rep["experience_rules_count"], 1)
            self.assertEqual(rep["hard_negatives_count"], 1)
            exp = json.loads((bank_dir / "experience_bank.jsonl").read_text(encoding="utf-8").strip())
            hn = json.loads((bank_dir / "hard_negatives.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(exp["layer"], "L3")
            self.assertIn("sibling_interface_regression", exp["contrast_signals"])
            self.assertIn("surface_fix_passed_weak_checks_failed_oracle", exp["contrast_signals"])
            self.assertEqual(hn["negative_type"], "previously_escaped_newly_caught")
            self.assertEqual(hn["failed_layer"], "L3")
            self.assertEqual(hn["failed_tests"], ["test_coevo_r1_ignore_non_editable"])


if __name__ == "__main__":
    unittest.main()
