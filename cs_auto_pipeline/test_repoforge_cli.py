"""Tests for the unified RepoForge CLI, provider presets, and OPENAI_API_KEY fallback."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
import experience_plugins
import run_pipeline
from llm_client import resolve_role_endpoint
from repoforge import __version__
from repoforge import cli as rf_cli


class RepoForgeCLITests(unittest.TestCase):
    def test_init_writes_provider_preset_and_respects_no_clobber(self):
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc1 = rf_cli.main(["init", "--provider", "deepseek", "--output", str(env_file)])
            self.assertEqual(rc1, 0)
            txt = env_file.read_text(encoding="utf-8")
            self.assertIn("https://api.deepseek.com/v1", txt)
            self.assertIn("deepseek-reasoner", txt)

            # Second call without --force must NOT overwrite custom edits
            env_file.write_text("OPENAI_API_KEY=custom_value\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                rc2 = rf_cli.main(["init", "--provider", "openai", "--output", str(env_file)])
            self.assertEqual(rc2, 0)
            self.assertIn("custom_value", env_file.read_text(encoding="utf-8"))

            # With --force it overwrites cleanly
            with redirect_stdout(io.StringIO()):
                rc3 = rf_cli.main(["init", "--provider", "openrouter", "--output", str(env_file), "--force"])
            self.assertEqual(rc3, 0)
            self.assertIn("https://openrouter.ai/api/v1", env_file.read_text(encoding="utf-8"))

    def test_init_creates_nested_parent_directories(self):
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "nested" / "sub" / ".env"
            with redirect_stdout(io.StringIO()):
                rc = rf_cli.main(["init", "--provider", "openai", "--output", str(nested)])
            self.assertEqual(rc, 0)
            self.assertTrue(nested.is_file())
            self.assertIn("https://api.openai.com/v1", nested.read_text(encoding="utf-8"))

    def test_profiles_and_doctor_json_commands(self):
        out_prof = io.StringIO()
        with redirect_stdout(out_prof):
            rc_p = rf_cli.main(["profiles", "--json"])
        self.assertEqual(rc_p, 0)
        pdata = json.loads(out_prof.getvalue())
        self.assertIn("general_tiered", pdata["profiles"])
        self.assertIn("data_factory_tiered", pdata["profiles"])
        self.assertIn("code_sense", pdata["profiles"])
        self.assertIn("branchcov_reset_k16", pdata["plugins"])
        self.assertIn("commit_issue_fallback", pdata["plugins"])

        out_doc = io.StringIO()
        with redirect_stdout(out_doc):
            rc_d = rf_cli.main(["doctor", "--json"])
        self.assertEqual(rc_d, 0)
        ddata = json.loads(out_doc.getvalue())
        names = [c["name"] for c in ddata["checks"]]
        self.assertIn("Python >= 3.10", names)
        self.assertIn("LLM API key", names)

    def test_unified_openai_api_key_fallback_and_public_defaults(self):
        self.assertTrue(__version__)
        clean_env = {
            k: v for k, v in os.environ.items()
            if not any(k.startswith(p) for p in ("REPOFORGE_", "CS_", "SUB2API_"))
        }
        clean_env["OPENAI_API_KEY"] = "test-unified-key-123"
        with mock.patch.dict(os.environ, clean_env, clear=True):
            ep_strong = resolve_role_endpoint("packager")
            ep_flash = resolve_role_endpoint("precheck")
            self.assertEqual(ep_strong["api_key"], "test-unified-key-123")
            self.assertEqual(ep_flash["api_key"], "test-unified-key-123")
            H = config.load_harness()
            self.assertEqual(H.load_strong_api_key(), "test-unified-key-123")
            self.assertEqual(H.load_sub2api_astra_key(), "test-unified-key-123")
            self.assertEqual(H.SUB2API_QWEN_KEY, "test-unified-key-123")

    def test_dotenv_inline_comments_and_caller_cwd_propagation(self):
        # Unquoted inline comments stripped; quoted hashes and URL fragments preserved
        self.assertEqual(config._parse_dotenv_value("foo # trailing comment"), "foo")
        self.assertEqual(config._parse_dotenv_value('"foo # kept" # trailing'), "foo # kept")
        self.assertEqual(config._parse_dotenv_value("'bar # kept'"), "bar # kept")
        self.assertEqual(config._parse_dotenv_value("https://example.com/a#frag"), "https://example.com/a#frag")
        self.assertEqual(config._parse_dotenv_value("# only comment"), "")
        self.assertEqual(rf_cli._parse_dotenv_value("foo # comment"), "foo")

        with tempfile.TemporaryDirectory() as td:
            caller = Path(td)
            (caller / ".env").write_text(
                "\n".join([
                    "export OPENAI_API_KEY=caller-key-abc # inline comment",
                    "REPOFORGE_BASE_IMAGE=caller-img:v42 # custom runner",
                    'REPOFORGE_MODEL_STRONG="strong # tag" # comment',
                ]) + "\n",
                encoding="utf-8",
            )
            clean_env = {
                k: v for k, v in os.environ.items()
                if not any(k.startswith(p) for p in ("REPOFORGE_", "CS_", "SUB2API_", "OPENAI_"))
            }
            clean_env["REPOFORGE_CALLER_CWD"] = str(caller)
            probe = (
                "import json, os, sys; sys.path.insert(0, sys.argv[1]); import config; "
                "print(json.dumps({"
                "'img': config.BASE_RUNNER_IMAGE, "
                "'strong': config.MODEL_ASTRA, "
                "'key': os.environ.get('OPENAI_API_KEY')"
                "}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe, str(REPO_ROOT / "cs_auto_pipeline")],
                cwd=str(REPO_ROOT / "cs_auto_pipeline"),
                env=clean_env,
                capture_output=True,
                text=True,
                check=True,
            )
            got = json.loads(proc.stdout)
            self.assertEqual(got["img"], "caller-img:v42")
            self.assertEqual(got["strong"], "strong # tag")
            self.assertEqual(got["key"], "caller-key-abc")

            # Existing process env takes precedence over caller CWD .env
            clean_env_override = dict(clean_env, REPOFORGE_BASE_IMAGE="env-wins:v1")
            proc2 = subprocess.run(
                [sys.executable, "-c", probe, str(REPO_ROOT / "cs_auto_pipeline")],
                cwd=str(REPO_ROOT / "cs_auto_pipeline"),
                env=clean_env_override,
                capture_output=True,
                text=True,
                check=True,
            )
            got2 = json.loads(proc2.stdout)
            self.assertEqual(got2["img"], "env-wins:v1")

    def test_mine_preserves_profile_bucket_mode_and_base_env_profile(self):
        captured: dict[str, list[str]] = {}

        def _fake_run(cmd, **_kw):
            captured["cmd"] = list(cmd)
            return 0

        with mock.patch.object(rf_cli, "_run_subprocess", side_effect=_fake_run):
            rc = rf_cli.main(["mine", "owner/repo", "--profile", "code_sense"])
        self.assertEqual(rc, 0)
        self.assertNotIn("--bucket-mode", captured["cmd"])
        self.assertNotIn("--base-env-profile", captured["cmd"])

        with mock.patch.object(rf_cli, "_run_subprocess", side_effect=_fake_run):
            rc2 = rf_cli.main([
                "mine", "owner/repo", "--profile", "code_sense",
                "--bucket-mode", "strict_reject", "--base-env-profile", "scientific",
            ])
        self.assertEqual(rc2, 0)
        self.assertIn("--bucket-mode", captured["cmd"])
        self.assertIn("strict_reject", captured["cmd"])
        self.assertIn("--base-env-profile", captured["cmd"])
        self.assertIn("scientific", captured["cmd"])

    def test_cli_resolves_relative_caller_paths(self):
        with tempfile.TemporaryDirectory() as td:
            caller = Path(td).resolve()
            (caller / "local_repo").mkdir()
            (caller / "bank.jsonl").write_text("", encoding="utf-8")
            (caller / "cards.jsonl").write_text("", encoding="utf-8")

            captured: list[list[str]] = []

            def _fake_run(cmd, **_kw):
                captured.append(list(cmd))
                return 0

            orig_cwd = os.getcwd()
            try:
                os.chdir(caller)
                with mock.patch.object(rf_cli, "_run_subprocess", side_effect=_fake_run):
                    rf_cli.main([
                        "mine", "./local_repo", "owner/github-slug",
                        "--experience-bank", "./bank.jsonl",
                        "--failure-cards", "./cards.jsonl",
                    ])
                    rf_cli.main(["eval", "--run-dir", "./rdir", "--experience-bank", "./bank.jsonl"])
                    rf_cli.main(["evolve", "--task-dir", "./tdir", "--bank-dir", "./bdir"])
                    rf_cli.main(["export", "--format", "harbor", "--task-dir", "./tdir", "--out", "./hout"])
                    rf_cli.main(["snapshot", "./local_repo", "--out-dir", "./snaps"])
                    rf_cli.main(["review", "--task-dir", "./tdir"])
            finally:
                os.chdir(orig_cwd)

            mine_cmd = captured[0]
            self.assertIn(str((caller / "local_repo").resolve()), mine_cmd)
            self.assertIn("owner/github-slug", mine_cmd)
            self.assertIn(str((caller / "bank.jsonl").resolve()), mine_cmd)
            self.assertIn(str((caller / "cards.jsonl").resolve()), mine_cmd)
            self.assertIn(str((caller / "rdir").resolve()), captured[1])
            self.assertIn(str((caller / "tdir").resolve()), captured[2])
            self.assertIn(str((caller / "bdir").resolve()), captured[2])
            self.assertIn(str((caller / "hout").resolve()), captured[3])
            self.assertIn(str((caller / "snaps").resolve()), captured[4])
            self.assertIn(str((caller / "tdir").resolve()), captured[5])

    def test_doctor_warns_on_placeholder_api_key_and_github_token(self):
        for ph in (
            "YOUR_OPENAI_API_KEY",
            "YOUR_ANTHROPIC_API_KEY",
            "YOUR_MINIMAX_API_KEY",
            "YOUR_OPENROUTER_API_KEY",
            "YOUR_API_KEY",
            "sk-your-key",
            "ghp_optional_token_for_higher_rate_limits",
        ):
            self.assertTrue(rf_cli._is_placeholder_secret(ph), f"Expected placeholder: {ph}")
        self.assertFalse(rf_cli._is_placeholder_secret("ollama"))
        self.assertFalse(rf_cli._is_placeholder_secret("real-token-value-987654321"))

        clean_env = {
            k: v for k, v in os.environ.items()
            if not any(k.startswith(p) for p in ("REPOFORGE_", "CS_", "SUB2API_", "OPENAI_", "GITHUB_TOKEN", "GH_TOKEN"))
        }
        clean_env["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
        clean_env["GITHUB_TOKEN"] = "ghp_your_token"
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(config, "DEFAULT_GITHUB_TOKEN_FILE", Path("/nonexistent_rf_token_file")),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = rf_cli.main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            checks = {c["name"]: c for c in json.loads(buf.getvalue())["checks"]}
            self.assertEqual(checks["LLM API key"]["status"], "WARN")
            self.assertIn("Placeholder", checks["LLM API key"]["detail"])
            self.assertEqual(checks["GitHub token (optional)"]["status"], "WARN")

    def test_strict_arg_parsing_rejects_unknown_flags_on_leaf_subcommands(self):
        for argv in (
            ["doctor", "--bogus-flag"],
            ["init", "--provder", "deepseek"],
            ["profiles", "--unknown-opt"],
            ["verify", "--not-a-flag"],
        ):
            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit) as cm:
                rf_cli.main(argv)
            self.assertEqual(cm.exception.code, 2, f"Expected rc=2 for {argv}")
            self.assertIn("unrecognized arguments", err_buf.getvalue())

    def test_boolean_optional_action_flags_for_mine_and_evolve(self):
        cmds: list[list[str]] = []

        def _fake_run(cmd, **_kw):
            cmds.append(list(cmd))
            return 0

        with mock.patch.object(rf_cli, "_run_subprocess", side_effect=_fake_run):
            rf_cli.main(["mine", "owner/repo"])
            rf_cli.main(["mine", "owner/repo", "--no-allow-reused-repos"])
            rf_cli.main(["evolve", "--task-dir", "."])
            rf_cli.main(["evolve", "--task-dir", ".", "--no-auto-augment", "--no-regrade"])

        self.assertIn("--allow-reused-repos", cmds[0])
        self.assertNotIn("--allow-reused-repos", cmds[1])
        self.assertIn("--auto-augment", cmds[2])
        self.assertIn("--regrade", cmds[2])
        self.assertNotIn("--auto-augment", cmds[3])
        self.assertNotIn("--regrade", cmds[3])

    def test_plugin_runtime_wiring_and_unknown_plugin_stderr_warning(self):
        # Unknown plugin warnings on stderr
        err_dis = io.StringIO()
        with redirect_stderr(err_dis):
            experience_plugins.load_profile("general_tiered", disable_plugins=["unknown_plugin_xyz"])
        self.assertIn("Unknown plugin", err_dis.getvalue())

        err_en = io.StringIO()
        with redirect_stderr(err_en), self.assertRaises(ValueError):
            experience_plugins.load_profile("general_tiered", enable_plugins=["unknown_plugin_xyz"])
        self.assertIn("Unknown plugin", err_en.getvalue())

        # behavioral_penalty_filter wired into Stage 3 strong gate & run_pipeline filter
        prof_bf = experience_plugins.load_profile("general_tiered", enable_plugins=["behavioral_penalty_filter"])
        prof_no_bf = experience_plugins.load_profile("general_tiered", disable_plugins=["behavioral_penalty_filter"])
        degen_ar = {
            "infra_error": False,
            "integrity_violations": [],
            "whole_task_score": 1,
            "ut_pass_rate": 1.0,
            "turns_used": 25,
            "trajectory_quality": "degenerate",
            "behavioral_penalty": 0.40,
        }
        st_bf, rsn_bf, _ = experience_plugins.evaluate_stage3_strong_gate(prof_bf, degen_ar, qr=None)
        self.assertEqual(st_bf, "REJECT")
        self.assertIn("behavioral_penalty_filter", rsn_bf)
        st_no, _, _ = experience_plugins.evaluate_stage3_strong_gate(prof_no_bf, degen_ar, qr=None)
        self.assertEqual(st_no, "PASS_ASTRA_ANTI_KILL")

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            task_dir = run_dir / "tasks" / "T-REV-01"
            (task_dir / "tests").mkdir(parents=True)
            (task_dir / "instruction.md").write_text(
                "When parsing an empty input sequence, return an empty list instead of raising an unhandled error.",
                encoding="utf-8",
            )
            (task_dir / "tests" / "test_suite.py").write_text(
                "def test_empty():\n    assert [] == []\n",
                encoding="utf-8",
            )
            (run_dir / "stage2_report.json").write_text(
                json.dumps({"tasks": [{"task_id": "T-REV-01", "task_dir": str(task_dir)}]}),
                encoding="utf-8",
            )
            (run_dir / "stage3_report.json").write_text(
                json.dumps({
                    "decisions": [{
                        "task_id": "T-REV-01",
                        "status": "PASS_STAGE3",
                        "reason": "ok",
                        "rlvr_eligible": True,
                        "astra": degen_ar,
                    }],
                    "stage3_survived_count": 1,
                }),
                encoding="utf-8",
            )
            # Disabled -> no-op
            self.assertIsNone(run_pipeline.run_reviewer_mill_stage(run_dir, prof_no_bf))
            self.assertIsNone(run_pipeline.apply_behavioral_penalty_filter(run_dir, prof_no_bf))

            # Enabled -> reviewer_mill writes reviewer_mill_report.json and behavioral filter demotes degenerate task
            prof_both = experience_plugins.load_profile(
                "general_tiered",
                enable_plugins=["reviewer_mill", "behavioral_penalty_filter"],
            )
            rm_sum = run_pipeline.run_reviewer_mill_stage(run_dir, prof_both)
            self.assertIsNotNone(rm_sum)
            self.assertEqual(rm_sum["tasks_reviewed"], 1)
            self.assertTrue((run_dir / "reviewer_mill_report.json").is_file())

            bf_sum = run_pipeline.apply_behavioral_penalty_filter(run_dir, prof_both)
            self.assertIsNotNone(bf_sum)
            self.assertEqual(bf_sum["filtered_degenerate_tasks"], ["T-REV-01"])
            self.assertEqual(bf_sum["stage3_survived_count"], 0)

    def test_codenames_scrubbed_and_pyproject_package_data(self):
        with tempfile.TemporaryDirectory() as td:
            md_path = run_pipeline.write_markdown_report(Path(td), wall_sec=1.5)
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertNotIn("Qwen4-Max", md_txt)
            self.assertNotIn("GPT-6-Astra", md_txt)
            self.assertIn("Cheap Solver", md_txt)
            self.assertIn("Strong Solver", md_txt)

        llm_src = (REPO_ROOT / "cs_auto_pipeline" / "llm_client.py").read_text(encoding="utf-8")
        self.assertNotIn(".codex-sub2api-astra", llm_src)

        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("runs/*/*.json", pyproject_txt)
        self.assertIn("runs/*/*/*.md", pyproject_txt)


if __name__ == "__main__":
    unittest.main()
