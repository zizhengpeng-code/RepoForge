"""Tests for the unified RepoToTask CLI, provider presets, and OPENAI_API_KEY fallback."""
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
import http.server
import llm_client
import run_pipeline
import shutil
import stage3_screen_models
import threading
from llm_client import resolve_role_endpoint
from repototask import __version__
from repototask import cli as rf_cli


class RepoToTaskCLITests(unittest.TestCase):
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
            if not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_", "SUB2API_"))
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
                    "REPOTOTASK_BASE_IMAGE=caller-img:v42 # custom runner",
                    'REPOTOTASK_MODEL_STRONG="strong # tag" # comment',
                ]) + "\n",
                encoding="utf-8",
            )
            clean_env = {
                k: v for k, v in os.environ.items()
                if not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_", "SUB2API_", "OPENAI_"))
            }
            clean_env["REPOTOTASK_CALLER_CWD"] = str(caller)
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
            clean_env_override = dict(clean_env, REPOTOTASK_BASE_IMAGE="env-wins:v1")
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
            if not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_", "SUB2API_", "OPENAI_", "GITHUB_TOKEN", "GH_TOKEN"))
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

        pyproject_p = REPO_ROOT / "pyproject.toml"
        if not pyproject_p.is_file():
            self.skipTest("pyproject.toml not present in non-editable wheel install")
        pyproject_txt = pyproject_p.read_text(encoding="utf-8")
        self.assertIn("runs/*/*.json", pyproject_txt)
        self.assertIn("runs/*/*/*.md", pyproject_txt)

    def test_dotenv_bom_escapes_tab_export_empty_env_and_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # UTF-8 BOM + export\t + escaped quotes + empty env fallback
            env_p = root / ".env"
            env_p.write_bytes(
                (
                    "\ufeffOPENAI_API_KEY=bom-key-ok\n"
                    "export\tTAB_KEY=tab-val\n"
                    'ESCAPED_VAL="say \\"hello\\" # kept" # trailing\n'
                    "EMPTY_FALLBACK=populated-from-dotenv\n"
                ).encode("utf-8")
            )
            dst_cfg = {"EMPTY_FALLBACK": "", "NON_EMPTY": "keep-me"}
            config._load_dotenv_file(env_p, dst_cfg)
            self.assertEqual(dst_cfg.get("OPENAI_API_KEY"), "bom-key-ok")
            self.assertEqual(dst_cfg.get("TAB_KEY"), "tab-val")
            self.assertEqual(dst_cfg.get("ESCAPED_VAL"), 'say "hello" # kept')
            self.assertEqual(dst_cfg.get("EMPTY_FALLBACK"), "populated-from-dotenv")
            self.assertEqual(dst_cfg.get("NON_EMPTY"), "keep-me")

            dst_cli = {"EMPTY_FALLBACK": ""}
            rf_cli._load_dotenv_into_env(env_p, dst_cli)
            self.assertEqual(dst_cli.get("OPENAI_API_KEY"), "bom-key-ok")
            self.assertEqual(dst_cli.get("TAB_KEY"), "tab-val")
            self.assertEqual(dst_cli.get("ESCAPED_VAL"), 'say "hello" # kept')
            self.assertEqual(dst_cli.get("EMPTY_FALLBACK"), "populated-from-dotenv")

            # Precedence: BUNDLE_ROOT/.env beats PIPELINE_ROOT/.env even when subprocess cwd == PIPELINE_ROOT
            fake_repo = root / "fake_repo"
            fake_pipe = fake_repo / "cs_auto_pipeline"
            fake_pipe.mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "cs_auto_pipeline" / "config.py", fake_pipe / "config.py")
            (fake_repo / ".env").write_text("REPOTOTASK_BASE_IMAGE=bundle-wins:v1\n", encoding="utf-8")
            (fake_pipe / ".env").write_text("REPOTOTASK_BASE_IMAGE=pipeline-loses:v2\n", encoding="utf-8")
            outside = root / "outside"
            outside.mkdir()
            clean_env = {
                k: v for k, v in os.environ.items()
                if len(v) < 8192 and not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_", "SUB2API_", "OPENAI_"))
            }
            sub_env = dict(clean_env, REPOTOTASK_CALLER_CWD=str(outside))
            probe = "import sys; sys.path.insert(0, sys.argv[1]); import config; print(config.BASE_RUNNER_IMAGE)"
            p_sub = subprocess.run(
                [sys.executable, "-c", probe, str(fake_pipe)],
                cwd=str(fake_pipe),
                env=sub_env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(p_sub.stdout.strip(), "bundle-wins:v1")

            # _build_subprocess_env respects pre-set REPOTOTASK_CALLER_CWD consistently
            caller_a = root / "caller_a"
            caller_b = root / "caller_b"
            caller_a.mkdir()
            caller_b.mkdir()
            (caller_a / ".env").write_text("REPOTOTASK_BASE_IMAGE=from-a:v1\n", encoding="utf-8")
            (caller_b / ".env").write_text("REPOTOTASK_BASE_IMAGE=from-b:v2\n", encoding="utf-8")
            orig_cwd = os.getcwd()
            try:
                os.chdir(caller_b)
                with mock.patch.dict(os.environ, {"REPOTOTASK_CALLER_CWD": str(caller_a)}, clear=False):
                    os.environ.pop("REPOTOTASK_BASE_IMAGE", None)
                    os.environ.pop("REPOFORGE_BASE_IMAGE", None)
                    built = rf_cli._build_subprocess_env(propagate_caller_env=True)
            finally:
                os.chdir(orig_cwd)
            self.assertEqual(built.get("REPOTOTASK_BASE_IMAGE"), "from-a:v1")

    def test_doctor_warns_placeholder_strong_key_repo_arg_and_build_platform(self):
        # Strong placeholder + real flash key -> doctor must WARN
        clean_env = {
            k: v for k, v in os.environ.items()
            if len(v) < 8192 and not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_", "SUB2API_", "OPENAI_", "GITHUB_TOKEN", "GH_TOKEN"))
        }
        clean_env["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
        clean_env["REPOTOTASK_FLASH_API_KEY"] = "real-flash-only-token"
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(config, "DEFAULT_GITHUB_TOKEN_FILE", Path("/nonexistent_rf_tok")),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = rf_cli.main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            chks = {c["name"]: c for c in json.loads(buf.getvalue())["checks"]}
            self.assertEqual(chks["LLM API key"]["status"], "WARN")
            self.assertIn("Placeholder strong", chks["LLM API key"]["detail"])

        # Explicit ./ and ../ non-existent local repo paths resolve against caller CWD; GitHub slug stays raw
        with tempfile.TemporaryDirectory() as td:
            caller = Path(td).resolve()
            orig_cwd = os.getcwd()
            try:
                os.chdir(caller)
                self.assertEqual(rf_cli._resolve_repo_arg("./missing_repo"), str((caller / "missing_repo").resolve()))
                self.assertEqual(rf_cli._resolve_repo_arg("../sibling_repo"), str((caller / "../sibling_repo").resolve()))
                self.assertEqual(rf_cli._resolve_repo_arg("owner/repo"), "owner/repo")
                self.assertEqual(rf_cli._resolve_repo_arg("https://github.com/a/b.git"), "https://github.com/a/b.git")
            finally:
                os.chdir(orig_cwd)

        # init --build-image honors REPOTOTASK_DOCKER_PLATFORM when set
        with tempfile.TemporaryDirectory() as td:
            env_out = Path(td) / ".env"
            built_cmds: list[list[str]] = []

            def _fake_subproc(cmd, **_kw):
                built_cmds.append(list(cmd))
                return mock.Mock(returncode=0)

            with (
                mock.patch.dict(os.environ, {"REPOTOTASK_DOCKER_PLATFORM": "linux/arm64"}, clear=False),
                mock.patch.object(rf_cli.subprocess, "run", side_effect=_fake_subproc),
                redirect_stdout(io.StringIO()),
            ):
                rc_b = rf_cli.main(["init", "--provider", "openai", "--output", str(env_out), "--build-image"])
            self.assertEqual(rc_b, 0)
            self.assertEqual(len(built_cmds), 1)
            self.assertIn("--platform", built_cmds[0])
            self.assertIn("linux/arm64", built_cmds[0])

    def test_llm_client_json_responses_sse_chat_list_content_and_json_key_file(self):
        # 1. load_secret_key on JSON auth files (non-sk token and empty dict must not return "{")
        with tempfile.TemporaryDirectory() as td:
            key_ok = Path(td) / "auth.json"
            key_ok.write_text(json.dumps({"api_key": "or-custom-token-999"}), encoding="utf-8")
            key_empty = Path(td) / "empty.json"
            key_empty.write_text("{\n  \"other\": 123\n}\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(llm_client.load_secret_key(env_vars=(), default_key_files=(key_ok,)), "or-custom-token-999")
                self.assertEqual(llm_client.load_secret_key(env_vars=(), default_key_files=(key_empty,)), "")

        # 2. call_llm_unified protocol matrix via local mock HTTP server
        mode_state = {"case": ""}

        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                case = mode_state["case"]
                if case == "responses_json":
                    body = json.dumps({
                        "output": [{"type": "message", "content": [{"type": "output_text", "text": "resp-json-ok"}]}],
                        "usage": {"input_tokens": 11, "output_tokens": 7},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif case == "chat_sse_nospace":
                    sse = (
                        'data:{"choices":[{"delta":{"content":"hello "}}]}\n\n'
                        'data:{"choices":[{"delta":{"content":"world"}}],"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'
                        "data:[DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse)
                elif case == "chat_list_content":
                    body = json.dumps({
                        "choices": [{"message": {"content": [{"type": "text", "text": "part1-"}, {"type": "text", "text": "part2"}]}}],
                        "usage": {"prompt_tokens": 9, "completion_tokens": 4},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        try:
            mode_state["case"] = "responses_json"
            txt1, u1, _ = llm_client.call_llm_unified(
                "sys", "usr", base_url=base_url, api_key="k", model="m", api_mode="responses", bypass_proxy=True, retries=1,
            )
            self.assertEqual(txt1, "resp-json-ok")
            self.assertEqual(u1, {"input_tokens": 11, "output_tokens": 7})

            mode_state["case"] = "chat_sse_nospace"
            txt2, u2, _ = llm_client.call_llm_unified(
                "sys", "usr", base_url=base_url, api_key="k", model="m", api_mode="chat", bypass_proxy=True, retries=1,
            )
            self.assertEqual(txt2, "hello world")
            self.assertEqual(u2, {"input_tokens": 5, "output_tokens": 3})

            mode_state["case"] = "chat_list_content"
            txt3, u3, _ = llm_client.call_llm_unified(
                "sys", "usr", base_url=base_url, api_key="k", model="m", api_mode="chat", bypass_proxy=True, retries=1,
            )
            self.assertEqual(txt3, "part1-part2")
            self.assertEqual(u3, {"input_tokens": 9, "output_tokens": 4})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_v222_pipeline_hooks_plugin_disable_and_null_usage_tokens(self):
        # 1. disable_plugins reverts eval_plugin and selector_plugin enabled via enable_plugins
        p_rev = experience_plugins.load_profile(
            "code_sense",
            enable_plugins=["rlvr_skip_screen", "branchcov_reset_k8"],
            disable_plugins=["rlvr_skip_screen", "branchcov_reset_k8"],
        )
        self.assertEqual(p_rev.eval_plugin, "cheap_first_1plus1")
        self.assertEqual(p_rev.selector_plugin, "cs_k16_per_trap_cap")
        self.assertEqual(p_rev.params["panel_mode"], "patch_ast_v3")
        self.assertEqual(p_rev.params["k"], 16)

        # 2. evaluate_stage3_strong_gate safely handles non-numeric behavioral_penalty
        prof_bf = experience_plugins.load_profile("general_tiered", enable_plugins=["behavioral_penalty_filter"])
        st, rsn, _ = experience_plugins.evaluate_stage3_strong_gate(
            prof_bf,
            {
                "infra_error": False, "integrity_violations": [], "whole_task_score": 1,
                "ut_pass_rate": 1.0, "turns_used": 25, "trajectory_quality": "degenerate",
                "behavioral_penalty": "not-a-float",
            },
            qr=None,
        )
        self.assertEqual(st, "REJECT")
        self.assertIn("penalty=0.00", rsn)

        # 3. parse_usage_tokens handles None token fields without TypeError
        stream = "\n".join([
            json.dumps({"type": "assistant", "message": {"usage": {"input_tokens": None, "output_tokens": 12}}}),
            json.dumps({"type": "result", "usage": {"input_tokens": 50, "output_tokens": None, "cache_read_input_tokens": None}}),
        ])
        parsed_u = stage3_screen_models.parse_usage_tokens(stream)
        self.assertEqual(parsed_u["input_tokens"], 50)
        self.assertEqual(parsed_u["output_tokens"], 0)
        self.assertEqual(parsed_u["cache_read_input_tokens"], 0)

        # 4. apply_behavioral_penalty_filter syncs bucket_index.json, includes already-rejected tasks, skips bad entries
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            (rdir / "stage3_report.json").write_text(
                json.dumps({
                    "decisions": [
                        None,
                        {
                            "task_id": "T_DEMOTE",
                            "status": "PASS_STAGE3",
                            "final_bucket": "code_sense_hard",
                            "rlvr_eligible": True,
                            "astra": {"trajectory_quality": "degenerate", "behavioral_penalty": "bad"},
                        },
                        {
                            "task_id": "T_ALREADY",
                            "status": "REJECT",
                            "reason": "behavioral_penalty_filter(degenerate, penalty=0.40)",
                            "final_bucket": "code_sense_medium",
                            "rlvr_eligible": True,
                            "astra": {"trajectory_quality": "degenerate", "behavioral_penalty": 0.40},
                        },
                    ],
                    "bucket_counts": {"code_sense_hard": 1, "code_sense_medium": 1},
                    "stage3_survived_count": 1,
                }),
                encoding="utf-8",
            )
            import task_bucketing

            task_bucketing.write_bucket_index(
                rdir,
                [
                    {"task_id": "T_DEMOTE", "final_bucket": "code_sense_hard", "rlvr_eligible": True},
                    {"task_id": "T_ALREADY", "final_bucket": "code_sense_medium", "rlvr_eligible": True},
                ],
                stage="stage3",
            )
            bf_res = run_pipeline.apply_behavioral_penalty_filter(rdir, prof_bf)
            self.assertEqual(bf_res["filtered_degenerate_tasks"], ["T_DEMOTE", "T_ALREADY"])
            self.assertEqual(bf_res["stage3_survived_count"], 0)
            s3_after = json.loads((rdir / "stage3_report.json").read_text(encoding="utf-8"))
            self.assertEqual(s3_after["bucket_counts"], {})
            self.assertNotIn("rejected", s3_after["bucket_counts"])
            self.assertTrue(
                all(
                    d["final_bucket"] is None and not d["rlvr_eligible"]
                    for d in s3_after["decisions"]
                    if isinstance(d, dict)
                )
            )
            bidx_after = json.loads((rdir / "bucket_index.json").read_text(encoding="utf-8"))
            self.assertEqual(bidx_after["bucket_counts"], {})
            self.assertEqual(bidx_after["buckets"], {})
            self.assertEqual(bidx_after["total_archived"], 0)
            hard_sub = json.loads((rdir / "buckets" / "code_sense_hard" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(hard_sub["count"], 0)
            self.assertEqual(hard_sub["tasks"], [])

            # 5. run_reviewer_mill_stage resolves relative task_dir and isolates corrupt manifests
            t_bad = rdir / "tasks" / "T_BAD"
            t_bad.mkdir(parents=True)
            (t_bad / "version_manifest.json").write_text("{CORRUPT", encoding="utf-8")
            t_good = rdir / "tasks" / "T_GOOD"
            (t_good / "tests").mkdir(parents=True)
            (t_good / "instruction.md").write_text(
                "Return an empty list on empty sequence input instead of raising an error.",
                encoding="utf-8",
            )
            (t_good / "tests" / "test_suite.py").write_text("def test_ok():\n    assert len([]) == 0\n", encoding="utf-8")
            (rdir / "stage2_report.json").write_text(
                json.dumps({
                    "tasks": [
                        {"task_id": "T_BAD", "task_dir": "tasks/T_BAD"},
                        {"task_id": "T_GOOD", "task_dir": "tasks/T_GOOD"},
                    ]
                }),
                encoding="utf-8",
            )
            prof_rm = experience_plugins.load_profile("general_tiered", enable_plugins=["reviewer_mill"])
            with redirect_stderr(io.StringIO()):
                rm_res = run_pipeline.run_reviewer_mill_stage(rdir, prof_rm)
            self.assertEqual(rm_res["tasks_reviewed"], 2)
            self.assertEqual(rm_res["error_count"], 1)
            self.assertEqual(rm_res["promoted_count"], 0)
            self.assertEqual(rm_res["pending_count"], 1)


if __name__ == "__main__":
    unittest.main()
