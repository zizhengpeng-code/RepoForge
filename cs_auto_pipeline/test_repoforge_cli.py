"""Tests for the unified RepoForge CLI, provider presets, and OPENAI_API_KEY fallback."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config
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
            self.assertEqual(H.load_sub2api_astra_key(), "test-unified-key-123")
            self.assertEqual(H.SUB2API_QWEN_KEY, "test-unified-key-123")


if __name__ == "__main__":
    unittest.main()
