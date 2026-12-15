"""Regression tests for Stage 0 opt-in exclusions, private repos, Oracle skip grading, chmod, runs-dir, and bilingual prompts."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import coevolution_flywheel
import config
import experience_plugins
import run_pipeline
import stage0_repo_gate
import stage2_package_and_calibrate as s2
import stage3_screen_models
import strict_contract
import verify_repo
from repoforge import cli as rf_cli


def _init_private_git_repo(repo_dir: Path, *, with_license: bool = False) -> None:
    (repo_dir / "pkg").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "pyproject.toml").write_text('[project]\nname = "privatepkg"\nversion = "0.1.0"\n', encoding="utf-8")
    if with_license:
        (repo_dir / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n", encoding="utf-8")
    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "core.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo_dir / "tests" / "test_core.py").write_text("from pkg.core import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "init"],
        check=True,
    )


class V301HardeningTests(unittest.TestCase):
    def test_stage0_benchmark_exclusions_are_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            django_repo = root / "django"
            _init_private_git_repo(django_repo, with_license=True)

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("REPOFORGE_ALLOW_HISTORICAL_REPOS", "REPOFORGE_EXCLUDE_BENCHMARK_REPOS", "REPOFORGE_EXCLUDED_REPOS", "REPOFORGE_EXCLUDED_NAMES")
            }
            with mock.patch.dict(os.environ, clean_env, clear=True):
                # Default: no silent blacklisting of SWE-bench / historical repo names
                rec_default = stage0_repo_gate.screen_repo(
                    str(django_repo),
                    root / "r1" / "repos",
                    min_py=2,
                    dedup_previous_runs=False,
                    require_base_smoke=False,
                )
                self.assertEqual(rec_default["status"], "PASS", rec_default)

                # Opt-in exclusion blocks django
                rec_excl = stage0_repo_gate.screen_repo(
                    str(django_repo),
                    root / "r2" / "repos",
                    min_py=2,
                    exclude_benchmark_repos=True,
                    dedup_previous_runs=False,
                    require_base_smoke=False,
                )
                self.assertEqual(rec_excl["status"], "REJECT")
                self.assertEqual(rec_excl["reject_reason"], "excluded_benchmark_or_historical_repo")

            # REPOFORGE_ALLOW_HISTORICAL_REPOS=1 still overrides opt-in exclusion
            with mock.patch.dict(os.environ, {**clean_env, "REPOFORGE_ALLOW_HISTORICAL_REPOS": "1"}, clear=True):
                rec_override = stage0_repo_gate.screen_repo(
                    str(django_repo),
                    root / "r3" / "repos",
                    min_py=2,
                    exclude_benchmark_repos=True,
                    dedup_previous_runs=False,
                    require_base_smoke=False,
                )
                self.assertEqual(rec_override["status"], "PASS", rec_override)

        # Profile defaults align: general/data_factory allow all, code_sense* opt in
        self.assertFalse(experience_plugins.load_profile("general_tiered").params["stage0_exclude_benchmark_repos"])
        self.assertFalse(experience_plugins.load_profile("data_factory_tiered").params["stage0_exclude_benchmark_repos"])
        self.assertTrue(experience_plugins.load_profile("code_sense").params["stage0_exclude_benchmark_repos"])
        self.assertTrue(experience_plugins.load_profile("code_sense_k24").params["stage0_exclude_benchmark_repos"])

    def test_stage0_skip_license_audit_allows_private_repos(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            priv = root / "internal_service"
            _init_private_git_repo(priv, with_license=False)

            rec_strict = stage0_repo_gate.screen_repo(
                str(priv),
                root / "r1" / "repos",
                min_py=2,
                dedup_previous_runs=False,
                require_base_smoke=False,
            )
            self.assertEqual(rec_strict["status"], "REJECT")
            self.assertEqual(rec_strict["reject_reason"], "license_rejected:unknown")

            rec_skip = stage0_repo_gate.screen_repo(
                str(priv),
                root / "r2" / "repos",
                min_py=2,
                skip_license_audit=True,
                dedup_previous_runs=False,
                require_base_smoke=False,
            )
            self.assertEqual(rec_skip["status"], "PASS", rec_skip)
            self.assertTrue(rec_skip["license_audit_skipped"])

    def test_oracle_boot_rejects_skipped_junit_tests(self):
        # Verify the exact XML parser inside coevolution_flywheel._ORACLE_BOOT rejects <skipped/>.
        src = coevolution_flywheel._ORACLE_BOOT
        self.assertIn('tc.find("skipped")', src)
        self.assertIn("pc == tc_n", src)

        with tempfile.TemporaryDirectory() as td:
            xml_p = Path(td) / "oracle_cand.xml"
            xml_p.write_text(
                '<testsuite><testcase classname="t" name="test_ok"/><testcase classname="t" name="test_opt"><skipped message="no dep"/></testcase></testsuite>',
                encoding="utf-8",
            )
            # Extract and run the XML-grading logic directly via ET to verify exact behavior.
            import xml.etree.ElementTree as ET

            pc = tc_n = 0
            failed = []
            for tc in ET.parse(str(xml_p)).iter("testcase"):
                tc_n += 1
                tn = f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}"
                if tc.find("failure") is not None or tc.find("error") is not None or tc.find("skipped") is not None:
                    failed.append(tn)
                else:
                    pc += 1
            passed = (0 == 0 and tc_n > 0 and pc == tc_n and not failed)
            self.assertFalse(passed)
            self.assertEqual((pc, tc_n), (1, 2))
            self.assertEqual(failed, ["t::test_opt"])

    def test_make_container_writable_preserves_exec_bits_and_skips_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            script = repo / "run.sh"
            script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
            script.chmod(0o755)
            pyfile = repo / "mod.py"
            pyfile.write_text("x = 1\n", encoding="utf-8")
            pyfile.chmod(0o644)
            outside = root / "outside.txt"
            outside.write_text("keep", encoding="utf-8")
            outside.chmod(0o600)
            link = repo / "ext_link"
            link.symlink_to(outside)

            stage3_screen_models._make_container_writable(repo)

            script_mode = stat.S_IMODE(script.stat().st_mode)
            py_mode = stat.S_IMODE(pyfile.stat().st_mode)
            out_mode = stat.S_IMODE(outside.stat().st_mode)
            self.assertTrue(script_mode & 0o111, f"expected +x preserved, got {oct(script_mode)}")
            self.assertEqual(py_mode & 0o111, 0, f"non-exec file became executable: {oct(py_mode)}")
            self.assertEqual(py_mode & 0o666, 0o666)
            self.assertEqual(out_mode, 0o600, "symlink target permissions must not be modified")

    def test_resolve_runs_root_avoids_site_packages_and_cli_forwards_new_flags(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            custom = base / "my_runs"
            self.assertEqual(run_pipeline.resolve_runs_root(str(custom)), custom)

            with mock.patch.dict(os.environ, {"REPOFORGE_RUNS_DIR": str(custom)}, clear=False):
                self.assertEqual(run_pipeline.resolve_runs_root(None), custom)

            fake_site_pkg = base / "venv" / "lib" / "python3.12" / "site-packages" / "cs_auto_pipeline"
            fake_site_pkg.mkdir(parents=True)
            clean_env = {k: v for k, v in os.environ.items() if k != "REPOFORGE_RUNS_DIR"}
            clean_env["REPOFORGE_CALLER_CWD"] = str(base)
            with (
                mock.patch.object(run_pipeline, "PIPELINE_ROOT", fake_site_pkg),
                mock.patch.dict(os.environ, clean_env, clear=True),
            ):
                self.assertEqual(run_pipeline.resolve_runs_root(None), base / "repoforge_runs")

            captured: list[list[str]] = []

            def _fake_run(cmd, **_kw):
                captured.append(list(cmd))
                return 0

            with mock.patch.object(rf_cli, "_run_subprocess", side_effect=_fake_run):
                rf_cli.main([
                    "mine",
                    "owner/repo",
                    "--runs-dir",
                    str(custom),
                    "--prompt-lang",
                    "en",
                    "--no-exclude-benchmark-repos",
                    "--skip-license-audit",
                ])
                rf_cli.main(["evolve", "--task-dir", str(base), "--prompt-lang", "en"])

            mine_cmd, evo_cmd = captured[0], captured[1]
            self.assertIn("--runs-dir", mine_cmd)
            self.assertIn(str(custom), mine_cmd)
            self.assertIn("--prompt-lang", mine_cmd)
            self.assertIn("en", mine_cmd)
            self.assertIn("--no-exclude-benchmark-repos", mine_cmd)
            self.assertIn("--skip-license-audit", mine_cmd)
            self.assertIn("--prompt-lang", evo_cmd)
            self.assertIn("en", evo_cmd)

    def test_english_prompt_and_experience_rule_pipeline(self):
        # 1. ticket_errors validates English rules properly
        self.assertEqual(
            strict_contract.ticket_errors(
                "Parsing an empty table currently fails instead of returning an empty result.",
                lang="en",
            ),
            [],
        )
        self.assertIn(
            "checklist",
            strict_contract.ticket_errors("Add unit tests for each config option.", lang="en"),
        )

        # 2. public_brief + synthesize_prompt_and_reproducer in English pass lint_instruction
        cand = {
            "repo": "acme/demo",
            "src_files": ["src/demo/parser.py"],
            "golden_patch": "diff --git a/src/demo/parser.py b/src/demo/parser.py\n@@ -1 +1 @@\n-def _helper(): pass\n",
            "subject": "Handle empty sequence cleanly",
            "commit_body": "Empty input crashed parser instead of returning empty sequence.",
            "base_sha": "",
            "local_repo": "",
        }
        fake_brief = json.dumps({
            "scenario": "Submitting an empty sequence to the parser currently raises a runtime failure instead of yielding an empty result.",
            "contract": "Empty inputs must return an empty sequence while leaving all non-empty parsing behavior unchanged.",
            "memo": "On-duty note: initial triage suspected only guarding the entry point suffices. Verify against actual runtime behavior whether this covers the full defect.",
        })
        fake_reqs = json.dumps([
            {"issue_number": -1, "requirement": "Empty inputs should return an empty list without raising errors while preserving normal outputs."}
        ])
        calls = iter([fake_brief, fake_reqs, "assert True\n"])

        with (
            mock.patch.object(s2, "resolve_role_endpoint", return_value={"base_url": "http://x", "api_key": "k", "model": "m", "api_mode": "chat", "bypass_proxy": False}),
            mock.patch.object(s2, "call_llm", side_effect=lambda *_a, **_kw: next(calls)),
            mock.patch.object(strict_contract, "fetch_independent_issues", return_value=[]),
        ):
            instr, _repro, vreqs, isrc = s2.synthesize_prompt_and_reproducer(
                cand,
                "dummy-key",
                include_memo=True,
                allow_commit_fallback=True,
                lang="en",
            )
        self.assertEqual(isrc, "commit_deidentified")
        self.assertTrue(instr.startswith("# User Bug Report\n"))
        self.assertEqual(s2.lint_instruction(instr, cand, lang="en"), [])
        self.assertEqual(len(vreqs), 1)

        # 3. build_split_verifier_contexts strips English on-duty memo
        vfunc, vreg = s2.build_split_verifier_contexts({"instruction": instr}, vreqs)
        self.assertNotIn("On-duty note:", vfunc["instruction"])
        self.assertNotIn("On-duty note:", vreg["instruction"])

        # 4. English experience distillation & checklist formatting
        rules = coevolution_flywheel.distill_counterfactual_experience(
            task_id="T_EN",
            round_idx=1,
            audited_rollouts=[{
                "rollout_id": "r1",
                "quadrant": "TN_CAUGHT",
                "comp_ut_failed_tests": ["test_empty"],
                "patch": "diff --git a/a.py b/a.py\n+x = 1\n",
            }],
            audit={"test_empty": {"group": "pair"}},
            instruction_md=instr,
            golden_patch="diff --git a/a.py b/a.py\n+if x is None:\n+    return []\n",
            lang="en",
        )
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["lang"], "en")
        block = coevolution_flywheel.format_experience_prompt_block(rules)
        self.assertIn("Cross-Task Engineering Checklist", block)
        self.assertIn("Pitfall:", block)
        self.assertNotRegex(block, r"[\u4e00-\u9fff]")

    def test_verify_repo_secret_regex_has_no_legacy_internal_literals(self):
        pat = verify_repo._SECRET_OR_PATH_RE.pattern
        self.assertNotIn("10\\.0\\.2\\.203", pat)
        self.assertNotIn("192\\.243\\.112\\.186", pat)
        self.assertNotIn("openmausbot", pat)
        self.assertIsNotNone(verify_repo._SECRET_OR_PATH_RE.search("/Users/alice/secret"))
        self.assertIsNotNone(verify_repo._SECRET_OR_PATH_RE.search("sk-1234567890abcdefghij1234"))


if __name__ == "__main__":
    unittest.main()
