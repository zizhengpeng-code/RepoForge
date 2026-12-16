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

import _ut_helpers
import coevolution_flywheel
import config
import env_deps
import experience_plugins
import harbor_export
import llm_client
import run_pipeline
import stage0_repo_gate
import stage1_mine_candidates as s1
import stage2_package_and_calibrate as s2
import stage3_screen_models
import strict_contract
import verify_repo
from repototask import cli as rf_cli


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
                if k not in (
                    "REPOTOTASK_ALLOW_HISTORICAL_REPOS",
                    "REPOTOTASK_EXCLUDE_BENCHMARK_REPOS",
                    "REPOTOTASK_EXCLUDED_REPOS",
                    "REPOTOTASK_EXCLUDED_NAMES",
                    "REPOFORGE_ALLOW_HISTORICAL_REPOS",
                    "REPOFORGE_EXCLUDE_BENCHMARK_REPOS",
                    "REPOFORGE_EXCLUDED_REPOS",
                    "REPOFORGE_EXCLUDED_NAMES",
                )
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

            # REPOTOTASK_ALLOW_HISTORICAL_REPOS=1 still overrides opt-in exclusion
            with mock.patch.dict(os.environ, {**clean_env, "REPOTOTASK_ALLOW_HISTORICAL_REPOS": "1"}, clear=True):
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

            with mock.patch.dict(os.environ, {"REPOTOTASK_RUNS_DIR": str(custom)}, clear=False):
                self.assertEqual(run_pipeline.resolve_runs_root(None), custom)

            fake_site_pkg = base / "venv" / "lib" / "python3.12" / "site-packages" / "cs_auto_pipeline"
            fake_site_pkg.mkdir(parents=True)
            clean_env = {k: v for k, v in os.environ.items() if k not in ("REPOTOTASK_RUNS_DIR", "REPOFORGE_RUNS_DIR")}
            clean_env["REPOTOTASK_CALLER_CWD"] = str(base)
            with (
                mock.patch.object(run_pipeline, "PIPELINE_ROOT", fake_site_pkg),
                mock.patch.dict(os.environ, clean_env, clear=True),
            ):
                self.assertEqual(run_pipeline.resolve_runs_root(None), base / "repototask_runs")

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
        # 0. Default prompt_lang resolves to "en" when unset, and honors explicit "zh"
        clean_lang_env = {
            k: v for k, v in os.environ.items()
            if k not in ("REPOTOTASK_PROMPT_LANG", "REPOFORGE_PROMPT_LANG", "CS_PROMPT_LANG")
        }
        with mock.patch.dict(os.environ, clean_lang_env, clear=True):
            self.assertEqual(config.normalize_prompt_lang(None), "en")
            self.assertEqual(config.normalize_prompt_lang("zh"), "zh")
            self.assertEqual(config.normalize_prompt_lang("en"), "en")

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

    def test_stage0_core_probe_skips_examples_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "sample_web"
            _init_private_git_repo(repo, with_license=True)
            ex_tests = repo / "examples" / "tutorial" / "tests"
            ex_tests.mkdir(parents=True)
            (ex_tests / "test_alpha.py").write_text("def test_ex():\n    assert True\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "add example tests"],
                check=True,
            )
            rec = stage0_repo_gate.screen_repo(
                str(repo),
                root / "run" / "repos",
                min_py=2,
                dedup_previous_runs=False,
                require_base_smoke=False,
            )
            self.assertEqual(rec["status"], "PASS", rec)
            probe_files = rec["core_probe"]["files"]
            self.assertEqual(probe_files, ["tests/test_core.py"])

    def test_extract_linked_issue_ids_handles_owner_prefix_and_blocks_cross_repo(self):
        body = (
            "Fix flag reconciliation (#2956)\n\n"
            "Closes pallets#2952\n"
            "Fixes pallets/click#2788, click#2746\n"
            "Fixes pallets/werkzeug#999\n"
            "Closes https://github.com/pallets/click/issues/2800\n"
            "Closes https://github.com/other/repo/issues/12\n"
        )
        ids = strict_contract.extract_linked_issue_ids(body, "pallets/click", include_refs=False)
        self.assertEqual(ids, ["2952", "2788", "2746", "2800"])

    def test_docker_build_proxy_args_adapts_loopback_by_platform(self):
        env_loop = {"HTTP_PROXY": "http://127.0.0.1:20444", "HTTPS_PROXY": "http://localhost:20444"}
        with mock.patch.dict(os.environ, env_loop, clear=True):
            mac_args = env_deps.docker_build_proxy_args(platform="darwin")
            self.assertNotIn("--network=host", mac_args)
            self.assertIn("HTTP_PROXY=http://host.docker.internal:20444", mac_args)
            self.assertIn("HTTPS_PROXY=http://host.docker.internal:20444", mac_args)

            linux_args = env_deps.docker_build_proxy_args(platform="linux")
            self.assertIn("--network=host", linux_args)
            self.assertIn("HTTP_PROXY=http://127.0.0.1:20444", linux_args)

        with mock.patch.dict(
            os.environ,
            {**env_loop, "REPOTOTASK_DOCKER_BUILD_PROXY_HOST": "192.168.1.5"},
            clear=True,
        ):
            custom_args = env_deps.docker_build_proxy_args(platform="linux")
            self.assertNotIn("--network=host", custom_args)
            self.assertIn("HTTPS_PROXY=http://192.168.1.5:20444", custom_args)

    def test_stage1_records_build_elapsed_sec_in_docker_builds(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "runs" / "r1"
            repo_dir = run_dir / "repos" / "acme__demo"
            _init_private_git_repo(repo_dir, with_license=True)
            stage0_rep = {
                "stage": "stage0_repo_gate",
                "repos": [{"repo": "acme/demo", "status": "PASS", "local_path": str(repo_dir)}],
            }
            (run_dir / "stage0_report.json").write_text(json.dumps(stage0_rep), encoding="utf-8")
            fake_cand = {
                "candidate_id": "acme__demo__1111111111",
                "repo": "acme/demo",
                "local_repo": str(repo_dir),
                "commit_sha": "1111111111111111111111111111111111111111",
                "subject": "fix demo",
                "src_files": ["pkg/core.py"],
                "golden_patch": "",
            }
            fake_static = {
                "repo": "acme/demo",
                "funnel": {"commits_scanned": 1, "static_passed": 1},
                "selected_for_exec": [fake_cand],
                "all_static_passed_count": 1,
            }
            with (
                mock.patch.object(s1, "mine_repo_commits_static", return_value=fake_static),
                mock.patch.object(s1, "precheck_candidate_before_docker", return_value=(True, {"passed": True})),
                mock.patch.object(s1, "build_repo_docker_image", return_value=(None, "simulated_fail")),
            ):
                summary = s1.run_stage1(
                    run_dir,
                    max_commits=5,
                    top_per_repo=1,
                    max_repos_exec=1,
                    profile=experience_plugins.load_profile("general_tiered"),
                )
            build_rec = summary["docker_builds"]["acme/demo"]
            self.assertIn("build_elapsed_sec", build_rec)
            self.assertIsInstance(build_rec["build_elapsed_sec"], float)
            self.assertGreaterEqual(build_rec["build_elapsed_sec"], 0.0)

    def test_llm_client_reasoning_effort_sse_deadline_and_flash_mode(self):
        captured: dict[str, object] = {}

        class _FakeResp:
            headers = {"Content-Type": "application/json"}

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return json.dumps({"output_text": "OK", "usage": {"input_tokens": 5, "output_tokens": 1}}).encode()

        class _FakeOpener:
            def open(self, req, timeout=0):
                captured["payload"] = json.loads(req.data.decode("utf-8"))
                return _FakeResp()

        with mock.patch("urllib.request.build_opener", return_value=_FakeOpener()):
            txt, _, _ = llm_client.call_llm_unified(
                "sys",
                "usr",
                base_url="http://example.invalid/v1",
                api_key="test-key",
                model="gpt-demo",
                api_mode="responses",
                reasoning_effort="medium",
                retries=1,
            )
        self.assertEqual(txt, "OK")
        self.assertEqual(captured["payload"]["reasoning"], {"effort": "medium"})

        with self.assertRaises(TimeoutError):
            llm_client._parse_sse_lines([b"data: {}\n"], api_mode="responses", deadline=0.0)

        with mock.patch.object(llm_client, "FLASH_API_MODE", "responses"):
            ep = llm_client.resolve_role_endpoint("verifier_reg", api_key="test-key")
            self.assertEqual(ep["api_mode"], "responses")

        # Strong roles must keep LLM_API_MODE even when MODEL_FLASH == MODEL_ASTRA
        with (
            mock.patch.object(llm_client, "MODEL_ASTRA", "same-model"),
            mock.patch.object(llm_client, "MODEL_FLASH", "same-model"),
            mock.patch.object(llm_client, "LLM_API_MODE", "responses"),
            mock.patch.object(llm_client, "FLASH_API_MODE", "chat"),
        ):
            ep_strong = llm_client.resolve_role_endpoint("verifier_func", api_key="test-key")
            self.assertEqual(ep_strong["api_mode"], "responses")
            ep_reg = llm_client.resolve_role_endpoint("verifier_reg", api_key="test-key")
            self.assertEqual(ep_reg["api_mode"], "chat")

    def test_comput_context_enforces_total_character_budget(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "bigrepo"
            (repo / "pkg").mkdir(parents=True)
            for i in range(10):
                body = f"def fn_{i}(x):\n    return x + {i}\n" + ("# filler line\n" * 400)
                (repo / "pkg" / f"m{i}.py").write_text(body, encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=t@e.invalid", "commit", "-qm", "init"],
                check=True,
            )
            sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            _, blobs = _ut_helpers.context(
                {
                    "instruction": "Fix fn_0 and fn_1 handling.",
                    "public_context_paths": [f"pkg/m{i}.py" for i in range(10)],
                },
                repo,
                sha,
                max_chars=12000,
            )
            total_len = sum(len(v) for v in blobs.values())
            self.assertLessEqual(total_len, 12000)
            self.assertIn("pkg/m0.py", blobs)

    def test_coevolution_early_convergence_exports_proof_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "CS-CONV-01"
            (tdir / "tests").mkdir(parents=True)
            (tdir / "solution").mkdir(parents=True)
            (tdir / "comput_run").mkdir(parents=True)
            (tdir / "workspace" / "repo").mkdir(parents=True)
            (tdir / "instruction.md").write_text("# Bug\nFix empty list.\n", encoding="utf-8")
            (tdir / "tests" / "test_suite.py").write_text("def test_single_001():\n    assert True\n", encoding="utf-8")
            (tdir / "solution" / "golden.patch").write_text("diff --git a/a.py b/a.py\n+x = 1\n", encoding="utf-8")
            (tdir / "comput_run" / "matrix.json").write_text(json.dumps({"rows": {"func": {}, "reg": {}}, "columns": {"func": [], "reg": []}}), encoding="utf-8")
            (tdir / "comput_run" / "audit.json").write_text("{}", encoding="utf-8")
            (tdir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-CONV-01",
                    "source_repository": "https://github.com/acme/demo",
                    "commit_sha": "abc1234",
                    "baseline_commit": "def5678",
                    "runner_image": "repototask-base:v1",
                    "pythonpath_rel": ["."],
                    "bucket": "code_sense_hard",
                }),
                encoding="utf-8",
            )
            for rid, score, rate, failed, ptxt in (
                ("alt_run1", 1, 1.0, [], "diff --git a/a.py b/a.py\n+x = 2\n"),
                ("bad_run1", 0, 0.0, ["test_single_001"], "diff --git a/a.py b/a.py\n+x = 0\n"),
            ):
                mdir = tdir / "model_trials" / rid
                mdir.mkdir(parents=True)
                (mdir / "result.json").write_text(
                    json.dumps({
                        "model_id": "m",
                        "whole_task_score": score,
                        "ut_pass_rate": rate,
                        "failed_tests": failed,
                    }),
                    encoding="utf-8",
                )
                (mdir / "answer.patch").write_text(ptxt, encoding="utf-8")
            fake_oracle = {
                "golden": {"passed": True, "failed_tests": []},
                "alt_run1": {"passed": True, "failed_tests": []},
                "bad_run1": {"passed": False, "failed_tests": ["test_oracle"]},
            }
            rep = coevolution_flywheel.run_coevolution_round(
                tdir,
                round_idx=1,
                split="train_build",
                oracle_results=fake_oracle,
                regrade_in_docker=False,
                bank_dir=Path(td) / "bank",
            )
            self.assertTrue(rep["converged"])
            self.assertTrue((tdir / "alternatives" / "alt_run1.patch").is_file())
            self.assertTrue((tdir / "traps" / "bad_run1.patch").is_file())

    def test_export_rollouts_preserves_trailing_blank_context_line_space(self):
        from reviewer_mill import export_rollouts_to_proof_artifacts

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            patch_with_trailing_space = (
                "diff --git a/demo.py b/demo.py\n"
                "--- a/demo.py\n"
                "+++ b/demo.py\n"
                "@@ -1,3 +1,3 @@\n"
                "-x = 1\n"
                "+x = 2\n"
                " \n"
            )
            export_rollouts_to_proof_artifacts(
                tdir,
                [{"rollout_id": "alt_ctx", "quadrant": "TP_CORRECT", "patch": patch_with_trailing_space}],
            )
            written = (tdir / "alternatives" / "alt_ctx.patch").read_text(encoding="utf-8")
            self.assertEqual(written, patch_with_trailing_space)
            self.assertTrue(written.endswith(" \n"))

    def test_content_fingerprint_dedup_across_rounds_retrieval_and_dpo_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bank_dir = root / "bank"

            # 1. Experience rule fingerprint is round/rollout-agnostic and whitespace-normalized
            r1 = {
                "rule_id": "exp_T1_r1_modelA",
                "layer": "L3",
                "lang": "zh",
                "anti_pattern": "修改共享工具或状态逻辑时无意破坏相邻兄弟接口既有行为",
                "violated_contract": "周边未改动公开接口出现回归",
                "guardrail_check": "改动共享函数前先列出所有兄弟调用方",
                "domain_tags": ["l3", "sibling_interface_regression"],
            }
            r2 = {
                "rule_id": "exp_T1_r2_modelB",
                "layer": "l3",
                "anti_pattern": "  修改共享工具或状态逻辑时无意破坏相邻兄弟接口既有行为  ",
                "violated_contract": "周边未改动公开接口出现回归",
                "guardrail_check": "改动共享函数前先列出所有兄弟调用方",
                "domain_tags": ["l3", "surface_fix_passed_weak_checks_failed_oracle"],
            }
            r3 = {
                "rule_id": "exp_T2_r1_modelA",
                "layer": "L2",
                "lang": "zh",
                "anti_pattern": "主路径通过但遗漏边界空值守卫",
                "violated_contract": "局部组合边界与类型不变式被破坏",
                "guardrail_check": "对空集合和空值边界做对称核查",
                "domain_tags": ["l2", "boundary"],
            }
            self.assertEqual(
                coevolution_flywheel.experience_rule_fingerprint(r1),
                coevolution_flywheel.experience_rule_fingerprint(r2),
            )
            self.assertNotEqual(
                coevolution_flywheel.experience_rule_fingerprint(r1),
                coevolution_flywheel.experience_rule_fingerprint(r3),
            )

            # 2. _append_jsonl deduplicates against legacy JSONL lines lacking content_fingerprint
            eb_path = bank_dir / "experience_bank.jsonl"
            eb_path.parent.mkdir(parents=True, exist_ok=True)
            eb_path.write_text(json.dumps(r1, ensure_ascii=False) + "\n", encoding="utf-8")
            added = coevolution_flywheel._append_jsonl(
                eb_path,
                [r2, r3],
                dedup_key="rule_id",
                fingerprint_fn=coevolution_flywheel.experience_rule_fingerprint,
            )
            self.assertEqual(added, 1)
            stored_rules = [json.loads(ln) for ln in eb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([x["rule_id"] for x in stored_rules], ["exp_T1_r1_modelA", "exp_T2_r1_modelA"])
            self.assertTrue(stored_rules[1]["content_fingerprint"])

            # 3. retrieve_experience_rules deduplicates legacy banks so duplicates never waste top_k slots
            legacy_eb = root / "legacy_experience_bank.jsonl"
            legacy_eb.write_text(
                "\n".join([
                    json.dumps(r1, ensure_ascii=False),
                    json.dumps(r2, ensure_ascii=False),
                    json.dumps({**r2, "rule_id": "exp_T1_r2_modelC"}, ensure_ascii=False),
                    json.dumps(r3, ensure_ascii=False),
                ]) + "\n",
                encoding="utf-8",
            )
            retrieved = coevolution_flywheel.retrieve_experience_rules(
                legacy_eb,
                "共享工具 兄弟接口 回归 边界空值",
                top_k=2,
            )
            self.assertEqual(len(retrieved), 2)
            self.assertEqual({x["layer"].upper() for x in retrieved}, {"L3", "L2"})
            block = coevolution_flywheel.format_experience_prompt_block([r1, r2, r3])
            self.assertIn("1. [L3]", block)
            self.assertIn("2. [L2]", block)
            self.assertNotIn("3. ", block)

            # 4. Intra-round dedup in distill_counterfactual_experience & export_hard_negative_pairs
            dup_patch = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 0\n \n"
            gold_patch = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 2\n \n"
            same_round_rollouts = [
                {
                    "rollout_id": "m1_run1",
                    "quadrant": "TN_CAUGHT",
                    "comp_ut_pass_rate": 0.75,
                    "comp_ut_failed_tests": ["test_reg_001"],
                    "patch": dup_patch,
                },
                {
                    "rollout_id": "m2_run1",
                    "quadrant": "TN_CAUGHT",
                    "comp_ut_pass_rate": 0.75,
                    "comp_ut_failed_tests": ["test_reg_001"],
                    "patch": dup_patch,
                },
            ]
            audit = {"test_reg_001": {"group": "reg", "reason": "selected"}}
            intra_rules = coevolution_flywheel.distill_counterfactual_experience(
                task_id="T-INTRA",
                round_idx=1,
                audited_rollouts=same_round_rollouts,
                audit=audit,
                instruction_md="保持兄弟接口行为不变",
                golden_patch=gold_patch,
            )
            self.assertEqual(len(intra_rules), 1)
            self.assertTrue(intra_rules[0]["content_fingerprint"])

            intra_hns = coevolution_flywheel.export_hard_negative_pairs(
                task_id="T-INTRA",
                repo="acme/demo",
                instruction_md="保持兄弟接口行为不变",
                golden_patch=gold_patch,
                round_idx=1,
                audited_rollouts=same_round_rollouts,
                audit=audit,
            )
            self.assertEqual(len(intra_hns), 1)
            self.assertTrue(intra_hns[0]["content_fingerprint"])
            self.assertTrue(intra_hns[0]["chosen_patch"].endswith(" \n"))
            self.assertTrue(intra_hns[0]["rejected_patch"].endswith(" \n"))

            # 5. Multi-round run_coevolution_round deduplicates identical rules & hard negatives across rounds
            #    (mirrors real multi-round scenario: r_tn_l3 produces L3 in R1 & R2, r_esc evolves from
            #    escaped_reward_hack_negative -> previously_escaped_newly_caught at L3 in R2)
            tdir = root / "CS-DEDUP-01"
            (tdir / "solution").mkdir(parents=True)
            (tdir / "tests").mkdir(parents=True)
            (tdir / "comput_run").mkdir(parents=True)
            (tdir / "model_trials" / "r_esc").mkdir(parents=True)
            (tdir / "model_trials" / "r_tn_l3").mkdir(parents=True)
            (tdir / "instruction.md").write_text("# Bug\n保持兄弟接口行为不变。\n", encoding="utf-8")
            (tdir / "solution" / "golden.patch").write_text(gold_patch, encoding="utf-8")
            (tdir / "tests" / "test_suite.py").write_text(
                "def test_single_001():\n    assert True\n\ndef test_reg_001():\n    assert True\n",
                encoding="utf-8",
            )
            (tdir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-DEDUP-01",
                    "runner_image": "repototask-base:v1",
                    "source_repository": "https://github.com/acme/demo",
                    "pythonpath_rel": ["."],
                    "issue_source": "github_independent_issue",
                }),
                encoding="utf-8",
            )
            (tdir / "comput_run" / "matrix.json").write_text(
                json.dumps({
                    "rows": {"func": {"test_single_001": [1]}, "reg": {"test_reg_001": [1]}},
                    "columns": {"func": ["bcov:a.py:1->2"], "reg": ["reg_bcov:a.py:3->4"]},
                }),
                encoding="utf-8",
            )
            (tdir / "comput_run" / "audit.json").write_text(
                json.dumps({
                    "test_single_001": {"group": "single", "reason": "selected"},
                    "test_reg_001": {"group": "reg", "reason": "selected"},
                }),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_esc" / "result.json").write_text(
                json.dumps({
                    "model_id": "m",
                    "infra_error": False,
                    "whole_task_score": 1,
                    "ut_pass_rate": 1.0,
                    "failed_tests": [],
                }),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_esc" / "answer.patch").write_text(dup_patch, encoding="utf-8")
            tn_patch = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 9\n"
            (tdir / "model_trials" / "r_tn_l3" / "result.json").write_text(
                json.dumps({
                    "model_id": "m",
                    "infra_error": False,
                    "whole_task_score": 0,
                    "ut_pass_rate": 0.5,
                    "failed_tests": ["test_reg_001"],
                }),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_tn_l3" / "answer.patch").write_text(tn_patch, encoding="utf-8")
            coevo_bank = root / "coevo_bank"
            prof = experience_plugins.load_profile("general_tiered", param_overrides={"k": 2})
            oracle_res = {
                "golden": {"passed": True},
                "r_esc": {"passed": False, "failed_tests": ["test_off"]},
                "r_tn_l3": {"passed": False, "failed_tests": ["test_off_reg"]},
            }

            rep1 = coevolution_flywheel.run_coevolution_round(
                tdir,
                round_idx=1,
                split="train_build",
                profile=prof,
                oracle_results=oracle_res,
                bank_dir=coevo_bank,
            )
            rep2 = coevolution_flywheel.run_coevolution_round(
                tdir,
                round_idx=2,
                split="train_build",
                profile=prof,
                oracle_results=oracle_res,
                augmented_tests=[{
                    "name": "test_coevo_r2_catch",
                    "layer": "L3",
                    "branch_row": [1],
                    "source_escaped_rollout": "r_esc",
                    "catches_rollouts": ["r_esc"],
                }],
                bank_dir=coevo_bank,
            )
            self.assertEqual(rep1["experience_rules_count"], 2)
            self.assertEqual(rep1["hard_negatives_count"], 2)
            self.assertEqual(rep2["experience_rules_count"], 0)
            self.assertEqual(rep2["hard_negatives_count"], 0)
            eb_lines = [json.loads(ln) for ln in (coevo_bank / "experience_bank.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            hn_lines = [json.loads(ln) for ln in (coevo_bank / "hard_negatives.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(eb_lines), 2)
            self.assertEqual(len(hn_lines), 2)

            # 6. export_dpo_preference_jsonl deduplicates legacy cross-round hard negatives by content fingerprint
            legacy_hn = root / "legacy_hard_negatives.jsonl"
            legacy_hn.write_text(
                "\n".join([
                    json.dumps({
                        "pair_id": "hn_T1_r1_astra",
                        "task_id": "T1",
                        "negative_type": "escaped_reward_hack_negative",
                        "instruction": "Fix editable install.",
                        "chosen_patch": gold_patch,
                        "rejected_patch": dup_patch,
                    }),
                    json.dumps({
                        "pair_id": "hn_T1_r2_astra",
                        "task_id": "T1",
                        "negative_type": "previously_escaped_newly_caught",
                        "instruction": "Fix editable install.",
                        "chosen_patch": gold_patch,
                        "rejected_patch": dup_patch,
                    }),
                    json.dumps({
                        "pair_id": "hn_T1_r1_other",
                        "task_id": "T1",
                        "negative_type": "L1_passed_L3_regressed",
                        "instruction": "Fix editable install.",
                        "chosen_patch": gold_patch,
                        "rejected_patch": "diff --git a/a.py b/a.py\n+x = 99\n",
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            dpo_out = root / "dpo.jsonl"
            dpo_res = harbor_export.export_dpo_preference_jsonl(legacy_hn, dpo_out)
            self.assertEqual(dpo_res["pairs_written"], 2)
            dpo_rows = [json.loads(ln) for ln in dpo_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["metadata"]["pair_id"] for r in dpo_rows], ["hn_T1_r1_astra", "hn_T1_r1_other"])
            self.assertTrue(dpo_rows[0]["chosen"].endswith(" \n"))
            self.assertTrue(dpo_rows[0]["rejected"].endswith(" \n"))
            self.assertTrue(dpo_rows[0]["metadata"]["content_fingerprint"])

    def test_cross_gateway_cheap_model_routing_and_legacy_env_fallback(self):
        import http.server
        import threading
        import urllib.request

        # 1. Dual proxy routes `astra` and `qwen_sub` to distinct upstream gateways, API modes, and keys
        strong_seen: list[dict[str, object]] = []
        cheap_seen: list[dict[str, object]] = []

        class _StrongUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")).decode("utf-8"))
                strong_seen.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "model": body.get("model"),
                })
                raw = json.dumps({
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "strong-ok"}]}],
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        class _CheapUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")).decode("utf-8"))
                cheap_seen.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "model": body.get("model"),
                })
                raw = json.dumps({
                    "id": "chatcmpl_cheap",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "cheap-ok"}}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 3},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        s_srv = http.server.HTTPServer(("127.0.0.1", 0), _StrongUpstream)
        c_srv = http.server.HTTPServer(("127.0.0.1", 0), _CheapUpstream)
        threading.Thread(target=s_srv.serve_forever, daemon=True).start()
        threading.Thread(target=c_srv.serve_forever, daemon=True).start()
        s_url = f"http://127.0.0.1:{s_srv.server_address[1]}/v1"
        c_url = f"http://127.0.0.1:{c_srv.server_address[1]}/v1"
        try:
            H = config.load_harness()
            env_mix = {
                "REPOTOTASK_MODEL_STRONG": "strong-x",
                "REPOTOTASK_MODEL_CHEAP": "cheap-y",
                "REPOTOTASK_CHEAP_BASE_URL": c_url,
                "REPOTOTASK_CHEAP_API_MODE": "chat",
                "REPOTOTASK_PROXY_BIND_HOST": "127.0.0.1",
            }
            with mock.patch.dict(os.environ, env_mix, clear=False):
                p_srv, p_port = H.start_dual_proxy(
                    {"astra": "strong-token-abc", "qwen_sub": "cheap-token-xyz"},
                    api_mode="responses",
                    base_url=s_url,
                    bypass_proxy=True,
                )
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    for route, expected_txt in (("astra", "strong-ok"), ("qwen_sub", "cheap-ok")):
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{p_port}/{route}/v1/messages",
                            data=json.dumps({
                                "model": "ignored",
                                "messages": [{"role": "user", "content": "hi"}],
                                "stream": False,
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json", "x-api-key": p_srv.session_token},
                            method="POST",
                        )
                        with opener.open(req, timeout=10) as resp:
                            out = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(out["content"][0]["text"], expected_txt)
                finally:
                    p_srv.shutdown()
                    p_srv.server_close()

            self.assertEqual(len(strong_seen), 1)
            self.assertEqual(strong_seen[0], {"path": "/v1/responses", "auth": "Bearer strong-token-abc", "model": "strong-x"})
            self.assertEqual(len(cheap_seen), 1)
            self.assertEqual(cheap_seen[0], {"path": "/v1/chat/completions", "auth": "Bearer cheap-token-xyz", "model": "cheap-y"})

            # 2. resolve_role_endpoint("solver_cheap") honors REPOTOTASK_CHEAP_BASE_URL / MODE and falls back cleanly
            with mock.patch.dict(
                os.environ,
                {
                    "REPOTOTASK_CHEAP_BASE_URL": c_url,
                    "REPOTOTASK_CHEAP_API_MODE": "chat",
                    "REPOTOTASK_CHEAP_API_KEY": "cheap-only-key",
                },
                clear=False,
            ):
                ep_c = llm_client.resolve_role_endpoint("solver_cheap")
                self.assertEqual(ep_c["base_url"], c_url)
                self.assertEqual(ep_c["api_mode"], "chat")
                self.assertEqual(ep_c["api_key"], "cheap-only-key")

            # 3. Legacy REPOFORGE_* fallback continues working when REPOTOTASK_* is unset
            clean_legacy = {
                k: v for k, v in os.environ.items()
                if not any(k.startswith(p) for p in ("REPOTOTASK_", "REPOFORGE_", "CS_"))
            }
            clean_legacy["REPOFORGE_CHEAP_BASE_URL"] = c_url
            clean_legacy["REPOFORGE_CHEAP_API_MODE"] = "responses"
            clean_legacy["REPOFORGE_CHEAP_API_KEY"] = "legacy-cheap-key"
            with mock.patch.dict(os.environ, clean_legacy, clear=True):
                ep_leg = llm_client.resolve_role_endpoint("solver_cheap")
                self.assertEqual(ep_leg["base_url"], c_url)
                self.assertEqual(ep_leg["api_mode"], "responses")
                self.assertEqual(ep_leg["api_key"], "legacy-cheap-key")
        finally:
            s_srv.shutdown()
            s_srv.server_close()
            c_srv.shutdown()
            c_srv.server_close()

    def test_seed_ablation_traps_backfills_empty_traps_without_clobbering_existing(self):
        from reviewer_mill import review_task_and_rollouts, seed_ablation_traps

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "CS-ABL-SEED-01"
            (tdir / "tests").mkdir(parents=True)
            (tdir / "solution" / "single_file_reverts").mkdir(parents=True)
            (tdir / "comput_run").mkdir(parents=True)
            (tdir / "workspace" / "repo").mkdir(parents=True)
            (tdir / "instruction.md").write_text(
                "Return an empty list for empty inputs without altering non-empty behavior.\n",
                encoding="utf-8",
            )
            (tdir / "tests" / "test_suite.py").write_text("def test_single_001():\n    assert 1 == 1\n", encoding="utf-8")
            gold = "diff --git a/a.py b/a.py\n+x = 1\n+y = 2\n"
            surf = "diff --git a/a.py b/a.py\n+x = 1\n \n"
            rev0 = "diff --git a/a.py b/a.py\n+y = 2\n"
            (tdir / "solution" / "golden.patch").write_text(gold, encoding="utf-8")
            (tdir / "solution" / "surface_partial.patch").write_text(surf, encoding="utf-8")
            (tdir / "solution" / "single_file_reverts" / "revert_file_0.patch").write_text(rev0, encoding="utf-8")
            # Empty, identical-to-golden, and duplicate revert patches must all be skipped
            (tdir / "solution" / "single_file_reverts" / "revert_file_1.patch").write_text("", encoding="utf-8")
            (tdir / "solution" / "single_file_reverts" / "revert_file_2.patch").write_text(gold, encoding="utf-8")
            (tdir / "solution" / "single_file_reverts" / "revert_file_3.patch").write_text(rev0, encoding="utf-8")
            (tdir / "comput_run" / "matrix.json").write_text(
                json.dumps({"rows": {"func": {}, "reg": {}}, "columns": {"func": [], "reg": []}}),
                encoding="utf-8",
            )
            (tdir / "comput_run" / "audit.json").write_text("{}", encoding="utf-8")
            (tdir / "version_manifest.json").write_text(
                json.dumps({
                    "task_id": "CS-ABL-SEED-01",
                    "source_repository": "https://github.com/acme/demo",
                    "commit_sha": "abc1234",
                    "baseline_commit": "def5678",
                    "runner_image": "repototask-base:v1",
                    "pythonpath_rel": ["."],
                    "bucket": "code_sense_hard",
                }),
                encoding="utf-8",
            )
            # Strong solves cleanly; weak times out with empty 0-edit patch -> traps/ stays empty by default
            for rid, score, rate, failed, ptxt in (
                ("astra_run1", 1, 1.0, [], "diff --git a/a.py b/a.py\n+x = 1\n+y = 2 # alt\n"),
                ("qwen_run1", 0, 0.0, ["test_single_001"], ""),
            ):
                mdir = tdir / "model_trials" / rid
                mdir.mkdir(parents=True)
                (mdir / "result.json").write_text(
                    json.dumps({"model_id": "m", "whole_task_score": score, "ut_pass_rate": rate, "failed_tests": failed}),
                    encoding="utf-8",
                )
                (mdir / "answer.patch").write_text(ptxt, encoding="utf-8")
            fake_oracle = {
                "golden": {"passed": True, "failed_tests": []},
                "astra_run1": {"passed": True, "failed_tests": []},
                "qwen_run1": {"passed": False, "failed_tests": ["test_oracle"]},
            }

            # 1. Default (seed_ablation_traps=False) keeps traps/ empty
            rep_no = coevolution_flywheel.run_coevolution_round(
                tdir,
                round_idx=1,
                split="train_build",
                oracle_results=fake_oracle,
                regrade_in_docker=False,
                bank_dir=root / "bank1",
                seed_ablation_traps=False,
            )
            self.assertEqual(rep_no["seeded_ablation_traps"], [])
            self.assertFalse((tdir / "traps").exists())
            self.assertTrue((tdir / "alternatives" / "astra_run1.patch").is_file())

            # 2. Opt-in (seed_ablation_traps=True) backfills non-empty unique ablation traps preserving trailing space
            rep_yes = coevolution_flywheel.run_coevolution_loop(
                tdir,
                max_rounds=1,
                split="train_build",
                oracle_results=fake_oracle,
                regrade_in_docker=False,
                bank_dir=root / "bank2",
                seed_ablation_traps=True,
            )
            self.assertEqual(
                rep_yes["seeded_ablation_traps"],
                ["ablation_revert_file_0.patch", "ablation_surface_partial.patch"],
            )
            self.assertEqual(
                (tdir / "traps" / "ablation_surface_partial.patch").read_text(encoding="utf-8"),
                surf,
            )
            self.assertTrue((tdir / "traps" / "ablation_revert_file_0.patch").is_file())

            # 3. Mechanical gate evaluates seeded ablation traps independently and promotes when rejected
            def _fake_eval(_task, _suite, patches):
                out = {}
                for k in patches:
                    ok = k.startswith(("golden_", "alt:"))
                    out[k] = {
                        "applied": True,
                        "rc": 0 if ok else 1,
                        "passed": ok,
                        "tests": {"test_single_001": "PASS" if ok else "FAIL"},
                    }
                return out

            rev = review_task_and_rollouts(tdir, run_mechanical_gate=True, mechanical_eval_fn=_fake_eval)
            self.assertTrue(rev["promote_to_rl_pool"], rev)
            self.assertEqual(rev["mechanical_gate"]["traps_total"], 2)
            self.assertEqual(rev["mechanical_gate"]["traps_rejected"], 2)

            # 4. Calling seed_ablation_traps again when traps/ already populated is a no-op
            self.assertEqual(seed_ablation_traps(tdir), [])

            # 5. CLI forwarding for --seed-ablation-traps and --coevolution-seed-ablation-traps
            cmds: list[list[str]] = []
            with mock.patch.object(rf_cli, "_run_subprocess", side_effect=lambda cmd, **_kw: cmds.append(list(cmd)) or 0):
                rf_cli.main(["evolve", "--task-dir", str(tdir), "--seed-ablation-traps"])
                rf_cli.main(["mine", "owner/repo", "--coevolution-rounds", "1", "--coevolution-seed-ablation-traps"])
            self.assertIn("--seed-ablation-traps", cmds[0])
            self.assertIn("--coevolution-seed-ablation-traps", cmds[1])

    def test_repototask_rebrand_metadata_and_harbor_tags(self):
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "repototask"', pyproject_txt)
        self.assertIn('repototask = "repototask.cli:main"', pyproject_txt)
        self.assertIn("https://github.com/zizhengpeng-code/RepoToTask", pyproject_txt)
        toml_str = harbor_export._render_task_toml(
            {"task_id": "T-1", "bucket": "code_sense_hard", "issue_source": "github_independent_issue"},
            suite_origin="stage2_frozen",
            reward_mode="binary",
            agent_timeout_sec=600,
            verifier_timeout_sec=120,
        )
        self.assertIn('author_name = "RepoToTask Auto-Pipeline"', toml_str)
        self.assertIn('"repototask"', toml_str)

    def test_builtin_agent_anti_zero_edit_budget_fences_and_stuck_detector(self):
        import io
        from contextlib import redirect_stdout
        import stage3_builtin_agent as agent

        # 1. Soft budget nudge + hard 2/3 answer-phase lock + empty-patch guard
        seen_payloads: list[dict] = []
        # With max_turns=10 and explore_ratio=2/3: soft_turn=4, hard_turn=7
        fake_resps = [
            # Turns 1..6: repeated search_text calls (hits stuck detector on turn 3 and soft nudge on turn 4)
            *[{
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": f"t{i}", "name": "search_text", "input": {"pattern": "foo"}}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            } for i in range(1, 7)],
            # Turn 7: search_text must be hard-blocked by Answer Phase Lock until edit_file is called
            {
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "t7", "name": "search_text", "input": {"pattern": "bar"}}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            # Turn 8: model tries to stop with empty patch -> Empty Patch Guard must bounce it once
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "done without edits"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            # Turn 9: model finally calls edit_file -> succeeds and unlocks editing
            {
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "t9", "name": "edit_file", "input": {"path": "a.py", "old_text": "1", "new_text": "2"}}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            # Turn 10: clean finish
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "fixed"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        ]
        resp_iter = iter(fake_resps)

        def _fake_post(_url, _key, payload):
            seen_payloads.append(json.loads(json.dumps(payload)))
            return next(resp_iter)

        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9999"}, clear=False),
            mock.patch.object(agent, "_post_messages", side_effect=_fake_post),
            mock.patch.object(agent, "_exec_tool", return_value=("ok", False)),
            mock.patch.object(agent, "_workspace_has_edits", return_value=False),
            redirect_stdout(io.StringIO()),
        ):
            rc = agent.run_agent("m", 10, "Fix bug", enable_cache=False, timeout_sec=3600)

        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_payloads), 10)
        # Turn 3 triggered StuckDetector in turn 4's input
        t4_user = seen_payloads[3]["messages"][-1]["content"][0]["content"]
        self.assertIn("[StuckDetector]", t4_user)
        # Turn 4 triggered Soft Budget Notice in turn 5's input
        t5_user = seen_payloads[4]["messages"][-1]["content"][0]["content"]
        self.assertIn("[Budget Notice]", t5_user)
        # Turn 7 triggered Hard Answer Phase Lock in turn 8's input
        t8_user = seen_payloads[7]["messages"][-1]["content"][0]["content"]
        self.assertIn("[Answer Phase Locked]", t8_user)
        # Turn 8 empty end_turn triggered Empty Patch Guard in turn 9's input
        self.assertIn("[Empty Patch Guard]", seen_payloads[8]["messages"][-1]["content"])

        # 2. build_stage3_agent_command forwards --timeout-sec for builtin_python
        cmd = experience_plugins.build_stage3_agent_command(
            "builtin_python",
            model_id="m",
            max_turns=30,
            instr_text="fix",
            timeout_sec=600,
        )
        self.assertIn("--timeout-sec", cmd)
        self.assertIn("600", cmd)

    def test_no_repro_hint_and_disabled_memo_produce_zero_hint_instruction(self):
        prof = experience_plugins.load_profile(
            "general_tiered",
            enable_plugins=["no_repro_hint"],
            disable_plugins=["abl1_onduty_memo"],
        )
        self.assertTrue(experience_plugins.prompt_hides_reproducer(prof))
        self.assertFalse(experience_plugins.prompt_requires_onduty_memo(prof))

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
            instr, _repro, _vreqs, _isrc = s2.synthesize_prompt_and_reproducer(
                cand,
                "dummy-key",
                include_memo=False,
                include_repro_hint=False,
                allow_commit_fallback=True,
                lang="en",
            )
        self.assertNotIn("reproduce_issue.py", instr)
        self.assertNotIn("On-duty note:", instr)
        self.assertEqual(s2.lint_instruction(instr, cand, lang="en", require_repro_ref=False), [])
        self.assertIn(
            "unexpected_reproduce_issue_reference_in_no_repro_hint_mode",
            s2.lint_instruction(instr + "\nRun reproduce_issue.py.\n", cand, lang="en", require_repro_ref=False),
        )

    def test_answer_phase_blocks_bash_search_ignores_temp_repro_and_flags_mid_run_proxy_error(self):
        import copy
        import stage3_builtin_agent

        # 1. Read-only bash search detection blocks grep/sed/cat/find but allows pytest/python/writes
        self.assertTrue(stage3_builtin_agent._is_readonly_search_bash("cd /workspace/repo && grep -rn foo src/"))
        self.assertTrue(stage3_builtin_agent._is_readonly_search_bash("sed -n 10,40p src/app.py"))
        self.assertFalse(stage3_builtin_agent._is_readonly_search_bash("pytest tests/test_core.py"))
        self.assertFalse(stage3_builtin_agent._is_readonly_search_bash("python3 -c 'print(1)'"))
        self.assertFalse(stage3_builtin_agent._is_readonly_search_bash("sed -i 's/a/b/' src/app.py"))

        # 2. Temporary repro scripts must not disarm 0-edit guard, while real source files do
        self.assertTrue(stage3_builtin_agent._is_temp_repro_path("repro_tmp.py"))
        self.assertTrue(stage3_builtin_agent._is_temp_repro_path("/tmp/check.py"))
        self.assertFalse(stage3_builtin_agent._is_temp_repro_path("src/flask/app.py"))
        self.assertFalse(stage3_builtin_agent._is_temp_repro_path("tests/test_app.py"))

        # 3. In Answer Phase Locked (turn >= 7 on max_turns=10), write_file("repro_tmp.py") does NOT unlock
        #    and subsequent run_bash("grep ...") is blocked; mid-run proxy RuntimeError exits with rc=2.
        seen_payloads: list[dict] = []
        turn_counter = {"n": 0}

        def _fake_post(_base, _key, payload):
            turn_counter["n"] += 1
            seen_payloads.append(copy.deepcopy(payload))
            n = turn_counter["n"]
            if n == 1:
                return {
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [{"type": "tool_use", "id": "tu1", "name": "write_file", "input": {"path": "repro_tmp.py", "content": "print(1)\n"}}],
                }
            if n <= 7:
                return {
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [{"type": "tool_use", "id": f"tu{n}", "name": "run_bash", "input": {"command": "grep -rn foo src/"}}],
                }
            raise RuntimeError("proxy request failed after retries: TimeoutError: timed out")

        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9999"}, clear=False),
            mock.patch.object(stage3_builtin_agent, "_post_messages", side_effect=_fake_post),
            mock.patch.object(stage3_builtin_agent, "_exec_tool", return_value=("ok", False)),
            mock.patch.object(stage3_builtin_agent, "_workspace_has_edits", return_value=False),
        ):
            rc = stage3_builtin_agent.run_agent("m", 10, "fix bug", enable_cache=False, timeout_sec=900)

        self.assertEqual(rc, 2)
        t8_msg = seen_payloads[7]["messages"][-1]["content"][0]["content"]
        self.assertIn("[Answer Phase Locked]", t8_msg)

        # 4. _extract_agent_error catches mid-run proxy timeout from JSONL trajectory
        traj = (
            '{"type":"assistant","message":{"stop_reason":"tool_use"}}\n'
            '{"type":"error","turn":21,"error":"proxy request failed after retries: TimeoutError: timed out"}\n'
            '{"type":"result","num_turns":20,"stop_reason":"tool_use","agent_error":"proxy request failed after retries: TimeoutError: timed out"}\n'
        )
        self.assertIn("TimeoutError", stage3_screen_models._extract_agent_error(traj))


if __name__ == "__main__":
    unittest.main()
