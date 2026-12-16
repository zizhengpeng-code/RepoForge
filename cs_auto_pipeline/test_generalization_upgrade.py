"""Comprehensive zero-network regression tests for the P0 + P1 Generalization Upgrade Pack."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from blind_domain_stems import (
    collect_base_repo_module_inventory,
    extract_blind_domain_stems,
    extract_deterministic_blind_stems,
)
from branch_cov_panel import (
    align_arcs_to_existing_columns,
    build_branchcov_matrices_from_arcs,
    parse_modified_py_lines,
    select_branchcov_reset,
)
from coevolution_flywheel import (
    audit_rollouts_against_oracle,
    distill_counterfactual_experience,
    evolve_verifier_pool_one_round,
    export_hard_negative_pairs,
    format_experience_prompt_block,
    require_train_build_split,
    retrieve_experience_rules,
    run_coevolution_loop,
    run_coevolution_round,
)
from env_deps import (
    compute_dep_manifest_hash,
    detect_repo_execution_spec,
    extract_repo_test_deps,
    render_repo_dockerfile,
    resolve_base_env_packages,
)
from experience_plugins import (
    build_stage3_agent_command,
    evaluate_stage3_cheap_gate,
    evaluate_stage3_strong_gate,
    load_profile,
    prompt_allows_commit_issue_fallback,
)
from issue_diff_precheck import check_issue_diff_alignment, heuristic_issue_diff_alignment
from llm_client import resolve_role_endpoint
from stage0_repo_gate import resolve_repo_clone_url
from stage2_package_and_calibrate import _classify_issue_source
from stage3_screen_models import parse_usage_tokens, run_stage3
import stage3_builtin_agent as builtin_agent
from strict_contract import (
    build_deidentified_commit_fallback_reports,
    has_code_identifiers,
    public_brief,
)
from task_bucketing import classify_stage2_bucket, classify_stage3_bucket, write_bucket_index


class GeneralizationUpgradeTests(unittest.TestCase):
    def test_p0_portable_paths_and_zero_machine_hardcodes(self):
        # 用实际安装位置校验相对路径，开发者主目录的名称不应影响测试。
        with mock.patch.dict(os.environ, {"CS_COMP_UT_SRC": "", "CS_HARNESS_PATH": ""}), \
                mock.patch.object(config, "RUNTIME_CONFIG", {}):
            here = Path(__file__).resolve().parent
            self.assertEqual(config.resolve_comp_ut_src(), here)
            self.assertEqual(config.resolve_harness_path(), here / "proxy_harness.py")
            self.assertTrue(config.resolve_harness_path().is_file())

        # Env override works cleanly
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"CS_COMP_UT_SRC": td}):
                self.assertEqual(config.resolve_comp_ut_src(), Path(td).resolve())

        # Unified role endpoint resolves models and modes cleanly
        ep_reg = resolve_role_endpoint("verifier_reg", api_key="dummy-key")
        self.assertEqual(ep_reg["api_mode"], config.FLASH_API_MODE)
        self.assertEqual(ep_reg["model"], config.MODEL_FLASH)
        ep_pre = resolve_role_endpoint("precheck", api_key="dummy-key", model_override="custom-mini")
        self.assertEqual(ep_pre["model"], "custom-mini")

        # Stage 0 clone URL supports GitHub slugs, custom hosts, and full URLs
        self.assertEqual(resolve_repo_clone_url("org/repo"), "https://github.com/org/repo.git")
        self.assertEqual(resolve_repo_clone_url("https://gitlab.example.com/a/b.git"), "https://gitlab.example.com/a/b.git")
        with mock.patch.dict(os.environ, {"CS_GIT_HOST": "https://git.internal.local"}):
            self.assertEqual(resolve_repo_clone_url("team/service"), "https://git.internal.local/team/service.git")

    def test_p1_env_deps_full_manifest_parsing_and_zero_plugin_pollution(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            # Mix PEP 735 (including extras like `black[jupyter]` that have `]` inside quotes!),
            # Poetry group, setup.cfg, requirements-test.txt, and utest/requirements.txt
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "demo_pkg"\n'
                '[dependency-groups]\n'
                'test = [\n'
                '    "pytest>=8.0",\n'
                '    "black[jupyter]>=23.7.0,<24",\n'
                '    "types-requests>=2.25",\n'
                '    "flake8-bugbear>=24.0",\n'
                '    "cryptography>=42.0",\n'
                '    "ruff>=0.4",\n'
                '    "torch>=2.0",\n'
                ']\n'
                'dev = [\n'
                '    "codeflash>=0.19",\n'
                '    "ty>=0.1",\n'
                '    "zizmor>=1.0",\n'
                ']\n'
                '[tool.poetry.group.test.dependencies]\n'
                'pytest-cov = "^5.0"\n'
                'orjson = {version = "^3.10", optional = false}\n'
                'psycopg2-binary = "^2.9"\n'
                '[tool.poetry.group.dev.dependencies]\n'
                'neovim = "^0.3"\n'
                '[tool.pytest.ini_options]\n'
                'testpaths = ["utest"]\n'
                'pythonpath = ["src", "utest"]\n',
                encoding="utf-8",
            )
            (repo / "setup.cfg").write_text(
                "[options.extras_require]\ntesting =\n    duckdb>=1.0\n    mypy>=1.8\n",
                encoding="utf-8",
            )
            (repo / "requirements-test.txt").write_text(
                "responses>=0.25\ntestcontainers>=4.0\nplaywright>=1.40\n",
                encoding="utf-8",
            )
            (repo / "requirements-dev.txt").write_text(
                "some-random-dev-profiler>=1.0\n",
                encoding="utf-8",
            )
            (repo / "src").mkdir()
            (repo / "utest").mkdir()
            (repo / "utest" / "requirements.txt").write_text("jsonschema>=4.0\npyyaml>=6.0\n", encoding="utf-8")

            deps = extract_repo_test_deps(repo)
            dep_str = " ".join(deps).lower()
            # Lightweight repo-declared test deps (including items AFTER `black[jupyter]` and in utest/requirements.txt!) MUST be kept
            for expected in ("cryptography", "pytest-cov", "orjson", "duckdb", "responses", "jsonschema", "pyyaml"):
                self.assertIn(expected, dep_str, f"Expected {expected} in {deps}")
            # Heavy external/GPU/lint/stubs AND ALL `dev`-group / `requirements-dev.txt` deps MUST be excluded structurally
            for forbidden in (
                "ruff", "torch", "psycopg2", "mypy", "testcontainers", "playwright",
                "types-requests", "flake8-bugbear", "neovim", "codeflash", "ty", "zizmor", "some-random-dev-profiler",
            ):
                self.assertNotIn(forbidden, dep_str, f"Forbidden {forbidden} leaked into {deps}")

            # Minimal base profile has ZERO conflicting pytest11 plugins (pure `coverage` has no pytest11 entrypoints)
            min_pkgs = resolve_base_env_packages("minimal")
            self.assertEqual(min_pkgs, ["pytest", "pytest-socket", "coverage"])
            self.assertNotIn("pytest-lazy-fixtures", min_pkgs)
            self.assertNotIn("pytest-asyncio", min_pkgs)
            self.assertNotIn("pytest-emoji", min_pkgs)
            self.assertNotIn("pytest-cov", min_pkgs)

            # Dependency hash is stable and changes when manifest changes
            h1 = compute_dep_manifest_hash(repo, base_env_profile="minimal")
            h2 = compute_dep_manifest_hash(repo, base_env_profile="minimal")
            self.assertEqual(h1, h2)
            self.assertEqual(len(h1), 10)
            h_web = compute_dep_manifest_hash(repo, base_env_profile="web_async")
            self.assertNotEqual(h1, h_web)

            # Dockerfile supports wheelhouse + BuildKit cache + uv fallback without global pollution
            df = render_repo_dockerfile(
                base_runner_image="demo:base",
                python_bin="/opt/eval/bin/python3",
                use_wheelhouse=True,
                use_buildkit_cache=True,
            )
            self.assertIn("COPY wheelhouse /tmp/wheelhouse", df)
            self.assertIn("--find-links /tmp/wheelhouse", df)
            self.assertIn("uv pip install", df)
            self.assertIn("--mount=type=cache,target=/root/.cache/uv", df)
            # Self-cleanup must unlink individual files ONLY (never rmtree namespace pkg root like poetry/)
            self.assertNotIn("shutil.rmtree", df)
            self.assertIn(".unlink(missing_ok=True)", df)

            # Dotted namespace package & local test helper filtering in Stage 1B dep extractor
            from stage1_mine_candidates import extract_missing_modules_from_probe
            self.assertEqual(
                extract_missing_modules_from_probe(
                    "ModuleNotFoundError: No module named 'poetry.core'\n"
                    "ModuleNotFoundError: No module named 'test_robottypes'\n"
                    "ModuleNotFoundError: No module named 'conftest'"
                ),
                ["poetry-core"],
            )

            # Auto-detected RepoExecutionSpec discovers utest & src, and NEVER adds package dirs with __init__.py
            (repo / "demo_pkg").mkdir()
            (repo / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
            (repo / "demo_pkg" / "types.py").write_text("X = 1\n", encoding="utf-8")
            (repo / "pytest.ini").write_text("[pytest]\ntestpaths = demo_pkg utest\n", encoding="utf-8")
            spec = detect_repo_execution_spec(repo)
            self.assertIn("utest", spec["pythonpath_rel"])
            self.assertIn("src", spec["pythonpath_rel"])
            self.assertNotIn("demo_pkg", spec["pythonpath_rel"])
            self.assertIn("utest", spec["testpaths"])

    def test_p1_issue_diff_semantic_alignment_precheck(self):
        # 1. Real dlt #4052-style mismatch: Issue about DuckDB incremental state vs PR modifying Airflow helper
        dlt_issue = [{
            "issue_number": 4052,
            "title": "DuckDB incremental state loses cursor on empty batch",
            "summary": "When loading incremental tables into DuckDB, cursor state resets unexpectedly.",
        }]
        airflow_files = ["dlt/helpers/airflow_helper.py", "dlt/common/configuration/specs/airflow_spec.py"]
        airflow_diff = (
            "+++ b/dlt/helpers/airflow_helper.py\n"
            "@@ -10,2 +10,5 @@ def default_airflow_args():\n"
            "+    return {'retries': 2, 'dag_owner': 'dlt'}\n"
        )
        h_bad = heuristic_issue_diff_alignment(dlt_issue, airflow_files, airflow_diff, subject="Fix airflow helper config")
        self.assertFalse(h_bad["aligned"])
        self.assertEqual(h_bad["mismatch_type"], "unrelated_subsystem")

        v_hard = check_issue_diff_alignment(dlt_issue, airflow_files, airflow_diff, subject="Fix airflow helper config", hard_gate=True)
        self.assertFalse(v_hard["passed"])
        v_diag = check_issue_diff_alignment(dlt_issue, airflow_files, airflow_diff, subject="Fix airflow helper config", hard_gate=False)
        self.assertTrue(v_diag["passed"])

        # 2. Properly aligned Pyomo-style issue & diff passes both heuristic & mocked Flash LLM
        pyomo_issue = [{
            "issue_number": 3672,
            "title": "lp_dual fails on fixed parameterized variables and trivial constraints",
            "summary": "Applying linear programming dual transformation loses symbolic parameters.",
        }]
        pyomo_files = ["pyomo/core/plugins/transform/lp_dual.py", "pyomo/repn/parameterized.py"]
        pyomo_diff = "+++ b/pyomo/core/plugins/transform/lp_dual.py\n@@ -1,2 +1,4 @@\n+def check_parameterized_dual(var):\n+    return var.fixed\n"
        v_ok = check_issue_diff_alignment(pyomo_issue, pyomo_files, pyomo_diff, subject="Fix lp_dual parameterized vars", hard_gate=True)
        self.assertTrue(v_ok["aligned"])
        self.assertTrue(v_ok["passed"])

        # 3. Mocked Flash LLM verdict path
        def fake_flash(_sys, _usr):
            return json.dumps({
                "aligned": False,
                "mismatch_type": "config_vs_runtime",
                "confidence": 0.92,
                "reason": "PR only updates Airflow DAG defaults unrelated to DuckDB cursor bug.",
            })

        v_llm = check_issue_diff_alignment(
            dlt_issue, airflow_files, airflow_diff, llm_ask=fake_flash, hard_gate=True, min_confidence=0.75
        )
        self.assertEqual(v_llm["mode"], "llm_flash")
        self.assertFalse(v_llm["aligned"])
        self.assertFalse(v_llm["passed"])

    def test_p1_dynamic_blind_domain_stems_zero_golden_leak_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "bio_repo"
            (repo / "bioseq" / "alignment").mkdir(parents=True)
            (repo / "bioseq" / "phylogeny").mkdir(parents=True)
            (repo / "bioseq" / "__init__.py").write_text("", encoding="utf-8")
            (repo / "bioseq" / "alignment" / "needleman.py").write_text("def align(a, b):\n    return 0\n", encoding="utf-8")
            (repo / "bioseq" / "phylogeny" / "newick.py").write_text("def parse_tree(s):\n    return s\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "base"], check=True)
            base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            # Commit post-fix file that MUST NEVER appear in base_sha inventory
            (repo / "bioseq" / "secret_golden_module.py").write_text("SECRET = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-qm", "golden"], check=True)

            inv = collect_base_repo_module_inventory(repo, base_sha)
            self.assertIn("bioseq/alignment/needleman", inv)
            self.assertFalse(any("secret_golden_module" in x for x in inv))

            # Deterministic offline stems ground cleanly on unseen domain (bioinformatics!)
            det = extract_deterministic_blind_stems(
                "Alignment score mismatch in Needleman sequence alignment",
                reproduce_py="from bioseq.alignment.needleman import align\nassert align('AC', 'AT') == 1\n",
                repo_inventory=inv,
            )
            self.assertIn("alignment", det)
            self.assertIn("needleman", det)

            # LLM-backed cross-lingual extraction (Chinese description -> English module stems) + disk cache
            cache_p = Path(td) / "blind_domain_stems.json"
            calls = []

            def fake_stem_llm(_sys, usr):
                calls.append(usr)
                return '["phylogeny", "newick", "alignment"]'

            r1 = extract_blind_domain_stems(
                repo, base_sha, "解析系统发育树时分支长度丢失", cache_path=cache_p, llm_ask=fake_stem_llm
            )
            self.assertEqual(r1["mode"], "llm_flash")
            self.assertIn("phylogeny", r1["stems"])
            self.assertIn("newick", r1["stems"])
            self.assertEqual(len(calls), 1)
            self.assertNotIn("secret_golden_module", calls[0])

            # Second call hits disk cache (0 LLM calls)
            r2 = extract_blind_domain_stems(
                repo, base_sha, "解析系统发育树时分支长度丢失", cache_path=cache_p, llm_ask=fake_stem_llm
            )
            self.assertEqual(r2["mode"], "cached")
            self.assertEqual(len(calls), 1)

    def test_p1_tiered_bucketing_and_hook4_profiles(self):
        # 1. Hard Floor failure ALWAYS rejects even in tiered_archive mode
        bad_flaky = classify_stage2_bucket(
            golden_ok=False, nop_ok=True, n_func_uts=10, files_caught=["a.py", "b.py", "c.py"],
            min_files_caught=3, distinct_trap_sigs=4, trap_gate_passed=True, hunk_gate_passed=True,
            surface_ok=True, bucket_mode="tiered_archive",
        )
        self.assertEqual(bad_flaky["status"], "REJECT")
        self.assertIsNone(bad_flaky["bucket"])

        # 2. Sweet spot -> FROZEN_PASS / code_sense_hard
        hard_ok = classify_stage2_bucket(
            golden_ok=True, nop_ok=True, n_func_uts=14, files_caught=["a.py", "b.py", "c.py"],
            min_files_caught=3, distinct_trap_sigs=5, trap_gate_passed=True, hunk_gate_passed=True,
            surface_ok=True, bucket_mode="tiered_archive",
        )
        self.assertEqual(hard_ok["status"], "FROZEN_PASS")
        self.assertEqual(hard_ok["bucket"], "code_sense_hard")
        self.assertTrue(hard_ok["stage3_eligible"])

        # 3. 2-file, 2-trap deterministic task: REJECT under strict_reject, code_sense_medium under tiered_archive
        med_strict = classify_stage2_bucket(
            golden_ok=True, nop_ok=True, n_func_uts=10, files_caught=["a.py", "b.py"],
            min_files_caught=3, distinct_trap_sigs=2, trap_gate_passed=False, hunk_gate_passed=True,
            surface_ok=True, bucket_mode="strict_reject",
        )
        self.assertEqual(med_strict["status"], "REJECT")

        med_tiered = classify_stage2_bucket(
            golden_ok=True, nop_ok=True, n_func_uts=10, files_caught=["a.py", "b.py"],
            min_files_caught=3, distinct_trap_sigs=2, trap_gate_passed=False, hunk_gate_passed=True,
            surface_ok=True, bucket_mode="tiered_archive",
        )
        self.assertEqual(med_tiered["status"], "FROZEN_BUCKETED")
        self.assertEqual(med_tiered["bucket"], "code_sense_medium")
        self.assertTrue(med_tiered["rlvr_eligible"])

        # 4. 1-file full-hunk deterministic task -> rlvr_train bucket
        rlvr_tiered = classify_stage2_bucket(
            golden_ok=True, nop_ok=True, n_func_uts=8, files_caught=["base.py"],
            min_files_caught=3, distinct_trap_sigs=3, trap_gate_passed=True, hunk_gate_passed=True,
            surface_ok=True, bucket_mode="tiered_archive",
        )
        self.assertEqual(rlvr_tiered["status"], "FROZEN_BUCKETED")
        self.assertEqual(rlvr_tiered["bucket"], "rlvr_train")

        # 5. Stage 3 re-bucketing + Hook 4 evaluators + AgentDriver
        gen_prof = load_profile("general_tiered")
        self.assertEqual(gen_prof.params["bucket_mode"], "tiered_archive")
        self.assertTrue(gen_prof.params["issue_diff_precheck_hard_gate"])

        st_q, _, promo = evaluate_stage3_cheap_gate(
            gen_prof, {"infra_error": False, "integrity_violations": [], "changed_files": ["a.py"], "ut_pass_rate": 0.4}
        )
        self.assertEqual(st_q, "PROMOTED_TO_ASTRA")
        self.assertTrue(promo)

        st_a, _, gap = evaluate_stage3_strong_gate(
            gen_prof,
            {"infra_error": False, "integrity_violations": [], "whole_task_score": 0, "turns_used": 32, "ut_pass_rate": 0.85},
            qr={"ut_pass_rate": 0.40, "turns_used": 45},
        )
        self.assertEqual(st_a, "PASS_STAGE3")
        self.assertEqual(gap, 0.45)

        b3_mid = classify_stage3_bucket(
            "code_sense_hard",
            {"status": "REJECT", "astra_minus_qwen_gap": 0.10, "qwen": {"ut_pass_rate": 0.50}, "astra": {"ut_pass_rate": 0.60}},
            bucket_mode="tiered_archive",
        )
        self.assertEqual(b3_mid["final_bucket"], "code_sense_medium")

        # Pluggable AgentDriver commands
        self.assertEqual(build_stage3_agent_command("claude_cli", model_id="m", max_turns=20, instr_text="hi")[0], "claude")
        self.assertEqual(build_stage3_agent_command("codex_cli", model_id="m", max_turns=20, instr_text="hi")[:2], ["codex", "exec"])
        with mock.patch.dict(os.environ, {"CS_AGENT_CMD_JSON": '["my-agent", "--m", "{model}", "{instruction}"]'}):
            self.assertEqual(
                build_stage3_agent_command("custom_cmd", model_id="x", max_turns=10, instr_text="do"),
                ["my-agent", "--m", "x", "do"],
            )

        # 6. data_factory_tiered profile skips Stage 3 cleanly and writes bucket_index.json with 0 model cost
        df_prof = load_profile("data_factory_tiered")
        self.assertEqual(df_prof.eval_plugin, "rlvr_skip_screen")
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            (rdir / "stage2_report.json").write_text(
                json.dumps({
                    "tasks": [{
                        "task_id": "CS-DF-01",
                        "repo": "org/repo",
                        "status": "FROZEN_BUCKETED",
                        "bucket": "rlvr_train",
                        "stage3_eligible": False,
                        "rlvr_eligible": True,
                        "manifest_path": str(rdir / "manifest.json"),
                    }]
                }),
                encoding="utf-8",
            )
            s3 = run_stage3(rdir, profile=df_prof)
            self.assertEqual(s3["eval_plugin"], "rlvr_skip_screen")
            self.assertEqual(s3["decisions"][0]["status"], "SKIPPED_STAGE3")
            self.assertTrue((rdir / "bucket_index.json").is_file())
            self.assertTrue((rdir / "buckets" / "rlvr_train" / "index.json").is_file())

        # 7. Bucket index helper
        with tempfile.TemporaryDirectory() as td:
            idx_p = write_bucket_index(Path(td), [{"task_id": "T1", "bucket": "code_sense_hard"}], stage="stage2")
            data = json.loads(idx_p.read_text(encoding="utf-8"))
            self.assertEqual(data["bucket_counts"], {"code_sense_hard": 1})

    def test_p2_commit_issue_fallback_plugin_and_provenance(self):
        # 1. Profile defaults & toggleability: OFF in strict code_sense, ON in general_tiered / data_factory_tiered
        cs_prof = load_profile("code_sense")
        gen_prof = load_profile("general_tiered")
        df_prof = load_profile("data_factory_tiered")
        self.assertFalse(prompt_allows_commit_issue_fallback(cs_prof))
        self.assertTrue(prompt_allows_commit_issue_fallback(gen_prof))
        self.assertTrue(prompt_allows_commit_issue_fallback(df_prof))

        cs_on = load_profile("code_sense", enable_plugins=["commit_issue_fallback"])
        gen_off = load_profile("general_tiered", disable_plugins=["commit_issue_fallback"])
        self.assertTrue(prompt_allows_commit_issue_fallback(cs_on))
        self.assertFalse(prompt_allows_commit_issue_fallback(gen_off))

        # 2. Strict de-identification strips paths, backticks, and code identifiers; never reads golden_patch
        member = {
            "subject": "Handle PEP 557 mandatory dataclass fields typed as descriptors in `beartype/_check/redpep557.py`",
            "commit_body": (
                "Generalize runtime type checking for mandatory dataclass fields typed as descriptors.\n"
                "Replaces `is_type_pep252_descriptor_data()` and updates BeartypeCallDecorFunc.\n"
                "```python\nassert foo_bar_baz() == 1\n```\n"
            ),
            "golden_patch": "diff --git a/secret_file.py b/secret_file.py\n+SECRET_PATCH_TOKEN = 999\n",
        }
        reps = build_deidentified_commit_fallback_reports([member])
        self.assertEqual(len(reps), 1)
        rep = reps[0]
        self.assertEqual(rep["source"], "commit_deidentified")
        self.assertLess(rep["issue_number"], 0)
        for field in ("title", "summary", "raw_body"):
            self.assertFalse(has_code_identifiers(rep[field]), f"leaked code identifier in {field}: {rep[field]}")
            self.assertNotIn("SECRET_PATCH_TOKEN", rep[field])
            self.assertNotIn("redpep557", rep[field])

        # Too-short or code-only commit message produces no fallback report
        self.assertEqual(build_deidentified_commit_fallback_reports([{"subject": "fix `foo_bar`", "commit_body": ""}]), [])

        # 3. public_brief rejects missing issue when fallback is disabled, succeeds & tags provenance when enabled
        cand = {
            "repo": "beartype/beartype",
            "commit_sha": "33c61a90bb",
            "subject": member["subject"],
            "commit_body": member["commit_body"],
            "golden_patch": member["golden_patch"],
        }

        def fake_brief_llm(_sys, _usr):
            return json.dumps({
                "scenario": "在校验数据类字段时，将描述符作为必填字段类型声明后，运行时校验未能正确识别并处理对应字段行为。",
                "contract": "数据类中的描述符必填字段在整个运行时校验流程中应保持一致且正确的类型约束行为。",
                "memo": "值班同事初步排查后猜测，只需在入口处放行描述符字段即可解决全部问题，请结合实际运行结果核实这一判断是否完整。",
            }, ensure_ascii=False)

        with mock.patch("strict_contract.fetch_independent_issues", return_value=[]):
            with self.assertRaises(ValueError):
                public_brief(cand, fake_brief_llm, allow_commit_fallback=False)
            brief, used_reps = public_brief(cand, fake_brief_llm, return_reports=True, allow_commit_fallback=True, lang="zh")
            self.assertIn("scenario", brief)
            self.assertEqual(_classify_issue_source(used_reps), "commit_deidentified")

        # 4. Provenance classification covers all modes
        self.assertEqual(_classify_issue_source([]), "none")
        self.assertEqual(_classify_issue_source([{"source": "rest_issue"}]), "github_independent_issue")
        self.assertEqual(_classify_issue_source([{"source": "graphql_closingIssuesReferences"}]), "github_independent_issue")
        self.assertEqual(
            _classify_issue_source([{"source": "rest_issue"}, {"source": "commit_deidentified"}]),
            "mixed_issue_and_commit_deidentified",
        )

        # 5. Stage 3 preserves issue_source provenance into bucket_index.json
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td)
            (rdir / "stage2_report.json").write_text(
                json.dumps({
                    "tasks": [{
                        "task_id": "CS-COMMIT-01",
                        "repo": "beartype/beartype",
                        "status": "FROZEN_BUCKETED",
                        "bucket": "rlvr_train",
                        "issue_source": "commit_deidentified",
                        "stage3_eligible": False,
                        "rlvr_eligible": True,
                        "manifest_path": str(rdir / "manifest.json"),
                    }]
                }),
                encoding="utf-8",
            )
            run_stage3(rdir, profile=df_prof)
            bidx = json.loads((rdir / "bucket_index.json").read_text(encoding="utf-8"))
            self.assertEqual(bidx["buckets"]["rlvr_train"][0]["issue_source"], "commit_deidentified")
            self.assertEqual(bidx["issue_source_counts"], {"commit_deidentified": 1})
            b_sub = json.loads((rdir / "buckets" / "rlvr_train" / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(b_sub["tasks"][0]["issue_source"], "commit_deidentified")

    def test_stage3_builtin_python_agent_driver_and_tools(self):
        # 1. Driver command builds cleanly for builtin_python
        cmd = build_stage3_agent_command(
            "builtin_python",
            model_id="gpt-6-astra",
            max_turns=25,
            instr_text="fix bug",
            python_bin="/opt/eval/bin/python3",
        )
        self.assertEqual(cmd[:2], ["/opt/eval/bin/python3", "/opt/cs_agent/stage3_builtin_agent.py"])
        self.assertIn("--max-turns", cmd)

        # 2. Built-in agent workspace tools (read/edit/write/search) + strict workspace escape block
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td).resolve()
            (ws / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            with mock.patch.object(builtin_agent, "WORKSPACE_ROOT", ws):
                out_r, err_r = builtin_agent._exec_tool("read_file", {"path": "mod.py", "start_line": 1, "end_line": 10})
                self.assertFalse(err_r)
                self.assertIn("2:     return 1", out_r)

                out_e, err_e = builtin_agent._exec_tool(
                    "edit_file", {"path": "mod.py", "old_text": "return 1", "new_text": "return 42"}
                )
                self.assertFalse(err_e)
                self.assertIn("return 42", (ws / "mod.py").read_text(encoding="utf-8"))

                out_s, err_s = builtin_agent._exec_tool("search_text", {"pattern": r"return\s+42"})
                self.assertFalse(err_s)
                self.assertIn("mod.py:2:", out_s)

                # Path escape MUST fail
                _, err_esc = builtin_agent._exec_tool("read_file", {"path": "../outside.txt"})
                self.assertTrue(err_esc)

        # 3. Built-in agent JSONL output parses identically with Stage 3 turn/usage parsers
        H = config.load_harness()
        fake_stream = "\n".join([
            json.dumps({
                "type": "assistant",
                "message": {"id": "msg_1", "role": "assistant", "stop_reason": "tool_use", "usage": {"input_tokens": 100, "output_tokens": 20}},
            }),
            json.dumps({
                "type": "assistant",
                "message": {"id": "msg_2", "role": "assistant", "stop_reason": "end_turn", "usage": {"input_tokens": 150, "output_tokens": 30}},
            }),
            json.dumps({
                "type": "result",
                "num_turns": 2,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 250, "output_tokens": 50, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            }),
        ])
        turns, last_stop = H.parse_stream_turns(fake_stream)
        usage = parse_usage_tokens(fake_stream)
        self.assertEqual(turns, 2)
        self.assertEqual(last_stop, "end_turn")
        self.assertEqual(usage["input_tokens"], 250)
        self.assertEqual(usage["output_tokens"], 50)

    def test_branchcov_reset_panel_and_selector(self):
        # 1. Profile routing: general_tiered uses zero-mutant branchcov_reset_k16, code_sense preserves patch_ast_v3
        gen_prof = load_profile("general_tiered")
        cs_prof = load_profile("code_sense")
        self.assertEqual(gen_prof.selector_plugin, "branchcov_reset_k16")
        self.assertEqual(gen_prof.params.get("panel_mode"), "branch_cov")
        self.assertEqual(cs_prof.selector_plugin, "cs_k16_per_trap_cap")
        self.assertEqual(cs_prof.params.get("panel_mode"), "patch_ast_v3")
        cs_bcov = load_profile("code_sense", enable_plugins=["branchcov_reset_k16"])
        self.assertEqual(cs_bcov.selector_plugin, "branchcov_reset_k16")
        self.assertEqual(cs_bcov.params.get("panel_mode"), "branch_cov")

        # 2. Diff parser extracts modified Python file line numbers accurately
        diff = (
            "diff --git a/pkg/mod.py b/pkg/mod.py\n"
            "+++ b/pkg/mod.py\n"
            "@@ -10,3 +10,5 @@ def target():\n"
            "     x = 1\n"
            "+    if x > 0:\n"
            "+        return x\n"
        )
        mod_map = parse_modified_py_lines(diff)
        self.assertEqual(mod_map, {"pkg/mod.py": [11, 12]})

        # 3. Dual-channel arc matrix isolates unchanged functions for `reg` channel
        mat, cols, meta = build_branchcov_matrices_from_arcs(
            func_tests=["t_f1", "t_f2"],
            reg_tests=["t_r1", "t_r2"],
            func_arcs_by_test={
                "t_f1": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 11, 12]],
                "t_f2": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 11, 15]],
            },
            reg_arcs_by_test={
                "t_r1": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 40, 41]],
                "t_r2": [["pkg/mod.py", 40, 42]],
            },
            unchanged_func_lines={"pkg/mod.py": [40, 41, 42, 43]},
        )
        self.assertTrue(meta["reg_used_unchanged_func_scope"])
        self.assertEqual(len(cols["func"]), 3)
        self.assertEqual(cols["reg"], ["reg_bcov:pkg/mod.py:40->41", "reg_bcov:pkg/mod.py:40->42"])
        self.assertEqual(mat["reg"]["t_r1"], [1, 0])
        self.assertEqual(mat["reg"]["t_r2"], [0, 1])

        # 4. BranchCov-Reset NEVER early-stops on saturation: resets covered set and fills full K=8!
        # Only 3 distinct branch columns, 8 func tests + 2 reg tests -> must saturate after <=2 picks, reset, and fill all 8!
        f_cols = ["bcov:a.py:1->2", "bcov:a.py:2->3", "rollout_fail:r1"]
        f_rows = {
            "t_s1": [1, 1, 0],
            "t_s2": [0, 1, 1],
            "t_s3": [1, 0, 0],
            "t_s4": [1, 1, 0],
            "t_p1": [1, 0, 1],
            "t_p2": [0, 1, 0],
            "t_p3": [1, 1, 0],
            "t_p4": [0, 0, 1],
        }
        r_cols = ["reg_bcov:a.py:50->51", "reg_bcov:a.py:51->52"]
        r_rows = {"t_r1": [1, 0], "t_r2": [0, 1]}
        audit = {
            **{t: {"group": "pair" if t.startswith("t_p") else "single"} for t in f_rows},
            **{t: {"group": "reg"} for t in r_rows},
        }
        prof_k8 = load_profile("general_tiered", param_overrides={"k": 8, "alpha": 0.15, "min_pair": 3})
        chosen, trace = select_branchcov_reset(prof_k8, f_rows, r_rows, f_cols, audit, reg_cols=r_cols)
        self.assertEqual(len(chosen), 8)
        self.assertEqual(trace["panel_mode"], "branch_cov")
        self.assertGreaterEqual(trace["reset_rounds"], 1)
        self.assertEqual(trace["n_reg"], 1)
        self.assertEqual(trace["n_func"], 7)
        n_pairs = sum(1 for t in chosen if audit[t]["group"] == "pair")
        self.assertGreaterEqual(n_pairs, 3)

    def test_p2_coevolution_flywheel_prune_augment_experience_and_hard_negatives(self):
        # 1. Strict Train/Build vs Held-out anti-leak wall
        self.assertEqual(require_train_build_split("train_build"), "train_build")
        with self.assertRaises(PermissionError):
            require_train_build_split("held_out_eval")
        with self.assertRaises(PermissionError):
            audit_rollouts_against_oracle([], {}, split="held_out_eval")

        # 2. 4-quadrant oracle audit + Write-Op 1 (Prune brittle) + Write-Op 2 (Augment escaped + hybrid rollout col)
        rollouts = [
            {"rollout_id": "r_tp", "comp_ut_passed": True, "comp_ut_pass_rate": 1.0, "comp_ut_failed_tests": [], "patch": "diff --git a/a.py b/a.py\n+ok\n"},
            {"rollout_id": "r_fp_brittle", "comp_ut_passed": False, "comp_ut_pass_rate": 0.85, "comp_ut_failed_tests": ["test_brittle_mock"], "patch": "diff --git a/a.py b/a.py\n+alt_valid\n"},
            {"rollout_id": "r_fn_escaped", "comp_ut_passed": True, "comp_ut_pass_rate": 1.0, "comp_ut_failed_tests": [], "patch": "diff --git a/a.py b/a.py\n+reward_hack\n"},
            {"rollout_id": "r_tn_l3", "comp_ut_passed": False, "comp_ut_pass_rate": 0.75, "comp_ut_failed_tests": ["test_reg_sibling"], "patch": "diff --git a/a.py b/a.py\n+breaks_sibling\n"},
        ]
        oracle_res = {
            "golden": {"passed": True, "failed_tests": []},
            "r_tp": {"passed": True, "failed_tests": []},
            "r_fp_brittle": {"passed": True, "failed_tests": []},
            "r_fn_escaped": {"passed": False, "failed_tests": ["test_official_edge"]},
            "r_tn_l3": {"passed": False, "failed_tests": ["test_official_reg"]},
        }
        audited, metrics = audit_rollouts_against_oracle(rollouts, oracle_res, split="train_build")
        self.assertEqual(metrics["counts"]["TP_CORRECT"], 1)
        self.assertEqual(metrics["counts"]["FP_BRITTLE_REJECTION"], 1)
        self.assertEqual(metrics["counts"]["FN_ESCAPED_DEFECT"], 1)
        self.assertEqual(metrics["counts"]["TN_CAUGHT"], 1)
        self.assertEqual(metrics["false_rejection_rate"], 0.5)
        self.assertEqual(metrics["escape_rate"], 0.5)

        f_cols = ["bcov:a.py:1->2", "bcov:a.py:2->3", "bcov:a.py:3->4"]
        f_rows = {
            "test_s1": [1, 0, 0],
            "test_brittle_mock": [1, 1, 0],
            "test_p1": [0, 1, 1],
            "test_p2": [1, 0, 1],
            "test_p3": [0, 1, 0],
        }
        r_cols = ["reg_bcov:a.py:50->51"]
        r_rows = {"test_reg_sibling": [1]}
        audit = {
            "test_s1": {"group": "single", "reason": "selected"},
            "test_brittle_mock": {"group": "pair", "reason": "selected"},
            "test_p1": {"group": "pair", "reason": "selected"},
            "test_p2": {"group": "pair", "reason": "selected"},
            "test_p3": {"group": "pair", "reason": "not selected"},
            "test_reg_sibling": {"group": "reg", "reason": "selected"},
        }
        prof = load_profile("general_tiered", param_overrides={"k": 5, "alpha": 0.2, "min_pair": 2})
        evolved = evolve_verifier_pool_one_round(
            profile=prof,
            audited_rollouts=audited,
            rows_func=f_rows,
            rows_reg=r_rows,
            func_cols=f_cols,
            reg_cols=r_cols,
            audit=audit,
            round_idx=1,
            augmented_tests=[{
                "name": "test_coevo_r1_1_l2_edge",
                "layer": "L2",
                "branch_row": [0, 1, 1],
                "source_escaped_rollout": "r_fn_escaped",
                "catches_rollouts": ["r_fn_escaped"],
            }],
            split="train_build",
        )
        # Brittle test MUST be pruned; augmented gap test MUST enter; BranchCov columns MUST be preserved alongside hybrid rollout col!
        self.assertEqual(evolved["pruned_brittle_tests"], ["test_brittle_mock"])
        self.assertNotIn("test_brittle_mock", evolved["chosen_tests"])
        self.assertIn("test_coevo_r1_1_l2_edge", evolved["chosen_tests"])
        self.assertIn("rollout_fail:r_fn_escaped", evolved["hybrid_rollout_cols_added"])
        for bc in f_cols:
            self.assertIn(bc, evolved["func_cols"])

        # 3. Layer-2 Experience Distillation (zero raw diffs / code identifiers) & held-out retrieval
        rules = distill_counterfactual_experience(
            task_id="CS-COEVO-01",
            round_idx=1,
            audited_rollouts=audited,
            audit=audit,
            instruction_md="更新配置时兄弟接口发生回归",
            ask_fn=None,
        )
        self.assertEqual(len(rules), 2)
        self.assertTrue(any(r["layer"] == "L3" for r in rules))
        for rule in rules:
            self.assertNotIn("diff --git", json.dumps(rule, ensure_ascii=False))

        # 4. Layer-3 On-Policy Hard Negative Export (L1_passed_L3_regressed + previously_escaped_newly_caught)
        hns = export_hard_negative_pairs(
            task_id="CS-COEVO-01",
            repo="org/repo",
            instruction_md="修复问题",
            golden_patch="diff --git a/a.py b/a.py\n+gold\n",
            round_idx=1,
            audited_rollouts=audited,
            audit=audit,
            newly_caught_escaped_ids={"r_fn_escaped"},
        )
        neg_types = {h["negative_type"] for h in hns}
        self.assertIn("L1_passed_L3_regressed", neg_types)
        self.assertIn("previously_escaped_newly_caught", neg_types)

        # 5. End-to-end `run_coevolution_round` on a task dir writes round artifacts + retrievable experience bank
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "CS-COEVO-01"
            (tdir / "solution").mkdir(parents=True)
            (tdir / "comput_run").mkdir(parents=True)
            (tdir / "model_trials" / "r_tn_l3").mkdir(parents=True)
            (tdir / "version_manifest.json").write_text(
                json.dumps({"task_id": "CS-COEVO-01", "source_repository": "https://github.com/org/repo", "issue_source": "github_independent_issue"}),
                encoding="utf-8",
            )
            (tdir / "instruction.md").write_text("修复兄弟接口回归问题\n", encoding="utf-8")
            (tdir / "solution" / "golden.patch").write_text("diff --git a/a.py b/a.py\n+gold\n", encoding="utf-8")
            (tdir / "comput_run" / "matrix.json").write_text(
                json.dumps({"rows": {"func": f_rows, "reg": r_rows}, "columns": {"func": f_cols, "reg": r_cols}}),
                encoding="utf-8",
            )
            (tdir / "comput_run" / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
            (tdir / "model_trials" / "r_tn_l3" / "result.json").write_text(
                json.dumps({"model_id": "m", "infra_error": False, "whole_task_score": 0, "ut_pass_rate": 0.75, "failed_tests": ["test_reg_sibling"]}),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_tn_l3" / "answer.patch").write_text("diff --git a/a.py b/a.py\n+breaks_sibling\n", encoding="utf-8")

            rep = run_coevolution_round(
                tdir,
                round_idx=1,
                split="train_build",
                profile=prof,
                oracle_results={"golden": {"passed": True}, "r_tn_l3": {"passed": False, "failed_tests": ["test_official_reg"]}},
            )
            self.assertEqual(rep["hard_negatives_count"], 1)
            self.assertEqual(rep["experience_rules_count"], 1)
            ret = retrieve_experience_rules(tdir / "coevolution" / "experience_bank.jsonl", "共享函数兄弟接口回归")
            self.assertEqual(len(ret), 1)
            self.assertEqual(ret[0]["layer"], "L3")

        # 6. Regression lock from poetry #11022 stress test: L3 (`reg`) augmented gap test with 0 branch arcs
        #    MUST beat high-branch-count old `reg` tests inside a tight 2-slot `reg` quota!
        reg_cols_big = [f"reg_bcov:m.py:{i}->{i+1}" for i in range(10)]
        reg_rows_big = {
            "test_reg_old_a": [1] * 10,
            "test_reg_old_b": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            "test_reg_old_c": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        }
        func_rows_min = {
            "test_s1": [1, 0],
            "test_p1": [0, 1],
            "test_p2": [1, 1],
            "test_p3": [1, 0],
        }
        audit_l3 = {
            **{t: {"group": "reg", "reason": "selected"} for t in reg_rows_big},
            "test_s1": {"group": "single", "reason": "selected"},
            "test_p1": {"group": "pair", "reason": "selected"},
            "test_p2": {"group": "pair", "reason": "selected"},
            "test_p3": {"group": "pair", "reason": "selected"},
        }
        prof_reg2 = load_profile("general_tiered", param_overrides={"k": 6, "alpha": 0.34, "min_pair": 2})
        ev_l3 = evolve_verifier_pool_one_round(
            profile=prof_reg2,
            audited_rollouts=[{
                "rollout_id": "r_esc_l3",
                "quadrant": "FN_ESCAPED_DEFECT",
                "comp_ut_failed_tests": [],
            }],
            rows_func=func_rows_min,
            rows_reg=reg_rows_big,
            func_cols=["bcov:m.py:1->2", "bcov:m.py:2->3"],
            reg_cols=reg_cols_big,
            audit=audit_l3,
            round_idx=1,
            augmented_tests=[{
                "name": "test_coevo_r1_l3_regression",
                "layer": "L3",
                "branch_row": [],
                "source_escaped_rollout": "r_esc_l3",
                "catches_rollouts": ["r_esc_l3"],
            }],
            split="train_build",
        )
        self.assertIn("test_coevo_r1_l3_regression", ev_l3["chosen_tests"])
        self.assertEqual(ev_l3["selection_trace"]["n_reg"], 2)

    def test_p0_dual_proxy_chat_mode_and_cross_platform_diff(self):
        import http.server
        import threading
        import urllib.request

        H = config.load_harness()

        # 1. Anthropic <-> OpenAI Chat Completions translator round-trip (system + tool_use + tool_result + cached tokens)
        anth_req = {
            "model": "qwen4-max",
            "max_tokens": 1024,
            "system": [{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            }],
            "messages": [
                {"role": "user", "content": "Inspect app.py"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "app.py"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "x = 1"}]},
            ],
        }
        chat_req = H.anthropic_to_chat_payload(anth_req, model_override="custom-cheap-model")
        self.assertEqual(chat_req["model"], "custom-cheap-model")
        self.assertEqual(chat_req["messages"][0]["role"], "system")
        self.assertEqual(chat_req["messages"][2]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(chat_req["messages"][3]["role"], "tool")
        self.assertEqual(chat_req["messages"][3]["tool_call_id"], "tu_1")

        chat_resp = {
            "id": "chatcmpl_123",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Checking next file.",
                    "tool_calls": [{
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "util.py"}'},
                    }],
                },
            }],
            "usage": {"prompt_tokens": 500, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 300}},
        }
        anth_resp = H.chat_to_anthropic(chat_resp, req_model="qwen4-max")
        self.assertEqual(anth_resp["stop_reason"], "tool_use")
        self.assertEqual(anth_resp["usage"]["input_tokens"], 500)
        self.assertEqual(anth_resp["usage"]["cache_read_input_tokens"], 300)
        self.assertEqual(anth_resp["content"][1]["name"], "read_file")
        self.assertEqual(anth_resp["content"][1]["input"], {"path": "util.py"})

        # 2. Live loopback proxy test: CS_MODEL_CHEAP + api_mode="chat" routes to /chat/completions cleanly
        captured: dict = {}

        class _MockUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                captured["path"] = self.path
                captured["body"] = json.loads(self.rfile.read(n).decode("utf-8"))
                raw = json.dumps({
                    "id": "cmpl_ok",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        up_srv = http.server.HTTPServer(("127.0.0.1", 0), _MockUpstream)
        up_port = up_srv.server_address[1]
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()
        try:
            with mock.patch.dict(
                os.environ,
                {
                    "REPOTOTASK_MODEL_CHEAP": "",
                    "REPOFORGE_MODEL_CHEAP": "",
                    "CS_MODEL_CHEAP": "cheap-v9",
                    "CS_MODEL_QWEN": "",
                    "REPOTOTASK_CHEAP_BASE_URL": "",
                    "REPOFORGE_CHEAP_BASE_URL": "",
                    "CS_CHEAP_BASE_URL": "",
                    "REPOTOTASK_CHEAP_API_MODE": "",
                    "REPOFORGE_CHEAP_API_MODE": "",
                    "CS_CHEAP_API_MODE": "",
                    "REPOTOTASK_PROXY_BIND_HOST": "",
                    "REPOFORGE_PROXY_BIND_HOST": "",
                },
            ):
                proxy_srv, proxy_port = H.start_dual_proxy(
                    {"qwen_sub": "sk-dummy-secret"},
                    api_mode="chat",
                    base_url=f"http://127.0.0.1:{up_port}/v1",
                    bypass_proxy=True,
                )
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{proxy_port}/qwen_sub/v1/messages",
                        data=json.dumps({"model": "ignored", "messages": [{"role": "user", "content": "hi"}], "stream": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    self.assertEqual(proxy_srv.server_address[0], "127.0.0.1")
                    with self.assertRaises(urllib.error.HTTPError) as rejected:
                        opener.open(req, timeout=10)
                    self.assertEqual(rejected.exception.code, 401)
                    self.assertFalse(captured)
                    req.add_header("x-api-key", proxy_srv.session_token)
                    with opener.open(req, timeout=10) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(captured["path"], "/v1/chat/completions")
                    self.assertEqual(captured["body"]["model"], "cheap-v9")
                    self.assertEqual(out["content"][0]["text"], "done")
                finally:
                    proxy_srv.shutdown()
                    proxy_srv.server_close()
        finally:
            up_srv.shutdown()
            up_srv.server_close()

        # 3. Pure-Python cross-platform diff fallback + format_container_pythonpath + UV cache Dockerfile
        with tempfile.TemporaryDirectory() as td:
            base_d = Path(td) / "base"
            cand_d = Path(td) / "cand"
            (base_d / "__pycache__").mkdir(parents=True)
            (cand_d / "__pycache__").mkdir(parents=True)
            (base_d / "a.py").write_text("x = 1\n", encoding="utf-8")
            (cand_d / "a.py").write_text("x = 2\n", encoding="utf-8")
            (cand_d / "__pycache__" / "a.cpython-310.pyc").write_bytes(b"\x00\x01")
            diff_txt, changed = H._make_unified_diff_python(base_d, cand_d)
            self.assertEqual(changed, ["a.py"])
            self.assertIn("-x = 1", diff_txt)
            self.assertIn("+x = 2", diff_txt)

        self.assertEqual(
            config.format_container_pythonpath(["src", "utest", "."], "/workspace/repo"),
            "/workspace/repo/src:/workspace/repo/utest:/workspace/repo",
        )
        self.assertEqual(config.format_container_pythonpath("src", "/workspace/repo"), "/workspace/repo/src:/workspace/repo")

        df_uv = render_repo_dockerfile(
            base_runner_image="cs-general-base:v1",
            use_buildkit_cache=True,
            use_uv_cache_context=True,
        )
        self.assertIn("--mount=type=bind,from=uv_cache,source=.,target=/tmp/host_uv_cache,ro", df_uv)
        self.assertIn("UV_CACHE_DIR=/tmp/host_uv_cache", df_uv)

    def test_p1_coevolution_branch_row_triplet_distillation_and_loop(self):
        # 1. align_arcs_to_existing_columns projects augmented test arcs onto diff & ctx columns cleanly
        f_cols = ["bcov_diff:pkg/a.py:10->11", "bcov_diff:pkg/a.py:11->12", "bcov:pkg/a.py:50->51", "rollout_fail:r1"]
        aligned = align_arcs_to_existing_columns(
            {"test_aug_1": [["pkg/a.py", 10, 11], ["pkg/a.py", 50, 51]]},
            f_cols,
            channel="func",
            mod_lines={"pkg/a.py": [10, 11, 12]},
        )
        self.assertEqual(aligned["test_aug_1"], [1, 0, 1, 0])

        # 2. Counterfactual triplet distillation passes de-identified contrast signals (zero raw diffs / code symbols)
        seen_prompts: list[str] = []

        def fake_distill(_sys, usr):
            seen_prompts.append(usr)
            return json.dumps({
                "anti_pattern": "仅修补单文件入口导致跨模块对称分支遗漏",
                "violated_contract": "跨模块状态转换在边界输入下保持一致",
                "guardrail_check": "修改入口处理后同步排查所有下游调用链与空值边界",
                "domain_tags": ["l2", "cross_module"],
            }, ensure_ascii=False)

        audited = [{
            "rollout_id": "r_bad_1",
            "quadrant": "TN_CAUGHT",
            "comp_ut_failed_tests": ["test_p1"],
            "oracle_tail": "AssertionError: failed when empty input passed to secret_helper_func in pkg/mod.py",
            "patch": "diff --git a/pkg/a.py b/pkg/a.py\n+    return x\n",
        }]
        gold = (
            "diff --git a/pkg/a.py b/pkg/a.py\n+    if x is None:\n+        return 0\n"
            "diff --git a/pkg/b.py b/pkg/b.py\n+    return x\n"
        )
        rules = distill_counterfactual_experience(
            task_id="T_TRIPLET",
            round_idx=1,
            audited_rollouts=audited,
            audit={"test_p1": {"group": "pair"}},
            instruction_md="处理嵌套空值时状态丢失",
            golden_patch=gold,
            ask_fn=fake_distill,
        )
        self.assertEqual(len(rules), 1)
        payload = json.loads(seen_prompts[0])
        triplet = payload["counterfactual_triplet"]
        self.assertIn("under_scoped_file_coverage", triplet["contrast_signals"])
        self.assertIn("missing_null_or_empty_boundary_guard", triplet["contrast_signals"])
        self.assertIn("AssertionError", triplet["observed_error_classes"])
        self.assertNotIn("secret_helper_func", seen_prompts[0])
        self.assertNotIn("diff --git", seen_prompts[0])

        # 3. format_experience_prompt_block formats clean rules and drops poisoned rules containing code identifiers
        block = format_experience_prompt_block(rules + [{
            "layer": "L1",
            "anti_pattern": "忘记修改 foo_bar_baz",
            "guardrail_check": "调用 secret_fn()",
        }])
        self.assertIn("仅修补单文件入口", block)
        self.assertNotIn("foo_bar_baz", block)

        # 4. Multi-round run_coevolution_loop converges cleanly and stops early when FN=0 & FP=0
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "CS-LOOP-01"
            (tdir / "solution").mkdir(parents=True)
            (tdir / "comput_run").mkdir(parents=True)
            (tdir / "tests").mkdir(parents=True)
            (tdir / "model_trials" / "r_tp").mkdir(parents=True)
            (tdir / "version_manifest.json").write_text(
                json.dumps({"task_id": "CS-LOOP-01", "source_repository": "https://github.com/org/repo"}),
                encoding="utf-8",
            )
            (tdir / "instruction.md").write_text("修复状态不一致\n", encoding="utf-8")
            (tdir / "solution" / "golden.patch").write_text(gold, encoding="utf-8")
            (tdir / "tests" / "test_suite.py").write_text("def test_s1():\n    assert True\n", encoding="utf-8")
            (tdir / "comput_run" / "matrix.json").write_text(
                json.dumps({"rows": {"func": {"test_s1": [1]}, "reg": {}}, "columns": {"func": ["bcov:a.py:1->2"], "reg": []}}),
                encoding="utf-8",
            )
            (tdir / "comput_run" / "audit.json").write_text(
                json.dumps({"test_s1": {"group": "single", "reason": "selected"}}),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_tp" / "result.json").write_text(
                json.dumps({"model_id": "m", "infra_error": False, "whole_task_score": 1, "ut_pass_rate": 1.0, "failed_tests": []}),
                encoding="utf-8",
            )
            (tdir / "model_trials" / "r_tp" / "answer.patch").write_text(gold, encoding="utf-8")

            loop_sum = run_coevolution_loop(
                tdir,
                max_rounds=3,
                split="train_build",
                oracle_results={"golden": {"passed": True}, "r_tp": {"passed": True, "failed_tests": []}},
            )
            self.assertTrue(loop_sum["converged"])
            self.assertEqual(loop_sum["rounds_executed"], 1)
            self.assertTrue((tdir / "coevolution" / "coevolution_summary.json").is_file())
            with self.assertRaises(PermissionError):
                run_coevolution_loop(tdir, max_rounds=2, split="held_out_eval")

        # 5. Builtin agent command passes --protected-paths and --experience-file cleanly
        cmd = build_stage3_agent_command(
            "builtin_python",
            model_id="m",
            max_turns=30,
            instr_text="fix",
            protected_rel=["reproduce_issue.py", "tests"],
            experience_file="/opt/cs_agent/experience_rules.txt",
        )
        self.assertIn("--protected-paths", cmd)
        self.assertIn("reproduce_issue.py,tests", cmd)
        self.assertIn("--experience-file", cmd)
        self.assertIn("/opt/cs_agent/experience_rules.txt", cmd)

    def test_p2_branchcov_diff_weighting_and_function_trap_grain(self):
        # 1. Diff-touched arcs are tagged `bcov_diff:*` and mapped to enclosing modified function trap groups
        mat, cols, meta = build_branchcov_matrices_from_arcs(
            func_tests=["t_diff_hit", "t_setup_heavy_clone1", "t_setup_heavy_clone2"],
            reg_tests=[],
            func_arcs_by_test={
                "t_diff_hit": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 11, 12]],
                "t_setup_heavy_clone1": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 100, 101], ["pkg/mod.py", 101, 102], ["pkg/mod.py", 102, 103], ["pkg/mod.py", 103, 104]],
                "t_setup_heavy_clone2": [["pkg/mod.py", 10, 11], ["pkg/mod.py", 200, 201], ["pkg/mod.py", 201, 202]],
            },
            reg_arcs_by_test={},
            unchanged_func_lines={},
            mod_lines={"pkg/mod.py": [11, 12]},
            modified_func_lines={"pkg/mod.py": [10, 11, 12, 13]},
            modified_func_spans={"pkg/mod.py": [["target_fn", 10, 15]]},
        )
        self.assertEqual(meta["func_diff_arcs"], 2)
        self.assertTrue(any(c.startswith("bcov_diff:") for c in cols["func"]))
        self.assertEqual(meta["col_trap_groups"]["bcov_diff:pkg/mod.py:10->11"], "fn:pkg/mod.py:target_fn")

        # 2. Selector picks the test covering MORE `bcov_diff:*` arcs FIRST over a test with 4 unrelated setup arcs!
        audit = {t: {"group": "single"} for t in mat["func"]}
        prof_k2 = load_profile("general_tiered", param_overrides={"k": 2, "alpha": 0.0, "min_pair": 0})
        chosen, trace = select_branchcov_reset(
            prof_k2,
            mat["func"],
            {},
            cols["func"],
            audit,
            col_trap_groups=meta["col_trap_groups"],
        )
        self.assertEqual(chosen[0], "t_diff_hit")
        self.assertEqual(trace["diff_cols_covered"], 2)
        # All 3 tests hit ONLY `fn:pkg/mod.py:target_fn`, so function-level trap grain collapses them to 1 distinct trap sig!
        self.assertEqual(trace["distinct_trap_sigs"], 1)

    def test_p2_stage1a5_precheck_commit_dedup_and_fast_task_image(self):
        from stage1_mine_candidates import collect_previously_archived_commits, precheck_candidate_before_docker
        from stage2_package_and_calibrate import needs_task_editable_image

        # 1. Stage 1A.5 precheck blocks dlt #4052-style mismatch BEFORE Docker and caches verdict on cand
        gen_prof = load_profile("general_tiered")
        cand_bad = {
            "repo": "dlt-hub/dlt",
            "commit_sha": "abcdef123456",
            "subject": "Fix airflow helper config",
            "commit_body": "Closes #4052",
            "src_files": ["dlt/helpers/airflow_helper.py"],
            "golden_patch": "+++ b/dlt/helpers/airflow_helper.py\n@@ -1,2 +1,3 @@\n+retries = 2\n",
            "prefetched_reports": [{
                "issue_number": 4052,
                "title": "DuckDB incremental state loses cursor",
                "summary": "Loading incremental tables into DuckDB resets cursor state unexpectedly.",
                "source": "rest_issue",
            }],
        }
        ok_pre, pre_v = precheck_candidate_before_docker(cand_bad, gen_prof, llm_ask=None)
        self.assertFalse(ok_pre)
        self.assertEqual(pre_v["mismatch_type"], "unrelated_subsystem")
        self.assertEqual(cand_bad["precheck_verdict"], pre_v)

        # 2. Commit-level cross-run dedup skips previously frozen SHAs while ignoring rejected tasks & current run
        with tempfile.TemporaryDirectory() as td:
            runs_root = Path(td)
            (runs_root / "run_old").mkdir()
            (runs_root / "run_cur").mkdir()
            (runs_root / "run_old" / "stage2_report.json").write_text(
                json.dumps({
                    "tasks": [
                        {"repo": "Org/RepoA", "commit_sha": "1111222233334444", "status": "FROZEN_PASS"},
                        {"repo": "Org/RepoA", "commit_sha": "5555666677778888", "status": "FROZEN_BUCKETED"},
                        {"repo": "Org/RepoA", "commit_sha": "9999aaaabbbbcccc", "status": "REJECT"},
                    ]
                }),
                encoding="utf-8",
            )
            (runs_root / "run_cur" / "stage2_report.json").write_text(
                json.dumps({"tasks": [{"repo": "Org/RepoA", "commit_sha": "dddd000011112222", "status": "FROZEN_PASS"}]}),
                encoding="utf-8",
            )
            seen = collect_previously_archived_commits(runs_root, current_run_dir=runs_root / "run_cur")
            self.assertIn(("org/repoa", "111122223333"), seen)
            self.assertIn(("org/repoa", "555566667777"), seen)
            self.assertNotIn(("org/repoa", "9999aaaabbbb"), seen)
            self.assertNotIn(("org/repoa", "dddd00001111"), seen)

        # 3. Fast task image skips pure-Python repos under CS_FAST_TASK_IMAGE=1, preserves build for C-ext / scripts
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "pyproject.toml").write_text('[project]\nname = "purepy"\n', encoding="utf-8")
            (ws / "mod.py").write_text("X = 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CS_FAST_TASK_IMAGE": "1"}):
                self.assertFalse(needs_task_editable_image(ws))
                (ws / "ext.c").write_text("int main(){return 0;}\n", encoding="utf-8")
                self.assertTrue(needs_task_editable_image(ws))

    def test_p2_builtin_agent_hardening_protected_compaction_cache_list_files(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td).resolve()
            (ws / "pkg").mkdir()
            (ws / "tests").mkdir()
            (ws / "__pycache__").mkdir()
            (ws / "pkg" / "core.py").write_text("VAL = 1\n", encoding="utf-8")
            (ws / "reproduce_issue.py").write_text("assert False\n", encoding="utf-8")
            (ws / "tests" / "test_core.py").write_text("def test_x(): pass\n", encoding="utf-8")
            (ws / "__pycache__" / "core.pyc").write_bytes(b"\x00")

            with mock.patch.object(builtin_agent, "WORKSPACE_ROOT", ws):
                # 1. list_files respects glob & skips __pycache__
                out_ls, err_ls = builtin_agent._exec_tool("list_files", {"pattern": "*.py"})
                self.assertFalse(err_ls)
                self.assertIn("pkg/core.py", out_ls)
                self.assertNotIn("__pycache__", out_ls)

                # 2. Protected-path write guard blocks edits/writes to reproduce_issue.py & tests/
                msg_p1, err_p1 = builtin_agent._exec_tool(
                    "edit_file", {"path": "reproduce_issue.py", "old_text": "False", "new_text": "True"}
                )
                self.assertTrue(err_p1)
                self.assertIn("protected path", msg_p1)
                self.assertEqual((ws / "reproduce_issue.py").read_text(encoding="utf-8"), "assert False\n")

                msg_p2, err_p2 = builtin_agent._exec_tool(
                    "write_file", {"path": "tests/test_core.py", "content": "# hacked\n"}
                )
                self.assertTrue(err_p2)
                self.assertIn("protected path", msg_p2)
                self.assertIn("def test_x", (ws / "tests" / "test_core.py").read_text(encoding="utf-8"))

        # 3. Sliding-window compaction shrinks bulky older tool_result while keeping Turn 0 & recent turns intact
        msgs = [{"role": "user", "content": "ORIGINAL_INSTRUCTION"}]
        for i in range(16):
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"step {i}"}]})
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"id_{i}", "content": f"LOG_{i}_" + ("A" * 2000)}]})
        compacted = builtin_agent._compact_messages_if_needed(msgs, max_chars=8000, keep_recent=6)
        self.assertGreater(compacted, 0)
        self.assertEqual(msgs[0]["content"], "ORIGINAL_INSTRUCTION")
        self.assertIn("[compacted", msgs[2]["content"][0]["content"])
        # Latest tool output MUST remain verbatim
        self.assertNotIn("[compacted", msgs[-1]["content"][0]["content"])
        self.assertGreater(len(msgs[-1]["content"][0]["content"]), 2000)

        # 4. Prompt cache markers attach ephemeral checkpoints without mutating original messages
        orig = [{"role": "user", "content": "hello"}]
        sys_b, tools_b, msgs_b = builtin_agent._apply_prompt_cache_markers("SYS", builtin_agent.TOOLS, orig)
        self.assertEqual(sys_b[0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(tools_b[-1]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(msgs_b[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(orig[0]["content"], "hello")


if __name__ == "__main__":
    unittest.main()
