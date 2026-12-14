import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ast_mutation_v3 import build_dual_channel_panel, deduplicate_behavior_columns
from config import MAX_REPO_IMAGE_DEP_RETRIES
from experience_plugins import (
    compute_diversity_metrics,
    evaluate_candidate_plugins,
    evaluate_surface_decouple,
    load_profile,
    prompt_requires_onduty_memo,
)
from stage0_repo_gate import audit_external_runtime_requirements
from stage1_mine_candidates import extract_missing_modules_from_probe, patch_repo_image_once
from stage2_package_and_calibrate import (
    blind_repair_test_file,
    build_split_verifier_contexts,
    chunk_test_functions,
    detect_deterministic_merged_golden_collisions,
    infer_blind_public_context_paths,
    parse_blind_nop_diagnostic,
    prune_tests_from_suite_code,
    recompute_trap_diversity_after_prune,
    select_two_phase_orthogonal,
    split_test_functions_for_repair,
)
from strict_contract import (
    build_verifier_issue_requirements,
    cluster_ok,
    deep_single_pr_ok,
    deidentify_issue_text,
    fetch_independent_issues,
    has_code_identifiers,
    independent,
    load_github_token,
    ticket_errors,
)


class ContractTests(unittest.TestCase):
    def test_litestar(self):
        old = next(Path(__file__).parent.glob('runs/cluster_b8*/stage1_passed_candidates.json'), None)
        if old is None:
            self.skipTest("archived cluster fixture unavailable")
        c = json.loads(old.read_text(encoding="utf-8"))[0]
        ms = [dict(m, src_diff=c['only_member_patches'][f'only_member_{i}']) for i, m in enumerate(c['cluster_members'])]
        self.assertFalse(cluster_ok(ms))
        instr = next(old.parent.glob('tasks/*/instruction.md'), None)
        if instr is None:
            self.skipTest("archived cluster instruction fixture unavailable")
        self.assertIn('checklist', ticket_errors(instr.read_text(encoding="utf-8")))

    def test_exclusive(self):
        rows = [dict(zip('abcd', v)) for v in [('PASS', 'PASS', 'FAIL', 'FAIL'), ('FAIL', 'FAIL', 'PASS', 'PASS')]]
        m = {'only_member_0': rows[0], 'only_member_1': rows[1], 'revert_member_0': rows[1], 'revert_member_1': rows[0]}
        self.assertEqual(independent(m, 'abcd', 2), {'0': ['a', 'b'], '1': ['c', 'd']})
        del rows[0]['a']
        self.assertEqual(independent(m, 'abcd', 2), {})

    def test_deep_single_pr_gate(self):
        big_diff = '\n'.join([f'+x{i} = {i}' for i in range(35)])
        self.assertTrue(deep_single_pr_ok(['a.py', 'b.py', 'c.py'], 5, big_diff))
        # Reject __init__.py padding
        self.assertFalse(deep_single_pr_ok(['a.py', 'b.py', 'pkg/__init__.py'], 5, big_diff))
        # Reject parallel-backend symmetric clones (real Narwhals 602b007ef7 failure mode: 4 files, only 2 basenames)
        self.assertFalse(deep_single_pr_ok([
            'narwhals/_arrow/dataframe.py',
            'narwhals/_arrow/utils.py',
            'narwhals/_pandas_like/dataframe.py',
            'narwhals/_polars/dataframe.py',
        ], 5, big_diff))
        # Pass heterogeneous modules (real Pyomo f95d1195a5 sweet spot: 3 distinct basenames)
        self.assertTrue(deep_single_pr_ok([
            'pyomo/core/plugins/transform/lp_dual.py',
            'pyomo/repn/parameterized.py',
            'pyomo/repn/plugins/parameterized_standard_form.py',
        ], 6, big_diff))
        # Reject shallow hunk count
        self.assertFalse(deep_single_pr_ok(['a.py', 'b.py', 'c.py'], 4, big_diff))
        # Reject tiny churn
        self.assertFalse(deep_single_pr_ok(['a.py', 'b.py', 'c.py'], 5, '+a = 1\n+b = 2'))

    def test_abl1_memo_ticket_passes_strict_lint(self):
        p = Path(__file__).parent / 'runs/abl1_memo_pyomo_20261209/tasks/CS-AUTO-01-pyomo-f95d11/instruction.md'
        if p.exists():
            txt = p.read_text(encoding='utf-8')
            self.assertEqual(ticket_errors(txt), [])
            self.assertIn('值班同事', txt)

    def test_rlvr_profile_removed(self):
        with self.assertRaises(FileNotFoundError):
            load_profile('rlvr_compact')
        with self.assertRaises(ValueError):
            load_profile('code_sense', enable_plugins=['rlvr_sat_stop_k5'])

    def test_two_phase_selector_zero_escape_on_pyomo_matrix(self):
        """Regression test against Abl-F3: Phase 1 greedy core must cover ALL deduplicated coverable columns."""
        cdir = Path(__file__).parent / 'runs/abl3_fullhunk_ut_pyomo_20261209/tasks/CS-AUTO-01-pyomo-f95d11/comput_run'
        if not cdir.exists():
            return
        mat = json.loads((cdir / 'matrix.json').read_text(encoding='utf-8'))
        audit = json.loads((cdir / 'audit.json').read_text(encoding='utf-8'))
        rows_func = {t: r for t, r in mat['rows']['func'].items() if any(r)}
        rows_reg = mat['rows']['reg']
        func_cols = mat['columns']['func']

        for k in (6, 16):
            chosen, trace = select_two_phase_orthogonal(rows_func, rows_reg, func_cols, audit, k=k, alpha=0.15, min_pair=3)
            self.assertEqual(len(chosen), k)
            self.assertEqual(trace['covered_cols'], trace['coverable_cols'])
            self.assertEqual(trace['priority_hunk_covered'], trace['priority_hunk_coverable'])
            if k == 16:
                self.assertEqual(trace['n_reg'], 2)
                self.assertGreaterEqual(sum(1 for t in chosen if audit[t]['group'] == 'pair'), 3)
                self.assertTrue(trace['trap_diversity_gate']['passed'])
                self.assertGreaterEqual(trace['distinct_trap_sigs'], 3)
                self.assertLessEqual(trace['max_trap_sig_ratio'], 0.50)

    def test_trap_diversity_hard_gate_on_historical_matrices(self):
        """Stage 2 hard gate must block Tortoise (1 sig) & Narwhals (2 sigs [13,1]) and pass Pyomo (>=3 sigs, <=50%)."""
        base = Path(__file__).parent / 'runs'
        cases = [
            ('crossrepo_v2_tortoise_20261209/tasks/CS-AUTO-01-tortoise-8adcf8/comput_run', False),
            ('crossrepo_v2_narwhals_20261209/tasks/CS-AUTO-01-narwhals-602b00/comput_run', False),
            ('abl3_fullhunk_ut_pyomo_20261209/tasks/CS-AUTO-01-pyomo-f95d11/comput_run', True),
        ]
        cs = load_profile('code_sense')
        cs_nogate = load_profile('code_sense', disable_plugins=['trap_diversity_gate'])
        for rel, expect_pass in cases:
            cdir = base / rel
            if not cdir.exists():
                continue
            mat = json.loads((cdir / 'matrix.json').read_text(encoding='utf-8'))
            audit = json.loads((cdir / 'audit.json').read_text(encoding='utf-8'))
            rows_func = {t: r for t, r in mat['rows']['func'].items() if any(r)}
            rows_reg = mat['rows']['reg']
            func_cols = mat['columns']['func']
            reg_cols = mat['columns']['reg']
            _, trace = select_two_phase_orthogonal(rows_func, rows_reg, func_cols, audit, k=16, alpha=0.15, min_pair=3, profile=cs, reg_cols=reg_cols)
            self.assertEqual(trace['trap_diversity_gate']['passed'], expect_pass, (rel, trace['trap_diversity_gate']))
            _, trace_off = select_two_phase_orthogonal(rows_func, rows_reg, func_cols, audit, k=16, alpha=0.15, min_pair=3, profile=cs_nogate, reg_cols=reg_cols)
            self.assertTrue(trace_off['trap_diversity_gate']['passed'])

    def test_verifier_solver_input_split_and_deidentify(self):
        raw_reports = [
            {
                'issue_number': 1481,
                'title': 'Computed field fails in `pydantic_model_creator`',
                'summary': 'Calling `pydantic_model_creator(Model)` on tortoise/contrib/pydantic/creator.py ignores computed_field return annotation.\n```python\nclass A:\n    pass\n```',
            },
            {
                'issue_number': 1440,
                'title': 'Nullable ForeignKeyField breaks schema generation',
                'summary': 'When author_id is nullable, model validation rejects null values.',
            },
            {
                'issue_number': 1841,
                'title': 'ForwardRef resolution fails across modules',
                'summary': 'Cross-module forward references raise NameError on circular relations.',
            },
        ]
        reqs = build_verifier_issue_requirements(raw_reports, ask=None)
        self.assertEqual([r['issue_number'] for r in reqs], [1481, 1440, 1841])
        for r in reqs:
            self.assertFalse(has_code_identifiers(r['requirement']), r)
        cleaned = deidentify_issue_text('Crash in `foo_bar.py` via `MyClass.do_thing()` at src/pkg/mod.py')
        self.assertFalse(has_code_identifiers(cleaned), cleaned)

        solver_pub = {
            'instruction': '# 用户故障报告\n业务现象描述。\n统一行为契约。\n值班同事初步排查后猜测，只需修表层即可。\n请先运行 reproduce_issue.py。\n',
            'reproduce_script': 'assert True\n',
        }
        v_func, v_reg = build_split_verifier_contexts(solver_pub, reqs)
        # Memo stripped from BOTH verifier contexts, untouched in Solver's input
        self.assertIn('值班同事', solver_pub['instruction'])
        self.assertNotIn('值班同事', v_func['instruction'])
        self.assertNotIn('值班同事', v_reg['instruction'])
        # Independent issue requirements fed ONLY to single/pair Verifier context
        self.assertEqual(len(v_func['independent_issue_requirements']), 3)
        self.assertNotIn('independent_issue_requirements', v_reg)
        self.assertNotIn('independent_issue_requirements', solver_pub)

    def test_dual_channel_patch_ast_v3_and_behavioral_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a):
                return subprocess.check_output(['git', *a], cwd=tmp)

            git('init', '-q')
            a_py = Path(tmp) / 'mod_a.py'
            b_py = Path(tmp) / 'mod_b.py'
            old_a = (
                'from typing import TYPE_CHECKING\n'
                'def calc(x):\n'
                '    if TYPE_CHECKING:\n'
                '        z = 1\n'
                '    if x < 0:\n'
                '        return -1\n'
                '    return x + 1\n'
            )
            old_b = (
                'def check(flag, n):\n'
                '    if flag:\n'
                '        return n > 0\n'
                '    return n >= 10\n'
            )
            a_py.write_text(old_a, encoding='utf-8')
            b_py.write_text(old_b, encoding='utf-8')
            git('add', '.')
            git('-c', 'user.name=T', '-c', 'user.email=t@invalid', 'commit', '-qm', 'base')

            a_py.write_text(old_a.replace('return x + 1', 'if x == 0:\n        return 0\n    return x + 2'), encoding='utf-8')
            b_py.write_text(old_b.replace('return n >= 10', 'return n >= 5 and flag is False'), encoding='utf-8')
            gold = git('diff').decode('utf-8')
            a_py.write_text(old_a, encoding='utf-8')
            b_py.write_text(old_b, encoding='utf-8')

            patches, meta = build_dual_channel_panel(tmp, 'HEAD', gold, func_limit=16, reg_limit=8)
            channels = {m['channel'] for m in meta.values()}
            self.assertEqual(channels, {'func', 'reg'})
            func_paths = {m['path'] for m in meta.values() if m['channel'] == 'func'}
            reg_paths = {m['path'] for m in meta.values() if m['channel'] == 'reg'}
            self.assertEqual(func_paths, {'mod_a.py', 'mod_b.py'})
            self.assertEqual(reg_paths, {'mod_a.py', 'mod_b.py'})
            self.assertFalse(any('TYPE_CHECKING' in str(m.get('replacement', '')) for m in meta.values()))
            for diff in patches.values():
                subprocess.run(['git', 'apply', '--check', '-'], cwd=tmp, input=diff.encode('utf-8'), check=True)
            self.assertEqual(git('status', '--porcelain'), b'')

        # Behavioral equivalence column deduplication collapses duplicate columns & drops dead zero columns
        raw_rows = {
            't1': [1, 1, 0, 0, 1],
            't2': [1, 1, 0, 1, 0],
        }
        raw_cols = ['func_hunk_a', 'func_ast_a', 'func_dead', 'func_ast_b', 'func_ast_c']
        d_rows, d_cols, stats = deduplicate_behavior_columns(raw_rows, raw_cols)
        self.assertEqual(stats['raw_columns'], 5)
        self.assertEqual(stats['dead_zero_columns'], 1)
        self.assertEqual(stats['dedup_columns'], 3)
        # Canonical representative prefers fine-grained func_ast_a over raw func_hunk_a
        self.assertIn('func_ast_a', d_cols)
        self.assertNotIn('func_hunk_a', d_cols)
        self.assertNotIn('func_dead', d_cols)
        self.assertEqual(len(d_rows['t1']), 3)

    def test_graphql_closing_issues_references_and_token_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_file = Path(tmp) / 'gh_token'
            tok_file.write_text('# personal read-only token\nghp_dummy_test_token_123\n', encoding='utf-8')
            with mock.patch.dict('os.environ', {}, clear=True):
                self.assertEqual(load_github_token(tok_file), 'ghp_dummy_test_token_123')

        gql_pr_resp = {
            'data': {
                'repository': {
                    'pullRequest': {
                        'closingIssuesReferences': {
                            'nodes': [
                                {'number': 3672, 'title': 'Sidebar linked issue', 'body': 'Real user report without Fixes prose.'},
                            ]
                        }
                    }
                }
            }
        }
        with mock.patch('strict_contract._gh_graphql', return_value=gql_pr_resp) as m_gql, \
             mock.patch('strict_contract._gh_get_json') as m_rest:
            reps = fetch_independent_issues('pyomo/pyomo', 'No fixes line here', 'Fix lp dual (#3700)', token='ghp_fake')
            self.assertEqual([r['issue_number'] for r in reps], [3672])
            self.assertEqual(reps[0]['source'], 'graphql_closingIssuesReferences')
            m_gql.assert_called_once()
            m_rest.assert_not_called()

        # Also works when `(#N)` directly references an independent Issue (no `pull_request` key)
        with mock.patch('strict_contract._gh_graphql', return_value={}), \
             mock.patch('strict_contract._gh_get_json', return_value={'number': 4567, 'title': 'Direct issue bug', 'body': 'User report'}):
            reps_dir = fetch_independent_issues('robotframework/robotframework', '', 'Fix variable resolution (#4567)', token='ghp_fake')
            self.assertEqual([r['issue_number'] for r in reps_dir], [4567])
            self.assertEqual(reps_dir[0]['source'], 'rest_issue_direct_ref')

        # Also works from commit_sha when subject omits (#PR)
        gql_commit_resp = {
            'data': {
                'repository': {
                    'object': {
                        'associatedPullRequests': {
                            'nodes': [
                                {
                                    'number': 4100,
                                    'closingIssuesReferences': {
                                        'nodes': [
                                            {'number': 4099, 'title': 'Commit-linked sidebar issue', 'body': 'User report'},
                                        ]
                                    },
                                }
                            ]
                        }
                    }
                }
            }
        }
        with mock.patch('strict_contract._gh_graphql', return_value=gql_commit_resp):
            reps2 = fetch_independent_issues('owner/repo', 'Refactor dual logic', 'Fix dual bounds', commit_sha='abc1234', token='ghp_fake')
            self.assertEqual([r['issue_number'] for r in reps2], [4099])
            self.assertEqual(reps2[0]['source'], 'graphql_commit_closingIssuesReferences')

    def test_stage0_external_runtime_audit(self):
        # 1. Rejects Java/JVM repo
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'pyproject.toml').write_text('[project]\nname="x"\ndependencies=["pyspark>=3.5"]\n', encoding='utf-8')
            ok, reason, _ = audit_external_runtime_requirements(p)
            self.assertFalse(ok)
            self.assertTrue(reason.startswith('external_runtime_java_jvm:'), reason)

        # 2. Rejects External DB repo (testcontainers in conftest)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'pyproject.toml').write_text('[project]\nname="x"\ndependencies=[]\n', encoding='utf-8')
            (p / 'tests').mkdir()
            (p / 'tests' / 'conftest.py').write_text('from testcontainers.postgres import PostgresContainer\n', encoding='utf-8')
            ok, reason, _ = audit_external_runtime_requirements(p)
            self.assertFalse(ok)
            self.assertTrue(reason.startswith('external_runtime_db:'), reason)

        # 3. Rejects mandatory live-network conftest
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'pyproject.toml').write_text('[project]\nname="x"\ndependencies=[]\n', encoding='utf-8')
            (p / 'tests').mkdir()
            (p / 'tests' / 'conftest.py').write_text('import requests\ndef pytest_sessionstart():\n    requests.get("https://api.stripe.com/v1/charges")\n', encoding='utf-8')
            ok, reason, _ = audit_external_runtime_requirements(p)
            self.assertFalse(ok)
            self.assertTrue(reason.startswith('external_runtime_network:'), reason)

        # 4. Allows clean pure-Python repo with optional postgres extra + sqlite test fallback
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'pyproject.toml').write_text(
                '[project]\nname="x"\ndependencies=["aiosqlite"]\n[project.optional-dependencies]\npostgres=["asyncpg"]\ntest=["pytest"]\n',
                encoding='utf-8',
            )
            (p / 'tests').mkdir()
            (p / 'tests' / 'conftest.py').write_text('DB_URL = "sqlite://:memory:"\n', encoding='utf-8')
            ok, reason, _ = audit_external_runtime_requirements(p)
            self.assertTrue(ok, reason)

        # 5. Zero false positives on real local cloned pure-Python repos (pyomo / tortoise / narwhals)
        runs_dir = Path(__file__).parent / 'runs'
        for repo_rel in (
            'crossrepo_v2_tortoise_20261209/repos/tortoise__tortoise_orm',
            'crossrepo_v2_narwhals_20261209/repos/narwhals_dev__narwhals',
        ):
            rp = runs_dir / repo_rel
            if rp.exists():
                ok, reason, _ = audit_external_runtime_requirements(rp)
                self.assertTrue(ok, (repo_rel, reason))

    def test_stage1_single_repo_image_dep_retry_stop_loss(self):
        self.assertEqual(MAX_REPO_IMAGE_DEP_RETRIES, 1)
        pkgs = extract_missing_modules_from_probe(
            "ModuleNotFoundError: No module named 'yaml'\nModuleNotFoundError: No module named 'psycopg2'\nModuleNotFoundError: No module named 'dateutil.parser'"
        )
        self.assertEqual(pkgs, ['PyYAML', 'python-dateutil'])
        with tempfile.TemporaryDirectory() as tmp:
            img, note, used = patch_repo_image_once(
                'cs-auto-demo:v2',
                'org/demo',
                ['PyYAML'],
                Path(tmp),
                attempts_used=1,
                max_retries=MAX_REPO_IMAGE_DEP_RETRIES,
            )
            self.assertIsNone(img)
            self.assertIn('repo_image_dep_retry_budget_exhausted:1/1', note)
            self.assertEqual(used, 1)

    def test_fused_2hop_plus_rt_context_recall(self):
        """Regression test against Abl-F5: fused 2-hop AST + blind runtime trace must reach >=75% recall across the 5 benchmark tasks."""
        p5a = Path(__file__).parent / 'runs/ablation_flash_verifier_20261209/exp5a_context_recall_3way.json'
        prt = Path(__file__).parent / 'runs/ablation_flash_verifier_20261209/blind_rt_context_recall.json'
        if not (p5a.exists() and prt.exists()):
            return
        d5a = json.loads(p5a.read_text(encoding='utf-8'))
        drt = json.loads(prt.read_text(encoding='utf-8'))
        task_map = [
            ('pyomo_f95d11', 'abl3_fullhunk_ut_pyomo_20261209', 'CS-AUTO-01-pyomo-f95d11'),
            ('rf_71832_50b6b', 'strict_issue_rf_fix_20261209', 'CS-CLST-01-robotfra-71832_50b6b'),
            ('litestar_b8c149', 'pilot_20261208', 'CS-AUTO-03-litestar-b8c149'),
            ('strawber_d995d7', 'pilot_20261208', 'CS-AUTO-01-strawber-d995d7'),
            ('litestar_0377e2', 'pilot_20261208', 'CS-AUTO-02-litestar-0377e2'),
        ]
        hits = 0
        total = 0
        for label, run_name, tid in task_map:
            tdir = Path(__file__).parent / 'runs' / run_name / 'tasks' / tid
            cands = json.loads((Path(__file__).parent / 'runs' / run_name / 'stage1_passed_candidates.json').read_text(encoding="utf-8"))
            man = json.loads((tdir / 'version_manifest.json').read_text(encoding="utf-8"))
            cand = next((c for c in cands if c.get('commit_sha') == man.get('commit_sha')), cands[0])
            repro = (tdir / 'reproduce_issue.py').read_text(encoding='utf-8')
            instr = (tdir / 'instruction.md').read_text(encoding='utf-8')
            fused = infer_blind_public_context_paths(
                Path(cand['local_repo']),
                cand['base_sha'],
                repro,
                instr,
                runtime_traced_paths=drt[label]['rt_paths'],
                max_files=20,
            )
            gold = set(d5a[label]['gold'])
            hits += len(gold & set(fused))
            total += len(gold)
        self.assertGreaterEqual(hits, 14, f'Expected >=14/20 fused blind recall, got {hits}/{total}')

    def test_experience_plugins_candidate_hooks(self):
        big_diff = '\n'.join([f'+x{i} = {i}' for i in range(35)])
        cs = load_profile('code_sense')
        # Narwhals 3x dataframe.py clone is blocked under code_sense anti_symmetry, allowed if anti_symmetry disabled
        nar_files = ['narwhals/_arrow/dataframe.py', 'narwhals/_arrow/utils.py', 'narwhals/_pandas_like/dataframe.py', 'narwhals/_polars/dataframe.py']
        ok, reason, _, _ = evaluate_candidate_plugins(cs, src_files=nar_files, n_func_hunks=5, src_diff=big_diff)
        self.assertFalse(ok)
        self.assertIn('anti_symmetry', reason)
        cs_no_anti = load_profile('code_sense', disable_plugins=['anti_symmetry'])
        ok2, _, _, _ = evaluate_candidate_plugins(cs_no_anti, src_files=nar_files, n_func_hunks=5, src_diff=big_diff)
        self.assertTrue(ok2)
        # Same-method collapse across 3 different filenames is also blocked
        sym_diff = (
            '+++ b/a.py\n@@ -1,2 +1,12 @@\n def shared_op(x):\n' + '\n'.join(f'+a{i}={i}' for i in range(12)) + '\n'
            '+++ b/b.py\n@@ -1,2 +1,12 @@\n def shared_op(x):\n' + '\n'.join(f'+b{i}={i}' for i in range(12)) + '\n'
            '+++ b/c.py\n@@ -1,2 +1,12 @@\n def shared_op(x):\n' + '\n'.join(f'+c{i}={i}' for i in range(12)) + '\n'
        )
        ok3, reason3, _, _ = evaluate_candidate_plugins(cs, src_files=['a.py', 'b.py', 'c.py'], n_func_hunks=6, src_diff=sym_diff)
        self.assertFalse(ok3)
        self.assertIn('shared_single_method', reason3)
        # Multi-issue heterogeneous Twisted-style PR passes and receives weakness_hunter bonus
        ok4, _, bonus4, meta4 = evaluate_candidate_plugins(
            cs,
            src_files=['src/twisted/web/_ranges.py', 'src/twisted/web/static.py', 'src/twisted/web/http.py', 'src/twisted/web/_http2.py'],
            n_func_hunks=10,
            src_diff=big_diff,
            subject='Fix HTTP Range streaming and FD leak on disconnect (#12958)',
            commit_body='Fixes #4899, #11853, #12940. Handles notifyFinish and http2 range streaming.',
        )
        self.assertTrue(ok4)
        self.assertGreaterEqual(bonus4, 9.0)
        self.assertEqual(meta4['multi_issue_refs'], ['4899', '11853', '12940'])
        # Single-variable toggle for Abl-1 on-duty memo
        self.assertTrue(prompt_requires_onduty_memo(cs))
        cs_no_memo = load_profile('code_sense', disable_plugins=['abl1_onduty_memo'])
        self.assertFalse(prompt_requires_onduty_memo(cs_no_memo))

    def test_experience_plugins_surface_and_diversity(self):
        cs = load_profile('code_sense')
        cs_hard = load_profile('code_sense', enable_plugins=['surface_decouple_gate'])
        r_fail = {'surface': {'applied': True, 'rc': 1}}
        r_ok = {'surface': {'applied': True, 'rc': 0}}
        self.assertTrue(evaluate_surface_decouple(cs, r_fail)['passed'])
        self.assertFalse(evaluate_surface_decouple(cs_hard, r_fail)['passed'])
        self.assertTrue(evaluate_surface_decouple(cs_hard, r_ok)['passed'])
        div = compute_diversity_metrics([
            {'model_id': 'qwen', 'whole_task_score': 0, 'failed_tests': ['t1', 't2', 't3']},
            {'model_id': 'qwen', 'whole_task_score': 0, 'failed_tests': ['t1', 't2', 't4']},
            {'model_id': 'astra', 'whole_task_score': 0, 'failed_tests': ['t5']},
            {'model_id': 'astra', 'whole_task_score': 1, 'failed_tests': []},
        ])
        self.assertEqual(div['n_failed_trials'], 3)
        self.assertEqual(div['unique_fail_ratio'], 1.0)
        self.assertLessEqual(div['max_single_sig_ratio'], 0.5)
        self.assertGreater(div['jaccard_ratio'], 1.25)

    def test_blind_nop_repair_chunked_no_14kb_truncation(self):
        """Regression test against raw[:14000] truncation: 24-function (>28KB) multi-issue suite
        must be repaired by function chunks with ZERO tail truncation and surgical subset preservation."""
        issues = ['1481', '1440', '709', '1841']
        blocks = []
        all_names = []
        pad = '# ' + ('x' * 1100)
        for iss in issues:
            for j in range(1, 7):
                nm = f'test_{iss}_case_{j}'
                all_names.append(nm)
                blocks.append(f'def {nm}():\n    {pad}\n    broken_setup_call("{iss}", {j})\n    assert True\n')
        raw_24 = '\n\n'.join(blocks) + '\n'
        self.assertGreater(len(raw_24), 28000)

        # 1. Systematic setup error across all 24 functions -> chunked, NO 14KB truncation, all 24 preserved
        nop_out = '\n'.join(
            f'FAILED test_blind_chk.py::{nm} - ConfigurationError: invalid models module'
            for nm in all_names
        ) + '\n24 failed in 2.10s\n'
        diag = parse_blind_nop_diagnostic('single', nop_out)
        self.assertIsNotNone(diag)
        self.assertFalse(diag['is_collection_error'])
        self.assertEqual(diag['broken_tests'], set(all_names))

        calls = []

        def fake_repair(_sys, usr):
            calls.append(usr)
            m = usr.split('Test functions to repair (complete, untruncated):\n```python\n', 1)[1].split('\n```', 1)[0]
            return '```python\n' + m.replace('broken_setup_call', 'fixed_setup_call') + '\n```'

        repaired, meta = blind_repair_test_file(
            'single',
            raw_24,
            diag,
            'print("repro")\n',
            fake_repair,
            max_chunk_chars=12000,
            max_chunk_funcs=10,
            max_workers=1,
        )
        self.assertGreaterEqual(meta['chunks'], 3)
        self.assertEqual(meta['total_funcs'], 24)
        self.assertEqual(meta['repaired_funcs'], 24)
        _, out_fns = split_test_functions_for_repair(repaired)
        self.assertEqual([nm for nm, _ in out_fns], all_names)
        self.assertTrue(all('fixed_setup_call' in body for _, body in out_fns))
        self.assertIn('test_1841_case_6', repaired)
        self.assertIn('test_709_case_1', repaired)

        # 2. Subset repair: only 3 functions broken -> other 21 preserved verbatim without sending to LLM
        subset_broken = {'test_1481_case_1', 'test_709_case_3', 'test_1841_case_6'}
        subset_diag = {
            'summary': 'ConfigurationError on 3 tests',
            'is_collection_error': False,
            'broken_tests': subset_broken,
            'per_test_errors': {nm: f'FAILED test_blind_chk.py::{nm} - ConfigurationError' for nm in subset_broken},
        }
        calls.clear()
        rep_sub, meta_sub = blind_repair_test_file(
            'single',
            raw_24,
            subset_diag,
            'print("repro")\n',
            fake_repair,
            max_chunk_chars=12000,
            max_chunk_funcs=10,
            max_workers=1,
        )
        self.assertEqual(meta_sub['chunks'], 1)
        self.assertEqual(meta_sub['target_funcs'], 3)
        self.assertEqual(meta_sub['untouched_funcs'], 21)
        self.assertEqual(len(calls), 1)
        _, sub_fns = split_test_functions_for_repair(rep_sub)
        self.assertEqual([nm for nm, _ in sub_fns], all_names)
        for nm, body in sub_fns:
            if nm in subset_broken:
                self.assertIn('fixed_setup_call', body)
            else:
                self.assertIn('broken_setup_call', body)

        # 3. Missing-function targeted retry recovers a test accidentally omitted on first pass
        drop_once = {'done': False}

        def flaky_repair(_sys, usr):
            m = usr.split('Test functions to repair (complete, untruncated):\n```python\n', 1)[1].split('\n```', 1)[0]
            _, fns = split_test_functions_for_repair(m)
            if not drop_once['done'] and len(fns) > 1:
                drop_once['done'] = True
                kept = '\n\n'.join(b.replace('broken_setup_call', 'fixed_setup_call') for _, b in fns[:-1])
                return '```python\n' + kept + '\n```'
            return '```python\n' + m.replace('broken_setup_call', 'fixed_setup_call') + '\n```'

        rep_retry, meta_retry = blind_repair_test_file(
            'single',
            raw_24,
            subset_diag,
            'print("repro")\n',
            flaky_repair,
            max_workers=1,
        )
        self.assertEqual(meta_retry['retries'], 1)
        self.assertEqual(meta_retry['repaired_funcs'], 3)
        _, retry_fns = split_test_functions_for_repair(rep_retry)
        self.assertIn('fixed_setup_call', dict(retry_fns)['test_1841_case_6'])

        # 4. Non-splittable >18KB raw text still passed in full (zero 14KB truncation)
        huge_unsplit = '# broken module\n' + ('x = 1\n' * 3200)
        self.assertGreater(len(huge_unsplit), 18000)
        seen_prompts = []
        blind_repair_test_file(
            'single',
            huge_unsplit,
            {'summary': 'SyntaxError', 'is_collection_error': True, 'broken_tests': set(), 'per_test_errors': {}},
            'print("repro")\n',
            lambda _s, u: (seen_prompts.append(u), 'def test_fixed():\n    ' + 'a = 1\n    ' * 40)[1],
        )
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn(huge_unsplit, seen_prompts[0])

        # 5. Non-systematic single-issue NameError (<50%) must NOT trigger blind repair
        non_sys = (
            'FAILED test_blind_chk.py::test_1841_fwd - NameError: name "X" is not defined\n'
            'FAILED test_blind_chk.py::test_1481_a - AssertionError: bad schema\n'
            'FAILED test_blind_chk.py::test_1440_a - AssertionError: missing field\n'
            'FAILED test_blind_chk.py::test_709_a - AssertionError: reverse fail\n'
            '4 failed in 0.5s\n'
        )
        self.assertIsNone(parse_blind_nop_diagnostic('single', non_sys))

        # 6. reg group blind repair prompt includes explicit harness/module-string setup guidance
        reg_prompts = []
        reg_diag = {
            'summary': 'FAILED test_blind_chk.py::test_reg_a - ConfigurationError: bad module',
            'is_collection_error': False,
            'broken_tests': {'test_reg_a'},
            'per_test_errors': {'test_reg_a': 'FAILED test_blind_chk.py::test_reg_a - ConfigurationError'},
        }
        blind_repair_test_file(
            'reg',
            'def test_reg_a():\n    assert True\n',
            reg_diag,
            'print("repro")\n',
            lambda _s, u: (reg_prompts.append(u), 'def test_reg_a():\n    assert True\n')[1],
            max_workers=1,
        )
        self.assertEqual(len(reg_prompts), 1)
        self.assertIn('module name strings', reg_prompts[0])
        self.assertIn('MUST PASS on the unpatched baseline', reg_prompts[0])

    def test_strict_per_trap_cap_locks_without_backfill(self):
        """Strict per_trap_cap=3 must NEVER pad over-cap trap signatures just to reach K=16."""
        # 1. Real Tortoise 848ee2a matrix ([9, 2, 1, 1]) -> locked to [3, 2, 1, 1] (42.86% <= 50%, PASS)
        cdir = Path(__file__).parent / 'runs/stage2_v848ee2a_tortoise_8adcf8_20261210/tasks/CS-AUTO-01-tortoise-8adcf8/comput_run'
        if cdir.exists():
            mat = json.loads((cdir / 'matrix.json').read_text(encoding='utf-8'))
            audit = json.loads((cdir / 'audit.json').read_text(encoding='utf-8'))
            rows_func = {t: r for t, r in mat['rows']['func'].items() if any(r)}
            rows_reg = mat['rows']['reg']
            func_cols = mat['columns']['func']
            reg_cols = mat['columns']['reg']

            cs_strict = load_profile('code_sense')
            self.assertTrue(cs_strict.params.get('strict_per_trap_cap', False))
            chosen, trace = select_two_phase_orthogonal(
                rows_func, rows_reg, func_cols, audit, k=16, alpha=0.15, min_pair=3, profile=cs_strict, reg_cols=reg_cols
            )
            self.assertEqual(trace['trap_sig_distribution'], [3, 2, 1, 1])
            self.assertEqual(trace['distinct_trap_sigs'], 4)
            self.assertLessEqual(trace['max_trap_sig_count'], 3)
            self.assertLessEqual(trace['max_trap_sig_ratio'], 0.50)
            self.assertTrue(trace['stopped_by_per_trap_cap'])
            self.assertTrue(trace['trap_diversity_gate']['passed'])
            self.assertGreaterEqual(sum(1 for t in chosen if audit[t]['group'] == 'pair'), 3)

            # Ablation toggle: strict_per_trap_cap=False reproduces legacy backfill bloat [9, 2, 1, 1] -> REJECT
            cs_relaxed = load_profile('code_sense', param_overrides={'strict_per_trap_cap': False})
            _, trace_rel = select_two_phase_orthogonal(
                rows_func, rows_reg, func_cols, audit, k=16, alpha=0.15, min_pair=3, profile=cs_relaxed, reg_cols=reg_cols
            )
            self.assertEqual(trace_rel['trap_sig_distribution'], [9, 2, 1, 1])
            self.assertFalse(trace_rel['trap_diversity_gate']['passed'])

        # 2. Synthetic: capped pairs must NOT block under-cap singles or exceed per_trap_cap=3
        rows_func_syn = {
            'test_pair_001': [1, 1, 1],
            'test_pair_002': [1, 1, 1],
            'test_pair_003': [1, 1, 1],
            'test_pair_004': [1, 1, 1],
            'test_pair_005': [1, 1, 1],
            'test_single_001': [1, 0, 0],
            'test_single_002': [1, 0, 0],
            'test_single_003': [0, 1, 0],
            'test_single_004': [0, 0, 1],
        }
        audit_syn = {
            k: {'group': 'pair' if 'pair' in k else 'single'}
            for k in rows_func_syn
        }
        chosen_syn, trace_syn = select_two_phase_orthogonal(
            rows_func_syn, {}, ['c0', 'c1', 'c2'], audit_syn, k=16, alpha=0.0, min_pair=4
        )
        self.assertEqual(trace_syn['max_trap_sig_count'], 3)
        self.assertEqual(trace_syn['trap_sig_distribution'], [3, 2, 1, 1])
        self.assertEqual(len(chosen_syn), 7)
        self.assertTrue(trace_syn['stopped_by_per_trap_cap'])
        self.assertTrue(trace_syn['trap_diversity_gate']['passed'])

    def test_merged_golden_collision_pruning_and_post_prune_gate(self):
        """Deterministic merged-suite golden collisions prune cleanly only when flaky/systemic checks
        and post-prune trap-diversity hard gates all pass."""
        selected = [f'test_t_{i:02d}' for i in range(1, 16)]

        # 1. Deterministic 1-test collision across all 3 golden runs -> eligible
        det_cal = {
            'golden_1': {'total': 15, 'failed_tests': ['test_t_07']},
            'golden_2': {'total': 15, 'failed_tests': ['test_t_07']},
            'golden_3': {'total': 15, 'failed_tests': ['test_t_07']},
        }
        self.assertEqual(detect_deterministic_merged_golden_collisions(det_cal, selected), ['test_t_07'])

        # 2. Flaky / nondeterministic golden failures -> MUST refuse pruning
        flaky_cal = {
            'golden_1': {'total': 15, 'failed_tests': ['test_t_07']},
            'golden_2': {'total': 15, 'failed_tests': ['test_t_08']},
            'golden_3': {'total': 15, 'failed_tests': ['test_t_07']},
        }
        self.assertEqual(detect_deterministic_merged_golden_collisions(flaky_cal, selected), [])

        # 3. Systemic failure (> max_prune cap=3) -> MUST refuse pruning
        sys_cal = {
            f'golden_{i}': {'total': 15, 'failed_tests': ['test_t_01', 'test_t_02', 'test_t_03', 'test_t_04']}
            for i in (1, 2, 3)
        }
        self.assertEqual(detect_deterministic_merged_golden_collisions(sys_cal, selected), [])

        # 4. Incomplete collection -> MUST refuse pruning
        inc_cal = {
            f'golden_{i}': {'total': 14, 'failed_tests': ['test_t_07']}
            for i in (1, 2, 3)
        }
        self.assertEqual(detect_deterministic_merged_golden_collisions(inc_cal, selected), [])

        # 5. AST pruning preserves remaining functions and removes target cleanly (including decorators)
        sample_suite = (
            "def test_keep_1():\n    assert 1 == 1\n\n"
            "@staticmethod\ndef test_drop_me():\n    x = 1\n    assert x == 2\n\n"
            "def test_keep_2():\n    assert 2 == 2\n"
        )
        pruned_code, removed = prune_tests_from_suite_code(sample_suite, {'test_drop_me'})
        self.assertEqual(removed, ['test_drop_me'])
        self.assertNotIn('test_drop_me', pruned_code)
        self.assertIn('def test_keep_1():', pruned_code)
        self.assertIn('def test_keep_2():', pruned_code)

        # 6. Real tortoise 8adcf8 matrix: dropping colliding test_single_017 yields balanced [3, 3, 3, 3] PASS
        cdir = Path(__file__).parent / 'runs/stage2_v2c769bc_tortoise_8adcf8_20261210/tasks/CS-AUTO-01-tortoise-8adcf8/comput_run'
        if cdir.exists():
            audit = json.loads((cdir / 'audit.json').read_text(encoding='utf-8'))
            surv_func = [
                k for k, v in audit.items()
                if v.get('reason') == 'selected' and v.get('group') != 'reg' and k != 'test_single_017'
            ]
            post_div = recompute_trap_diversity_after_prune(load_profile('code_sense'), cdir, surv_func)
            self.assertIsNotNone(post_div)
            self.assertEqual(post_div['distinct_trap_sigs'], 4)
            self.assertEqual(post_div['trap_sig_distribution'], [3, 3, 3, 3])
            self.assertEqual(post_div['max_trap_sig_ratio'], 0.25)
            self.assertTrue(post_div['trap_diversity_gate']['passed'])

        # 7. Synthetic: if pruning drops the sole test of the 3rd trap signature -> post-prune gate FAILS
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            (td_path / 'matrix.json').write_text(
                json.dumps({
                    'rows': {
                        'func': {
                            'test_a': [1, 0, 0],
                            'test_b': [1, 0, 0],
                            'test_c': [0, 1, 0],
                            'test_d': [0, 1, 0],
                            'test_e': [0, 0, 1],
                        }
                    },
                    'columns': {'func': ['c0', 'c1', 'c2']},
                }),
                encoding='utf-8',
            )
            post_bad = recompute_trap_diversity_after_prune(
                load_profile('code_sense'), td_path, ['test_a', 'test_b', 'test_c', 'test_d']
            )
            self.assertEqual(post_bad['distinct_trap_sigs'], 2)
            self.assertFalse(post_bad['trap_diversity_gate']['passed'])


class HunkCoverageTests(unittest.TestCase):
    def evaluate(self, results, observed=(), count=16):
        from stage2_package_and_calibrate import evaluate_hunk_coverage
        return evaluate_hunk_coverage({"stage1_exec": {"observable_hunks": observed}}, results,
                                      count, load_profile("code_sense").params)

    def test_pyomo_calibration(self):
        ids = ["f1h1", "f1h2", "f1h3", "f1h4", "f2h1", "f3h1"]
        results = {"hunk_" + h: dict(applied=True, rc=int(h != "f1h3"),
                   passed=15 if h != "f1h3" else 16,
                   failed_tests=[] if h == "f1h3" else ["test_boundary"]) for h in ids}
        gate = self.evaluate(results)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["required_hunks_missed"], ["f1h3"])
        self.assertEqual(gate["raw_hunk_coverage_ratio"], 5 / 6)

    def test_archived_pyomo_suite(self):
        path = Path(__file__).parent / "runs/sprint_20261210_pyomo_f95d11/stage2_report.json"
        if not path.is_file():
            self.skipTest("archived run unavailable")
        rec = json.loads(path.read_text(encoding="utf-8"))["tasks"][0]
        # Every historical revert completed all selected tests, proving it was applied.
        runs = {k: v for k, v in rec["calibration_3x"].items() if k.startswith("hunk_")}
        self.assertEqual(len(runs), 6)
        self.assertTrue(all(r["total"] == rec["n_blind_uts"] for r in runs.values()))
        results = {k: dict(r, applied=True) for k, r in runs.items()}
        gate = self.evaluate(results, count=rec["n_blind_uts"])
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["required_hunks_missed"], ["f1h3"])

    def test_observed_after_pruning(self):
        observed = ["revert_f1h" + str(i) for i in range(1, 6)]
        results = {"hunk_f1h" + str(i): dict(applied=True, rc=int(i <= 5),
                   passed=13 if i <= 5 else 14, failed_tests=["collision"] if i <= 5 else [])
                   for i in range(1, 17)}
        self.assertTrue(self.evaluate(results, observed, 14)["passed"])
        results["hunk_f1h5"].update(rc=0, passed=13, failed_tests=[])
        self.assertFalse(self.evaluate(results, observed, 13)["passed"])

    def test_collection_crash_and_unapplied(self):
        results = {"hunk_f1h1": dict(applied=True, rc=2, passed=0, failed_tests=[]),
                   "hunk_f1h2": dict(applied=False, rc=1, passed=0, failed_tests=[])}
        gate = self.evaluate(results)
        self.assertEqual(gate["unapplied_hunks"], ["f1h2"])
        self.assertEqual(gate["raw_hunk_coverage_ratio"], 1)
        self.assertTrue(gate["passed"])

    def test_stage1_ablation_covers_all_files_beyond_10_hunks(self):
        from stage1_mine_candidates import build_ablation_patches

        # Mirror piccolo #884 shape: 4 files with 3 + 17 + 5 + 7 = 32 functional hunks.
        spec = [("pkg/a.py", 3), ("pkg/b.py", 17), ("pkg/c.py", 5), ("pkg/d.py", 7)]
        chunks = []
        for fname, n_hunks in spec:
            chunks.append(f"diff --git a/{fname} b/{fname}\n--- a/{fname}\n+++ b/{fname}\n")
            for idx in range(n_hunks):
                line_no = 10 + idx * 10
                chunks.append(f"@@ -{line_no},1 +{line_no},1 @@\n-x_{idx} = 0\n+x_{idx} = 1\n")
        diff_text = "".join(chunks)

        patches, meta = build_ablation_patches(diff_text)
        hunk_meta = {k: v for k, v in meta.items() if v["kind"] == "revert_hunk"}
        self.assertEqual(len(hunk_meta), 32)
        self.assertEqual({v["file"] for v in hunk_meta.values()}, {f for f, _ in spec})
        self.assertIn("hunk_revert_f3h1", patches)
        self.assertIn("hunk_revert_f4h7", patches)

        # Under a tighter cap, round-robin must still cover all 4 files evenly in numeric order.
        _, capped_meta = build_ablation_patches(diff_text, max_hunk_reverts=12)
        capped_hunks = [v for v in capped_meta.values() if v["kind"] == "revert_hunk"]
        self.assertEqual(len(capped_hunks), 12)
        self.assertEqual({v["file"] for v in capped_hunks}, {f for f, _ in spec})
        self.assertIn("revert_f2h2", {v["hunk"] for v in capped_hunks})
        self.assertNotIn("revert_f2h10", {v["hunk"] for v in capped_hunks})

    def test_large_pr_tiered_observable_hunk_gate(self):
        from stage2_package_and_calibrate import evaluate_hunk_coverage

        params = load_profile("code_sense").params
        obs_11 = [f"f2h{i}" for i in range(1, 3)] + [f"f3h{i}" for i in range(1, 6)] + [f"f4h{i}" for i in range(4, 8)]
        cand_piccolo = {
            "stage1_exec": {
                "observable_hunks": obs_11,
                "observable_files": ["pkg/migration_manager.py", "pkg/operations.py", "pkg/schema_differ.py"],
            }
        }
        # 10/11 = 90.9% (>= 85%), all 3 observable files caught, distinct_trap_sigs=5 -> PASS
        res_10_of_11 = {
            "hunk_" + h: dict(applied=True, rc=int(h != "f4h7"), passed=14 if h != "f4h7" else 15,
                              failed_tests=[] if h == "f4h7" else ["test_pair_1"])
            for h in obs_11
        }
        gate_pass = evaluate_hunk_coverage(
            cand_piccolo,
            res_10_of_11,
            15,
            params,
            files_caught=["pkg/diffable_table.py", "pkg/migration_manager.py", "pkg/operations.py", "pkg/schema_differ.py"],
            distinct_trap_sigs=5,
        )
        self.assertEqual(gate_pass["tier"], "observable_large_tiered")
        self.assertEqual(gate_pass["threshold"], 0.85)
        self.assertTrue(gate_pass["passed"])

        # Same 10/11 but missing an observable file -> falls back to 1.0 -> REJECT
        gate_missing_file = evaluate_hunk_coverage(
            cand_piccolo,
            res_10_of_11,
            15,
            params,
            files_caught=["pkg/migration_manager.py", "pkg/operations.py"],
            distinct_trap_sigs=5,
        )
        self.assertEqual(gate_missing_file["tier"], "observable_full")
        self.assertFalse(gate_missing_file["passed"])

        # Same 10/11 but only 4 distinct trap sigs -> falls back to 1.0 -> REJECT
        gate_low_sigs = evaluate_hunk_coverage(
            cand_piccolo,
            res_10_of_11,
            15,
            params,
            files_caught=["pkg/migration_manager.py", "pkg/operations.py", "pkg/schema_differ.py"],
            distinct_trap_sigs=4,
        )
        self.assertEqual(gate_low_sigs["tier"], "observable_full")
        self.assertFalse(gate_low_sigs["passed"])

        # Amaranth-like 7/13 (53.8%) even with all files & 10 trap sigs -> REJECT
        obs_13 = [f"f1h{i}" for i in range(1, 14)]
        res_7_of_13 = {
            "hunk_" + h: dict(applied=True, rc=int(i <= 7), passed=15 if i <= 7 else 16,
                              failed_tests=["test_1"] if i <= 7 else [])
            for i, h in enumerate(obs_13, 1)
        }
        gate_amaranth = evaluate_hunk_coverage(
            {"stage1_exec": {"observable_hunks": obs_13, "observable_files": ["pkg/a.py"]}},
            res_7_of_13,
            16,
            params,
            files_caught=["pkg/a.py"],
            distinct_trap_sigs=10,
        )
        self.assertFalse(gate_amaranth["passed"])


class SurfaceLazyAndFnrAuditTests(unittest.TestCase):
    def test_surface_lazy_probe_plugin_default_off_and_toggles(self):
        from experience_plugins import evaluate_surface_lazy_probe

        default_prof = load_profile("code_sense")
        self.assertFalse(default_prof.params["surface_lazy_probe_enabled"])
        self.assertFalse(default_prof.params["surface_lazy_hard_gate"])

        penetrated_probe = {"repro_passed": True, "hidden_ut_pass_rate": 0.9375}
        safe_probe = {"repro_passed": True, "hidden_ut_pass_rate": 0.25}
        unsolved_probe = {"repro_passed": False, "hidden_ut_pass_rate": 0.60}

        diag_prof = load_profile("code_sense", enable_plugins=["surface_lazy_probe_diagnostic"])
        self.assertTrue(diag_prof.params["surface_lazy_probe_enabled"])
        self.assertFalse(diag_prof.params["surface_lazy_hard_gate"])
        self.assertTrue(evaluate_surface_lazy_probe(diag_prof, penetrated_probe)["passed"])
        self.assertTrue(evaluate_surface_lazy_probe(diag_prof, penetrated_probe)["lazy_penetrated"])

        hard_prof = load_profile("code_sense", enable_plugins=["surface_lazy_hard_gate"])
        self.assertTrue(hard_prof.params["surface_lazy_hard_gate"])
        self.assertFalse(evaluate_surface_lazy_probe(hard_prof, penetrated_probe)["passed"])
        self.assertTrue(evaluate_surface_lazy_probe(hard_prof, safe_probe)["passed"])
        self.assertTrue(evaluate_surface_lazy_probe(hard_prof, unsolved_probe)["passed"])

    def test_suspected_fnr_auditor_flags_and_readonly_contract(self):
        from audit_suspected_fnr import audit_trial_for_suspected_fnr

        suite_code = (
            "import pytest\n"
            "def test_private_attr():\n"
            "    from pkg._internal import helper\n"
            "    obj = helper()\n"
            "    assert obj._secret_cache == 1\n\n"
            "def test_uncontracted_msg():\n"
            "    with pytest.raises(ValueError, match='exact internal wording'):\n"
            "        raise TypeError('different error')\n\n"
            "def test_clean_behavior():\n"
            "    assert 1 + 1 == 3\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "task"
            (tdir / "tests").mkdir(parents=True)
            suite_p = tdir / "tests" / "test_suite.py"
            suite_p.write_text(suite_code, encoding="utf-8")
            (tdir / "instruction.md").write_text("Fix schema migration bug.\n", encoding="utf-8")
            trial_dir = tdir / "model_trials" / "astra_run1"
            trial_dir.mkdir(parents=True)
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "task_id": "CS-TEST-01",
                    "trial_name": "astra_run1",
                    "model_id": "gpt-6-astra",
                    "ut_passed": 0,
                    "ut_total": 3,
                    "ut_pass_rate": 0.0,
                    "failed_tests": ["test_private_attr", "test_uncontracted_msg", "test_clean_behavior"],
                }),
                encoding="utf-8",
            )
            (trial_dir / "tests.xml").write_text(
                '<testsuite tests="3">'
                '<testcase name="test_private_attr"><failure message="AttributeError">AttributeError: x has no attribute \'_secret_cache\'</failure></testcase>'
                '<testcase name="test_uncontracted_msg"><failure message="TypeError">E   TypeError: different error</failure></testcase>'
                '<testcase name="test_clean_behavior"><failure message="AssertionError">E   assert 2 == 3</failure></testcase>'
                '</testsuite>',
                encoding="utf-8",
            )
            rep = audit_trial_for_suspected_fnr(tdir, trial_dir, write_outputs=True)
            self.assertFalse(rep["auto_delete_allowed"])
            self.assertEqual(suite_p.read_text(encoding="utf-8"), suite_code)  # strictly read-only
            by_name = {it["test_name"]: it for it in rep["items"]}
            self.assertEqual(by_name["test_private_attr"]["risk"], "HIGH")
            self.assertEqual(by_name["test_uncontracted_msg"]["risk"], "HIGH")
            self.assertIn("exception_type_mismatch", {f["code"] for f in by_name["test_uncontracted_msg"]["flags"]})
            self.assertEqual(by_name["test_clean_behavior"]["risk"], "LOW")
            self.assertTrue((trial_dir / "SUSPECTED_FNR_AUDIT.md").is_file())

    def test_anti_symmetry_v2_diagnostic_and_optional_gate(self):
        from experience_plugins import analyze_anti_symmetry_v2, evaluate_candidate_plugins, load_profile

        # 1) Single-param longitudinal propagation (A1 + A2 + C)
        prop_diff = "\n".join([
            "diff --git a/pkg/alpha.py b/pkg/alpha.py",
            "--- a/pkg/alpha.py",
            "+++ b/pkg/alpha.py",
            "@@ -1,3 +1,8 @@ def add_col():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -20,3 +25,8 @@ def drop_col():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "diff --git a/pkg/beta.py b/pkg/beta.py",
            "--- a/pkg/beta.py",
            "+++ b/pkg/beta.py",
            "@@ -1,3 +1,8 @@ def rename_col():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -20,3 +25,8 @@ def alter_col():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "diff --git a/pkg/gamma.py b/pkg/gamma.py",
            "--- a/pkg/gamma.py",
            "+++ b/pkg/gamma.py",
            "@@ -1,3 +1,8 @@ def diff_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    if schema is not None:",
            "+        self.schema = schema",
            "@@ -20,3 +25,8 @@ def apply_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -40,3 +45,8 @@ def finalize_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -60,3 +65,8 @@ def commit_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -80,3 +85,8 @@ def verify_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
            "@@ -100,3 +105,8 @@ def flush_tbl():",
            "+    schema: Optional[str] = None,",
            "+    schema=schema,",
            "+    self.schema = schema",
        ])
        as2_prop = analyze_anti_symmetry_v2(prop_diff)
        self.assertTrue(as2_prop["joint_hit"])
        self.assertIn("A1_param_plumbing", as2_prop["triggered_rules"])
        self.assertIn("A2_concept_clone", as2_prop["triggered_rules"])
        self.assertTrue(as2_prop["c_lt2_branch_diag"])

        # Default profile records diagnostic without hard-blocking
        default_prof = load_profile("code_sense")
        self.assertFalse(default_prof.params["anti_symmetry_v2_hard_gate"])
        ok, reason, _bonus, meta = evaluate_candidate_plugins(
            default_prof,
            src_files=["pkg/alpha.py", "pkg/beta.py", "pkg/gamma.py"],
            n_func_hunks=10,
            src_diff=prop_diff,
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)
        self.assertTrue(meta["anti_symmetry_v2"]["joint_hit"])
        self.assertFalse(meta["anti_symmetry_v2"]["hard_gate"])

        # Explicit opt-in gate hard-blocks
        gate_prof = load_profile("code_sense", enable_plugins=["anti_symmetry_v2_gate"])
        ok_g, reason_g, _, _ = evaluate_candidate_plugins(
            gate_prof,
            src_files=["pkg/alpha.py", "pkg/beta.py", "pkg/gamma.py"],
            n_func_hunks=10,
            src_diff=prop_diff,
        )
        self.assertFalse(ok_g)
        self.assertIn("plugin:anti_symmetry_v2:", reason_g)

        # 2) Single short helper fan-out swap (B1 only, total > 10 lines, excluding signature-edit false new def)
        helper_diff = "\n".join([
            "diff --git a/pkg/util.py b/pkg/util.py",
            "--- a/pkg/util.py",
            "+++ b/pkg/util.py",
            "@@ -10,2 +10,12 @@",
            "+def _fmt_utc(dt):",
            "+    if dt is None:",
            "+        return ''",
            "+    if hasattr(dt, 'tzinfo') and dt.tzinfo is not None:",
            "+        dt = dt.astimezone()",
            "+    year = dt.year",
            "+    month = dt.month",
            "+    return f'{year:04d}-{month:02d}'",
            "diff --git a/pkg/core.py b/pkg/core.py",
            "--- a/pkg/core.py",
            "+++ b/pkg/core.py",
            "@@ -1,2 +1,3 @@",
            "+from pkg.util import _fmt_utc",
            "@@ -20,4 +21,6 @@",
            "-def _set_props(self, dt: datetime):",
            "+def _set_props(self, dt: date):",
            "-    self.iso = dt.strftime('%Y')",
            "+    created = dt",
            "+    self.iso = _fmt_utc(created)",
            "+    self.has_date = True",
            "diff --git a/pkg/writer.py b/pkg/writer.py",
            "--- a/pkg/writer.py",
            "+++ b/pkg/writer.py",
            "@@ -1,2 +1,3 @@",
            "+from pkg.util import _fmt_utc",
            "@@ -30,3 +31,4 @@",
            "-    return dt.strftime('%Y')",
            "+    formatted = _fmt_utc(dt)",
            "+    return formatted",
        ])
        as2_help = analyze_anti_symmetry_v2(helper_diff)
        self.assertTrue(as2_help["joint_hit"])
        self.assertEqual(as2_help["triggered_rules"], ["B1_helper_fanout"])

        # 3) Single-branch-file genuine algorithm patch must NOT trigger joint_hit (C is diagnostic only)
        single_br_algo = "\n".join([
            "diff --git a/pkg/solver.py b/pkg/solver.py",
            "--- a/pkg/solver.py",
            "+++ b/pkg/solver.py",
            "@@ -10,2 +10,16 @@ def solve_matrix(a, b):",
            "+    if a.ndim == 1:",
            "+        lhs = reshape_1d(a)",
            "+    elif a.ndim > 2:",
            "+        lhs = broadcast_batch(a)",
            "+    else:",
            "+        lhs = a",
            "+    inner = lhs.shape[-1]",
            "+    target = compute_target(lhs, b)",
            "+    return finalize_prod(lhs, b, target, inner)",
            "diff --git a/pkg/shapes.py b/pkg/shapes.py",
            "--- a/pkg/shapes.py",
            "+++ b/pkg/shapes.py",
            "@@ -10,2 +10,8 @@ def compute_target(lhs, rhs):",
            "+    base_shape = lhs.shape[:-1]",
            "+    tail_shape = rhs.shape[-1:]",
            "+    merged = base_shape + tail_shape",
            "+    return tuple(merged)",
            "diff --git a/pkg/ops.py b/pkg/ops.py",
            "--- a/pkg/ops.py",
            "+++ b/pkg/ops.py",
            "@@ -10,2 +10,8 @@ def finalize_prod(lhs, rhs, target, inner):",
            "+    raw = multiply_blocks(lhs, rhs)",
            "+    aligned = align_axes(raw, target)",
            "+    scaled = normalize_inner(aligned, inner)",
            "+    return scaled",
        ])
        as2_algo = analyze_anti_symmetry_v2(single_br_algo)
        self.assertFalse(as2_algo["joint_hit"])
        self.assertTrue(as2_algo["c_lt2_branch_diag"])

    def test_checklist_lint_avoids_domain_false_positives_while_blocking_menus(self):
        # Natural domain prose like tortoise #2223 (disabling FK constraints) must NOT be false-positived
        clean_fk_ticket = "\n".join([
            "# 用户故障报告",
            "在多数据库迁移中明确禁用外键约束后，生成建表和删表语句时仍输出数据库外键定义，关闭外键约束并未生效。",
            "当模型字段声明不创建数据库级外键约束时，迁移生成器在跨方言建表与回滚阶段都必须省略对应外键语句。",
            "值班同事初步排查后猜测，只需在基础建表模板里跳过外键片段即可解决，请结合实际运行结果核实这一判断是否完整。",
            "请先运行仓库根目录的 python reproduce_issue.py 完成最小修复，再沿调用链核查同类路径。",
            "请保留 reproduce_issue.py 原样，不要修改仓库既有测试目录。",
        ])
        self.assertEqual(ticket_errors(clean_fk_ticket), [])

        # A single natural "此外" in prose is allowed, while >=2 enumeration connectors trigger checklist
        one_extra = "# 用户故障报告\n迁移执行时漏掉外键列，此外回滚顺序也有偏差。"
        self.assertEqual(ticket_errors(one_extra), [])
        two_extra = "# 用户故障报告\n迁移执行时漏掉外键列，此外回滚顺序出错，另外索引定义丢失。"
        self.assertIn("checklist", ticket_errors(two_extra))

        # Explicit numbered/bulleted lists, switch/config keywords, and toggle matrices MUST still be blocked
        for bad in (
            "# 用户故障报告\n1. 修复建表逻辑\n2. 修复删表逻辑",
            "# 用户故障报告\n一、修复建表逻辑\n二、修复删表逻辑",
            "# 用户故障报告\n- 修复建表逻辑",
            "# 用户故障报告\n当修改该配置项后行为异常。",
            "# 用户故障报告\n开启日志后禁用缓存并关闭校验，系统返回错误结果。",
            "# 用户故障报告\n禁用约束、禁用索引、禁用校验并禁用回滚时均异常。",
        ):
            self.assertIn("checklist", ticket_errors(bad), bad)

    def test_blind_repro_traceback_signatures_reads_only_base_sha(self):
        from stage2_package_and_calibrate import _collect_blind_repro_traceback_signatures

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "demo_repo"
            (repo / "pkg").mkdir(parents=True)
            (repo / "pkg" / "__init__.py").write_text("from .editor import SchemaEditor\n", encoding="utf-8")
            (repo / "pkg" / "editor.py").write_text(
                "class SchemaEditor:\n"
                "    def __init__(self, dialect: str = 'sqlite') -> None:\n"
                "        self.dialect = dialect\n\n"
                "    async def alter_field(self, model, field_name: str) -> str:\n"
                "        return model._meta.fields_map[field_name]\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True)
            base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            # Commit a golden fix with a secret marker that must NEVER be seen by the blind helper
            (repo / "pkg" / "editor.py").write_text(
                "class SchemaEditor:\n"
                "    GOLDEN_ONLY_SECRET = 'MUST_NOT_LEAK'\n"
                "    async def alter_field(self, model, field_name: str) -> str:\n"
                "        return str(field_name)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "golden"], check=True)

            repro_py = "from pkg import SchemaEditor\ned = SchemaEditor()\n"
            tb = (
                'Traceback (most recent call last):\n'
                '  File "/workspace/repo/pkg/editor.py", line 6, in alter_field\n'
                '    return model._meta.fields_map[field_name]\n'
                'KeyError: <Field object>\n'
            )
            hints = _collect_blind_repro_traceback_signatures(repo, base_sha, repro_py, tb)
            self.assertIn("pkg/editor.py", hints)
            blob = "\n".join(hints.values())
            self.assertIn("async def alter_field(self, model, field_name: str) -> str:", blob)
            self.assertIn("fields_map[field_name]", blob)
            self.assertNotIn("GOLDEN_ONLY_SECRET", blob)
            self.assertNotIn("MUST_NOT_LEAK", blob)


if __name__ == '__main__':
    unittest.main()
