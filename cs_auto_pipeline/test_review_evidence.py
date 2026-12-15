"""离线验证审核状态、实际执行证据与导出的一致性。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import formal_verify
from harbor_export import export_run_to_harbor, export_task_to_harbor
from reviewer_mill import review_task_and_rollouts
from test_v221_harbor_snapshot import _make_minimal_task


def evaluate(_task, _suite, patches):
    rows = {}
    for key in patches:
        ok = key.startswith(("golden_", "alt:"))
        rows[key] = {"applied": True, "rc": 0 if ok else 1, "passed": ok,
                     "tests": {"test_ok": "PASS" if ok else "FAIL"}}
    return rows


class ReviewEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = self.root / "tasks" / "mean"
        self.out = self.root / "harbor"
        _make_minimal_task(self.task, instruction="Preserve the original order when ignoring missing list entries.")
        for subfolder in ("traps", "alternatives"):
            (self.task / subfolder).mkdir()
            (self.task / subfolder / "one.patch").write_text(subfolder, encoding="utf-8")

    def review(self, fn=evaluate):
        return review_task_and_rollouts(self.task, run_mechanical_gate=True, mechanical_eval_fn=fn)

    def test_static_review_is_not_approval(self):
        for reviewed in (False, True):
            if reviewed:
                rep = review_task_and_rollouts(self.task)
                self.assertEqual(rep["mill_state"], "pending")
                self.assertFalse(rep["promote_to_rl_pool"])
            with self.assertRaises(PermissionError):
                export_task_to_harbor(self.task, self.out)
        self.assertFalse(self.out.exists())
        idx = export_run_to_harbor(self.root, self.out)
        self.assertEqual((idx["exported_count"], idx["skipped_count"]), (0, 1))

    def test_report_cannot_be_reused_for_changed_inputs(self):
        self.assertTrue(self.review()["promote_to_rl_pool"])
        export_task_to_harbor(self.task, self.out)
        for name in ("instruction.md", "solution/golden.patch", "tests/test_suite.py",
                     "alternatives/one.patch", "traps/one.patch", "workspace/repo/src/app.py"):
            with self.subTest(name=name):
                path = self.task / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaises(PermissionError):
                    export_task_to_harbor(self.task, self.out)
                path.write_bytes(original)
        (self.task / "review_report.json").write_text("{", encoding="utf-8")
        with self.assertRaises(PermissionError):
            export_task_to_harbor(self.task, self.out)

    def test_evolved_suite_and_frozen_suite_need_separate_approval(self):
        self.review()
        co = self.task / "coevolution"
        co.mkdir()
        ev = co / "new.py"
        ev.write_text("def test_new(): assert 2 + 2 == 4\n", encoding="utf-8")
        (co / "coevolution_summary.json").write_text(json.dumps({"evolved_suite_path": str(ev)}), encoding="utf-8")
        with self.assertRaises(PermissionError):
            export_task_to_harbor(self.task, self.out)
        self.assertEqual(export_task_to_harbor(self.task, self.out, use_evolved=False)["verifier_origin"], "stage2_frozen")
        seen = []
        def capture(task, suite, patches):
            seen.append(suite)
            return evaluate(task, suite, patches)
        self.review(capture)
        self.assertEqual(seen, [ev.read_text(encoding="utf-8")])
        self.assertEqual(export_task_to_harbor(self.task, self.out)["verifier_origin"], "stage4_evolved")
        with self.assertRaises(PermissionError):
            export_task_to_harbor(self.task, self.out, use_evolved=False)

    def test_missing_or_duplicate_proof_does_not_qualify(self):
        alt = self.task / "alternatives" / "one.patch"
        alt.unlink()
        self.assertFalse(self.review()["promote_to_rl_pool"])
        alt.write_bytes((self.task / "solution" / "golden.patch").read_bytes())
        self.assertFalse(self.review()["promote_to_rl_pool"])
        alt.write_text("other", encoding="utf-8")
        (self.task / "traps" / "one.patch").unlink()
        self.assertFalse(self.review()["promote_to_rl_pool"])

    def test_skipped_or_unapplied_traps_are_not_caught_bugs(self):
        for bad in (None, {"applied": False}, {"rc": 124}, {"tests": {"test_ok": "SKIP"}},
                    {"tests": {"test_ok": "ERROR"}}, {"tests": {}}):
            def incomplete(task, suite, patches):
                rows = evaluate(task, suite, patches)
                if bad is None:
                    del rows["trap:one"]
                else:
                    rows["trap:one"].update(bad)
                return rows
            with self.subTest(bad=bad):
                self.assertFalse(self.review(incomplete)["promote_to_rl_pool"])

    def test_failed_rerun_invalidates_old_approval(self):
        self.review()
        with self.assertRaises(RuntimeError):
            self.review(mock.Mock(side_effect=RuntimeError("runner failed")))
        with self.assertRaises(PermissionError):
            export_task_to_harbor(self.task, self.out)

    def test_solver_checks_are_skipped_without_z3(self):
        with mock.patch.object(formal_verify, "HAS_Z3", False):
            ok, summary, rows = formal_verify.run_all_formal_checks()
        self.assertTrue(ok, summary)
        self.assertEqual({r["id"] for r in rows if r["status"] == "SKIPPED"}, {"I1a", "I11", "I10a", "I13"})
        self.assertTrue(all(r["passed"] is None for r in rows if r["status"] == "SKIPPED"))
        self.assertIn("4 skipped", summary)
