"""Regression tests for v2.2.1 Docker, Harbor export, Snapshot replay, and De-identification fixes."""
from __future__ import annotations

import ast
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from harbor_export import (
    _render_harbor_dockerfile,
    _render_harbor_instruction,
    _render_test_sh,
    _resolve_best_suite,
    export_dpo_preference_jsonl,
    export_task_to_harbor,
)
from snapshot_replay import (
    _build_default_instruction,
    _extract_git_archive_to,
    capture_workspace_snapshot,
)
from strict_contract import deidentify_issue_text, has_code_identifiers


def _make_minimal_task(task_dir: Path, *, instruction: str = "Fix bug cleanly.\n") -> None:
    (task_dir / "workspace" / "repo" / "src").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "workspace" / "repo" / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text(instruction, encoding="utf-8")
    (task_dir / "reproduce_issue.py").write_text("assert False\r\n", encoding="utf-8")
    (task_dir / "solution" / "golden.patch").write_text(
        "diff --git a/src/app.py b/src/app.py\r\n--- a/src/app.py\r\n+++ b/src/app.py\r\n@@ -1 +1 @@\r\n-X = 1\r\n+X = 2\r\n",
        encoding="utf-8",
    )
    (task_dir / "tests" / "test_suite.py").write_text("def test_ok():\r\n    assert 1 == 1\r\n", encoding="utf-8")
    (task_dir / "version_manifest.json").write_text(
        json.dumps({
            "task_id": task_dir.name,
            "runner_image": "repototask-base:v1",
            "source_repository": "https://github.com/demo/app",
            "commit_sha": "deadbeef1234",
            "baseline_commit": "000011112222",
            "pythonpath_rel": ["src", "."],
            "bucket": "code_sense_medium",
            "issue_source": "workspace_snapshot",
        }),
        encoding="utf-8",
    )


def _extract_test_sh_python_block(test_sh_text: str) -> str:
    m = re.search(r"<<'PYEOF'\n([\s\S]*?)\nPYEOF", test_sh_text)
    if not m:
        raise AssertionError("PYEOF python block not found in test.sh")
    return m.group(1)


class HarborAndSnapshotV221Tests(unittest.TestCase):
    def test_extract_git_archive_blocks_sibling_prefix_and_windows_traversals(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dest = root / "repo"
            sibling_evil = Path(f"{dest.resolve()}_evil")

            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:") as tf:
                def _add_file(name: str, data: bytes) -> None:
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))

                _add_file("src/safe.py", b"OK = 1\n")
                _add_file(f"{dest.resolve()}_evil/pwned.txt", b"EVIL_SIBLING\n")
                _add_file("C:drive_rel.txt", b"EVIL_DRIVE_REL\n")
                _add_file("sub/foo:ads.txt", b"EVIL_NTFS_ADS\n")
                _add_file("C:\\Windows\\evil.txt", b"EVIL_DRIVE_ABS\n")
                _add_file("\\unc_or_root\\evil.txt", b"EVIL_BACKSLASH\n")
                _add_file("/etc/evil.txt", b"EVIL_POSIX_ABS\n")
                _add_file("../escape.txt", b"EVIL_DOTDOT\n")
                _add_file("sub/../../escape2.txt", b"EVIL_NESTED_DOTDOT\n")
                sym = tarfile.TarInfo(name="link_out")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "../outside"
                tf.addfile(sym)
                lnk = tarfile.TarInfo(name="hard_out")
                lnk.type = tarfile.LNKTYPE
                lnk.linkname = "src/safe.py"
                tf.addfile(lnk)

            raw_tar = buf.getvalue()
            with mock.patch("snapshot_replay._git_bytes", return_value=raw_tar):
                _extract_git_archive_to(root, "HEAD", dest)

            self.assertTrue((dest / "src" / "safe.py").is_file())
            self.assertEqual((dest / "src" / "safe.py").read_text(encoding="utf-8"), "OK = 1\n")
            self.assertFalse(sibling_evil.exists())
            self.assertFalse((root / "escape.txt").exists())
            self.assertFalse((root / "escape2.txt").exists())
            self.assertFalse((dest / "link_out").exists())
            self.assertFalse((dest / "hard_out").exists())
            extracted_files = sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())
            self.assertEqual(extracted_files, ["src/safe.py"])

    def test_dockerfiles_have_patch_workspace_and_logs_permissions_with_lf(self):
        base_df = PIPELINE_DIR / "Dockerfile.base"
        self.assertTrue(base_df.is_file(), f"Bundled Dockerfile.base missing at {base_df}")

        def _check_df(df: Path) -> None:
            raw = df.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {df}")
            txt = raw.decode("utf-8")
            self.assertIn("patch", txt)
            self.assertIn("pytest-timeout", txt)
            self.assertIn("--default-timeout=120", txt)
            self.assertIn("--retries 5", txt)
            self.assertIn("/workspace/repo", txt)
            self.assertIn("/logs/verifier", txt)
            self.assertIn("chown -R runner:runner /workspace /logs", txt)
            self.assertIn("chmod 1777 /logs /logs/verifier", txt)
            self.assertLess(txt.index("chown -R runner:runner"), txt.index("USER runner"))

        _check_df(base_df)

        root_df = REPO_ROOT / "Dockerfile"
        if not root_df.is_file():
            self.skipTest("Repo-root Dockerfile not present in non-editable wheel install")
        _check_df(root_df)

        # Non-comment build instructions must stay in lockstep
        root_instr = [ln for ln in root_df.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        base_instr = [ln for ln in base_df.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        self.assertEqual(root_instr, base_instr)

    def test_harbor_dockerfile_ownership_and_lf_line_endings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tdir = root / "T-HARBOR-LF"
            _make_minimal_task(
                tdir,
                instruction="Run `/workspace/repo/reproduce_issue.py` inside /workspace/repo (not /workspace/repo_other).\r\n",
            )
            out_dir = root / "harbor_out"
            res = export_task_to_harbor(tdir, out_dir, randomize_workspace_dir=True, reward_mode="fractional", preview=True)
            hdir = Path(res["harbor_dir"])
            ws_dir = res["workspace_dir"]
            self.assertTrue(ws_dir.startswith("/workspace/ws_"))

            # Verify every generated text file is strict LF (zero CR bytes)
            for rel in (
                "instruction.md",
                "task.preview.toml",
                "environment/Dockerfile",
                "environment/reproduce_issue.py",
                "solution/golden.patch",
                "solution/solve.sh",
                "tests/test_suite.py",
                "tests/test.sh",
            ):
                data = (hdir / rel).read_bytes()
                self.assertNotIn(b"\r", data, f"CR byte leaked into {rel}")

            # Verify Dockerfile creates & chowns WORKDIR and /logs/verifier as root before WORKDIR & USER runner
            df_txt = (hdir / "environment" / "Dockerfile").read_text(encoding="utf-8")
            self.assertIn("USER root", df_txt)
            self.assertIn(f"mkdir -p /workspace {ws_dir} /logs/verifier", df_txt)
            self.assertIn(f"chown -R runner:runner /workspace {ws_dir} /logs", df_txt)
            self.assertIn("chmod 1777 /logs /logs/verifier", df_txt)
            self.assertLess(df_txt.index("chown -R runner:runner"), df_txt.index(f"WORKDIR {ws_dir}"))
            self.assertLess(df_txt.index(f"COPY --chown=runner:runner workspace/repo {ws_dir}"), df_txt.index("USER runner"))

            # Verify instruction.md rewrites /workspace/repo -> randomized ws_dir without corrupting /workspace/repo_other
            instr_txt = (hdir / "instruction.md").read_text(encoding="utf-8")
            self.assertIn(f"{ws_dir}/reproduce_issue.py", instr_txt)
            self.assertIn(f"inside {ws_dir} (not /workspace/repo_other)", instr_txt)
            self.assertNotIn("/workspace/repo/", instr_txt)

            # Verify solve.sh uses --no-backup-if-mismatch on patch fallback
            solve_txt = (hdir / "solution" / "solve.sh").read_text(encoding="utf-8")
            self.assertIn("--no-backup-if-mismatch", solve_txt)

    def test_harbor_test_sh_hardening_and_fractional_nonzero_rc_cap(self):
        manifest = {"task_id": "T-SCORE", "runner_image": "repototask-base:v1", "pythonpath_rel": ["src"]}
        test_sh = _render_test_sh(manifest, reward_mode="fractional", per_test_timeout=7, verifier_timeout_sec=120)
        self.assertIn('rm -f "$JUNIT_XML" "$LOG_DIR/reward.txt" "$LOG_DIR/reward.json"', test_sh)
        self.assertIn("-o addopts=", test_sh)
        self.assertIn("-p no:cacheprovider", test_sh)
        self.assertIn("timeout -k 5", test_sh)
        self.assertIn('export PER_TEST_TIMEOUT="${PER_TEST_TIMEOUT:-7}"', test_sh)
        self.assertIn('SUITE_TIMEOUT="${HARBOR_SUITE_TIMEOUT:-120}"', test_sh)
        self.assertIn("pytest_timeout", test_sh)
        self.assertIn("_rf_timeout_plugin.py", test_sh)
        self.assertIn("signal.SIGALRM", test_sh)

        # Short verifier_timeout_sec must NOT be silently inflated to 15s
        short_sh = _render_test_sh(manifest, reward_mode="binary", per_test_timeout=15, verifier_timeout_sec=3)
        self.assertIn('SUITE_TIMEOUT="${HARBOR_SUITE_TIMEOUT:-3}"', short_sh)
        self.assertIn('export PER_TEST_TIMEOUT="${PER_TEST_TIMEOUT:-3}"', short_sh)

        py_block = _extract_test_sh_python_block(test_sh)
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            xml_all_pass = log_dir / "all_pass.xml"
            xml_all_pass.write_text(
                '<testsuite><testcase name="t1"/><testcase name="t2"/></testsuite>',
                encoding="utf-8",
            )
            xml_partial = log_dir / "partial.xml"
            xml_partial.write_text(
                '<testsuite><testcase name="t1"/><testcase name="t2"><failure/></testcase>'
                '<testcase name="t3"><error/></testcase><testcase name="t4"><skipped/></testcase></testsuite>',
                encoding="utf-8",
            )

            def _eval_block(*, mode: str, rc: int, xml_p: Path) -> tuple[str, dict]:
                env = dict(os.environ)
                env.update({
                    "REWARD_MODE": mode,
                    "PYTEST_RC": str(rc),
                    "JUNIT_XML": str(xml_p),
                    "LOG_DIR": str(log_dir),
                    "PER_TEST_TIMEOUT": "7",
                })
                subprocess.run([sys.executable, "-c", py_block], env=env, check=True)
                rtxt = (log_dir / "reward.txt").read_text(encoding="utf-8").strip()
                rjson = json.loads((log_dir / "reward.json").read_text(encoding="utf-8"))
                return rtxt, rjson

            # Fractional with PYTEST_RC != 0 and 2/2 passed XML MUST NEVER write 1.0
            rtxt, rjson = _eval_block(mode="fractional", rc=2, xml_p=xml_all_pass)
            self.assertEqual(rtxt, "0.9999")
            self.assertLess(rjson["reward"], 1.0)
            self.assertFalse(rjson["all_passed"])
            self.assertEqual(rjson["per_test_timeout"], 7)

            # Fractional with timeout (rc=124) and missing XML -> 0.0 and timed_out=True
            rtxt, rjson = _eval_block(mode="fractional", rc=124, xml_p=log_dir / "missing.xml")
            self.assertEqual(rtxt, "0.0")
            self.assertTrue(rjson["timed_out"])
            self.assertFalse(rjson["all_passed"])

            # Fractional normal partial pass (1/4)
            rtxt, rjson = _eval_block(mode="fractional", rc=1, xml_p=xml_partial)
            self.assertEqual(rtxt, "0.25")
            self.assertFalse(rjson["all_passed"])

            # Fractional clean full pass (rc=0, 2/2) -> 1.0
            rtxt, rjson = _eval_block(mode="fractional", rc=0, xml_p=xml_all_pass)
            self.assertEqual(rtxt, "1.0")
            self.assertTrue(rjson["all_passed"])

            # Binary mode with rc=2 and 2/2 passed XML -> 0
            rtxt, rjson = _eval_block(mode="binary", rc=2, xml_p=xml_all_pass)
            self.assertEqual(rtxt, "0")
            self.assertFalse(rjson["all_passed"])

            # Per-test timeout failure in XML sets timed_out=True
            xml_per_test_to = log_dir / "per_test_timeout.xml"
            xml_per_test_to.write_text(
                '<testsuite><testcase name="test_hang"><failure message="TimeoutError: per-test timeout (3s) exceeded"/></testcase></testsuite>',
                encoding="utf-8",
            )
            rtxt, rjson = _eval_block(mode="fractional", rc=1, xml_p=xml_per_test_to)
            self.assertEqual(rtxt, "0.0")
            self.assertTrue(rjson["timed_out"])
            self.assertFalse(rjson["all_passed"])

    def test_task_id_path_traversal_rejected_before_rmtree(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            out_dir.mkdir()
            innocent_sibling = root / "innocent_sibling"
            innocent_sibling.mkdir()
            sentinel = innocent_sibling / "keep.txt"
            sentinel.write_text("DO_NOT_DELETE\n", encoding="utf-8")

            bad_ids = ["", ".", "..", "../innocent_sibling", "a/b", "a\\b", "C:evil", "foo:ads"]

            # 1. Harbor export must reject unsafe manifest task_id without touching sibling dir
            for bad_id in bad_ids:
                tdir = root / "valid_src_task"
                _make_minimal_task(tdir)
                man_p = tdir / "version_manifest.json"
                man = json.loads(man_p.read_text(encoding="utf-8"))
                man["task_id"] = bad_id
                man_p.write_text(json.dumps(man), encoding="utf-8")
                with self.assertRaises(Exception, msg=f"Harbor should reject task_id={bad_id!r}"):
                    export_task_to_harbor(tdir, out_dir)
                self.assertTrue(sentinel.is_file(), f"Sibling sentinel deleted for bad_id={bad_id!r}")

            # 2. Snapshot replay must reject unsafe task_id without touching sibling dir
            repo = root / "git_proj"
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "a.py").write_text("X = 1\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "t@local"], cwd=str(repo), check=True)
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=str(repo), check=True)
            (repo / "src" / "a.py").write_text("X = 2\n", encoding="utf-8")
            for bad_id in bad_ids:
                if bad_id == "":
                    continue  # empty task_id falls back to auto SNAP-<repo>-<sha>
                with self.assertRaises(ValueError, msg=f"Snapshot should reject task_id={bad_id!r}"):
                    capture_workspace_snapshot(repo, out_dir, task_id=bad_id, base_ref="HEAD", fix_ref=None, query_text="Fix X.")
                self.assertTrue(sentinel.is_file(), f"Sibling sentinel deleted by snapshot for bad_id={bad_id!r}")

            # 3. Normal snapshot records version 3.0.0-snapshot
            ok_snap = capture_workspace_snapshot(repo, out_dir, task_id="SAFE-SNAP-01", base_ref="HEAD", fix_ref=None, query_text="Fix X.")
            ok_man = json.loads((Path(ok_snap["task_dir"]) / "version_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_man["version"], "3.0.0-snapshot")

    def test_resolve_best_suite_cross_os_and_flat_coevolution_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Case 1: Windows backslash nested round path relocated to current host
            t1 = root / "T-WIN-NESTED"
            _make_minimal_task(t1)
            nested_ev = t1 / "coevolution" / "round_2" / "test_suite_evolved.py"
            nested_ev.parent.mkdir(parents=True)
            nested_ev.write_text("def test_ev_nested():\n    assert True\n", encoding="utf-8")
            (t1 / "coevolution" / "coevolution_summary.json").write_text(
                json.dumps({
                    "rolled_back": False,
                    "evolved_suite_path": r"C:\foreign_host\runs\T-WIN-NESTED\coevolution\round_2\test_suite_evolved.py",
                }),
                encoding="utf-8",
            )
            p1, orig1 = _resolve_best_suite(t1, use_evolved=True)
            self.assertEqual(orig1, "stage4_evolved")
            self.assertEqual(p1.resolve(), nested_ev.resolve())

            # Case 2: Foreign flat coevolution/ path relocated cleanly
            t2 = root / "T-FLAT"
            _make_minimal_task(t2)
            flat_ev = t2 / "coevolution" / "test_suite_evolved.py"
            flat_ev.parent.mkdir(parents=True)
            flat_ev.write_text("def test_ev_flat():\n    assert True\n", encoding="utf-8")
            (t2 / "coevolution" / "coevolution_summary.json").write_text(
                json.dumps({
                    "rolled_back": False,
                    "evolved_suite_path": "/other_host/T-FLAT/coevolution/test_suite_evolved.py",
                }),
                encoding="utf-8",
            )
            p2, orig2 = _resolve_best_suite(t2, use_evolved=True)
            self.assertEqual(orig2, "stage4_evolved")
            self.assertEqual(p2.resolve(), flat_ev.resolve())

            # Case 3: Flat coevolution suite relocated into tests/
            t3 = root / "T-IN-TESTS"
            _make_minimal_task(t3)
            in_tests_ev = t3 / "tests" / "test_suite_evolved.py"
            in_tests_ev.write_text("def test_ev_in_tests():\n    assert True\n", encoding="utf-8")
            (t3 / "coevolution").mkdir(parents=True)
            (t3 / "coevolution" / "coevolution_summary.json").write_text(
                json.dumps({
                    "rolled_back": False,
                    "evolved_suite_path": r"D:\build\coevolution\test_suite_evolved.py",
                }),
                encoding="utf-8",
            )
            p3, orig3 = _resolve_best_suite(t3, use_evolved=True)
            self.assertEqual(orig3, "stage4_evolved")
            self.assertEqual(p3.resolve(), in_tests_ev.resolve())

            # Case 4: Rolled-back coevolution falls back to stage2_frozen
            (t3 / "coevolution" / "coevolution_summary.json").write_text(
                json.dumps({"rolled_back": True, "evolved_suite_path": str(in_tests_ev)}),
                encoding="utf-8",
            )
            p4, orig4 = _resolve_best_suite(t3, use_evolved=True)
            self.assertEqual(orig4, "stage2_frozen")
            self.assertEqual(p4.resolve(), (t3 / "tests" / "test_suite.py").resolve())

    def test_export_dpo_preference_jsonl_skips_malformed_and_avoids_id_collision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hn = root / "hard_negatives.jsonl"
            lines = [
                "",
                "{MALFORMED JSON",
                "[1, 2, 3]",
                '"just a string"',
                "42",
                json.dumps({"pair_id": "pair_1", "instruction": "Q", "chosen_patch": "+a", "rejected_patch": "+a"}),  # identical skipped, must not poison pair_1
                json.dumps({"pair_id": "pair_1", "instruction": "Q1", "chosen_patch": "+good1", "rejected_patch": "+bad1"}),
                json.dumps({"pair_id": "pair_1", "instruction": "Qdup", "chosen_patch": "+g", "rejected_patch": "+b"}),  # dup skipped
                json.dumps({"instruction": "Q2", "chosen_patch": "+good2", "rejected_patch": "+bad2"}),  # auto -> pair_0
                json.dumps({"instruction": "Q3", "chosen_patch": "+good3", "rejected_patch": "+bad3"}),  # must NOT collide with pair_1 -> pair_2
            ]
            hn.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out_p = root / "dpo_out.jsonl"
            res = export_dpo_preference_jsonl(hn, out_p)
            self.assertEqual(res["pairs_written"], 3)
            self.assertNotIn(b"\r", out_p.read_bytes())
            rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            pids = [r["metadata"]["pair_id"] for r in rows]
            self.assertEqual(pids, ["pair_1", "pair_0", "pair_2"])
            self.assertEqual([r["prompt"] for r in rows], ["Q1", "Q2", "Q3"])

    def test_deidentify_strips_acronym_pascal_digit_camel_and_never_falls_back_to_raw(self):
        raw = "Requests in HTTPClientFactory and parse2FooBar fail via JSONSchemaValidator."
        self.assertTrue(has_code_identifiers(raw))
        cleaned = deidentify_issue_text(raw)
        self.assertNotIn("HTTPClientFactory", cleaned)
        self.assertNotIn("parse2FooBar", cleaned)
        self.assertNotIn("JSONSchemaValidator", cleaned)
        self.assertFalse(has_code_identifiers(cleaned))

        # Single-cap digit-camelCase like parse2Foo
        self.assertTrue(has_code_identifiers("Fix parse2Foo handling"))
        self.assertNotIn("parse2Foo", deidentify_issue_text("Fix parse2Foo handling"))

        # Identifier-only query MUST NEVER fall back to unredacted raw
        ident_only = "`src/pkg/core.py` parse_items MyParser.run_check() HTTPClientFactory"
        md, warnings = _build_default_instruction(ident_only, deidentify=True)
        self.assertIn("query_contained_code_identifiers_deidentified", warnings)
        self.assertIn("query_collapsed_to_generic_fallback", warnings)
        self.assertNotIn("src/pkg/core.py", md)
        self.assertNotIn("parse_items", md)
        self.assertNotIn("MyParser", md)
        self.assertNotIn("HTTPClientFactory", md)
        self.assertIn("Resolve the reported behavioral defect", md)

    def test_snapshot_bundles_only_py_test_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "proj"
            (repo / "src").mkdir(parents=True)
            (repo / "tests").mkdir(parents=True)
            (repo / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
            subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo), check=True)
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=str(repo), check=True)

            # Commit 1: source fix + non-Python tests/README.md + tests/data.json ONLY
            (repo / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            (repo / "tests" / "README.md").write_text("# Test Notes\nPlain prose that is invalid Python!\n", encoding="utf-8")
            (repo / "tests" / "data.json").write_text('{"x": 1}\n', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-qm", "fix with non-py test docs"], cwd=str(repo), check=True)

            snap1 = capture_workspace_snapshot(
                repo,
                root / "snaps1",
                task_id="SNAP-NONPY-01",
                base_ref="HEAD~1",
                fix_ref="HEAD",
                query_text="Addition returns wrong sign.",
            )
            self.assertEqual(snap1["suite_source"], "scaffold")
            suite1_txt = (Path(snap1["task_dir"]) / "tests" / "test_suite.py").read_text(encoding="utf-8")
            ast.parse(suite1_txt)
            self.assertNotIn("Plain prose", suite1_txt)
            self.assertNotIn('{"x": 1}', suite1_txt)

            # Commit 2: add real tests/test_calc.py alongside tests/README.md
            (repo / "tests" / "test_calc.py").write_text("def test_add():\n    assert 1 + 2 == 3\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-qm", "add real py test"], cwd=str(repo), check=True)

            snap2 = capture_workspace_snapshot(
                repo,
                root / "snaps2",
                task_id="SNAP-MIXED-02",
                base_ref="HEAD~2",
                fix_ref="HEAD",
                query_text="Addition returns wrong sign.",
            )
            self.assertEqual(snap2["suite_source"], "extracted_from_diff_tests")
            suite2_txt = (Path(snap2["task_dir"]) / "tests" / "test_suite.py").read_text(encoding="utf-8")
            ast.parse(suite2_txt)
            self.assertIn("def test_add", suite2_txt)
            self.assertNotIn("Plain prose", suite2_txt)
            self.assertNotIn('{"x": 1}', suite2_txt)


if __name__ == "__main__":
    unittest.main()
