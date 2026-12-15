"""显式运行的断网 Docker 回归测试，使用已安装的 RepoToTask 兼容镜像。"""
from __future__ import annotations

from unittest import mock
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from _container_runner import WarmDockerPool
from config import BASE_RUNNER_IMAGE, DOCKER_PLATFORM
from harbor_export import export_task_to_harbor
from reviewer_mill import review_task_and_rollouts
from rules_registry import DOCKER_SECURITY_FLAGS
from snapshot_replay import capture_workspace_snapshot


class DockerVerificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        repo = self.root / "calc"
        repo.mkdir()
        src, test = repo / "calc.py", repo / "test_calc.py"
        src.write_text("def mean(xs):\n    return sum(xs) / len(xs)\n", encoding="utf-8")
        normal = "from calc import mean\n\ndef test_normal():\n    assert mean([2, 4]) == 3\n"
        test.write_text(normal, encoding="utf-8")

        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True)

        git("init", "-q")
        git("add", ".")
        git("-c", "user.name=Tester", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")

        def patch(body):
            src.write_text("def mean(xs):\n    " + body + "\n", encoding="utf-8")
            return git("diff", "HEAD", "--", "calc.py")

        self.traps = [patch(f"return {i}") for i in range(3)]
        self.alt = patch("if len(xs) == 0:\n        return 0.0\n    return sum(xs) / len(xs)")
        self.gold = patch("return sum(xs) / len(xs) if xs else 0.0")
        self.weak = normal + "\ndef test_more():\n    assert mean([1, 2, 3]) == 2\n"
        self.good = normal + "\ndef test_more():\n    assert mean([]) == 0.0\n"
        test.write_text(self.good, encoding="utf-8")
        snap = capture_workspace_snapshot(
            repo, self.root / "tasks", task_id="MEAN", runner_image=BASE_RUNNER_IMAGE,
            query_text="Return zero for empty sequences while preserving all non-empty averages.",
        )
        self.task = Path(snap["task_dir"])
        self.suite = self.task / "tests" / "test_suite.py"
        self.base = self.task / "workspace" / "repo"
        for name, patches in (("alternatives", [self.alt]), ("traps", self.traps)):
            (self.task / name).mkdir()
            for i, diff in enumerate(patches):
                (self.task / name / f"{i}.patch").write_text(diff, encoding="utf-8")

    def test_workspace_is_fresh_when_slot_is_reused(self):
        suite = self.good + """
from pathlib import Path

def test_first_run():
    cache = Path.cwd() / 'mean.cache'
    assert not cache.exists()
    cache.write_text('cached', encoding='utf-8')
"""
        self.suite.write_text(suite, encoding="utf-8")
        for mode in ("warm-fork", "cold"):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, {"REPOTOTASK_DOCKER_ISOLATION": mode}):
                report = review_task_and_rollouts(self.task, run_mechanical_gate=True)
                self.assertTrue(report["promote_to_rl_pool"], report["mechanical_gate"])

    def test_skips_do_not_pass_either_runner(self):
        for mode in ("warm-fork", "cold"):
            with self.subTest(mode=mode), WarmDockerPool(BASE_RUNNER_IMAGE, self.base, isolation=mode, pull_never=True) as pool:
                suite = self.good + "\nimport pytest\n@pytest.mark.skip(reason='optional')\ndef test_optional():\n    assert mean([0]) == 0\n"
                result = pool.evaluate_patches(suite, {"golden": self.gold})["golden"]
                self.assertFalse(result["passed"], result)
                self.assertEqual(result["tests"]["test_optional"], "SKIP")
                self.assertEqual((result["passed_count"], result["total_count"]), (2, 3))
                if mode == "warm-fork":
                    self.assertIsNotNone(pool._proc, "热模式测试不能隐式退回冷模式")

    def test_weak_suite_cannot_be_exported(self):
        self.suite.write_text(self.weak, encoding="utf-8")
        report = review_task_and_rollouts(self.task, run_mechanical_gate=True)
        self.assertFalse(report["promote_to_rl_pool"])
        with self.assertRaises(PermissionError):
            export_task_to_harbor(self.task, self.root / "out")

    def test_review_and_exported_grader_agree(self):
        report = review_task_and_rollouts(self.task, run_mechanical_gate=True)
        self.assertTrue(report["promote_to_rl_pool"], report)
        out = export_task_to_harbor(self.task, self.root / "out")
        # 直接运行导出的脚本，使用独立容器工作区。
        command = [
            "docker", "run", "--rm", "--platform", DOCKER_PLATFORM, "--pull=never", *DOCKER_SECURITY_FLAGS,
            "--tmpfs", "/workspace/repo:rw,mode=1777", "--workdir", "/workspace/repo",
            "-v", f"{out['harbor_dir']}:/case:ro", "--entrypoint", "/bin/bash", BASE_RUNNER_IMAGE, "-ec",
            """cp -R /case/environment/workspace/repo/. /workspace/repo/
export HARBOR_VERIFIER_LOG_DIR=/tmp/verifier
for step in base fixed; do
    if [ "$step" = fixed ]; then bash /case/solution/solve.sh; fi
    bash /case/tests/test.sh || true
    cat /tmp/verifier/reward.txt
done""",
        ]
        scores = subprocess.check_output(command, text=True, timeout=90).splitlines()
        self.assertEqual(scores, ["0", "1"])


if __name__ == "__main__":
    unittest.main()
