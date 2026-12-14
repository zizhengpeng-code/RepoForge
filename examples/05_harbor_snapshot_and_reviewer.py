#!/usr/bin/env python3
"""Recipe 5: Local Workspace Snapshot Replay -> Reviewer Mill -> Official Harbor Task Export.

Runs completely offline in <1 second with zero Docker or API key required:
    python examples/05_harbor_snapshot_and_reviewer.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cs_auto_pipeline"))

from harbor_export import export_task_to_harbor
from reviewer_mill import review_task_and_rollouts
from snapshot_replay import capture_workspace_snapshot


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        repo = tmp / "sample_repo"
        (repo / "src" / "calc").mkdir(parents=True)
        (repo / "tests").mkdir(parents=True)
        (repo / "pyproject.toml").write_text('[project]\nname = "calc"\n[tool.pytest.ini_options]\npythonpath = ["src"]\n', encoding="utf-8")
        (repo / "src" / "calc" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "src" / "calc" / "stats.py").write_text("def mean(xs):\n    return sum(xs) / len(xs)\n", encoding="utf-8")
        (repo / "tests" / "test_stats.py").write_text("from calc.stats import mean\ndef test_mean():\n    assert mean([2, 4]) == 3\n", encoding="utf-8")

        def _git(*args: str) -> None:
            subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        _git("init", "-q")
        _git("config", "user.email", "dev@example.com")
        _git("config", "user.name", "Dev")
        _git("add", ".")
        _git("commit", "-qm", "initial")

        # Simulate a local fix in working tree (no GitHub PR required!)
        (repo / "src" / "calc" / "stats.py").write_text(
            "def mean(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n",
            encoding="utf-8",
        )
        (repo / "tests" / "test_stats.py").write_text(
            "from calc.stats import mean\n\ndef test_mean():\n    assert mean([2, 4]) == 3\n\n"
            "def test_empty_mean():\n    assert mean([]) == 0.0\n",
            encoding="utf-8",
        )

        # 1. Capture working-tree snapshot into a replayable RepoForge task
        snap = capture_workspace_snapshot(
            repo,
            tmp / "snapshots",
            task_id="SNAP-DEMO-01",
            base_ref="HEAD",
            query_text="Computing the average of an empty sequence currently crashes; return 0.0 while keeping non-empty averages unchanged.",
        )

        # 2. Run Oracle-Free Adversarial Reviewer Mill (4-state controller)
        review = review_task_and_rollouts(Path(snap["task_dir"]))

        # 3. Export to official Harbor Task format with randomized container path
        harbor = export_task_to_harbor(
            Path(snap["task_dir"]),
            tmp / "harbor_out",
            randomize_workspace_dir=True,
        )
        print(json.dumps({
            "snapshot": {"task_id": snap["task_id"], "issue_source": snap["issue_source"], "suite_source": snap["suite_source"]},
            "reviewer_mill": {"mill_state": review["mill_state"], "mill_verdict": review["mill_verdict"], "promote_to_rl_pool": review["promote_to_rl_pool"]},
            "harbor_export": {"workspace_dir": harbor["workspace_dir"], "files": sorted(p.relative_to(Path(harbor["harbor_dir"])).as_posix() for p in Path(harbor["harbor_dir"]).rglob("*") if p.is_file())},
        }, indent=2))


if __name__ == "__main__":
    main()
