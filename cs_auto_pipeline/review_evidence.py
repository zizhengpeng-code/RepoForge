"""将正式导出绑定到实际审核过的题包和补丁。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from config import sha256_file


def review_digest(task: Path, suite: Path) -> str:
    # 使用相对路径，允许原样搬迁整个题包。
    files = [task / name for name in ("version_manifest.json", "instruction.md",
                                      "solution/golden.patch", "reproduce_issue.py")]
    files.append(suite)
    for folder in ("traps", "alternatives"):
        files.extend((task / folder).glob("*.patch"))
    for name in ("result.json", "answer.patch"):
        files.extend((task / "model_trials").glob(f"*/{name}"))
    files.extend((task / "workspace" / "repo").rglob("*"))
    h = hashlib.sha256()
    for path in sorted(files):
        if path.is_file():
            entry = [path.relative_to(task).as_posix(), path.stat().st_mode & 0o111, sha256_file(path)]
            h.update(json.dumps(entry, ensure_ascii=True).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def gate_approved(gate: object) -> bool:
    if not isinstance(gate, dict):
        return False
    return (
        gate.get("passed") is True and gate.get("golden_all_passed") is True
        and gate.get("nop_failed") is True and gate.get("golden_repeats", 0) >= 2
        and gate.get("traps_total", 0) > 0 and gate["traps_total"] == gate.get("traps_rejected")
        and gate.get("alternatives_total", 0) > 0 and gate["alternatives_total"] == gate.get("alternatives_accepted")
        and gate.get("traps_escaped") == [] and gate.get("alternatives_rejected") == []
    )


def require_review(task: Path, task_id: str, suite: Path) -> None:
    msg = f"{task_id}: run review --run-mechanical-gate on the selected suite with traps/ and alternatives/ before export"
    try:
        report = json.loads((task / "review_report.json").read_text(encoding="utf-8"))
        valid = (
            isinstance(report, dict) and report.get("task_id") == task_id
            and report.get("mill_state") in ("clean", "usable")
            and report.get("promote_to_rl_pool") is True
            and gate_approved(report.get("mechanical_gate"))
            and report.get("review_digest") == review_digest(task, suite)
        )
    except (OSError, ValueError, TypeError) as exc:
        raise PermissionError(msg) from exc
    if not valid:
        raise PermissionError(msg)
