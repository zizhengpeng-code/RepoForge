"""Thin compatibility shim delegating isolated AST pytest batches to `_container_runner`."""
from __future__ import annotations

from typing import Any

from _container_runner import run_ast_batch


def batch(
    task: dict[str, Any],
    suites: dict[str, str],
    patches: dict[str, str],
    per_run_timeout: int = 120,
    per_test_timeout: int = 15,
) -> dict[str, Any]:
    """Run an isolated AST-mutant pytest batch (delegated to `_container_runner.run_ast_batch`)."""
    return run_ast_batch(task, suites, patches, per_run_timeout=per_run_timeout, per_test_timeout=per_test_timeout)
