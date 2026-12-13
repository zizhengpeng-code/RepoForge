"""Single Source of Truth for isolated Docker container execution & PYTHONPATH normalization.

Eliminates copy-pasted `docker run` flag lists, missing `--platform` flags, and divergent
`pythonpath_rel` (str vs list[str]) handling across Stage 0/1/2/3, BranchCov, Patch-AST,
Surface Lazy Probe, and Co-Evolution Flywheel.
"""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from config import CONTAINER_PYTHON_BIN, DOCKER_PLATFORM


def normalize_pythonpath_rel(
    pp_spec: str | list[str] | tuple[str, ...] | None,
    *,
    defaults: tuple[str, ...] = ("src", "lib", "."),
) -> list[str]:
    """Normalize `pythonpath_rel` (single string or list from `RepoExecutionSpec`) into a
    deduplicated, ordered list of relative POSIX paths."""
    raw_items = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    out: list[str] = []
    for item in [*raw_items, *defaults]:
        rel = str(item or "").strip().strip("/")
        norm = "." if rel in ("", ".") else rel
        if norm not in out:
            out.append(norm)
    return out


def format_container_pythonpath(
    pp_spec: str | list[str] | tuple[str, ...] | None,
    repo_mount: str = "/workspace/repo",
) -> str:
    """Render `pythonpath_rel` (string or list) into a container-side colon-separated `PYTHONPATH`."""
    mount = repo_mount.rstrip("/")
    raw_items = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    out: list[str] = []
    for raw in raw_items:
        rel = str(raw or "").strip().strip("/")
        entry = mount if rel in ("", ".") else f"{mount}/{rel}"
        if entry not in out:
            out.append(entry)
    if mount not in out:
        out.append(mount)
    return ":".join(out)


def build_isolated_python_run_cmd(
    image: str,
    *,
    script: str,
    python_bin: str = CONTAINER_PYTHON_BIN,
    mounts: list[str] | None = None,
    name: str | None = None,
    workdir: str | None = None,
    pull_never: bool = False,
    env: dict[str, str] | None = None,
    platform: str = DOCKER_PLATFORM,
    interactive_stdin: bool = True,
) -> list[str]:
    """Build a hardened, offline, platform-pinned `docker run` command executing Python `-c <script>`."""
    cmd: list[str] = ["docker", "run", "--rm"]
    if pull_never:
        cmd.append("--pull=never")
    if platform:
        cmd += ["--platform", platform]
    if interactive_stdin:
        cmd.append("-i")
    if name:
        cmd += ["--name", name]
    cmd += [
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
    ]
    if workdir:
        cmd += ["--workdir", workdir]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    for m in (mounts or []):
        cmd += ["-v", m]
    cmd += ["--entrypoint", python_bin, image, "-c", script]
    return cmd


def run_isolated_python_json(
    image: str,
    *,
    script: str,
    payload: dict[str, Any],
    timeout_sec: int,
    name_prefix: str = "cs-iso",
    python_bin: str = CONTAINER_PYTHON_BIN,
    mounts: list[str] | None = None,
    workdir: str | None = None,
    pull_never: bool = False,
    env: dict[str, str] | None = None,
    platform: str = DOCKER_PLATFORM,
) -> dict[str, Any]:
    """Execute a JSON-in / JSON-out Python script inside a hardened offline container,
    guaranteeing container cleanup on timeout."""
    cname = f"{name_prefix}-{uuid.uuid4().hex[:12]}"
    cmd = build_isolated_python_run_cmd(
        image,
        script=script,
        python_bin=python_bin,
        mounts=mounts,
        name=cname,
        workdir=workdir,
        pull_never=pull_never,
        env=env,
        platform=platform,
        interactive_stdin=True,
    )
    try:
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        raise
    if proc.returncode != 0:
        raise RuntimeError(
            f"container ({name_prefix}) exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1200:]}"
        )
    return json.loads(proc.stdout)
