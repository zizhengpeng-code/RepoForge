"""Single Source of Truth for isolated Docker container execution & PYTHONPATH normalization."""
from __future__ import annotations

import json
import subprocess
import uuid
from typing import Any

from config import CONTAINER_PYTHON_BIN, DOCKER_PLATFORM
from rules_registry import DEFAULT_PYTHONPATH_DIRS, DOCKER_SECURITY_FLAGS


def normalize_pythonpath_rel(
    pp_spec: str | list[str] | tuple[str, ...] | None, *, defaults: tuple[str, ...] = DEFAULT_PYTHONPATH_DIRS,
) -> list[str]:
    """Normalize `pythonpath_rel` into an ordered deduplicated list of relative POSIX paths."""
    raw = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    return list(dict.fromkeys("." if str(x or "").strip().strip("/") in ("", ".") else str(x).strip().strip("/") for x in (*raw, *defaults)))


def format_container_pythonpath(pp_spec: str | list[str] | tuple[str, ...] | None, repo_mount: str = "/workspace/repo") -> str:
    """Render `pythonpath_rel` into a container-side colon-separated `PYTHONPATH`."""
    mount = repo_mount.rstrip("/")
    raw = [pp_spec] if isinstance(pp_spec, str) else list(pp_spec or [])
    entries = list(dict.fromkeys(mount if str(r or "").strip().strip("/") in ("", ".") else f"{mount}/{str(r).strip().strip('/')}" for r in raw))
    if mount not in entries:
        entries.append(mount)
    return ":".join(entries)


def build_isolated_python_run_cmd(
    image: str, *, script: str, python_bin: str = CONTAINER_PYTHON_BIN, mounts: list[str] | None = None,
    name: str | None = None, workdir: str | None = None, pull_never: bool = False,
    env: dict[str, str] | None = None, platform: str = DOCKER_PLATFORM,
    interactive_stdin: bool = True, unbuffered: bool = False,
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
    cmd += list(DOCKER_SECURITY_FLAGS)
    if workdir:
        cmd += ["--workdir", workdir]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    for m in (mounts or []):
        cmd += ["-v", m]
    return cmd + ["--entrypoint", python_bin, image, *(["-u", "-c", script] if unbuffered else ["-c", script])]


def run_isolated_python_json(
    image: str, *, script: str, payload: dict[str, Any], timeout_sec: int, name_prefix: str = "cs-iso",
    python_bin: str = CONTAINER_PYTHON_BIN, mounts: list[str] | None = None, workdir: str | None = None,
    pull_never: bool = False, env: dict[str, str] | None = None, platform: str = DOCKER_PLATFORM,
) -> dict[str, Any]:
    """Execute a JSON-in / JSON-out Python script inside a hardened offline container."""
    cname = f"{name_prefix}-{uuid.uuid4().hex[:12]}"
    cmd = build_isolated_python_run_cmd(
        image, script=script, python_bin=python_bin, mounts=mounts, name=cname,
        workdir=workdir, pull_never=pull_never, env=env, platform=platform, interactive_stdin=True,
    )
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"container ({name_prefix}) exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1200:]}")
    return json.loads(proc.stdout)
