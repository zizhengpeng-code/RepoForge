#!/usr/bin/env python3
"""Workspace Snapshot Replay Packager (`snapshot_replay.py`).

Captures ANY local Git repository snapshot + fix diff (committed or uncommitted working tree)
+ user failure description into a self-contained, replayable RepoForge task — with optional
one-shot Harbor Task export. Zero GitHub PR or GitHub Issue required!
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from config import BASE_RUNNER_IMAGE, safe_slug, sha256_file, utc_now, write_json
from env_deps import detect_repo_execution_spec
from harbor_export import export_task_to_harbor
from schemas import validate_task_manifest
from strict_contract import deidentify_issue_text, has_code_identifiers

_TEST_PATH_RE = re.compile(r"(?i)(?:^|/)(?:tests?|utests?|spec)/|(?:^|/)test_[^/]+\.py$|_test\.py$")


def _git_bytes(repo_dir: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _git_text(repo_dir: Path, *args: str) -> str:
    return _git_bytes(repo_dir, *args).decode("utf-8", errors="replace")


def _is_test_rel(rel_path: str) -> bool:
    return bool(_TEST_PATH_RE.search(rel_path.replace("\\", "/")))


def _extract_git_archive_to(repo_dir: Path, ref: str, dest_dir: Path) -> None:
    """Safely extract `git archive <ref>` into `dest_dir` (never copies `.git` or untracked secrets)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_tar = _git_bytes(repo_dir, "archive", "--format=tar", ref)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            raw_name = member.name or ""
            if not raw_name or raw_name.startswith(("/", "\\")):
                continue
            if member.issym() or member.islnk():
                continue
            norm_name = raw_name.replace("\\", "/")
            posix_p = PurePosixPath(norm_name)
            win_p = PureWindowsPath(raw_name)
            if Path(raw_name).is_absolute() or posix_p.is_absolute() or win_p.is_absolute():
                continue
            parts = posix_p.parts
            if not parts or any(":" in pt for pt in parts) or ".." in parts or ".." in Path(raw_name).parts:
                continue
            target = (dest_resolved / Path(*parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                if target == dest_resolved:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    target.write_bytes(src_f.read())


def _split_diff_by_test_flag(repo_dir: Path, base_ref: str, fix_ref: str | None) -> tuple[str, str, list[str], list[str]]:
    """Collect unified diff between `base_ref` and `fix_ref` (or working tree when `fix_ref` is None),
    split cleanly into `(golden_patch, orig_test_patch, src_files, test_files)`."""
    diff_range = [base_ref, fix_ref] if fix_ref else [base_ref]
    names_raw = _git_text(repo_dir, "diff", "--name-only", "--no-renames", *diff_range)
    changed = [ln.strip().replace("\\", "/") for ln in names_raw.splitlines() if ln.strip()]
    src_files = [p for p in changed if not _is_test_rel(p)]
    test_files = [p for p in changed if _is_test_rel(p)]

    golden_patch = _git_text(repo_dir, "diff", "--no-renames", *diff_range, "--", *src_files) if src_files else ""
    orig_test_patch = _git_text(repo_dir, "diff", "--no-renames", *diff_range, "--", *test_files) if test_files else ""
    return golden_patch, orig_test_patch, src_files, test_files


_DEFAULT_DEIDENTIFIED_QUERY = (
    "Resolve the reported behavioral defect while preserving existing public interface contracts."
)


def _build_default_instruction(query_text: str, *, deidentify: bool) -> tuple[str, list[str]]:
    warnings: list[str] = []
    raw = (query_text or "").strip()
    if not raw:
        raw = _DEFAULT_DEIDENTIFIED_QUERY
    if deidentify and has_code_identifiers(raw):
        warnings.append("query_contained_code_identifiers_deidentified")
        cleaned = deidentify_issue_text(raw, max_chars=2000).strip()
        if not cleaned or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", cleaned) or has_code_identifiers(cleaned):
            warnings.append("query_collapsed_to_generic_fallback")
            body = _DEFAULT_DEIDENTIFIED_QUERY
        else:
            body = cleaned
    else:
        body = raw
    md = "\n".join([
        "# Task Description",
        "",
        body,
        "",
        "## Acceptance Criteria",
        "- Reproduce and fix the root cause inside the repository without breaking sibling behavior.",
        "- Keep `reproduce_issue.py` (if present) unchanged and do not edit existing test suites.",
        "",
    ])
    return md, warnings


def _safe_snapshot_dest(out_dir: Path, task_id: str) -> Path:
    """Resolve `<out_dir>/<task_id>` while strictly preventing path traversal outside `out_dir`."""
    tid = str(task_id or "").strip()
    if (
        not tid
        or tid in (".", "..")
        or any(ch in tid for ch in ("/", "\\", ":", "\x00"))
        or ".." in Path(tid).parts
        or Path(tid).is_absolute()
    ):
        raise ValueError(f"Unsafe task_id for snapshot output: {task_id!r}")
    out_root = Path(out_dir).resolve()
    dest = (out_root / tid).resolve()
    if dest == out_root or not dest.is_relative_to(out_root) or dest.parent != out_root:
        raise ValueError(f"task_id escapes snapshot output directory: {task_id!r}")
    return dest


def capture_workspace_snapshot(
    repo_dir: Path,
    out_dir: Path,
    *,
    task_id: str | None = None,
    base_ref: str = "HEAD",
    fix_ref: str | None = None,
    query_text: str = "",
    test_file: Path | None = None,
    repro_file: Path | None = None,
    runner_image: str = BASE_RUNNER_IMAGE,
    bucket: str = "rlvr_train",
    deidentify_query: bool = False,
    export_harbor_dir: Path | None = None,
) -> dict[str, Any]:
    """Package a local Git workspace failure snapshot into a replayable RepoForge task directory."""
    repo_dir = Path(repo_dir).resolve()
    if not (repo_dir / ".git").exists():
        raise ValueError(f"Not a Git repository: {repo_dir}")

    base_sha = _git_text(repo_dir, "rev-parse", base_ref).strip()
    fix_sha = _git_text(repo_dir, "rev-parse", fix_ref).strip() if fix_ref else "working-tree"
    repo_name = safe_slug(repo_dir.name)
    eff_task_id = task_id or f"SNAP-{repo_name}-{base_sha[:8]}"
    task_dir = _safe_snapshot_dest(out_dir, eff_task_id)

    golden_patch, orig_test_patch, src_files, test_files = _split_diff_by_test_flag(repo_dir, base_ref, fix_ref)
    if not golden_patch.strip():
        raise ValueError(
            f"No source-file diff found between base_ref={base_ref!r} and fix_ref={fix_ref or 'working-tree'!r}. "
            "Pass --base-ref HEAD~1 --fix-ref HEAD for a committed fix, or keep edits in the working tree."
        )

    eff_query = query_text.strip()
    if not eff_query and fix_ref:
        eff_query = _git_text(repo_dir, "show", "-s", "--format=%B", fix_ref).strip()
    instr_md, query_warnings = _build_default_instruction(eff_query, deidentify=deidentify_query)

    if task_dir.exists():
        shutil.rmtree(task_dir)
    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    ws_repo = task_dir / "workspace" / "repo"

    # 1. Clean World snapshot at base_ref (zero .git leakage)
    _extract_git_archive_to(repo_dir, base_ref, ws_repo)
    exec_spec = detect_repo_execution_spec(ws_repo)

    # 2. Query + optional repro script
    instr_path = task_dir / "instruction.md"
    instr_path.write_text(instr_md.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    repro_path = task_dir / "reproduce_issue.py"
    if repro_file and Path(repro_file).is_file():
        shutil.copy2(Path(repro_file), repro_path)

    # 3. Solution patches
    golden_path = task_dir / "solution" / "golden.patch"
    golden_path.write_text(golden_patch.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    if orig_test_patch.strip():
        (task_dir / "solution" / "orig_test.patch").write_text(
            orig_test_patch.replace("\r\n", "\n"), encoding="utf-8", newline="\n"
        )

    # 4. Verifier suite (explicit --test-file, or Python test files from fix_ref/working tree, or scaffold)
    suite_path = task_dir / "tests" / "test_suite.py"
    suite_source = "scaffold"
    if test_file and Path(test_file).is_file():
        shutil.copy2(Path(test_file), suite_path)
        suite_source = "custom_test_file"
    elif test_files:
        py_test_files = [
            tf_rel
            for tf_rel in test_files
            if tf_rel.lower().endswith(".py") and Path(tf_rel).name != "__init__.py"
        ]
        chunks: list[str] = []
        for tf_rel in py_test_files:
            if fix_ref:
                try:
                    chunks.append(f"# From snapshot diff: {tf_rel}\n" + _git_text(repo_dir, "show", f"{fix_ref}:{tf_rel}"))
                except Exception:
                    pass
            else:
                cand_f = repo_dir / tf_rel
                if cand_f.is_file():
                    chunks.append(f"# From working tree: {tf_rel}\n" + cand_f.read_text(encoding="utf-8", errors="ignore"))
        if chunks:
            suite_path.write_text(
                ("\n\n".join(chunks).rstrip() + "\n").replace("\r\n", "\n"),
                encoding="utf-8",
                newline="\n",
            )
            suite_source = "extracted_from_diff_tests"
    if not suite_path.is_file():
        suite_path.write_text(
            "# Replace with deterministic behavioral assertions for this workspace snapshot.\n"
            "def test_snapshot_placeholder():\n"
            "    raise AssertionError('Replace test_snapshot_placeholder with a real verifier check or pass --test-file')\n",
            encoding="utf-8",
            newline="\n",
        )

    # 5. Validated version_manifest.json with real SHA-256 integrity hashes
    files_sha: dict[str, str] = {
        "instruction.md": sha256_file(instr_path),
        "solution/golden.patch": sha256_file(golden_path),
        "tests/test_suite.py": sha256_file(suite_path),
    }
    if repro_path.is_file():
        files_sha["reproduce_issue.py"] = sha256_file(repro_path)

    raw_manifest = {
        "task_id": eff_task_id,
        "version": "2.2.2-snapshot",
        "created_at": utc_now(),
        "runner_image": runner_image,
        "source_repository": str(repo_dir),
        "commit_sha": fix_sha,
        "baseline_commit": base_sha,
        "pythonpath_rel": exec_spec.get("pythonpath_rel", ["."]),
        "protected_rel": ["reproduce_issue.py", "tests", "test", "utest"],
        "bucket": bucket,
        "issue_source": "workspace_snapshot",
        "snapshot_meta": {
            "base_ref": base_ref,
            "fix_ref": fix_ref or "working-tree",
            "src_files": src_files,
            "test_files": test_files,
            "suite_source": suite_source,
            "query_warnings": query_warnings,
        },
        "files_sha256": files_sha,
    }
    manifest = validate_task_manifest(raw_manifest, strict_files=True)
    write_json(task_dir / "version_manifest.json", manifest)

    result: dict[str, Any] = {
        "task_id": eff_task_id,
        "task_dir": str(task_dir),
        "base_sha": base_sha,
        "fix_sha": fix_sha,
        "src_files": src_files,
        "test_files": test_files,
        "suite_source": suite_source,
        "issue_source": "workspace_snapshot",
        "query_warnings": query_warnings,
    }
    if export_harbor_dir is not None:
        result["harbor_export"] = export_task_to_harbor(task_dir, Path(export_harbor_dir))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Package a local Git workspace failure snapshot + fix diff into a replayable RepoForge / Harbor task."
    )
    ap.add_argument("repo_dir", help="Path to local Git repository")
    ap.add_argument("--out-dir", default="runs/snapshots", help="Output directory where <task_id>/ will be created")
    ap.add_argument("--task-id", default=None, help="Custom task ID (default: SNAP-<repo>-<sha8>)")
    ap.add_argument("--base-ref", default="HEAD", help="Baseline Git ref before the fix (e.g. HEAD or HEAD~1)")
    ap.add_argument("--fix-ref", default=None, help="Optional fixed Git ref (omit to capture working-tree diff against --base-ref)")
    ap.add_argument("--query", default="", help="Natural-language task objective / failure description")
    ap.add_argument("--query-file", default=None, help="Read task objective from a text/markdown file")
    ap.add_argument("--test-file", default=None, help="Path to pytest verifier file to bundle as tests/test_suite.py")
    ap.add_argument("--repro-file", default=None, help="Optional reproduce_issue.py script")
    ap.add_argument("--runner-image", default=BASE_RUNNER_IMAGE)
    ap.add_argument("--bucket", default="rlvr_train")
    ap.add_argument("--deidentify-query", action="store_true", help="Strip code symbols/paths from query text automatically")
    ap.add_argument("--export-harbor", default=None, help="Optional directory to also export directly to Harbor Task format")
    args = ap.parse_args()

    q_txt = args.query
    if args.query_file:
        q_txt = Path(args.query_file).read_text(encoding="utf-8")

    res = capture_workspace_snapshot(
        Path(args.repo_dir),
        Path(args.out_dir),
        task_id=args.task_id,
        base_ref=args.base_ref,
        fix_ref=args.fix_ref,
        query_text=q_txt,
        test_file=Path(args.test_file) if args.test_file else None,
        repro_file=Path(args.repro_file) if args.repro_file else None,
        runner_image=args.runner_image,
        bucket=args.bucket,
        deidentify_query=args.deidentify_query,
        export_harbor_dir=Path(args.export_harbor) if args.export_harbor else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
