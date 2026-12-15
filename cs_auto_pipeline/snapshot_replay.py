#!/usr/bin/env python3
"""Workspace Snapshot Replay Packager (`snapshot_replay.py`)."""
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
from harbor_export import _safe_task_dest as _safe_snapshot_dest, _write_lf, export_task_to_harbor
from rules_registry import PROTECTED_PATH_PREFIXES, is_test_path
from schemas import validate_task_manifest
from strict_contract import deidentify_issue_text, has_code_identifiers

_DEFAULT_DEIDENTIFIED_QUERY = (
    "Resolve the reported behavioral defect while preserving existing public interface contracts."
)


def _git_bytes(repo_dir: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True, check=True).stdout


def _git_text(repo_dir: Path, *args: str) -> str:
    return _git_bytes(repo_dir, *args).decode("utf-8", errors="replace")


def _extract_git_archive_to(repo_dir: Path, ref: str, dest_dir: Path) -> None:
    """Safely extract `git archive <ref>` into `dest_dir`, blocking symlinks, ADS, and traversals."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_tar = _git_bytes(repo_dir, "archive", "--format=tar", ref)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            raw_name = member.name or ""
            if not raw_name or raw_name.startswith(("/", "\\")) or member.issym() or member.islnk():
                continue
            posix_p, win_p = PurePosixPath(raw_name.replace("\\", "/")), PureWindowsPath(raw_name)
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
            elif member.isfile() and target != dest_resolved:
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    target.write_bytes(src_f.read())


def _split_diff_by_test_flag(repo_dir: Path, base_ref: str, fix_ref: str | None) -> tuple[str, str, list[str], list[str]]:
    """Split unified diff into `(golden_patch, orig_test_patch, src_files, test_files)` via `rules_registry`."""
    diff_range = [base_ref, fix_ref] if fix_ref else [base_ref]
    changed = [ln.strip().replace("\\", "/") for ln in _git_text(
        repo_dir,
        "diff",
        "--name-only",
        "--no-renames",
        *diff_range,
    ).splitlines() if ln.strip()]
    src_files = [p for p in changed if not is_test_path(p)]
    test_files = [p for p in changed if is_test_path(p)]
    golden = _git_text(repo_dir, "diff", "--no-renames", *diff_range, "--", *src_files) if src_files else ""
    orig_tests = _git_text(repo_dir, "diff", "--no-renames", *diff_range, "--", *test_files) if test_files else ""
    return golden, orig_tests, src_files, test_files


def _build_default_instruction(query_text: str, *, deidentify: bool) -> tuple[str, list[str]]:
    warnings: list[str] = []
    raw = (query_text or "").strip() or _DEFAULT_DEIDENTIFIED_QUERY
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
        "# Task Description", "", body, "", "## Acceptance Criteria",
        "- Reproduce and fix the root cause inside the repository without breaking sibling behavior.",
        "- Keep `reproduce_issue.py` (if present) unchanged and do not edit existing test suites.", "",
    ])
    return md, warnings


def capture_workspace_snapshot(
    repo_dir: Path, out_dir: Path, *, task_id: str | None = None, base_ref: str = "HEAD",
    fix_ref: str | None = None, query_text: str = "", test_file: Path | None = None,
    repro_file: Path | None = None, runner_image: str = BASE_RUNNER_IMAGE, bucket: str = "rlvr_train",
    deidentify_query: bool = False, export_harbor_dir: Path | None = None,
    proof_dir: Path | None = None, preview: bool = False,
) -> dict[str, Any]:
    """Package a local Git workspace failure snapshot into a replayable RepoToTask task directory."""
    repo_dir = Path(repo_dir).resolve()
    if not (repo_dir / ".git").exists():
        raise ValueError(f"Not a Git repository: {repo_dir}")
    base_sha = _git_text(repo_dir, "rev-parse", base_ref).strip()
    fix_sha = _git_text(repo_dir, "rev-parse", fix_ref).strip() if fix_ref else "working-tree"
    eff_task_id = task_id or f"SNAP-{safe_slug(repo_dir.name)}-{base_sha[:8]}"
    task_dir = _safe_snapshot_dest(out_dir, eff_task_id)

    golden_patch, orig_test_patch, src_files, test_files = _split_diff_by_test_flag(repo_dir, base_ref, fix_ref)
    if not golden_patch.strip():
        raise ValueError(
            f"No source-file diff found between base_ref={base_ref!r} and fix_ref={fix_ref or 'working-tree'!r}. "
            "Pass --base-ref HEAD~1 --fix-ref HEAD for a committed fix, or keep edits in the working tree."
        )
    eff_query = query_text.strip() or (_git_text(repo_dir, "show", "-s", "--format=%B", fix_ref).strip() if fix_ref else "")
    instr_md, query_warnings = _build_default_instruction(eff_query, deidentify=deidentify_query)

    if task_dir.exists():
        shutil.rmtree(task_dir)
    for sub in ("solution", "tests"):
        (task_dir / sub).mkdir(parents=True)
    ws_repo = task_dir / "workspace" / "repo"
    _extract_git_archive_to(repo_dir, base_ref, ws_repo)
    exec_spec = detect_repo_execution_spec(ws_repo)

    instr_path, repro_path = task_dir / "instruction.md", task_dir / "reproduce_issue.py"
    _write_lf(instr_path, instr_md)
    if repro_file and Path(repro_file).is_file():
        shutil.copy2(Path(repro_file), repro_path)

    golden_path = task_dir / "solution" / "golden.patch"
    _write_lf(golden_path, golden_patch)
    if orig_test_patch.strip():
        _write_lf(task_dir / "solution" / "orig_test.patch", orig_test_patch)

    suite_path, suite_source = task_dir / "tests" / "test_suite.py", "scaffold"
    if test_file and Path(test_file).is_file():
        shutil.copy2(Path(test_file), suite_path)
        suite_source = "custom_test_file"
    elif test_files:
        chunks: list[str] = []
        for tf_rel in [p for p in test_files if p.lower().endswith(".py") and Path(p).name != "__init__.py"]:
            if fix_ref:
                try:
                    chunks.append(f"# From snapshot diff: {tf_rel}\n" + _git_text(repo_dir, "show", f"{fix_ref}:{tf_rel}"))
                except Exception:
                    pass
            elif (repo_dir / tf_rel).is_file():
                chunks.append(f"# From working tree: {tf_rel}\n" + (repo_dir / tf_rel).read_text(encoding="utf-8", errors="ignore"))
        if chunks:
            _write_lf(suite_path, "\n\n".join(chunks).rstrip() + "\n")
            suite_source = "extracted_from_diff_tests"
    if not suite_path.is_file():
        _write_lf(
            suite_path,
            "# Replace with deterministic behavioral assertions for this workspace snapshot.\n"
            "def test_snapshot_placeholder():\n"
            "    raise AssertionError('Replace test_snapshot_placeholder with a real verifier check or pass --test-file')\n",
        )

    files_sha = {
        "instruction.md": sha256_file(instr_path),
        "solution/golden.patch": sha256_file(golden_path),
        "tests/test_suite.py": sha256_file(suite_path),
    }
    if repro_path.is_file():
        files_sha["reproduce_issue.py"] = sha256_file(repro_path)

    manifest = validate_task_manifest({
        "task_id": eff_task_id, "version": "3.0.0-snapshot", "created_at": utc_now(),
        "runner_image": runner_image, "source_repository": str(repo_dir), "commit_sha": fix_sha,
        "baseline_commit": base_sha, "pythonpath_rel": exec_spec.get("pythonpath_rel", ["."]),
        "protected_rel": list(PROTECTED_PATH_PREFIXES), "bucket": bucket, "issue_source": "workspace_snapshot",
        "snapshot_meta": {"base_ref": base_ref, "fix_ref": fix_ref or "working-tree", "src_files": src_files, "test_files": test_files, "suite_source": suite_source, "query_warnings": query_warnings},
        "files_sha256": files_sha,
    }, strict_files=True)
    write_json(task_dir / "version_manifest.json", manifest)
    result: dict[str, Any] = {
        "task_id": eff_task_id, "task_dir": str(task_dir), "base_sha": base_sha, "fix_sha": fix_sha,
        "src_files": src_files, "test_files": test_files, "suite_source": suite_source,
        "issue_source": "workspace_snapshot", "query_warnings": query_warnings,
    }
    if proof_dir is not None:
        for folder in ("alternatives", "traps"):
            for patch in (Path(proof_dir) / folder).glob("*.patch"):
                (task_dir / folder).mkdir(exist_ok=True)
                shutil.copyfile(patch, task_dir / folder / patch.name)
    if export_harbor_dir is not None:
        if not preview:
            from reviewer_mill import review_task_and_rollouts
            review_task_and_rollouts(task_dir, run_mechanical_gate=True)
        result["harbor_export"] = export_task_to_harbor(task_dir, Path(export_harbor_dir), preview=preview)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Package a local Git workspace failure snapshot + fix diff into a replayable RepoToTask / Harbor task.")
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
    ap.add_argument("--proof-dir", type=Path, help="Directory containing traps/ and alternatives/ patches")
    ap.add_argument("--preview", action="store_true", help="Preview a snapshot export without task.toml")
    args = ap.parse_args()
    q_txt = Path(args.query_file).read_text(encoding="utf-8") if args.query_file else args.query
    res = capture_workspace_snapshot(
        Path(args.repo_dir), Path(args.out_dir), task_id=args.task_id, base_ref=args.base_ref, fix_ref=args.fix_ref,
        query_text=q_txt, test_file=Path(args.test_file) if args.test_file else None,
        repro_file=Path(args.repro_file) if args.repro_file else None, runner_image=args.runner_image,
        bucket=args.bucket, deidentify_query=args.deidentify_query,
        export_harbor_dir=Path(args.export_harbor) if args.export_harbor else None,
        proof_dir=args.proof_dir, preview=args.preview,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except PermissionError as exc:
        raise SystemExit(str(exc)) from exc
