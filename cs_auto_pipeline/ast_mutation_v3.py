"""Dual-Channel Patch-AST v3 Mutation Panel & Behavioral Column Deduplication.

Ported and upgraded from the verified ast_mutation.py v3.1 engine:
  - Dual-channel AST mutation over exported Git blobs (never touches host worktree/index):
      * `func` channel: AST-first fine-grained mutations on patch-changed runtime lines,
        round-robin balanced across all modified files & hunks so one large file or coarse
        raw hunk reversion never starves sibling files/traps. Falls back to single-hunk
        reversion ONLY for functional hunks that have zero AST-mutable sites.
      * `reg` channel: nearby unchanged runtime lines (skipping `if TYPE_CHECKING:`),
        round-robin balanced across modified files to reliably activate regression fingerprints.
  - Behavioral equivalence column deduplication (`deduplicate_behavior_columns`):
      * Removes all-zero (unkilled) mutant columns and merges behaviorally identical columns
        (same kill vector across tests) into a single canonical column so trap signatures
        reflect genuine independent semantic traps rather than raw-hunk inflation.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from hunk_ablation import build_subset_patch, parse_unified_diff_hunks


def _walk_runtime(node: ast.AST):
    """Yield AST nodes while pruning `if TYPE_CHECKING:` / `if not TYPE_CHECKING:` blocks."""
    if isinstance(node, ast.If):
        t = node.test
        is_tc = (
            (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING")
            or (isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING")
            or (
                isinstance(t, ast.UnaryOp)
                and isinstance(t.op, ast.Not)
                and (
                    (isinstance(t.operand, ast.Name) and t.operand.id == "TYPE_CHECKING")
                    or (isinstance(t.operand, ast.Attribute) and t.operand.attr == "TYPE_CHECKING")
                )
            )
        )
        if is_tc:
            return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk_runtime(child)


def sites(src: str):
    """Enumerate valid Patch-AST v3 mutation sites:
    (lineno, end_lineno, byte_start, byte_end, replacement, stmt_kind)."""
    raw = src.encode("utf-8")
    offsets = [0]
    for ln in raw.splitlines(True):
        offsets.append(offsets[-1] + len(ln))
    ops = {
        ast.Lt: "<=",
        ast.LtE: "<",
        ast.Gt: ">=",
        ast.GtE: ">",
        ast.Eq: "!=",
        ast.NotEq: "==",
        ast.Is: "is not",
        ast.IsNot: "is",
    }
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return
    for n in _walk_runtime(tree):
        e = n
        vals: list[str] = []
        if isinstance(n, (ast.If, ast.While, ast.IfExp)):
            e = n.test
            if getattr(e, "lineno", None) and e.lineno == e.end_lineno:
                vals = ["not (" + ast.unparse(e) + ")"]
        elif isinstance(n, ast.Constant):
            if type(n.value) is bool:
                vals = [str(not n.value)]
            elif type(n.value) is int:
                vals = [str(n.value + i) for i in (-1, 1)]
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in ops:
            vals = [f"(({ast.unparse(n.left)}) {ops[type(n.ops[0])]} ({ast.unparse(n.comparators[0])}))"]
        elif isinstance(n, ast.BoolOp) and getattr(n, "lineno", None) and n.lineno == n.end_lineno:
            sep = " or " if isinstance(n.op, ast.And) else " and "
            vals = ["(" + sep.join("(" + ast.unparse(x) + ")" for x in n.values) + ")"]
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.Return, ast.Raise)):
            if getattr(n, "lineno", None) and getattr(n, "end_lineno", None):
                a = offsets[n.lineno - 1] + n.col_offset
                b = offsets[n.end_lineno - 1] + n.end_col_offset
                yield n.lineno, n.end_lineno, a, b, "pass", 2 if isinstance(n, (ast.Return, ast.Raise)) else 1
            continue
        if vals and getattr(e, "lineno", None) and e.lineno == e.end_lineno:
            a = offsets[e.lineno - 1] + e.col_offset
            b = offsets[e.lineno - 1] + e.end_col_offset
            for v in vals:
                yield e.lineno, e.end_lineno, a, b, v, 0


def _round_robin_ordered(items_by_group: dict[str, list[tuple]]) -> list[tuple]:
    """Deterministically interleave sorted candidate lists across files/hunks so every
    modified file and functional hunk receives balanced Patch-AST coverage."""
    queues = {k: sorted(v) for k, v in items_by_group.items() if v}
    keys = sorted(queues.keys())
    out: list[tuple] = []
    idx = {k: 0 for k in keys}
    while True:
        progressed = False
        for k in keys:
            i = idx[k]
            if i < len(queues[k]):
                out.append(queues[k][i])
                idx[k] = i + 1
                progressed = True
        if not progressed:
            break
    return out


def build_dual_channel_panel(
    repo: str | Path,
    base: str,
    golden: str,
    func_limit: int = 24,
    reg_limit: int = 10,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Build Dual-Channel Patch-AST v3 mutation panel (`func` + `reg`) in an isolated Git index.

    - `func`: AST-first mutations on patch-changed lines, round-robin balanced across all
      (file, hunk_index) buckets. Falls back to single-hunk reversion ONLY for functional
      hunks with 0 compilable AST mutants (eliminates raw-hunk budget starvation & collapse).
    - `reg`: nearby unchanged runtime lines, round-robin balanced across all modified files
      to activate regression channel fingerprints without touching `TYPE_CHECKING` blocks.
    """
    if min(func_limit, reg_limit) < 0:
        raise ValueError("negative budget")
    with tempfile.TemporaryDirectory() as tmp:
        objects = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects"],
            cwd=repo,
            text=True,
        ).strip()
        obj = Path(tmp) / "objects"
        obj.mkdir()
        env = dict(
            os.environ,
            GIT_INDEX_FILE=tmp + "/idx",
            GIT_OBJECT_DIRECTORY=str(obj),
            GIT_ALTERNATE_OBJECT_DIRECTORIES=objects,
        )

        def git(*a, data=None):
            return subprocess.run(["git", *a], cwd=repo, env=env, input=data, stdout=subprocess.PIPE, check=True).stdout

        git("read-tree", base)
        norm_golden = (golden.rstrip("\n") + "\n") if golden.strip() else ""
        git("apply", "--cached", "--whitespace=nowarn", "-", data=norm_golden.encode("utf-8"))
        dif = git("diff", "--cached", "--no-renames", "--binary", base).decode("utf-8", errors="replace")
        chunks = re.split(r"(?m)(?=^diff --git )", dif)

        func_buckets: dict[str, list[tuple]] = {}
        reg_buckets: dict[str, list[tuple]] = {}
        files: dict[str, tuple[int, bytes, list[str]]] = {}
        hunk_spans_by_file: dict[str, list[tuple[int, int, int]]] = {}

        for idx, chunk in enumerate(chunks):
            m = re.search(r"^\+\+\+ b/(.+\.py)$", chunk, re.M)
            if not m:
                continue
            path = m[1]
            raw = git("show", ":" + path)
            src = raw.decode("utf-8", errors="replace")
            changed: set[int] = set()
            anchors: set[int] = set()
            pos = 0
            active = False
            hunk_idx = 0
            cur_hunk_lines: set[int] = set()
            hunk_line_sets: list[tuple[int, set[int]]] = []
            for l in chunk.splitlines():
                h = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)", l)
                if h:
                    if cur_hunk_lines:
                        hunk_line_sets.append((hunk_idx, cur_hunk_lines))
                    hunk_idx += 1
                    cur_hunk_lines = set()
                    pos = int(h[1])
                    active = True
                elif active and l.startswith("+"):
                    changed.add(pos)
                    anchors.add(pos)
                    cur_hunk_lines.add(pos)
                    pos += 1
                elif active and l.startswith("-"):
                    anchors.add(pos)
                    cur_hunk_lines.add(pos)
                elif active and l.startswith(" "):
                    pos += 1
            if cur_hunk_lines:
                hunk_line_sets.append((hunk_idx, cur_hunk_lines))
            if not anchors:
                continue

            hunk_spans_by_file[path] = [
                (hi, min(ls), max(ls)) for hi, ls in hunk_line_sets if ls
            ]
            old = (
                git("show", base + ":" + path).decode("utf-8", errors="replace").splitlines(True)
                if "new file mode " not in chunk
                else []
            )
            files[path] = (idx, raw, old)

            for line, end_line, a, b, v, stmt_kind in sites(src):
                on_changed = bool(changed.intersection(range(line, end_line + 1)))
                # Match v3.1: avoid broad Assign-pass deletions on unchanged reg lines
                if stmt_kind == 1 and not on_changed:
                    continue
                distance = min(abs(line - i) for i in anchors)
                ch = "func" if on_changed else "reg"
                digest = hashlib.sha256(f"{path}:{a}:{b}:{v}".encode("utf-8")).hexdigest()
                if ch == "func":
                    # Identify which hunk bucket this changed AST site belongs to
                    bucket_hi = 0
                    for hi, lo, hi_ln in hunk_spans_by_file[path]:
                        if lo <= line <= hi_ln or lo <= end_line <= hi_ln:
                            bucket_hi = hi
                            break
                    # Prefer expression/branch/return/raise mutations before generic assignment pass
                    prio = (0 if stmt_kind in (0, 2) else 1, line)
                    bucket_key = f"{path}::h{bucket_hi}"
                    func_buckets.setdefault(bucket_key, []).append(
                        (prio, digest, path, line, a, b, v, distance, bucket_hi)
                    )
                else:
                    prio = (distance, 0 if stmt_kind == 0 else 1, line)
                    reg_buckets.setdefault(path, []).append(
                        (prio, digest, path, line, a, b, v, distance, 0)
                    )

        patches: dict[str, str] = {}
        meta: dict[str, dict[str, Any]] = {}
        covered_file_hunks: set[tuple[str, int]] = set()

        def _emit_ast_channel(ch: str, ordered: list[tuple], cap: int) -> int:
            count = 0
            seen_site_keys: set[tuple[str, int, int, str]] = set()
            for _, digest, path, line, a, b, v, dist, bucket_hi in ordered:
                if count >= cap:
                    break
                sk = (path, a, b, v)
                if sk in seen_site_keys:
                    continue
                seen_site_keys.add(sk)
                idx, raw, old = files[path]
                text = (raw[:a] + v.encode("utf-8") + raw[b:]).decode("utf-8", errors="replace")
                try:
                    compile(text, path, "exec")
                except (ValueError, SyntaxError):
                    continue
                prefix = chunks[idx].split("--- ", 1)[0]
                prefix = re.sub(r"^index .*\n", "", prefix, flags=re.M)
                oldname = "/dev/null" if "new file mode " in prefix else "a/" + path
                stream = list(difflib.unified_diff(old, text.splitlines(True), fromfile=oldname, tofile="b/" + path))
                delta = (
                    prefix + "".join(l if l.endswith("\n") else l + "\n\\ No newline at end of file\n" for l in stream)
                    if stream
                    else ""
                )
                if not delta or delta == chunks[idx]:
                    continue
                full_diff = "".join(chunks[:idx] + [delta] + chunks[idx + 1 :])
                if full_diff == dif:
                    continue
                key = f"{ch}_{digest[:16]}"
                patches[key] = full_diff
                meta[key] = {
                    "channel": ch,
                    "kind": "patch_ast_v3",
                    "path": path,
                    "line": line,
                    "hunk_idx": bucket_hi,
                    "distance": dist,
                    "replacement": v,
                }
                if ch == "func" and bucket_hi > 0:
                    covered_file_hunks.add((path, bucket_hi))
                count += 1
            return count

        func_ordered = _round_robin_ordered(func_buckets)
        reg_ordered = _round_robin_ordered(reg_buckets)

        func_emitted = _emit_ast_channel("func", func_ordered, func_limit)
        _emit_ast_channel("reg", reg_ordered, reg_limit)

        # Fallback ONLY for functional hunks that yielded 0 compilable AST sites (e.g., pure constant/dict edits)
        if func_limit > func_emitted:
            try:
                parsed = parse_unified_diff_hunks(dif)
            except Exception:
                parsed = []
            for fobj in parsed:
                fpath = fobj["file"]
                for h_i, h in enumerate(fobj["hunks"], 1):
                    if func_emitted >= func_limit:
                        break
                    if not h.get("is_functional"):
                        continue
                    if (fpath, h_i) in covered_file_hunks:
                        continue
                    keep = {x["id"] for ff in parsed for x in ff["hunks"] if x["id"] != h["id"]}
                    rdiff = build_subset_patch(parsed, keep)
                    if not rdiff.strip() or rdiff == dif:
                        continue
                    digest = hashlib.sha256(f"fallback_hunk:{fpath}:{h_i}:{rdiff}".encode("utf-8")).hexdigest()
                    key = f"func_hunk_{digest[:11]}"
                    patches[key] = rdiff
                    meta[key] = {
                        "channel": "func",
                        "kind": "hunk_revert_fallback",
                        "path": fpath,
                        "hunk_idx": h_i,
                        "distance": 0,
                    }
                    func_emitted += 1

        return patches, meta


# Backwards-compatible alias matching ast_mutation.py v3.1 API
build_panel = build_dual_channel_panel


def deduplicate_behavior_columns(
    rows: dict[str, list[int]],
    columns: list[str],
) -> tuple[dict[str, list[int]], list[str], dict[str, Any]]:
    """Deduplicate behaviorally equivalent mutant columns and drop dead (all-zero) columns.

    Two mutant columns that fail the exact same subset of tests are behaviorally equivalent
    and collapse into one canonical column. Returns (dedup_rows, dedup_columns, stats).
    """
    if not rows or not columns:
        return (
            {t: [] for t in rows},
            [],
            {
                "raw_columns": len(columns),
                "dead_zero_columns": len(columns),
                "dedup_columns": 0,
                "merged_groups": [],
            },
        )
    test_order = sorted(rows.keys())
    m = min(len(columns), *(len(rows[t]) for t in test_order))
    vec_to_cols: dict[tuple[int, ...], list[tuple[int, str]]] = {}
    dead_zero = 0
    for j in range(m):
        vec = tuple(int(bool(rows[t][j])) for t in test_order)
        if not any(vec):
            dead_zero += 1
            continue
        vec_to_cols.setdefault(vec, []).append((j, columns[j]))

    kept_indices: list[int] = []
    dedup_cols: list[str] = []
    merged_groups: list[dict[str, Any]] = []
    for vec, members in vec_to_cols.items():
        # Prefer fine-grained patch_ast_v3 column as canonical representative over raw hunk fallback
        members_sorted = sorted(
            members,
            key=lambda item: (
                item[1].startswith(("func_hunk_", "func_cluster_")),
                item[0],
            ),
        )
        rep_idx, rep_name = members_sorted[0]
        kept_indices.append(rep_idx)
        dedup_cols.append(rep_name)
        merged_groups.append(
            {
                "canonical": rep_name,
                "members": [name for _, name in members_sorted],
                "kill_count": sum(vec),
            }
        )

    # Preserve deterministic original order of canonical representatives
    order = sorted(range(len(kept_indices)), key=lambda i: kept_indices[i])
    kept_indices = [kept_indices[i] for i in order]
    dedup_cols = [dedup_cols[i] for i in order]
    merged_groups = [merged_groups[i] for i in order]

    dedup_rows = {t: [rows[t][j] for j in kept_indices] for t in rows}
    stats = {
        "raw_columns": m,
        "dead_zero_columns": dead_zero,
        "dedup_columns": len(dedup_cols),
        "merged_groups": merged_groups,
    }
    return dedup_rows, dedup_cols, stats


def select_reg(rows: dict[str, list[int]], budget: int) -> list[str]:
    """Select behaviorally diverse regression tests covering distinct reg-channel mutants."""
    sig = {k: frozenset(i for i, v in enumerate(r) if v) for k, r in rows.items()}
    kept: list[str] = []
    covered: set[int] = set()
    seen: set[frozenset[int]] = set()
    while len(kept) < budget:
        pool = sorted(k for k, s in sig.items() if s and s not in seen)
        if not pool:
            break

        def rank(k: str):
            s = sig[k]
            overlap = max((len(s & r) / len(s | r) for r in seen), default=0.0)
            return len(s - covered), -overlap, -len(s)

        k = max(pool, key=rank)
        kept.append(k)
        seen.add(sig[k])
        covered.update(sig[k])
    return kept
