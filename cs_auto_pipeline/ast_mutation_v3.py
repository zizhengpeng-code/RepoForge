"""Dual-Channel Patch-AST v3 Mutation Panel (in-memory diff apply + lazy unparse + local-hunk diff).

Re-exports permutation-invariant `deduplicate_behavior_columns` and bitmask `select_reg` from `selector`.
"""
from __future__ import annotations

import ast
import bisect
import difflib
import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any

from hunk_ablation import build_subset_patch, parse_unified_diff_hunks
from selector import deduplicate_behavior_columns, select_reg

_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_AST_CMP_OPS = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=", ast.NotEq: "==", ast.Is: "is not", ast.IsNot: "is"}


def _walk_runtime(node: ast.AST):
    """Yield AST nodes while pruning `if TYPE_CHECKING:` / `if not TYPE_CHECKING:` blocks."""
    if isinstance(node, ast.If):
        op = node.test.operand if (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)) else node.test
        if (isinstance(op, ast.Name) and op.id == "TYPE_CHECKING") or (isinstance(op, ast.Attribute) and op.attr == "TYPE_CHECKING"):
            return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk_runtime(child)


def _sites_lazy(src: str, changed: set[int] | None, anchors: list[int] | None, max_reg_dist: int = 25):
    """Enumerate Patch-AST v3 sites, filtering by line locality BEFORE calling `ast.unparse()`."""
    raw = src.encode("utf-8")
    offsets = [0]
    for ln in raw.splitlines(True):
        offsets.append(offsets[-1] + len(ln))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return
    for n in _walk_runtime(tree):
        e = n.test if isinstance(n, (ast.If, ast.While, ast.IfExp)) else n
        is_stmt = isinstance(n, (ast.Assign, ast.AugAssign, ast.Return, ast.Raise))
        ln, eln = getattr(e, "lineno", None), getattr(e, "end_lineno", None)
        if not ln or not eln:
            continue
        if changed is not None and anchors is not None:
            on_changed = any(x in changed for x in range(ln, eln + 1))
            if not on_changed:
                if is_stmt and isinstance(n, (ast.Assign, ast.AugAssign)):
                    continue
                pos = bisect.bisect_left(anchors, ln)
                dist = min(anchors[pos] - ln if pos < len(anchors) else 10**9, ln - anchors[pos - 1] if pos > 0 else 10**9)
                if dist > max_reg_dist:
                    continue
            else:
                dist = 0
        else:
            on_changed, dist = True, 0
        if is_stmt:
            yield ln, eln, offsets[ln - 1] + n.col_offset, offsets[eln - 1] + n.end_col_offset, "pass", (2 if isinstance(n, (ast.Return, ast.Raise)) else 1), on_changed, dist
            continue
        if ln != eln:
            continue
        vals: list[str] = []
        if isinstance(n, (ast.If, ast.While, ast.IfExp)):
            vals = [f"not ({ast.unparse(e)})"]
        elif isinstance(n, ast.Constant):
            if type(n.value) is bool:
                vals = [str(not n.value)]
            elif type(n.value) is int:
                vals = [str(n.value - 1), str(n.value + 1)]
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _AST_CMP_OPS:
            vals = [f"(({ast.unparse(n.left)}) {_AST_CMP_OPS[type(n.ops[0])]} ({ast.unparse(n.comparators[0])}))"]
        elif isinstance(n, ast.BoolOp):
            sep = " or " if isinstance(n.op, ast.And) else " and "
            vals = ["(" + sep.join(f"({ast.unparse(x)})" for x in n.values) + ")"]
        if vals:
            a, b = offsets[ln - 1] + e.col_offset, offsets[ln - 1] + e.end_col_offset
            for v in vals:
                yield ln, eln, a, b, v, 0, on_changed, dist


def sites(src: str):
    """Backwards-compatible site iterator yielding `(lineno, end_lineno, a, b, repl, stmt_kind)`."""
    for ln, eln, a, b, v, sk, _, _ in _sites_lazy(src, None, None):
        yield ln, eln, a, b, v, sk


def _round_robin_ordered(buckets: dict[str, list[tuple]]) -> list[tuple]:
    keys = sorted(buckets.keys())
    queues = {k: sorted(v, key=lambda x: (x[0], x[1])) for k, v in buckets.items()}
    ordered, idx = [], {k: 0 for k in keys}
    while any(idx[k] < len(queues[k]) for k in keys):
        for k in keys:
            if idx[k] < len(queues[k]):
                ordered.append(queues[k][idx[k]])
                idx[k] += 1
    return ordered


def _load_base_blobs_batch(repo: Path, base: str, paths: list[str]) -> dict[str, bytes]:
    """Fetch all touched base blobs in ONE `git cat-file --batch` call (zero index mutation)."""
    if not paths:
        return {}
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input="".join(f"{base}:{p}\n" for p in paths).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        return {}
    buf, pos, out = proc.stdout, 0, {}
    for p in paths:
        nl = buf.find(b"\n", pos)
        if nl < 0:
            break
        hdr = buf[pos:nl].decode("utf-8", errors="replace").split()
        pos = nl + 1
        if len(hdr) >= 3 and hdr[1] == "blob":
            sz = int(hdr[2])
            out[p] = buf[pos : pos + sz]
            pos += sz + 1
    return out


def _apply_unified_diff_in_memory(base_files: dict[str, bytes], norm_golden: str) -> tuple[dict[str, bytes], list[str]]:
    """Apply unified diff strictly in memory without invoking `git apply` or touching disk."""
    chunks = [c for c in re.split(r"(?m)(?=^diff --git )", norm_golden) if c.strip()]
    patched: dict[str, bytes] = {}
    for chunk in chunks:
        m = re.search(r"^\+\+\+ b/(.+)$", chunk, re.M)
        if not m:
            continue
        path = m.group(1).split("\t", 1)[0].strip()
        old = [] if "new file mode " in chunk else base_files.get(path, b"").decode("utf-8", errors="replace").splitlines(True)
        out, si, raw, i = [], 0, chunk.splitlines(True), 0
        while i < len(raw):
            hm = _HUNK_HDR_RE.match(raw[i])
            if not hm:
                i += 1
                continue
            ost = max(0, int(hm.group(1)) - 1) if int(hm.group(1)) > 0 else 0
            out.extend(old[si:ost])
            si = ost
            i += 1
            while i < len(raw) and not raw[i].startswith("@@ "):
                ln = raw[i]
                if ln.startswith("\\ No newline"):
                    if out and out[-1].endswith("\n"):
                        out[-1] = out[-1][:-1]
                elif ln.startswith("+"):
                    out.append(ln[1:])
                elif ln.startswith("-"):
                    si += 1
                elif ln.startswith(" "):
                    out.append(old[si] if si < len(old) else ln[1:])
                    si += 1
                i += 1
        out.extend(old[si:])
        patched[path] = "".join(out).encode("utf-8")
    return patched, chunks


def _fmt_ln(pfx: str, ln: str) -> str:
    return pfx + (ln if ln.endswith("\n") else ln + "\n\\ No newline at end of file\n")


def _fast_unified_diff_mut(
    old: list[str],
    gold: list[str],
    base_ops: list[tuple],
    ml: int,
    me: int,
    new: list[str],
    oldname: str,
    newname: str,
) -> str:
    """Build exact unified diff in O(hunk) by diffing only affected narrow line windows."""
    if len(new) != len(gold):
        st = list(difflib.unified_diff(old, new, fromfile=oldname, tofile=newname))
        return "".join(_fmt_ln("", l) for l in st) if st else ""
    wins: list[tuple[int, int, int, int]] = []
    for tag, i1, i2, j1, j2 in base_ops:
        if tag == "equal":
            lo, hi = max(j1, ml - 1), min(j2, me)
            if lo < hi:
                sh, cl, ch = i1 - j1, max(j1, lo - 3), min(j2, hi + 3)
                wins.append((cl + sh, ch + sh, cl, ch))
        else:
            wins.append((max(0, i1 - 3), min(len(old), i2 + 3), max(0, j1 - 3), min(len(new), j2 + 3)))
    if not wins:
        return ""
    wins.sort()
    merged = [[*wins[0]]]
    for o1, o2, n1, n2 in wins[1:]:
        if o1 <= merged[-1][1] and n1 <= merged[-1][3]:
            merged[-1][1], merged[-1][3] = max(merged[-1][1], o2), max(merged[-1][3], n2)
        else:
            merged.append([o1, o2, n1, n2])
    out, has_diff = [f"--- {oldname}\n", f"+++ {newname}\n"], False
    for o1, o2, n1, n2 in merged:
        so, sn = old[o1:o2], new[n1:n2]
        if so == sn:
            continue
        has_diff = True
        for grp in difflib.SequenceMatcher(None, so, sn, autojunk=False).get_grouped_opcodes(3):
            gi1, gi2, gj1, gj2 = grp[0][1] + o1, grp[-1][2] + o1, grp[0][3] + n1, grp[-1][4] + n1
            ol, nl = gi2 - gi1, gj2 - gj1
            out.append(f"@@ -{f'{gi1 + 1 if ol else gi1},{ol}' if ol != 1 else gi1 + 1} +{f'{gj1 + 1 if nl else gj1},{nl}' if nl != 1 else gj1 + 1} @@\n")
            for tag, a1, a2, b1, b2 in grp:
                if tag == "equal":
                    out.extend(_fmt_ln(" ", ln) for ln in so[a1:a2])
                elif tag in ("replace", "delete"):
                    out.extend(_fmt_ln("-", ln) for ln in so[a1:a2])
                if tag in ("replace", "insert"):
                    out.extend(_fmt_ln("+", ln) for ln in sn[b1:b2])
    return "".join(out) if has_diff else ""


def build_dual_channel_panel(
    repo: str | Path, base: str, golden: str, func_limit: int = 24, reg_limit: int = 10, *, base_files: dict[str, bytes] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Generate balanced dual-channel (`func` + `reg`) Patch-AST v3 mutant patches without touching disk."""
    norm_golden = (golden.rstrip("\n") + "\n") if golden and golden.strip() else ""
    if not norm_golden:
        return {}, {}
    raw_chunks = [c for c in re.split(r"(?m)(?=^diff --git )", norm_golden) if c.strip()]
    if base_files is None:
        needed = list(dict.fromkeys(
            m.group(1).split("\t", 1)[0].strip() for ch in raw_chunks if "new file mode " not in ch
            if (m := re.search(r"^\+\+\+ b/(.+)$", ch, re.M))
        ))
        base_files = _load_base_blobs_batch(Path(repo), base, needed)

    patched_blobs, chunks = _apply_unified_diff_in_memory(base_files, norm_golden)
    func_buckets: dict[str, list[tuple]] = {}
    reg_buckets: dict[str, list[tuple]] = {}
    files: dict[str, tuple[int, bytes, list[str], list[str], list[tuple], str]] = {}
    for idx, chunk in enumerate(chunks):
        m = re.search(r"^\+\+\+ b/(.+\.py)$", chunk, re.M)
        if not m:
            continue
        path = m.group(1).split("\t", 1)[0].strip()
        raw = patched_blobs.get(path, b"")
        src = raw.decode("utf-8", errors="replace")
        changed, anchors, pos, active, hi, cur_hl, hl_sets = set(), set(), 0, False, 0, set(), []
        for l in chunk.splitlines():
            h = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)", l)
            if h:
                if cur_hl:
                    hl_sets.append((hi, cur_hl))
                hi, cur_hl, pos, active = hi + 1, set(), int(h[1]), True
            elif active and l.startswith("+"):
                changed.add(pos)
                anchors.add(pos)
                cur_hl.add(pos)
                pos += 1
            elif active and l.startswith("-"):
                anchors.add(pos)
                cur_hl.add(pos)
            elif active and l.startswith(" "):
                pos += 1
        if cur_hl:
            hl_sets.append((hi, cur_hl))
        if not anchors:
            continue
        hspans = [(h_i, min(ls), max(ls)) for h_i, ls in hl_sets if ls]
        prefix = re.sub(r"^index .*\n", "", chunk.split("--- ", 1)[0], flags=re.M)
        old = [] if "new file mode " in prefix else base_files.get(path, b"").decode("utf-8", errors="replace").splitlines(True)
        gold_lines = src.splitlines(True)
        files[path] = (idx, raw, old, gold_lines, difflib.SequenceMatcher(None, old, gold_lines, autojunk=False).get_opcodes(), prefix)
        for line, end_line, a, b, v, sk, on_changed, dist in _sites_lazy(src, changed, sorted(anchors)):
            digest = hashlib.sha256(f"{path}:{a}:{b}:{v}".encode("utf-8")).hexdigest()
            if on_changed:
                bhi = next((h_i for h_i, lo, hi_ln in hspans if lo <= line <= hi_ln or lo <= end_line <= hi_ln), 0)
                func_buckets.setdefault(f"{path}::h{bhi}", []).append((
                    (0 if sk in (0, 2) else 1, line),
                    digest,
                    path,
                    line,
                    end_line,
                    a,
                    b,
                    v,
                    dist,
                    bhi,
                ))
            else:
                reg_buckets.setdefault(path, []).append(((dist, 0 if sk == 0 else 1, line), digest, path, line, end_line, a, b, v, dist, 0))

    patches, meta, covered_fh = {}, {}, set()
    def _emit(ch: str, ordered: list[tuple], limit: int) -> int:
        count = 0
        for _, digest, path, line, end_line, a, b, v, dist, bhi in ordered:
            if count >= limit:
                break
            idx, raw, old, gold_lines, base_ops, prefix = files[path]
            text = (raw[:a] + v.encode("utf-8") + raw[b:]).decode("utf-8", errors="replace")
            try:
                compile(text, path, "exec")
            except (ValueError, SyntaxError):
                continue
            body = _fast_unified_diff_mut(
                old,
                gold_lines,
                base_ops,
                line,
                end_line,
                text.splitlines(True),
                "/dev/null" if "new file mode " in prefix else f"a/{path}",
                f"b/{path}",
            )
            delta = (prefix + body) if body else ""
            if not delta or delta == chunks[idx]:
                continue
            full = "".join(chunks[:idx] + [delta] + chunks[idx + 1 :])
            if full == norm_golden:
                continue
            key = f"{ch}_{digest[:16]}"
            patches[key] = full
            meta[key] = {
                "channel": ch,
                "kind": "patch_ast_v3",
                "path": path,
                "line": line,
                "hunk_idx": bhi,
                "distance": dist,
                "replacement": v,
            }
            if ch == "func" and bhi > 0:
                covered_fh.add((path, bhi))
            count += 1
        return count

    func_emitted = _emit("func", _round_robin_ordered(func_buckets), func_limit)
    _emit("reg", _round_robin_ordered(reg_buckets), reg_limit)
    if func_limit > func_emitted:
        try:
            parsed = parse_unified_diff_hunks(norm_golden)
        except Exception:
            parsed = []
        for fobj in parsed:
            fpath = fobj["file"]
            for h_i, h in enumerate(fobj["hunks"], 1):
                if func_emitted >= func_limit:
                    break
                if not h.get("is_functional") or (fpath, h_i) in covered_fh:
                    continue
                rdiff = build_subset_patch(parsed, {x["id"] for ff in parsed for x in ff["hunks"] if x["id"] != h["id"]})
                if not rdiff.strip() or rdiff == norm_golden:
                    continue
                key = f"func_hunk_{hashlib.sha256(f'fallback_hunk:{fpath}:{h_i}:{rdiff}'.encode('utf-8')).hexdigest()[:11]}"
                patches[key] = rdiff
                meta[key] = {"channel": "func", "kind": "hunk_revert_fallback", "path": fpath, "hunk_idx": h_i, "distance": 0}
                func_emitted += 1
    return patches, meta


build_panel = build_dual_channel_panel
__all__ = ["_walk_runtime", "sites", "build_dual_channel_panel", "build_panel", "deduplicate_behavior_columns", "select_reg"]
