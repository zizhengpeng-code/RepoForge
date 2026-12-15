"""Textual source-hunk ablations, always relative to the original base tree."""
from __future__ import annotations

import ast
import random
import re
import textwrap
from pathlib import PurePosixPath

from rules_registry import is_test_path

RANGE = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)')
_STR_RE = re.compile(r'''(?i)^[ru]*(?:"|')''')


def _kind(lines: list[str], side: str) -> str:
    rel = [s for s in lines if s[0] in (" ", side)]
    changed = {i for i, s in enumerate(rel) if s.startswith(side) and s[1:].strip() and not s[1:].lstrip().startswith("#")}
    if not changed:
        return "trivia"
    kinds: set[str] = set()
    for i, s in enumerate(rel):
        first = s[1:].lstrip()
        is_imp = first.startswith(("from ", "import "))
        if not is_imp and not _STR_RE.match(first):
            continue
        for j in range(i, len(rel)):
            try:
                body = ast.parse(textwrap.dedent("".join(x[1:] for x in rel[i : j + 1])).lstrip()).body
            except (SyntaxError, ValueError):
                if j == i and not (first.rstrip().endswith(("(", "\\")) or '"""' in first or "'''" in first):
                    break
                continue
            if body and all(isinstance(n, (ast.Import, ast.ImportFrom)) if is_imp else (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)) for n in body):
                hit = changed.intersection(range(i, j + 1))
                if hit and is_imp:
                    kinds.add("import")
                changed -= hit
            break
    return "code" if changed else ("import" if kinds else "trivia")


def parse_unified_diff_hunks(diff_text: str) -> list[dict]:
    raw = (diff_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [s + "\n" for s in raw[:-1]] + ([raw[-1] + "\n"] if raw[-1] else [])
    files, pending, f, i = [], [], None, 0
    while i < len(lines):
        s, i = lines[i], i + 1
        if s.startswith("diff --git "):
            pending, f = [s], None
        elif s.startswith("--- ") and i < len(lines) and lines[i].startswith("+++ "):
            target, i = lines[i], i + 1
            a, b = s[4:].rstrip("\r\n").split("\t")[0].strip('"'), target[4:].rstrip("\r\n").split("\t")[0].strip('"')
            f = {"file": re.sub(r"^[ab]/", "", a if b == "/dev/null" else b), "preamble": pending + [s, target], "hunks": []}
            files.append(f)
            pending = []
        elif s.startswith("@@ "):
            m = RANGE.match(s)
            if f is None or not m:
                raise ValueError("invalid hunk header")
            old, oc, new, nc = [int(v) if v is not None else 1 for v in m.groups()[:4]]
            left, right, body = oc, nc, []
            while left or right:
                if i >= len(lines) or lines[i][0] not in " +-\\":
                    raise ValueError("short hunk")
                ln, i = lines[i], i + 1
                body.append(ln)
                left -= ln[0] in " -"
                right -= ln[0] in " +"
                if min(left, right) < 0:
                    raise ValueError("bad hunk counts")
            if i < len(lines) and lines[i].startswith("\\ No newline"):
                body.append(lines[i])
                i += 1
            p = PurePosixPath(f["file"])
            kinds = {_kind(body, k) for k in "+-"} if (p.suffix == ".py" and not is_test_path(f["file"])) else set()
            f["hunks"].append({
                "id": f"f{len(files)}h{len(f['hunks']) + 1}",
                "file": str(p),
                "header": s,
                "lines": body,
                "old": old,
                "old_count": oc,
                "new_count": nc,
                "suffix": m[5].rstrip("\r\n"),
                "is_functional": "code" in kinds,
                "is_import_only": "import" in kinds and "code" not in kinds,
            })
        elif pending:
            pending.append(s)
    return files


def build_subset_patch(parsed_files: list[dict], keep_hunk_ids: set[str]) -> str:
    out: list[str] = []
    for f in parsed_files:
        hs = f["hunks"]
        active = any(h["is_functional"] and h["id"] in keep_hunk_ids for h in hs)
        chosen = [h for h in hs if h["id"] in keep_hunk_ids or (active and h["is_import_only"])]
        if not chosen:
            continue
        out.extend(s for s in f["preamble"] if not s.startswith("index ") or len(chosen) == len(hs))
        delta = 0
        for h in chosen:
            old, oc, nc = h["old"], h["old_count"], h["new_count"]
            out.append(f"@@ -{old},{oc} +{old + delta + (oc == 0) - (nc == 0)},{nc} @@{h['suffix']}\n")
            out.extend(h["lines"])
            delta += nc - oc
    return "".join(out)


def generate_single_hunk_reversions(diff_text: str) -> dict[str, str]:
    fs = parse_unified_diff_hunks(diff_text)
    all_ids = {h["id"] for f in fs for h in f["hunks"]}
    return {"revert_" + h["id"]: build_subset_patch(fs, all_ids - {h["id"]}) for f in fs for h in f["hunks"] if h["is_functional"]}


def generate_hunk_ladder_patches(diff_text: str, seed: int = 42) -> list[dict]:
    fs = parse_unified_diff_hunks(diff_text)
    ids = [h["id"] for f in fs for h in f["hunks"] if h["is_functional"]]
    n, rng = len(ids), random.Random(seed)
    row = lambda name, prog, kept, patch: {"name": name, "progress": prog, "kept_hunks": sorted(kept), "total_hunks": n, "patch": patch}
    out = [row("nop", 0, [], "")]
    for k in sorted({max(1, min(n - 1, int(n * r + 0.5))) for r in (0.25, 0.5, 0.75)}):
        if k >= n:
            continue
        a = set(rng.sample(ids, k))
        b = (a - {rng.choice(sorted(a))}) | {rng.choice(sorted(set(ids) - a))}
        for j, subset in enumerate((a, b), 1):
            out.append(row(f"keep_{k}_{j}", k / n, subset, build_subset_patch(fs, subset)))
    return out + [row("golden", 1, ids, diff_text)]
