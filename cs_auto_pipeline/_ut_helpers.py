"""Shared blind UT generation helpers (inlined from deleted legacy `external_deps/comp_ut_src`)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from llm_client import call_llm_unified

GROUPS = ("single", "pair", "reg")
COUNTS = {"naive": 24, "prompt_comp": 24, "single": 20, "pair": 14, "reg": 6}
STRICT_POLICY = {
    "single": (
        "Write {n} standalone synchronous test_* functions (no arguments, helpers or decorators; ALL imports and local classes INSIDE each function). "
        "Match the execution/harness pattern shown in reproduce_script (e.g., if reproduce_script uses asyncio.run(...) with an async context manager, wrap each test in asyncio.run(...) with that exact context manager instead of blocking loops that can hang on assertion failure). "
        "Cover each user-observable requirement independently using minimal fresh public fixtures (one factor per test). "
        "GROUNDING RULE: Every assertion MUST trace directly to an observable public behavior explicitly stated in the supplied instruction/issue or demonstrated in reproduce_script. "
        "Do NOT invent unstated requirements, do NOT guess arbitrary behavior where the instruction is silent, and do NOT fabricate private attributes when public APIs exist. "
        "Each test must fail before the fix and pass afterward."
    ),
    "pair": (
        "Write {n} standalone synchronous test_* functions (no arguments, helpers or decorators; ALL imports and local classes INSIDE each function). "
        "Match the execution/harness pattern shown in reproduce_script (e.g., if reproduce_script uses asyncio.run(...) with an async context manager, wrap each test in asyncio.run(...) with that exact context manager instead of blocking loops that can hang on assertion failure). "
        "CRITICAL COMPOSITIONAL REQUIREMENT: Each test MUST execute ONE coherent multi-step end-to-end public workflow (Step 1 -> Step 2 -> Step 3) "
        "where the live state/artifacts produced by Step 1 directly drive Step 2 and Step 3, simultaneously exercising >=2 distinct behaviors or interacting subsystems stated in the instruction/reproduce_script. "
        "STRICTLY FORBIDDEN: (1) concatenating two unrelated checks into one function; (2) mutating or fabricating internal/private state attributes (e.g. direct dict/cache assignment) to bypass real public user actions/API calls; "
        "(3) asserting undocumented requirements not grounded in the supplied instruction or reproduce_script. "
        "Assert only observable public behavior; each test must fail before the fix and pass afterward."
    ),
    "reg": (
        "Write {n} standalone synchronous test_* functions (no arguments, helpers or decorators; ALL imports and local classes INSIDE each function). "
        "Match the execution/harness pattern shown in reproduce_script (e.g., if reproduce_script uses asyncio.run(...) with an async context manager, wrap each test in asyncio.run(...) with that exact context manager instead of blocking loops that can hang on assertion failure). "
        "Guard adjacent unchanged public behaviors across varied public APIs without contradicting the requested fix. Each test must pass BOTH before and after the fix."
    ),
}
_STOP_TOKS = frozenset({
    "from", "import", "return", "none", "true", "false", "self", "class", "with", "that", "this",
    "when", "then", "must", "should", "have", "does", "into", "only", "also", "text", "file",
    "line", "test", "python", "assert", "print", "async", "await",
})


def _excerpt_large(src: str, public_text: str, max_chars: int) -> str:
    if len(src) <= max_chars:
        return src
    toks = {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", public_text) if t.lower() not in _STOP_TOKS}
    lines = src.splitlines(True)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src[:max_chars]
    spans: list[tuple[int, int, int, str]] = []
    head_limit = min(3000, max(600, max_chars // 4))
    head_end, acc = 0, 0
    for i, ln in enumerate(lines, 1):
        acc += len(ln)
        if acc >= head_limit:
            head_end = i
            break
    head = "".join(lines[: head_end or len(lines)])
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            c_txt = "".join(lines[node.lineno - 1 : node.end_lineno])
            if len(c_txt) <= 6000 and any(t in c_txt for t in toks):
                spans.append((
                    sum(1 for t in toks if t in c_txt),
                    node.lineno,
                    node.end_lineno,
                    f"# class {node.name} (L{node.lineno}-L{node.end_lineno})\n" + c_txt,
                ))
            else:
                hdr = lines[node.lineno - 1]
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        s_txt = "".join(lines[sub.lineno - 1 : sub.end_lineno])
                        sc = sum(3 if t == sub.name else 1 for t in toks if t in s_txt)
                        if sc:
                            spans.append((
                                sc,
                                sub.lineno,
                                sub.end_lineno,
                                f"# {node.name}.{sub.name} (L{sub.lineno}-L{sub.end_lineno})\n" + hdr + s_txt,
                            ))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            f_txt = "".join(lines[node.lineno - 1 : node.end_lineno])
            sc = sum(3 if t == node.name else 1 for t in toks if t in f_txt)
            if sc:
                spans.append((sc, node.lineno, node.end_lineno, f"# {node.name} (L{node.lineno}-L{node.end_lineno})\n" + f_txt))
    if not spans:
        return src[:max_chars]
    spans.sort(key=lambda x: (-x[0], x[1]))
    chosen, budget = [], max_chars - len(head) - 200
    for _, s, _, txt in spans:
        if len(txt) <= budget:
            chosen.append((s, txt))
            budget -= len(txt) + 2
    chosen.sort(key=lambda x: x[0])
    return head + "\n# ... [ast-excerpted baseline sections relevant to public spec] ...\n" + "\n".join(t for _, t in chosen)


def context(
    task: dict[str, Any],
    repo: Path,
    base: str,
    max_chars: int = 65000,
    max_total_chars: int | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    ssot = ("instruction_file" in task) or ("instruction" in task)
    if ssot:
        legacy_keys = [k for k in ("problem_statement", "requirements", "interface") if task.get(k)]
        if legacy_keys:
            raise ValueError("single-source mode forbids separate " + ",".join(legacy_keys))
        instr = Path(task["instruction_file"]).read_text(encoding="utf-8") if "instruction_file" in task else str(task["instruction"])
        public: dict[str, str] = {"instruction": instr}
        if task.get("reproduce_file"):
            public["reproduce_script"] = Path(task["reproduce_file"]).read_text(encoding="utf-8")
        elif task.get("reproduce_script"):
            public["reproduce_script"] = str(task["reproduce_script"])
    else:
        public = {k: task.get(k, "") for k in ("problem_statement", "requirements", "interface")}
    explicit = "public_context_paths" in task
    pub_text = json.dumps(public, ensure_ascii=False)
    paths = task.get("public_context_paths") if explicit else re.findall(r"(?<![\w./-])[\w./-]+\.py\b", pub_text)
    if not isinstance(paths, list):
        raise ValueError("paths must be a list")
    raw_files: list[tuple[str, str]] = []
    for name in dict.fromkeys(paths):
        p = PurePosixPath(name)
        bad = (not re.fullmatch(r"[\w./-]+\.py", name) or p.is_absolute() or ".." in p.parts
               or any(x.lower() in (".git", "test", "tests", "solution", "solutions") for x in p.parts)
               or p.name.startswith("test_") or p.name.endswith("_test.py"))
        if bad:
            if explicit:
                raise ValueError("non-source context path")
            continue
        r = subprocess.run(["git", "-C", str(repo), "show", f"{base}:{name}"], capture_output=True)
        if r.returncode:
            if explicit:
                raise ValueError("missing public context: " + name)
        else:
            raw_files.append((name, r.stdout.decode("utf-8", errors="replace")))
    if not raw_files:
        raise ValueError("provide public_context_paths naming baseline source files")

    total_budget = max(4000, int(max_total_chars if max_total_chars is not None else max_chars))
    per_file_cap = min(max_chars, max(3000, total_budget // max(1, min(len(raw_files), 6))))
    blobs: dict[str, str] = {}
    remaining = total_budget
    for idx, (name, src) in enumerate(raw_files):
        if remaining < 800 and blobs:
            break
        files_left = len(raw_files) - idx
        fair_share = max(1200, remaining // max(1, min(files_left, 4)))
        cap = min(per_file_cap, remaining, max(fair_share, min(len(src), per_file_cap)))
        excerpt = _excerpt_large(src, pub_text, cap)
        if len(excerpt) > remaining:
            excerpt = excerpt[:remaining]
        blobs[name] = excerpt
        remaining -= len(excerpt)
    return public, blobs


def parse_group(raw: str, g: str, audit: dict[str, Any]) -> dict[str, str]:
    parts = re.split(r"(?m)(?=^(?:async )?def test_\w+\s*\()", raw)
    out: dict[str, str] = {}
    for i, part in enumerate(parts[1:], 1):
        key = f"test_{g}_{i:03}"
        a = audit[key] = {"group": g, "source_index": i, "kills": []}
        try:
            mod = ast.parse(part)
        except SyntaxError:
            segs = re.split(r"(?m)^(?=[^\s#])", part, maxsplit=2)
            try:
                mod = ast.parse(segs[1] if len(segs) > 1 else part)
            except (ValueError, SyntaxError) as e:
                a["reason"] = "invalid candidate: " + type(e).__name__
                continue
        try:
            n = mod.body[0]
            a["original"] = n.name
            if not isinstance(n, ast.FunctionDef) or ast.unparse(n.args) or (parts[i - 1].rstrip().splitlines() or [""])[-1].lstrip().startswith("@"):
                raise ValueError("not a standalone synchronous function")
            n.name = key
            out[key] = ast.unparse(n) + "\n"
            a["reason"] = "awaiting anchors"
        except (ValueError, SyntaxError, IndexError, AttributeError) as e:
            a["reason"] = "invalid candidate: " + type(e).__name__
    return out


def module(names: list[str], codes: dict[str, str]) -> str:
    return "\n".join(codes[t] for t in names)


def reg_budget(k: int, n: int) -> int:
    return min(k, 2, n, max(1, 15 * k // 100))


select_orthogonal_comp_ut = None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return (max(blocks, key=len).strip() if blocks else text.strip()) + "\n"


def call_llm(
    system: str,
    user: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_mode: str = "chat",
    bypass_proxy: bool = False,
    extra_headers: dict[str, str] | None = None,
    temperature: float = 0.2,
    max_tokens: int = 8192,
    timeout: int = 240,
    retries: int = 2,
    **_extra: Any,
) -> str:
    txt, _, _ = call_llm_unified(
        system, user, base_url=base_url, api_key=api_key, model=model,
        api_mode=api_mode, bypass_proxy=bypass_proxy, extra_headers=extra_headers,
        temperature=temperature, max_tokens=max_tokens, timeout=timeout, retries=retries,
    )
    return txt
