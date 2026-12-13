#!/usr/bin/env python3
"""Minimal Phase 1 MVP: Blind-to-Patch synthesis & head-to-head Docker audit
comparing Orig-UT vs matched-count Naive-LLM-UT vs Minimal Comp-UT.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from docker_verifier import extract_files_from_container, run_batch_in_container

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Blind-to-Patch Context Extraction (NEVER reads golden.patch!)
# ---------------------------------------------------------------------------

def infer_public_context_paths(task: Dict[str, Any]) -> List[str]:
    """Infer relevant baseline repo paths strictly from test_patch and problem_statement.

    Strictly blind to `task['patch']` (golden.patch) to eliminate file-path leakage.
    """
    candidates: List[str] = []
    seen: Set[str] = set()

    def add(p: str) -> None:
        p = p.strip().lstrip("./")
        if p and p.endswith(".py") and p not in seen:
            seen.add(p)
            candidates.append(p)

    # 1) Test files modified in Orig-UT (test_patch)
    test_patch = task.get("test_patch", "")
    for m in re.finditer(r"^\+\+\+ b/([^\s]+)", test_patch, flags=re.MULTILINE):
        tpath = m.group(1)
        add(tpath)
        if "/tests/test_" in tpath:
            add(tpath.replace("/tests/test_", "/"))
            add(tpath.replace("/tests/test_", "/core/"))
        elif "/test/test_" in tpath:
            add(tpath.replace("/test/test_", "/"))

    # 2) Explicit .py paths mentioned in problem_statement
    prob = task.get("problem_statement", "")
    for m in re.finditer(r"([a-zA-Z0-9_]+(?:/[a-zA-Z0-9_]+)+\.py)", prob):
        add(m.group(1))

    # 3) Dotted module imports mentioned in test_patch (e.g. `from astropy.io.fits.header import ...`)
    for m in re.finditer(r"^\+?\s*(?:from|import)\s+([a-zA-Z0-9_.]+)", test_patch, flags=re.MULTILINE):
        mod = m.group(1)
        parts = mod.split(".")
        if len(parts) >= 2:
            add("/".join(parts) + ".py")
            add("/".join(parts[:-1]) + ".py")

    return candidates[:8]


# ---------------------------------------------------------------------------
# 2. LLM API Client (supports OpenAI /v1/responses and /v1/chat/completions)
# ---------------------------------------------------------------------------

def load_api_key(key_env: str = "COMP_UT_API_KEY", key_file: Optional[str] = None) -> str:
    val = os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY")
    if val:
        return val.strip()
    if key_file:
        txt = Path(key_file).expanduser().read_text(encoding="utf-8")
        m = re.search(r"(sk-[A-Za-z0-9_-]+)", txt)
        if m:
            return m.group(1)
    raise RuntimeError(f"No API key found in ${key_env}/$OPENAI_API_KEY or {key_file}")


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_mode: str = "responses",
    extra_headers: Optional[Dict[str, str]] = None,
    bypass_proxy: bool = False,
    timeout: int = 240,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if bypass_proxy
        else urllib.request.build_opener()
    )

    if api_mode == "responses":
        url = f"{base_url.rstrip('/')}/responses"
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user_prompt}]}],
            "stream": True,
        }
        headers.setdefault("Accept", "text/event-stream, application/json")
        headers.setdefault("Accept-Encoding", "identity")
        headers.setdefault("User-Agent", "codex-cli")
        headers.setdefault("Connection", "close")
    else:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

    req_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=req_bytes, headers=headers, method="POST")
            with opener.open(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in ctype or api_mode == "responses":
                    deltas: List[str] = []
                    final_text = ""
                    for raw in resp:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data: "):
                            continue
                        ds = line[6:].strip()
                        if ds == "[DONE]":
                            break
                        try:
                            ev = json.loads(ds)
                        except Exception:
                            continue
                        etype = ev.get("type", "")
                        if etype == "response.output_text.delta":
                            deltas.append(ev.get("delta", ""))
                        elif etype in ("response.completed", "response.done"):
                            resp_obj = ev.get("response") or ev
                            for item in resp_obj.get("output", []) or []:
                                if item.get("type") == "message":
                                    for c in item.get("content", []) or []:
                                        if c.get("type") in ("output_text", "text"):
                                            final_text += c.get("text", "")
                    text = final_text or "".join(deltas)
                    if text.strip():
                        return text
                    raise RuntimeError("Empty SSE response from /v1/responses")
                else:
                    body = json.loads(resp.read().decode("utf-8"))
                    return body["choices"][0]["message"]["content"]
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        # Return longest python block
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


# ---------------------------------------------------------------------------
# 3. Strictly Matched Prompts (Naive-LLM-UT vs Minimal Comp-UT)
# ---------------------------------------------------------------------------

NAIVE_SYSTEM = """You are a senior Python test engineer expanding unit test coverage for an open-source bug fix.
Output ONLY a single runnable Python pytest module inside one ```python ... ``` code block. No prose outside the code block."""

COMP_SYSTEM = """You are a senior Python verification engineer designing Compositional Behavioral Unit Tests (Comp-UT) for an open-source bug fix.
Output ONLY a single runnable Python pytest module inside one ```python ... ``` code block. No prose outside the code block."""


def build_user_prompt(
    mode: str,
    task: Dict[str, Any],
    context_files: Dict[str, str],
    n_tests: int = 16,
) -> str:
    ctx_parts = []
    for path, content in context_files.items():
        ctx_parts.append(f"### File: {path} (baseline before fix)\n```python\n{content[:12000]}\n```")
    ctx_blob = "\n\n".join(ctx_parts) if ctx_parts else "(No additional source snippets loaded.)"

    common_header = f"""Repository: {task['repo']} (version {task.get('version', '')})
Instance ID: {task['instance_id']}

## Issue Description
{task['problem_statement']}

## Original Unit Test Patch (Orig-UT)
```diff
{task['test_patch'][:8000]}
```

## Relevant Baseline Source Files (before fix)
{ctx_blob}
"""

    django_note = ""
    if task["repo"] == "django/django":
        django_note = (
            "\n5. This is a Django repo (pytest is NOT installed; tests are invoked as plain Python functions "
            "with `DJANGO_SETTINGS_MODULE=test_sqlite` and `django.setup()` already initialized). "
            "Do NOT import `pytest`; use plain `assert` or `try/except` checks and `django.test.utils.override_settings`."
        )

    if mode == "naive":
        instructions = f"""## Task
Write exactly {n_tests} standalone top-level test functions named `test_naive_01` through `test_naive_{n_tests:02d}` that thoroughly test the expected fixed behavior, edge cases, and regressions described in the issue.

## Hard Constraints
1. Every test MUST fail on the buggy baseline code (`nop`) and pass on any correct fix of the issue.
2. Use ONLY public APIs and standard behavior implied by the issue and Orig-UT (do NOT assert private helper names or implementation-specific internals).
3. Keep all {n_tests} tests self-contained, deterministic, fast (<0.5s each), and free of network access.
4. Do NOT use `@pytest.mark.parametrize` (write {n_tests} explicit `def test_naive_XX():` functions so each test has a unique name).{django_note}
"""
    elif mode == "comp":
        instructions = f"""## Task
Design exactly {n_tests} standalone top-level test functions named `test_comp_01` through `test_comp_{n_tests:02d}` strictly following the **Minimal Compositional Behavioral UT (Comp-UT)** design:

### Axiom 1 — Horizontal Factor Decoupling (4–5 Independent Behavioral Sub-Contracts)
- Decompose the issue's behavioral contract into **4 to 5 orthogonal sub-contracts / entry points / failure modes** (for example: distinct public entry points affected by the same bug, symmetric branches like deep vs shallow or read vs write, different data types/structures, mutation/state boundaries, or error/edge contracts).
- Group tests clearly with comments `# Group 1: ...` through `# Group 5: ...` (3–4 tests per group, totaling {n_tests}).
- **Strict Fixture Isolation**: Every test builds its own minimal fresh fixture from scratch so fixing sub-contract A makes Group A pass even if sub-contract B is still broken (zero cascade blocking across groups).

### Axiom 2 — Vertical Multi-Operation Compositional Invariants (Falsifying Shortcut Fixes)
- Within each group, DO NOT write trivial single-call duplicate checks. Each test must target and falsify a distinct shallow/shortcut engineering mistake by **chaining multiple lifecycle or state operations** (e.g., construct -> copy/transform/serialize -> mutate original -> check isolation & downstream ops; round-trip format/parse -> compute; combine with sibling APIs; repeated stateful invocations; symmetric branch equivalence).
- **Pure Public Behavioral Assertions**: Assert ONLY external public contracts (return values, dtypes, raised public exception classes, behavioral invariants; use set equality for unordered collections). NEVER assert private method names, internal cache attributes, or exact undocumented formatting.

## Hard Constraints
1. Every test MUST fail on the buggy baseline code (`nop`) and pass on any correct fix of the issue (be careful not to invent requirements outside the issue's contract!).
2. Keep all {n_tests} tests self-contained, deterministic, fast (<0.5s each), and free of network access.
3. Do NOT use `@pytest.mark.parametrize` (write {n_tests} explicit `def test_comp_XX():` functions so each test has a unique name).{django_note}
"""
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return common_header + "\n" + instructions


# ---------------------------------------------------------------------------
# 4. AST Pruner (keep module helpers + exact selected test functions)
# ---------------------------------------------------------------------------

def prune_test_module(source_code: str, keep_test_names: Sequence[str]) -> str:
    """Keep all imports/helpers/classes and ONLY the top-level `test_*` functions in keep_test_names."""
    keep_set = set(keep_test_names)
    tree = ast.parse(source_code)
    lines = source_code.splitlines(keepends=True)
    kept_chunks: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            if node.name not in keep_set:
                continue
        start = node.lineno - 1
        if getattr(node, "decorator_list", None):
            start = min(d.lineno - 1 for d in node.decorator_list)
        end = node.end_lineno
        kept_chunks.append("".join(lines[start:end]))
    return "\n\n".join(c.strip() for c in kept_chunks if c.strip()) + "\n"


# ---------------------------------------------------------------------------
# 5. Metrics (Unique Signature Ratio, Max Share, Inter/Intra-Tier Jaccard)
# ---------------------------------------------------------------------------

def jaccard_dist(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    return 1.0 - (len(a & b) / len(union))


def compute_suite_metrics(
    model_rows: List[Dict[str, Any]],
    suite_key: str,
    test_names: List[str],
) -> Dict[str, Any]:
    """Compute pass rates, fake-pass catch count, and failure-signature diversity metrics."""
    n_tests = len(test_names)
    orig_pass_models = [r for r in model_rows if r["orig_resolved"] is True]
    caught_orig_pass = []
    failing_sigs: List[Tuple[str, str, Set[str]]] = []

    tier_ut_rates: Dict[str, List[float]] = {"strong": [], "mid": [], "weak": []}
    tier_full_pass: Dict[str, List[int]] = {"strong": [], "mid": [], "weak": []}

    for r in model_rows:
        tmap: Dict[str, str] = r[suite_key]["tests"]
        passed = sum(1 for t in test_names if tmap.get(t) == "PASS")
        failed_set = {t for t in test_names if tmap.get(t) != "PASS"}
        ut_rate = passed / n_tests if n_tests else 0.0
        all_pass = (passed == n_tests and n_tests > 0 and r[suite_key]["applied"])

        tier_ut_rates[r["tier"]].append(ut_rate)
        tier_full_pass[r["tier"]].append(1 if all_pass else 0)

        if r["orig_resolved"] is True and not all_pass:
            caught_orig_pass.append({
                "model": r["model"],
                "tier": r["tier"],
                "passed": passed,
                "total": n_tests,
                "failed_tests": sorted(failed_set),
            })

        if failed_set:
            failing_sigs.append((r["model"], r["tier"], failed_set))

    # Signature diversity
    sig_tuples = [tuple(sorted(s)) for _, _, s in failing_sigs]
    n_fail = len(sig_tuples)
    if n_fail > 0:
        from collections import Counter
        cnt = Counter(sig_tuples)
        unique_ratio = len(cnt) / n_fail
        max_share = cnt.most_common(1)[0][1] / n_fail
    else:
        unique_ratio = 0.0
        max_share = 0.0

    # Pairwise Jaccard across failing models (inter-tier vs intra-tier)
    inter_dists: List[float] = []
    intra_dists: List[float] = []
    all_pair_dists: List[float] = []
    for i in range(len(failing_sigs)):
        for j in range(i + 1, len(failing_sigs)):
            _, ti, si = failing_sigs[i]
            _, tj, sj = failing_sigs[j]
            d = jaccard_dist(si, sj)
            all_pair_dists.append(d)
            if ti == tj:
                intra_dists.append(d)
            else:
                inter_dists.append(d)

    mean_inter = sum(inter_dists) / len(inter_dists) if inter_dists else None
    mean_intra = sum(intra_dists) / len(intra_dists) if intra_dists else None
    mean_all = sum(all_pair_dists) / len(all_pair_dists) if all_pair_dists else 0.0

    return {
        "n_tests": n_tests,
        "orig_pass_count": len(orig_pass_models),
        "caught_orig_pass_count": len(caught_orig_pass),
        "caught_orig_pass_details": caught_orig_pass,
        "tier_mean_ut_rate": {k: round(sum(v) / max(1, len(v)), 4) for k, v in tier_ut_rates.items()},
        "tier_full_pass": {k: f"{sum(v)}/{len(v)}" for k, v in tier_full_pass.items()},
        "n_failing_models": n_fail,
        "unique_sig_ratio": round(unique_ratio, 4),
        "max_sig_share": round(max_share, 4),
        "mean_pairwise_jaccard": round(mean_all, 4),
        "mean_inter_tier_jaccard": round(mean_inter, 4) if mean_inter is not None else None,
        "mean_intra_tier_jaccard": round(mean_intra, 4) if mean_intra is not None else None,
    }


# ---------------------------------------------------------------------------
# 6. End-to-End Single-Task Driver
# ---------------------------------------------------------------------------

def run_task(
    task: Dict[str, Any],
    submissions: List[Dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    api_mode: str,
    bypass_proxy: bool,
    extra_headers: Dict[str, str],
    n_tests: int = 16,
    skip_synth: bool = False,
) -> Dict[str, Any]:
    tid = task["instance_id"]
    is_django = task["repo"] == "django/django"
    tdir = RUNS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ {tid} ({task['repo']}) ================", flush=True)

    # Step 1: Blind context extraction
    ctx_cache = tdir / "blind_context.json"
    if ctx_cache.exists():
        ctx_files = json.loads(ctx_cache.read_text(encoding="utf-8"))
    else:
        rel_paths = infer_public_context_paths(task)
        print(f"[1/4] Extracting blind baseline files: {rel_paths}", flush=True)
        ctx_files = extract_files_from_container(tid, rel_paths)
        ctx_cache.write_text(json.dumps(ctx_files, indent=2), encoding="utf-8")
        print(f"      Loaded {len(ctx_files)} files: {list(ctx_files.keys())}", flush=True)

    # Step 2: Synthesize raw Naive-LLM-UT and Minimal Comp-UT (strictly blind to golden.patch)
    raw_codes: Dict[str, str] = {}
    for mode, sys_prompt in [("naive", NAIVE_SYSTEM), ("comp", COMP_SYSTEM)]:
        raw_path = tdir / f"raw_{mode}.py"
        if skip_synth and raw_path.exists():
            raw_codes[mode] = raw_path.read_text(encoding="utf-8")
            print(f"[2/4] Reusing cached {raw_path.name}", flush=True)
        else:
            print(f"[2/4] Synthesizing {mode} ({n_tests} tests) via {model}...", flush=True)
            user_prompt = build_user_prompt(mode, task, ctx_files, n_tests=n_tests)
            reply = call_llm(
                sys_prompt,
                user_prompt,
                base_url=base_url,
                api_key=api_key,
                model=model,
                api_mode=api_mode,
                extra_headers=extra_headers,
                bypass_proxy=bypass_proxy,
            )
            (tdir / f"raw_{mode}_reply.txt").write_text(reply, encoding="utf-8")
            code = extract_python_code(reply)
            raw_path.write_text(code, encoding="utf-8")
            raw_codes[mode] = code

    # Step 3: Deterministic filter: fail(nop) && pass(golden)
    print("[3/4] Filtering raw tests against nop (must fail) and golden (must pass)...", flush=True)
    gate_res = run_batch_in_container(
        tid,
        test_files={"naive_raw": raw_codes["naive"], "comp_raw": raw_codes["comp"]},
        patches={"nop": "", "golden": task["patch"]},
        is_django=is_django,
    )
    (tdir / "gate_results.json").write_text(json.dumps(gate_res, indent=2), encoding="utf-8")

    valid_tests: Dict[str, List[str]] = {}
    for mode in ("naive", "comp"):
        sk = f"{mode}_raw"
        nop_t = gate_res["nop"][sk]["tests"]
        gold_t = gate_res["golden"][sk]["tests"]
        valid = sorted(
            t for t in gold_t
            if gold_t.get(t) == "PASS" and nop_t.get(t) in ("FAIL", "ERROR")
        )
        valid_tests[mode] = valid
        print(
            f"      {mode:5s}: total_collected={len(gold_t)}, "
            f"gold_pass={sum(1 for v in gold_t.values() if v == 'PASS')}, "
            f"valid(nop_fail & gold_pass)={len(valid)}",
            flush=True,
        )

    matched_k = min(len(valid_tests["naive"]), len(valid_tests["comp"]))
    print(f"      Matched count K = min({len(valid_tests['naive'])}, {len(valid_tests['comp'])}) = {matched_k}", flush=True)

    if matched_k == 0:
        out = {
            "instance_id": tid,
            "repo": task["repo"],
            "yield_naive": len(valid_tests["naive"]),
            "yield_comp": len(valid_tests["comp"]),
            "matched_k": 0,
            "status": "ZERO_MATCHED_TESTS",
        }
        (tdir / "audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    # Prune both suites to matched_k (preserving order)
    naive_keep = valid_tests["naive"][:matched_k]
    comp_keep = valid_tests["comp"][:matched_k]
    naive_matched_code = prune_test_module(raw_codes["naive"], naive_keep)
    comp_matched_code = prune_test_module(raw_codes["comp"], comp_keep)
    (tdir / "matched_naive.py").write_text(naive_matched_code, encoding="utf-8")
    (tdir / "matched_comp.py").write_text(comp_matched_code, encoding="utf-8")

    # Step 4: Batch-evaluate all 12 public model submissions inside ONE container
    print(f"[4/4] Re-scoring {len(submissions)} public model submissions on matched K={matched_k} suites...", flush=True)
    sub_patches: Dict[str, str] = {}
    for sub in submissions:
        pfile = DATA_DIR / "submissions" / tid / sub["model"] / "patch.diff"
        sub_patches[sub["model"]] = pfile.read_text(encoding="utf-8") if pfile.exists() else ""

    eval_res = run_batch_in_container(
        tid,
        test_files={"naive_matched": naive_matched_code, "comp_matched": comp_matched_code},
        patches=sub_patches,
        is_django=is_django,
    )
    (tdir / "submissions_eval.json").write_text(json.dumps(eval_res, indent=2), encoding="utf-8")

    model_rows = []
    for sub in submissions:
        mname = sub["model"]
        model_rows.append({
            "model": mname,
            "tier": sub["tier"],
            "orig_resolved": sub["orig_resolved"],
            "naive_matched": eval_res[mname]["naive_matched"],
            "comp_matched": eval_res[mname]["comp_matched"],
        })

    naive_metrics = compute_suite_metrics(model_rows, "naive_matched", naive_keep)
    comp_metrics = compute_suite_metrics(model_rows, "comp_matched", comp_keep)

    out = {
        "instance_id": tid,
        "repo": task["repo"],
        "yield_naive": len(valid_tests["naive"]),
        "yield_comp": len(valid_tests["comp"]),
        "matched_k": matched_k,
        "naive_tests": naive_keep,
        "comp_tests": comp_keep,
        "naive_metrics": naive_metrics,
        "comp_metrics": comp_metrics,
        "status": "OK",
    }
    (tdir / "audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"  -> Naive (K={matched_k}): caught OrigPass={naive_metrics['caught_orig_pass_count']}/{naive_metrics['orig_pass_count']}, "
        f"uniqSig={naive_metrics['unique_sig_ratio']}, maxShare={naive_metrics['max_sig_share']}, "
        f"jaccard={naive_metrics['mean_pairwise_jaccard']} | tiers={naive_metrics['tier_mean_ut_rate']}",
        flush=True,
    )
    print(
        f"  -> Comp  (K={matched_k}): caught OrigPass={comp_metrics['caught_orig_pass_count']}/{comp_metrics['orig_pass_count']}, "
        f"uniqSig={comp_metrics['unique_sig_ratio']}, maxShare={comp_metrics['max_sig_share']}, "
        f"jaccard={comp_metrics['mean_pairwise_jaccard']} | tiers={comp_metrics['tier_mean_ut_rate']}",
        flush=True,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal Comp-UT vs Naive-LLM-UT MVP Runner")
    p.add_argument("--tasks", nargs="+", required=True, help="Instance IDs to run")
    p.add_argument("--base-url", default=os.environ.get("COMP_UT_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--model", default=os.environ.get("COMP_UT_MODEL", "gpt-4.1"))
    p.add_argument("--api-mode", choices=["responses", "chat"], default="chat")
    p.add_argument("--key-file", default=None)
    p.add_argument("--bypass-proxy", action="store_true")
    p.add_argument("--extra-header", action="append", default=[], help="Key:Value")
    p.add_argument("--n-tests", type=int, default=16)
    p.add_argument("--skip-synth", action="store_true")
    args = p.parse_args()

    api_key = "" if args.skip_synth else load_api_key(key_file=args.key_file)
    extra_headers: Dict[str, str] = {}
    for h in args.extra_header:
        k, v = h.split(":", 1)
        extra_headers[k.strip()] = v.strip()

    all_tasks = {
        r["instance_id"]: r
        for r in map(json.loads, (DATA_DIR / "swebench_verified.jsonl").read_text(encoding="utf-8").splitlines())
        if r
    }
    orig_matrix = json.loads((DATA_DIR / "mvp10_orig_matrix.json").read_text(encoding="utf-8"))

    summaries = []
    for tid in args.tasks:
        if tid not in all_tasks:
            raise KeyError(f"Unknown instance_id: {tid}")
        subs = orig_matrix["by_task"].get(tid, [])
        if not subs:
            raise RuntimeError(f"No downloaded submissions for {tid}; run fetch_public_patches.py first.")
        try:
            s = run_task(
                all_tasks[tid],
                subs,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                api_mode=args.api_mode,
                bypass_proxy=args.bypass_proxy,
                extra_headers=extra_headers,
                n_tests=args.n_tests,
                skip_synth=args.skip_synth,
            )
        except Exception as exc:
            print(f"[ERROR] {tid} failed: {exc}", flush=True)
            s = {"instance_id": tid, "status": "ERROR", "error": str(exc)}
        summaries.append(s)

    out_path = RESULTS_DIR / "mvp_summary.json"
    out_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nSaved combined MVP summary to {out_path}")


if __name__ == "__main__":
    main()
