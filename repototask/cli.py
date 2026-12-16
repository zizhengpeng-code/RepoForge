#!/usr/bin/env python3
"""Unified developer-friendly CLI for RepoToTask."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_ROOT / "cs_auto_pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import _load_dotenv_file, _parse_dotenv_value  # noqa: E402

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {"REPOTOTASK_LLM_BASE_URL": "https://api.openai.com/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "gpt-4.1", "REPOTOTASK_MODEL_CHEAP": "gpt-4.1-mini", "REPOTOTASK_MODEL_FLASH": "gpt-4.1-nano", "OPENAI_API_KEY": "YOUR_OPENAI_API_KEY"},
    "openrouter": {"REPOTOTASK_LLM_BASE_URL": "https://openrouter.ai/api/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "anthropic/claude-sonnet-4", "REPOTOTASK_MODEL_CHEAP": "openai/gpt-4.1-mini", "REPOTOTASK_MODEL_FLASH": "google/gemini-2.5-flash", "OPENAI_API_KEY": "YOUR_OPENROUTER_API_KEY"},
    "deepseek": {"REPOTOTASK_LLM_BASE_URL": "https://api.deepseek.com/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "deepseek-reasoner", "REPOTOTASK_MODEL_CHEAP": "deepseek-chat", "REPOTOTASK_MODEL_FLASH": "deepseek-chat", "OPENAI_API_KEY": "YOUR_DEEPSEEK_API_KEY"},
    "qwen": {"REPOTOTASK_LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "qwen3-coder-plus", "REPOTOTASK_MODEL_CHEAP": "qwen-plus", "REPOTOTASK_MODEL_FLASH": "qwen-turbo", "OPENAI_API_KEY": "YOUR_DASHSCOPE_API_KEY"},
    "ollama": {"REPOTOTASK_LLM_BASE_URL": "http://localhost:11434/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "qwen2.5-coder:32b", "REPOTOTASK_MODEL_CHEAP": "qwen2.5-coder:14b", "REPOTOTASK_MODEL_FLASH": "qwen2.5-coder:7b", "OPENAI_API_KEY": "ollama"},
    "custom": {"REPOTOTASK_LLM_BASE_URL": "https://your-openai-compatible-gateway/v1", "REPOTOTASK_LLM_API_MODE": "chat", "REPOTOTASK_MODEL_STRONG": "your-strong-model", "REPOTOTASK_MODEL_CHEAP": "your-cheap-model", "REPOTOTASK_MODEL_FLASH": "your-fast-model", "OPENAI_API_KEY": "YOUR_API_KEY"},
}
_PATH_FLAGS = {
    "--out-dir",
    "--runs-dir",
    "--task-dir",
    "--run-dir",
    "--repo-dir",
    "--output",
    "--out-jsonl",
    "--out",
    "--experience-bank",
    "--failure-cards",
    "--bank-dir",
    "--github-token-file",
    "--query-file",
    "--test-file",
    "--repro-file",
    "--export-harbor",
    "--proof-dir",
}
_PLACEHOLDER_EXACT = {
    "your_api_key",
    "your_openai_api_key",
    "your_openrouter_api_key",
    "your_deepseek_api_key",
    "your_dashscope_api_key",
    "your_anthropic_api_key",
    "your_minimax_api_key",
    "your_token",
    "changeme",
    "change_me",
    "replace_me",
    "placeholder",
    "xxx",
    "xxxx",
    "sk-...",
    "ghp_...",
}
_PLACEHOLDER_PREFIXES = (
    "your_",
    "<your",
    "replace_",
    "change_me",
    "placeholder",
    "todo_",
    "sk-your-",
    "sk-placeholder",
    "sk-xxx",
    "ghp_optional",
    "ghp_your",
    "ghp_xxx",
    "ghp_placeholder",
)


def _ensure_pipeline_on_path() -> None:
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))


def _load_dotenv_into_env(env_path: Path, env: dict[str, str]) -> None:
    _load_dotenv_file(env_path, env)


def _build_subprocess_env(*, propagate_caller_env: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    if propagate_caller_env:
        preset = (env.get("REPOTOTASK_CALLER_CWD") or env.get("REPOFORGE_CALLER_CWD") or "").strip()
        caller_cwd = Path(preset).expanduser().resolve() if preset else Path.cwd().resolve()
        env.setdefault("REPOTOTASK_CALLER_CWD", str(caller_cwd))
        _load_dotenv_into_env(caller_cwd / ".env", env)
    return env


def _resolve_caller_path(raw: str) -> str:
    return str(Path(raw).expanduser().resolve())


def _resolve_repo_arg(repo: str) -> str:
    if "://" in repo or repo.startswith("git@"):
        return repo
    cand = Path(repo).expanduser()
    return str(cand.resolve()) if (repo.startswith(("./", "../", ".\\", "..\\", "~", "/")) or cand.is_absolute() or cand.exists()) else repo


def _resolve_profile_arg(profile: str) -> str:
    cand = Path(profile).expanduser()
    return str(cand.resolve()) if cand.is_file() else profile


def _resolve_passthrough_paths(passthrough: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(passthrough):
        tok = passthrough[i]
        if tok in _PATH_FLAGS and i + 1 < len(passthrough):
            out.extend([tok, _resolve_caller_path(passthrough[i + 1])])
            i += 2
            continue
        flag, eq, val = tok.partition("=")
        out.append(f"{flag}={_resolve_caller_path(val)}" if (eq and flag in _PATH_FLAGS) else tok)
        i += 1
    return out


def _is_placeholder_secret(val: str | None) -> bool:
    if not (s := (val or "").strip()):
        return True
    low = s.lower()
    return low in _PLACEHOLDER_EXACT or any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES) or (low.endswith("_api_key") and low.startswith("your")) or ("..." in low and low.startswith((
        "sk-",
        "ghp_",
        "gho_",
    )))


def _run_subprocess(cmd: list[str], *, cwd: Path | None = None, propagate_caller_env: bool = True) -> int:
    return int(subprocess.run(
        cmd,
        cwd=str(cwd or PIPELINE_DIR),
        env=_build_subprocess_env(propagate_caller_env=propagate_caller_env),
    ).returncode)


def _check_docker_image(image_name: str) -> bool:
    return bool(shutil.which("docker")) and subprocess.run(
        ["docker", "image", "inspect", image_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def cmd_doctor(args: argparse.Namespace) -> int:
    _ensure_pipeline_on_path()
    import config
    from llm_client import resolve_role_endpoint

    checks: list[tuple[str, str, str]] = [
        (
            "PASS" if sys.version_info >= (3, 10) else "FAIL",
            "Python >= 3.10",
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        ),
        ("PASS" if (g := shutil.which("git")) else "FAIL", "Git CLI", g or "Install git"),
    ]
    docker_ok = bool(shutil.which("docker")) and subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0
    checks.append((
        "PASS" if docker_ok else "WARN",
        "Docker daemon",
        "reachable" if docker_ok else "Not running (needed for Stage 1B/2/3/4; offline `repototask verify` still works)",
    ))

    base_img = config.BASE_RUNNER_IMAGE
    img_ok = docker_ok and _check_docker_image(base_img)
    alt_img = next(
        (cand for cand in ("repoforge-base:v1", "cs-general-base:v1") if docker_ok and not img_ok and base_img != cand and _check_docker_image(cand)),
        None,
    )
    checks.append(("PASS", "Base runner image", f"{base_img} (present)") if img_ok else ((
        "PASS",
        "Base runner image",
        f"{alt_img} present (set REPOTOTASK_BASE_IMAGE={alt_img} or re-tag: docker tag {alt_img} {base_img})",
    ) if alt_img else ("WARN", "Base runner image", f"{base_img} not built -> run: docker build -t {base_img} .")))

    strong_k, flash_k = (resolve_role_endpoint("packager")["api_key"] or "").strip(), (resolve_role_endpoint("precheck")["api_key"] or "").strip()
    strong_ok, flash_ok = bool(strong_k) and not _is_placeholder_secret(strong_k), bool(flash_k) and not _is_placeholder_secret(flash_k)
    cheap_extra = ""
    if config.CHEAP_BASE_URL or config.CHEAP_API_MODE:
        cheap_extra = f", cheap_base={config.CHEAP_BASE_URL or config.LLM_BASE_URL}, cheap_mode={config.CHEAP_API_MODE or config.LLM_API_MODE}"
    cfg_desc = f"configured (base={config.LLM_BASE_URL}, mode={config.LLM_API_MODE}, strong={config.MODEL_ASTRA}, cheap={config.MODEL_QWEN}, flash={config.MODEL_FLASH}{cheap_extra})"
    if strong_ok:
        checks.append(("PASS", "LLM API key", cfg_desc))
    elif strong_k:
        checks.append((
            "WARN",
            "LLM API key",
            "Placeholder strong API key detected (e.g. YOUR_*_API_KEY) -> replace OPENAI_API_KEY or REPOTOTASK_STRONG_API_KEY in .env with a real key before running LLM stages",
        ))
    elif flash_ok:
        checks.append(("PASS", "LLM API key", cfg_desc))
    elif flash_k:
        checks.append((
            "WARN",
            "LLM API key",
            "Placeholder API key detected (e.g. YOUR_*_API_KEY) -> replace OPENAI_API_KEY in .env with a real key before running LLM stages",
        ))
    else:
        checks.append(("WARN", "LLM API key", "Not set -> run `repototask init --provider openai` or export OPENAI_API_KEY=..."))

    gh_env = (os.environ.get("GITHUB_TOKEN") or "").strip() or (os.environ.get("GH_TOKEN") or "").strip()
    if (gh_env and not _is_placeholder_secret(gh_env)) or config.DEFAULT_GITHUB_TOKEN_FILE.is_file():
        checks.append(("PASS", "GitHub token (optional)", "configured"))
    elif gh_env:
        checks.append(("WARN", "GitHub token (optional)", "Placeholder GitHub token detected (optional; replace or unset GITHUB_TOKEN)"))
    else:
        checks.append(("INFO", "GitHub token (optional)", "Not set (optional; avoids GitHub API rate limits on large batches)"))

    if args.json:
        print(json.dumps({"checks": [{"status": s, "name": n, "detail": d} for s, n, d in checks]}, indent=2))
    else:
        print("RepoToTask Environment Doctor\n\n" + "\n".join(f"  [{s:4s}] {n:24s}  {d}" for s, n, d in checks) + "\n")
    return 1 if any(s == "FAIL" for s, _, _ in checks) else 0


def cmd_init(args: argparse.Namespace) -> int:
    preset, target = PROVIDER_PRESETS[args.provider], Path(args.output).expanduser().resolve()
    if target.exists() and not args.force:
        print(f"[SKIP] {target} already exists (pass --force to overwrite).")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# RepoToTask configuration (provider preset: {args.provider})",
            "# Generated by `repototask init`. Replace placeholder API keys before running.", "",
            *[f"{k}={preset[k]}" for k in (
                "OPENAI_API_KEY",
                "REPOTOTASK_LLM_BASE_URL",
                "REPOTOTASK_LLM_API_MODE",
                "REPOTOTASK_MODEL_STRONG",
                "REPOTOTASK_MODEL_CHEAP",
                "REPOTOTASK_MODEL_FLASH",
            )],
            "# Optional cross-gateway cheap solver overrides:",
            "# REPOTOTASK_CHEAP_BASE_URL=",
            "# REPOTOTASK_CHEAP_API_MODE=",
            "# REPOTOTASK_CHEAP_API_KEY=",
            "", "# Docker runner & caching", "REPOTOTASK_BASE_IMAGE=repototask-base:v1", "REPOTOTASK_DOCKER_PLATFORM=linux/amd64",
            "REPOTOTASK_AGENT_DRIVER=auto", "# REPOTOTASK_PROMPT_LANG=en  # en | zh", "# REPOTOTASK_RUNS_DIR=/path/to/runs", "# REPOTOTASK_WHEELHOUSE_DIR=/path/to/wheelhouse", "# REPOTOTASK_UV_CACHE_DIR=/path/to/uv-cache",
            "# GITHUB_TOKEN=ghp_optional_token_for_higher_rate_limits", "",
        ]
        target.write_text("\n".join(lines), encoding="utf-8")
        print(f"[OK] Wrote {target} using preset '{args.provider}'.")
    if args.build_image:
        dockerfile = REPO_ROOT / "Dockerfile" if (REPO_ROOT / "Dockerfile").is_file() else PIPELINE_DIR / "Dockerfile.base"
        build_cmd = ["docker", "build"]
        if plat := (
            os.environ.get("REPOTOTASK_DOCKER_PLATFORM")
            or os.environ.get("REPOFORGE_DOCKER_PLATFORM")
            or os.environ.get("CS_DOCKER_PLATFORM")
            or ""
        ).strip():
            build_cmd.extend(["--platform", plat])
        build_cmd.extend(["-f", str(dockerfile), "-t", args.image_tag, str(REPO_ROOT)])
        print(f"[DOCKER] Building {args.image_tag} from {dockerfile}...")
        if (rc := subprocess.run(build_cmd).returncode) != 0:
            return int(rc)
        print(f"[OK] Built Docker base image: {args.image_tag}")
    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    _ensure_pipeline_on_path()
    from experience_plugins import KNOWN_CANDIDATE_PLUGINS, KNOWN_EVAL_PLUGINS, KNOWN_PROMPT_PLUGINS, KNOWN_SELECTOR_PLUGINS, PROFILES_DIR, load_profile

    names = sorted(p.stem for p in PROFILES_DIR.glob("*.json"))
    slots = {
        "candidate": sorted(KNOWN_CANDIDATE_PLUGINS),
        "prompt_repro": sorted(KNOWN_PROMPT_PLUGINS),
        "selector": sorted(KNOWN_SELECTOR_PLUGINS),
        "eval": sorted(KNOWN_EVAL_PLUGINS),
    }
    if args.json:
        print(json.dumps(
            {
                "profiles": {n: json.loads((PROFILES_DIR / f"{n}.json").read_text(encoding="utf-8")) for n in names},
                "slots": slots,
                "plugins": {pn: {"slot": slot} for slot, pns in slots.items() for pn in pns},
            },
            indent=2,
            ensure_ascii=False,
        ))
        return 0
    print("=== Built-in Pipeline Profiles ===")
    for name in names:
        prof = load_profile(name)
        print(f"\n  * {name}\n    - Candidate : {', '.join(prof.candidate_plugins) or '(none)'}\n    - Prompt    : {', '.join(prof.prompt_plugins) or '(none)'}\n    - Selector  : {prof.selector_plugin} (panel={prof.params.get('panel_mode', 'patch_ast_v3')})\n    - Eval      : {prof.eval_plugin} (buckets={prof.params.get('bucket_mode', 'strict_reject')})")
    print("\n=== External Plugin Slots (Toggle via --enable-plugin / --disable-plugin) ===")
    for slot, items in slots.items():
        print(f"\n  [{slot}]\n" + "\n".join(f"    - {pn}" for pn in items))
    print()
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    from repototask.studio_server import serve_studio

    runs_dir = Path(_resolve_caller_path(args.runs_dir)) if args.runs_dir else (Path.cwd() / "pilot_runs")
    return serve_studio(
        runs_dir,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


def _dispatch_subprocess(
    script: str,
    args: argparse.Namespace,
    spec: list[tuple[str, str, str]],
    passthrough: list[str],
    *,
    positional: list[str] | None = None,
) -> int:
    cmd = [sys.executable, str(PIPELINE_DIR / script), *(positional or [])]
    for attr, flag, mode in spec:
        val: Any = getattr(args, attr, None)
        if mode == "flag" and val:
            cmd.append(flag)
        elif mode == "bool_opt" and val is not None:
            cmd.append(flag if val else f"--no-{flag.lstrip('-')}")
        elif mode == "val" and val is not None and val != "":
            cmd.extend([flag, str(val)])
        elif mode == "path" and val:
            cmd.extend([flag, _resolve_caller_path(str(val))])
        elif mode == "profile" and val:
            cmd.extend([flag, _resolve_profile_arg(str(val))])
        elif mode == "repeat":
            for item in val or []:
                cmd.extend([flag, str(item)])
        elif mode == "repeat_path":
            for item in val or []:
                cmd.extend([flag, _resolve_caller_path(str(item))])
        elif mode == "list" and val:
            cmd.extend([flag, *[str(x) for x in val]])
    return _run_subprocess(cmd + _resolve_passthrough_paths(passthrough))


_DISPATCH_TABLE: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    "eval": ("stage3_screen_models.py", [("run_dir", "--run-dir", "path"), ("profile", "--profile", "profile"), ("max_turns", "--max-turns", "val"), ("driver", "--agent-driver", "val"), ("drivers", "--drivers", "list"), ("experience_bank", "--experience-bank", "path"), ("include_bucketed", "--include-bucketed", "flag")]),
    "evolve": ("coevolution_flywheel.py", [("task_dir", "--task-dir", "path"), ("max_rounds", "--max-rounds", "val"), ("split", "--split", "val"), ("profile", "--profile", "profile"), ("prompt_lang", "--prompt-lang", "val"), ("auto_augment", "--auto-augment", "flag"), ("regrade", "--regrade", "flag"), ("apply_to_task", "--apply-to-task", "flag"), ("seed_ablation_traps", "--seed-ablation-traps", "flag"), ("bank_dir", "--bank-dir", "path")]),
    "snapshot": ("snapshot_replay.py", [("out_dir", "--out-dir", "path"), ("base_ref", "--base-ref", "val"), ("bucket", "--bucket", "val"), ("task_id", "--task-id", "val"), ("fix_ref", "--fix-ref", "val"), ("query", "--query", "val"), ("query_file", "--query-file", "path"), ("test_file", "--test-file", "path"), ("repro_file", "--repro-file", "path"), ("deidentify_query", "--deidentify-query", "flag"), ("export_harbor", "--export-harbor", "path"), ("preview", "--preview", "flag"), ("proof_dir", "--proof-dir", "path")]),
    "review": ("reviewer_mill.py", [("task_dir", "--task-dir", "path"), ("use_llm", "--use-llm", "flag"), ("run_mechanical_gate", "--run-mechanical-gate", "flag"), ("no_evolved", "--no-evolved", "flag")]),
}


def cmd_mine(args: argparse.Namespace, passthrough: list[str]) -> int:
    run_id = args.run_id or f"forge_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    spec = [
        ("runs_dir", "--runs-dir", "path"),
        ("profile", "--profile", "profile"),
        ("max_tasks", "--max-stage2", "val"),
        ("workers", "--stage2-workers", "val"),
        ("depth", "--depth", "val"),
        ("bucket_mode", "--bucket-mode", "val"),
        ("base_env_profile", "--base-env-profile", "val"),
        ("prompt_lang", "--prompt-lang", "val"),
        ("allow_reused_repos", "--allow-reused-repos", "flag"),
        ("exclude_benchmark_repos", "--exclude-benchmark-repos", "bool_opt"),
        ("skip_license_audit", "--skip-license-audit", "bool_opt"),
        ("skip_eval", "--skip-stage3", "flag"),
        ("split", "--split", "val"),
        ("experience_bank", "--experience-bank", "path"),
        ("failure_cards", "--failure-cards", "repeat_path"),
        ("enable_plugin", "--enable-plugin", "repeat"),
        ("disable_plugin", "--disable-plugin", "repeat"),
    ]
    pos = ["--run-id", run_id, "--repos", *[_resolve_repo_arg(r) for r in args.repos]]
    if args.coevolution_rounds > 0:
        pos.extend(["--coevolution-rounds", str(args.coevolution_rounds)])
        if args.coevolution_auto_augment:
            pos.append("--coevolution-auto-augment")
        if args.coevolution_apply_to_task:
            pos.append("--coevolution-apply-to-task")
        if args.coevolution_seed_ablation_traps:
            pos.append("--coevolution-seed-ablation-traps")
    return _dispatch_subprocess("run_pipeline.py", args, spec, passthrough, positional=pos)


def cmd_export(args: argparse.Namespace, passthrough: list[str]) -> int:
    spec = [
        ("format", "--format", "val"),
        ("out", "--out", "path"),
        ("task_dir", "--task-dir", "path"),
        ("run_dir", "--run-dir", "path"),
        ("source", "--source", "path"),
    ]
    if args.format == "harbor":
        spec += [
            ("preview", "--preview", "flag"),
            ("reward_mode", "--reward-mode", "val"),
            ("no_evolved", "--no-evolved", "flag"),
            ("no_copy_workspace", "--no-copy-workspace", "flag"),
            ("randomize_workspace", "--randomize-workspace", "flag"),
            ("bucket", "--bucket", "repeat"),
        ]
    return _dispatch_subprocess("harbor_export.py", args, spec, passthrough)


def _add_sub(sub, name: str, help_txt: str, args_spec: list[tuple[str, dict[str, Any]]]) -> None:
    sp = sub.add_parser(name, help=help_txt)
    for flag, kw in args_spec:
        sp.add_argument(flag, **kw)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="repototask",
        description="RepoToTask — Turn any Python repository into verified Docker coding tasks, anti-cheat blind test suites, and RLVR/DPO training data.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    _add_sub(
        sub,
        "doctor",
        "Check Docker, base runner image, LLM API key, and GitHub token",
        [("--json", {"action": "store_true", "help": "Output checks as JSON"})],
    )
    _add_sub(
        sub,
        "init",
        "Create .env from a provider preset and optionally build the base Docker image",
        [
            ("--provider", {"choices": sorted(PROVIDER_PRESETS), "default": "openai", "help": "LLM provider preset"}),
            ("--output", {"default": ".env", "help": "Target .env file path"}),
            ("--force", {"action": "store_true", "help": "Overwrite existing .env"}),
            ("--build-image", {"action": "store_true", "help": "Also build the universal base Docker image"}),
            ("--image-tag", {"default": "repototask-base:v1", "help": "Docker tag to build with --build-image"}),
        ],
    )
    _add_sub(
        sub,
        "profiles",
        "List built-in profiles and all 4 external plugin slots",
        [("--json", {"action": "store_true", "help": "Output profiles and plugin catalog as JSON"})],
    )
    _add_sub(sub, "mine", "Mine & package verified Docker tasks + blind tests from Python repos", [
        ("repos", {"nargs": "+", "help": "GitHub slugs (owner/repo), Git URLs, or local git repo paths"}), (
            "--run-id",
            {
                "default": None,
                "help": "Run folder name under --runs-dir (default: cs_auto_pipeline/runs in source checkout or ./repototask_runs when installed)",
            },
        ), ("--runs-dir", {"default": None, "help": "Parent directory for pipeline run outputs"}),
        (
            "--profile",
            {
                "default": "general_tiered",
                "help": "Profile: general_tiered | data_factory_tiered | code_sense | code_sense_k24 | path/to/custom.json",
            },
        ), ("--bucket-mode", {"default": None, "choices": ["tiered_archive", "strict_reject"], "help": "Override profile bucket mode"}),
        (
            "--base-env-profile",
            {"default": None, "choices": ["minimal", "web_async", "scientific", "legacy_21"], "help": "Override profile base env profile"},
        ), (
            "--prompt-lang",
            {"default": None, "choices": ["zh", "en"], "help": "Language for synthesized instructions and experience rules (zh | en)"},
        ), ("--max-tasks", {"type": int, "default": 4, "help": "Max candidates to package in Stage 2"}),
        (
            "--workers",
            {"type": int, "default": 2, "help": "Concurrent Stage 2 worker threads"},
        ), ("--depth", {"type": int, "default": 150, "help": "Git shallow clone depth"}),
        ("--allow-reused-repos", {"action": argparse.BooleanOptionalAction, "default": True, "help": "Allow re-mining repos while skipping already-frozen SHAs"}), (
            "--exclude-benchmark-repos",
            {
                "action": argparse.BooleanOptionalAction,
                "default": None,
                "help": "Exclude SWE-bench 12 and historical benchmark repos in Stage 0 (overrides profile)",
            },
        ), (
            "--skip-license-audit",
            {
                "action": argparse.BooleanOptionalAction,
                "default": None,
                "help": "Skip Stage 0 open-source license check (useful for private repositories)",
            },
        ), ("--skip-eval", {"action": "store_true", "help": "Stop after Stage 2 task freeze & bucketing"}),
        ("--split", {"default": "train_build", "choices": ["train_build", "held_out_eval"]}), (
            "--coevolution-rounds",
            {"type": int, "default": 0, "help": "Enable Stage 4 Verifier-Solver co-evolution rounds"},
        ),
        ("--coevolution-auto-augment", {"action": "store_true", "help": "Auto-synthesize gap tests in Stage 4"}), (
            "--coevolution-apply-to-task",
            {"action": "store_true", "help": "Promote converged evolved suite into tests/test_suite.py"},
        ), (
            "--coevolution-seed-ablation-traps",
            {"action": "store_true", "help": "When Stage 4 traps/ is empty, seed Stage 2 ablation patches for Mechanical Gate verification"},
        ),
        ("--experience-bank", {"default": None, "help": "Path to experience_bank.jsonl for blind Solver injection"}), (
            "--failure-cards",
            {"action": "append", "default": [], "help": "JSON/JSONL failure-pattern cards for targeted Stage 1A mining"},
        ),
        ("--enable-plugin", {"action": "append", "default": [], "help": "Enable an external plugin by name (repeatable)"}), (
            "--disable-plugin",
            {"action": "append", "default": [], "help": "Disable an external plugin by name (repeatable)"},
        ),
    ])
    _add_sub(
        sub,
        "eval",
        "Evaluate coding agents in --network none Docker containers",
        [
            ("--run-dir", {"required": True, "help": "Pipeline run directory containing stage2_report.json"}),
            ("--profile", {"default": "general_tiered"}),
            ("--driver", {"default": None, "choices": ["auto", "builtin_python", "claude_cli", "codex_cli", "custom_cmd"]}),
            ("--drivers", {"nargs": "+", "default": None, "help": "Multi-harness trajectory mixing"}),
            ("--experience-bank", {"default": None, "help": "Inject distilled cross-task rules from experience_bank.jsonl"}),
            ("--max-turns", {"type": int, "default": 55}),
            ("--include-bucketed", {"action": "store_true", "help": "Evaluate all tiered-bucketed tasks"}),
        ],
    )
    _add_sub(
        sub,
        "evolve",
        "Run Stage 4 Verifier-Solver Co-Evolution Flywheel on Stage 3 rollouts",
        [
            ("--task-dir", {"required": True, "help": "Frozen task directory containing model_trials/"}),
            ("--max-rounds", {"type": int, "default": 2}),
            ("--split", {"default": "train_build", "choices": ["train_build", "held_out_eval"]}),
            ("--profile", {"default": "general_tiered"}),
            ("--prompt-lang", {"default": None, "choices": ["zh", "en"], "help": "Language for distilled experience rules (zh | en)"}),
            (
                "--auto-augment",
                {"action": argparse.BooleanOptionalAction, "default": True, "help": "Synthesize gap tests for escaped defects"},
            ),
            (
                "--regrade",
                {"action": argparse.BooleanOptionalAction, "default": True, "help": "Re-grade rollouts in Docker with rollback guard"},
            ),
            ("--apply-to-task", {"action": "store_true", "help": "Overwrite tests/test_suite.py once converged"}),
            (
                "--seed-ablation-traps",
                {
                    "action": "store_true",
                    "help": "When traps/ is empty, seed Stage 2 surface_partial and single_file_reverts patches for Mechanical Gate verification",
                },
            ),
            ("--bank-dir", {"default": None, "help": "Directory for experience_bank.jsonl and hard_negatives.jsonl"}),
        ],
    )
    _add_sub(
        sub,
        "export",
        "Export frozen tasks to standard Harbor Task or DPO JSONL format",
        [
            ("--format", {"choices": ["harbor", "dpo-jsonl"], "default": "harbor"}),
            ("--task-dir", {"default": None, "help": "Single frozen task directory"}),
            ("--run-dir", {"default": None, "help": "Pipeline run directory (batch export)"}),
            ("--source", {"default": None, "help": "Source hard_negatives.jsonl or run_dir (for dpo-jsonl)"}),
            ("--out", {"required": True, "help": "Output directory (harbor) or .jsonl file (dpo-jsonl)"}),
            ("--reward-mode", {"choices": ["binary", "fractional"], "default": "binary"}),
            ("--no-evolved", {"action": "store_true", "help": "Ignore Stage 4 evolved suite"}),
            ("--preview", {"action": "store_true", "help": "Write a preview without task.toml"}),
            ("--no-copy-workspace", {"action": "store_true", "help": "Skip copying workspace/repo"}),
            ("--randomize-workspace", {"action": "store_true", "help": "Use randomized container path (/workspace/ws_<hash>)"}),
            ("--bucket", {"action": "append", "default": [], "help": "Filter by bucket name when batch-exporting"}),
        ],
    )
    _add_sub(
        sub,
        "snapshot",
        "Package a local Git workspace failure snapshot + fix diff into a replayable task",
        [
            ("repo_dir", {"help": "Path to local Git repository"}),
            ("--out-dir", {"default": "runs/snapshots", "help": "Destination directory for <task_id>/"}),
            ("--task-id", {"default": None, "help": "Custom task ID"}),
            ("--base-ref", {"default": "HEAD", "help": "Baseline Git ref before the fix"}),
            ("--fix-ref", {"default": None, "help": "Fixed Git ref (omit to capture working-tree diff)"}),
            ("--query", {"default": "", "help": "Natural-language problem description"}),
            ("--query-file", {"default": None, "help": "Read problem description from a file"}),
            ("--test-file", {"default": None, "help": "Custom pytest verifier file to bundle"}),
            ("--repro-file", {"default": None, "help": "Optional reproduce_issue.py script"}),
            ("--bucket", {"default": "rlvr_train"}),
            ("--deidentify-query", {"action": "store_true"}),
            ("--preview", {"action": "store_true", "help": "Write a preview without task.toml"}),
            ("--proof-dir", {"help": "Directory containing traps/ and alternatives/"}),
            ("--export-harbor", {"default": None, "help": "Also export directly to Harbor format in this directory"}),
        ],
    )
    _add_sub(
        sub,
        "review",
        "Run Oracle-Free Adversarial Reviewer Mill on a task (Spec / FN / FP audit)",
        [
            ("--task-dir", {"required": True, "help": "Frozen or snapshot task directory"}),
            ("--use-llm", {"action": "store_true", "help": "Enable optional LLM Reviewer pass"}),
            ("--no-evolved", {"action": "store_true", "help": "Review the frozen Stage 2 suite"}),
            ("--run-mechanical-gate", {"action": "store_true", "help": "Run Agent-Free Mechanical Gate in Docker"}),
        ],
    )
    _add_sub(sub, "verify", "Run the 6-gate zero-network self-test suite", [])
    _add_sub(
        sub,
        "ui",
        "Launch the local zero-dependency RepoToTask Studio web UI",
        [
            ("--runs-dir", {"default": None, "help": "Pipeline runs directory (default: ./pilot_runs)"}),
            ("--host", {"default": "127.0.0.1", "help": "Bind host address (default: 127.0.0.1)"}),
            ("--port", {"type": int, "default": 8765, "help": "Bind port (default: 8765)"}),
            ("--no-browser", {"action": "store_true", "help": "Do not automatically open the browser"}),
        ],
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, passthrough = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.command in ("doctor", "init", "profiles", "verify", "ui") and passthrough:
        parser.error(f"unrecognized arguments for '{args.command}': {' '.join(passthrough)}")
    direct = {"doctor": cmd_doctor, "init": cmd_init, "profiles": cmd_profiles, "ui": cmd_ui}
    if args.command in direct:
        return direct[args.command](args)
    if args.command == "verify":
        return _run_subprocess([sys.executable, str(PIPELINE_DIR / "verify_repo.py")], propagate_caller_env=False)
    if args.command == "mine":
        return cmd_mine(args, passthrough)
    if args.command == "export":
        return cmd_export(args, passthrough)
    if args.command in _DISPATCH_TABLE:
        script, spec = _DISPATCH_TABLE[args.command]
        return _dispatch_subprocess(
            script,
            args,
            spec,
            passthrough,
            positional=[_resolve_caller_path(args.repo_dir)] if args.command == "snapshot" else None,
        )
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
