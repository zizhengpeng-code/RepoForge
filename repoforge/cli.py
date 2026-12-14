#!/usr/bin/env python3
"""Unified developer-friendly CLI for RepoForge.

Subcommands:
  repoforge doctor     Check Docker, base image, LLM API key, and GitHub token
  repoforge init       Generate .env from a provider preset (and optionally build Docker base)
  repoforge profiles   List built-in profiles and all 4 external plugin slots
  repoforge mine       Mine & freeze verified Docker tasks + blind tests from Python repos
  repoforge eval       Evaluate coding agents in --network none Docker containers
  repoforge evolve     Run Stage 4 Verifier-Solver Co-Evolution Flywheel on agent rollouts
  repoforge export     Export frozen tasks to Harbor Task or TRL/verl DPO JSONL format
  repoforge snapshot   Package any local Git workspace failure + fix diff into a replayable task
  repoforge review     Run Oracle-Free Adversarial Reviewer Mill (Spec / FN / FP audit)
  repoforge verify     Run the 5-gate zero-network self-test suite
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_ROOT / "cs_auto_pipeline"

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "openai": {
        "REPOFORGE_LLM_BASE_URL": "https://api.openai.com/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "gpt-4.1",
        "REPOFORGE_MODEL_CHEAP": "gpt-4.1-mini",
        "REPOFORGE_MODEL_FLASH": "gpt-4.1-nano",
        "OPENAI_API_KEY": "YOUR_OPENAI_API_KEY",
    },
    "openrouter": {
        "REPOFORGE_LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "anthropic/claude-sonnet-4",
        "REPOFORGE_MODEL_CHEAP": "openai/gpt-4.1-mini",
        "REPOFORGE_MODEL_FLASH": "google/gemini-2.5-flash",
        "OPENAI_API_KEY": "YOUR_OPENROUTER_API_KEY",
    },
    "deepseek": {
        "REPOFORGE_LLM_BASE_URL": "https://api.deepseek.com/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "deepseek-reasoner",
        "REPOFORGE_MODEL_CHEAP": "deepseek-chat",
        "REPOFORGE_MODEL_FLASH": "deepseek-chat",
        "OPENAI_API_KEY": "YOUR_DEEPSEEK_API_KEY",
    },
    "qwen": {
        "REPOFORGE_LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "qwen3-coder-plus",
        "REPOFORGE_MODEL_CHEAP": "qwen-plus",
        "REPOFORGE_MODEL_FLASH": "qwen-turbo",
        "OPENAI_API_KEY": "YOUR_DASHSCOPE_API_KEY",
    },
    "ollama": {
        "REPOFORGE_LLM_BASE_URL": "http://localhost:11434/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "qwen2.5-coder:32b",
        "REPOFORGE_MODEL_CHEAP": "qwen2.5-coder:14b",
        "REPOFORGE_MODEL_FLASH": "qwen2.5-coder:7b",
        "OPENAI_API_KEY": "ollama",
    },
    "custom": {
        "REPOFORGE_LLM_BASE_URL": "https://your-openai-compatible-gateway/v1",
        "REPOFORGE_LLM_API_MODE": "chat",
        "REPOFORGE_MODEL_STRONG": "your-strong-model",
        "REPOFORGE_MODEL_CHEAP": "your-cheap-model",
        "REPOFORGE_MODEL_FLASH": "your-fast-model",
        "OPENAI_API_KEY": "YOUR_API_KEY",
    },
}


def _ensure_pipeline_on_path() -> None:
    p = str(PIPELINE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a `.env` value: unwrap matching quotes (with `\\"` escapes in double quotes)
    or strip unquoted trailing `# comment`."""
    v = raw_val.strip()
    if not v:
        return ""
    if v[0] == '"':
        chars: list[str] = []
        i = 1
        while i < len(v):
            ch = v[i]
            if ch == "\\" and i + 1 < len(v):
                nxt = v[i + 1]
                if nxt == '"':
                    chars.append('"')
                elif nxt == "\\":
                    chars.append("\\")
                elif nxt == "n":
                    chars.append("\n")
                elif nxt == "t":
                    chars.append("\t")
                else:
                    chars.append("\\")
                    chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                return "".join(chars)
            chars.append(ch)
            i += 1
        return "".join(chars).strip()
    if v[0] == "'":
        end_idx = v.find("'", 1)
        if end_idx != -1:
            return v[1:end_idx]
        return v[1:].strip()
    if v.startswith("#"):
        return ""
    return re.sub(r"\s+#.*$", "", v).strip()


def _load_dotenv_into_env(env_path: Path, env: dict[str, str]) -> None:
    """Populate `env` from `env_path` without overriding already-set non-empty variables."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            line = re.sub(r"^export\s+", "", line)
            k, _, raw_v = line.partition("=")
            k = k.strip()
            v = _parse_dotenv_value(raw_v)
            if k and not env.get(k):
                env[k] = v
    except OSError:
        return


def _build_subprocess_env(*, propagate_caller_env: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    if propagate_caller_env:
        preset_cwd = (env.get("REPOFORGE_CALLER_CWD") or "").strip()
        if preset_cwd:
            caller_cwd = Path(preset_cwd).expanduser().resolve()
        else:
            caller_cwd = Path.cwd().resolve()
            env["REPOFORGE_CALLER_CWD"] = str(caller_cwd)
        _load_dotenv_into_env(caller_cwd / ".env", env)
    return env


def _resolve_caller_path(raw: str) -> str:
    return str(Path(raw).expanduser().resolve())


def _resolve_repo_arg(repo: str) -> str:
    """Resolve local repo paths relative to caller CWD; preserve GitHub slugs and Git URLs."""
    if "://" in repo or repo.startswith("git@"):
        return repo
    cand = Path(repo).expanduser()
    explicit_local = (
        repo.startswith(("./", "../", ".\\", "..\\", "~", "/"))
        or cand.is_absolute()
    )
    if explicit_local or cand.exists():
        return str(cand.resolve())
    return repo


def _resolve_profile_arg(profile: str) -> str:
    cand = Path(profile).expanduser()
    if cand.is_file():
        return str(cand.resolve())
    return profile


def _resolve_passthrough_paths(passthrough: list[str]) -> list[str]:
    """Resolve known path-taking flags if passed through from caller CWD."""
    path_flags = {
        "--out-dir", "--task-dir", "--run-dir", "--repo-dir",
        "--output", "--out-jsonl", "--out", "--experience-bank",
        "--failure-cards", "--bank-dir", "--github-token-file",
        "--query-file", "--test-file", "--repro-file", "--export-harbor",
    }
    out: list[str] = []
    i = 0
    while i < len(passthrough):
        tok = passthrough[i]
        if tok in path_flags and i + 1 < len(passthrough):
            out.append(tok)
            out.append(_resolve_caller_path(passthrough[i + 1]))
            i += 2
            continue
        matched_eq = False
        for pf in path_flags:
            if tok.startswith(pf + "="):
                out.append(f"{pf}={_resolve_caller_path(tok.split('=', 1)[1])}")
                matched_eq = True
                break
        if not matched_eq:
            out.append(tok)
        i += 1
    return out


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


def _is_placeholder_secret(val: str | None) -> bool:
    s = (val or "").strip()
    if not s:
        return True
    low = s.lower()
    if low in _PLACEHOLDER_EXACT:
        return True
    if any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES):
        return True
    if low.endswith("_api_key") and low.startswith("your"):
        return True
    if "..." in low and (low.startswith("sk-") or low.startswith("ghp_") or low.startswith("gho_")):
        return True
    return False


def _run_subprocess(cmd: list[str], *, cwd: Path | None = None, propagate_caller_env: bool = True) -> int:
    env = _build_subprocess_env(propagate_caller_env=propagate_caller_env)
    proc = subprocess.run(cmd, cwd=str(cwd or PIPELINE_DIR), env=env)
    return int(proc.returncode)


def _check_docker_image(image_name: str) -> bool:
    if not shutil.which("docker"):
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def cmd_doctor(args: argparse.Namespace) -> int:
    _ensure_pipeline_on_path()
    import config
    from llm_client import resolve_role_endpoint

    checks: list[tuple[str, str, str]] = []

    py_ok = sys.version_info >= (3, 10)
    checks.append((
        "PASS" if py_ok else "FAIL",
        "Python >= 3.10",
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    ))

    git_bin = shutil.which("git")
    checks.append(("PASS" if git_bin else "FAIL", "Git CLI", git_bin or "Install git"))

    docker_bin = shutil.which("docker")
    docker_ok = False
    if docker_bin:
        info = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        docker_ok = info.returncode == 0
    checks.append((
        "PASS" if docker_ok else "WARN",
        "Docker daemon",
        "reachable" if docker_ok else "Not running (needed for Stage 1B/2/3/4; offline `repoforge verify` still works)",
    ))

    base_img = config.BASE_RUNNER_IMAGE
    img_ok = _check_docker_image(base_img) if docker_ok else False
    alt_ok = _check_docker_image("cs-general-base:v1") if (docker_ok and not img_ok and base_img != "cs-general-base:v1") else False
    if img_ok:
        img_status, img_msg = "PASS", f"{base_img} (present)"
    elif alt_ok:
        img_status, img_msg = "PASS", "cs-general-base:v1 present (set REPOFORGE_BASE_IMAGE=cs-general-base:v1 or re-tag)"
    else:
        img_status, img_msg = "WARN", f"{base_img} not built -> run: docker build -t {base_img} ."
    checks.append((img_status, "Base runner image", img_msg))

    ep_strong = resolve_role_endpoint("packager")
    ep_flash = resolve_role_endpoint("precheck")
    strong_k = (ep_strong["api_key"] or "").strip()
    flash_k = (ep_flash["api_key"] or "").strip()
    strong_ok = bool(strong_k) and not _is_placeholder_secret(strong_k)
    flash_ok = bool(flash_k) and not _is_placeholder_secret(flash_k)
    strong_placeholder = bool(strong_k) and _is_placeholder_secret(strong_k)
    raw_any_key = bool(strong_k or flash_k)
    if strong_ok:
        llm_status = "PASS"
        llm_detail = (
            f"configured (base={config.LLM_BASE_URL}, mode={config.LLM_API_MODE}, "
            f"strong={config.MODEL_ASTRA}, cheap={config.MODEL_QWEN}, flash={config.MODEL_FLASH})"
        )
    elif strong_placeholder:
        llm_status = "WARN"
        llm_detail = (
            "Placeholder strong API key detected (e.g. YOUR_*_API_KEY) -> replace OPENAI_API_KEY "
            "or REPOFORGE_STRONG_API_KEY in .env with a real key before running LLM stages"
        )
    elif flash_ok:
        llm_status = "PASS"
        llm_detail = (
            f"configured (base={config.LLM_BASE_URL}, mode={config.LLM_API_MODE}, "
            f"strong={config.MODEL_ASTRA}, cheap={config.MODEL_QWEN}, flash={config.MODEL_FLASH})"
        )
    elif raw_any_key:
        llm_status = "WARN"
        llm_detail = (
            "Placeholder API key detected (e.g. YOUR_*_API_KEY) -> replace OPENAI_API_KEY in .env "
            "with a real key before running LLM stages"
        )
    else:
        llm_status = "WARN"
        llm_detail = "Not set -> run `repoforge init --provider openai` or export OPENAI_API_KEY=..."
    checks.append((llm_status, "LLM API key", llm_detail))

    gh_env = (os.environ.get("GITHUB_TOKEN") or "").strip() or (os.environ.get("GH_TOKEN") or "").strip()
    gh_file = config.DEFAULT_GITHUB_TOKEN_FILE.is_file()
    gh_ok = (bool(gh_env) and not _is_placeholder_secret(gh_env)) or gh_file
    if gh_ok:
        gh_status, gh_detail = "PASS", "configured"
    elif gh_env:
        gh_status, gh_detail = "WARN", "Placeholder GitHub token detected (optional; replace or unset GITHUB_TOKEN)"
    else:
        gh_status, gh_detail = "INFO", "Not set (optional; avoids GitHub API rate limits on large batches)"
    checks.append((gh_status, "GitHub token (optional)", gh_detail))

    if args.json:
        print(json.dumps({"checks": [{"status": s, "name": n, "detail": d} for s, n, d in checks]}, indent=2))
    else:
        print("RepoForge Environment Doctor\n")
        for status, name, detail in checks:
            print(f"  [{status:4s}] {name:24s}  {detail}")
        print()

    has_fail = any(s == "FAIL" for s, _, _ in checks)
    return 1 if has_fail else 0


def cmd_init(args: argparse.Namespace) -> int:
    preset = PROVIDER_PRESETS[args.provider]
    target = Path(args.output).expanduser().resolve()
    if target.exists() and not args.force:
        print(f"[SKIP] {target} already exists (pass --force to overwrite).")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# RepoForge configuration (provider preset: {args.provider})",
            "# Generated by `repoforge init`. Replace placeholder API keys before running.",
            "",
            f"OPENAI_API_KEY={preset['OPENAI_API_KEY']}",
            f"REPOFORGE_LLM_BASE_URL={preset['REPOFORGE_LLM_BASE_URL']}",
            f"REPOFORGE_LLM_API_MODE={preset['REPOFORGE_LLM_API_MODE']}",
            f"REPOFORGE_MODEL_STRONG={preset['REPOFORGE_MODEL_STRONG']}",
            f"REPOFORGE_MODEL_CHEAP={preset['REPOFORGE_MODEL_CHEAP']}",
            f"REPOFORGE_MODEL_FLASH={preset['REPOFORGE_MODEL_FLASH']}",
            "",
            "# Docker runner & caching",
            "REPOFORGE_BASE_IMAGE=repoforge-base:v1",
            "REPOFORGE_DOCKER_PLATFORM=linux/amd64",
            "REPOFORGE_AGENT_DRIVER=auto",
            "# REPOFORGE_WHEELHOUSE_DIR=/path/to/wheelhouse",
            "# REPOFORGE_UV_CACHE_DIR=/path/to/uv-cache",
            "# GITHUB_TOKEN=ghp_optional_token_for_higher_rate_limits",
            "",
        ]
        target.write_text("\n".join(lines), encoding="utf-8")
        print(f"[OK] Wrote {target} using preset '{args.provider}'.")

    if args.build_image:
        dockerfile = REPO_ROOT / "Dockerfile"
        if not dockerfile.is_file():
            dockerfile = PIPELINE_DIR / "Dockerfile.base"
        img_tag = args.image_tag
        build_cmd = ["docker", "build"]
        platform = (
            os.environ.get("REPOFORGE_DOCKER_PLATFORM")
            or os.environ.get("CS_DOCKER_PLATFORM")
            or ""
        ).strip()
        if platform:
            build_cmd.extend(["--platform", platform])
        build_cmd.extend(["-f", str(dockerfile), "-t", img_tag, str(REPO_ROOT)])
        print(f"[DOCKER] Building {img_tag} from {dockerfile}...")
        rc = subprocess.run(build_cmd).returncode
        if rc != 0:
            return int(rc)
        print(f"[OK] Built Docker base image: {img_tag}")

    return 0


def cmd_profiles(args: argparse.Namespace) -> int:
    _ensure_pipeline_on_path()
    from experience_plugins import (
        KNOWN_CANDIDATE_PLUGINS,
        KNOWN_EVAL_PLUGINS,
        KNOWN_PROMPT_PLUGINS,
        KNOWN_SELECTOR_PLUGINS,
        PROFILES_DIR,
        load_profile,
    )

    names = sorted(p.stem for p in PROFILES_DIR.glob("*.json"))
    slots = {
        "candidate": sorted(KNOWN_CANDIDATE_PLUGINS),
        "prompt_repro": sorted(KNOWN_PROMPT_PLUGINS),
        "selector": sorted(KNOWN_SELECTOR_PLUGINS),
        "eval": sorted(KNOWN_EVAL_PLUGINS),
    }
    flat_plugins = {
        pname: {"slot": slot}
        for slot, pnames in slots.items()
        for pname in pnames
    }
    if args.json:
        payload = {
            "profiles": {
                n: json.loads((PROFILES_DIR / f"{n}.json").read_text(encoding="utf-8"))
                for n in names
            },
            "slots": slots,
            "plugins": flat_plugins,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("=== Built-in Pipeline Profiles ===")
    for name in names:
        prof = load_profile(name)
        print(f"\n  * {name}")
        print(f"    - Candidate : {', '.join(prof.candidate_plugins) or '(none)'}")
        print(f"    - Prompt    : {', '.join(prof.prompt_plugins) or '(none)'}")
        print(f"    - Selector  : {prof.selector_plugin} (panel={prof.params.get('panel_mode', 'patch_ast_v3')})")
        print(f"    - Eval      : {prof.eval_plugin} (buckets={prof.params.get('bucket_mode', 'strict_reject')})")

    print("\n=== External Plugin Slots (Toggle via --enable-plugin / --disable-plugin) ===")
    for slot, items in slots.items():
        print(f"\n  [{slot}]")
        for pname in items:
            print(f"    - {pname}")
    print()
    return 0


def cmd_mine(args: argparse.Namespace, passthrough: list[str]) -> int:
    run_id = args.run_id or f"forge_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "run_pipeline.py"),
        "--run-id", run_id,
        "--profile", _resolve_profile_arg(args.profile),
        "--max-stage2", str(args.max_tasks),
        "--stage2-workers", str(args.workers),
        "--depth", str(args.depth),
        "--repos", *[_resolve_repo_arg(r) for r in args.repos],
    ]
    if args.bucket_mode:
        cmd.extend(["--bucket-mode", args.bucket_mode])
    if args.base_env_profile:
        cmd.extend(["--base-env-profile", args.base_env_profile])
    if args.allow_reused_repos:
        cmd.append("--allow-reused-repos")
    if args.skip_eval:
        cmd.append("--skip-stage3")
    if args.split:
        cmd.extend(["--split", args.split])
    if args.coevolution_rounds > 0:
        cmd.extend(["--coevolution-rounds", str(args.coevolution_rounds)])
        if args.coevolution_auto_augment:
            cmd.append("--coevolution-auto-augment")
        if args.coevolution_apply_to_task:
            cmd.append("--coevolution-apply-to-task")
    if args.experience_bank:
        cmd.extend(["--experience-bank", _resolve_caller_path(args.experience_bank)])
    for fc in args.failure_cards:
        cmd.extend(["--failure-cards", _resolve_caller_path(fc)])
    for pl in args.enable_plugin:
        cmd.extend(["--enable-plugin", pl])
    for pl in args.disable_plugin:
        cmd.extend(["--disable-plugin", pl])
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_eval(args: argparse.Namespace, passthrough: list[str]) -> int:
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "stage3_screen_models.py"),
        "--run-dir", _resolve_caller_path(args.run_dir),
        "--profile", _resolve_profile_arg(args.profile),
        "--max-turns", str(args.max_turns),
    ]
    if args.driver:
        cmd.extend(["--agent-driver", args.driver])
    if args.drivers:
        cmd.extend(["--drivers", *args.drivers])
    if args.experience_bank:
        cmd.extend(["--experience-bank", _resolve_caller_path(args.experience_bank)])
    if args.include_bucketed:
        cmd.append("--include-bucketed")
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_evolve(args: argparse.Namespace, passthrough: list[str]) -> int:
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "coevolution_flywheel.py"),
        "--task-dir", _resolve_caller_path(args.task_dir),
        "--max-rounds", str(args.max_rounds),
        "--split", args.split,
        "--profile", _resolve_profile_arg(args.profile),
    ]
    if args.auto_augment:
        cmd.append("--auto-augment")
    if args.regrade:
        cmd.append("--regrade")
    if args.apply_to_task:
        cmd.append("--apply-to-task")
    if args.bank_dir:
        cmd.extend(["--bank-dir", _resolve_caller_path(args.bank_dir)])
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_export(args: argparse.Namespace, passthrough: list[str]) -> int:
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "harbor_export.py"),
        "--format", args.format,
        "--out", _resolve_caller_path(args.out),
    ]
    if args.task_dir:
        cmd.extend(["--task-dir", _resolve_caller_path(args.task_dir)])
    if args.run_dir:
        cmd.extend(["--run-dir", _resolve_caller_path(args.run_dir)])
    if args.source:
        cmd.extend(["--source", _resolve_caller_path(args.source)])
    if args.format == "harbor":
        cmd.extend(["--reward-mode", args.reward_mode])
        if args.no_evolved:
            cmd.append("--no-evolved")
        if args.no_copy_workspace:
            cmd.append("--no-copy-workspace")
        if args.randomize_workspace:
            cmd.append("--randomize-workspace")
        for b in args.bucket:
            cmd.extend(["--bucket", b])
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_snapshot(args: argparse.Namespace, passthrough: list[str]) -> int:
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "snapshot_replay.py"),
        _resolve_caller_path(args.repo_dir),
        "--out-dir", _resolve_caller_path(args.out_dir),
        "--base-ref", args.base_ref,
        "--bucket", args.bucket,
    ]
    if args.task_id:
        cmd.extend(["--task-id", args.task_id])
    if args.fix_ref:
        cmd.extend(["--fix-ref", args.fix_ref])
    if args.query:
        cmd.extend(["--query", args.query])
    if args.query_file:
        cmd.extend(["--query-file", _resolve_caller_path(args.query_file)])
    if args.test_file:
        cmd.extend(["--test-file", _resolve_caller_path(args.test_file)])
    if args.repro_file:
        cmd.extend(["--repro-file", _resolve_caller_path(args.repro_file)])
    if args.deidentify_query:
        cmd.append("--deidentify-query")
    if args.export_harbor:
        cmd.extend(["--export-harbor", _resolve_caller_path(args.export_harbor)])
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_review(args: argparse.Namespace, passthrough: list[str]) -> int:
    cmd = [
        sys.executable,
        str(PIPELINE_DIR / "reviewer_mill.py"),
        "--task-dir", _resolve_caller_path(args.task_dir),
    ]
    if args.use_llm:
        cmd.append("--use-llm")
    if args.run_mechanical_gate:
        cmd.append("--run-mechanical-gate")
    cmd.extend(_resolve_passthrough_paths(passthrough))
    return _run_subprocess(cmd)


def cmd_verify(_args: argparse.Namespace) -> int:
    return _run_subprocess([sys.executable, str(PIPELINE_DIR / "verify_repo.py")], propagate_caller_env=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="repoforge",
        description=(
            "RepoForge — Turn any Python repository into verified Docker coding tasks, "
            "anti-cheat blind test suites, and RLVR/DPO training data."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Docker, base runner image, LLM API key, and GitHub token")
    p_doc.add_argument("--json", action="store_true", help="Output checks as JSON")

    p_init = sub.add_parser("init", help="Create .env from a provider preset and optionally build the base Docker image")
    p_init.add_argument("--provider", choices=sorted(PROVIDER_PRESETS.keys()), default="openai", help="LLM provider preset")
    p_init.add_argument("--output", default=".env", help="Target .env file path")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing .env")
    p_init.add_argument("--build-image", action="store_true", help="Also build the universal base Docker image")
    p_init.add_argument("--image-tag", default="repoforge-base:v1", help="Docker tag to build with --build-image")

    p_prof = sub.add_parser("profiles", help="List built-in profiles and all 4 external plugin slots")
    p_prof.add_argument("--json", action="store_true", help="Output profiles and plugin catalog as JSON")

    p_mine = sub.add_parser("mine", help="Mine & package verified Docker tasks + blind tests from Python repos")
    p_mine.add_argument("repos", nargs="+", help="GitHub slugs (owner/repo), Git URLs, or local git repo paths")
    p_mine.add_argument("--run-id", default=None, help="Run folder name under cs_auto_pipeline/runs/")
    p_mine.add_argument("--profile", default="general_tiered", help="Profile: general_tiered | data_factory_tiered | code_sense")
    p_mine.add_argument("--bucket-mode", default=None, choices=["tiered_archive", "strict_reject"], help="Override profile bucket mode (default: use profile setting)")
    p_mine.add_argument("--base-env-profile", default=None, choices=["minimal", "web_async", "scientific", "legacy_21"], help="Override profile base env profile (default: use profile setting)")
    p_mine.add_argument("--max-tasks", type=int, default=4, help="Max candidates to package in Stage 2")
    p_mine.add_argument("--workers", type=int, default=2, help="Concurrent Stage 2 worker threads")
    p_mine.add_argument("--depth", type=int, default=150, help="Git shallow clone depth")
    p_mine.add_argument("--allow-reused-repos", action=argparse.BooleanOptionalAction, default=True, help="Allow re-mining repos while skipping already-frozen SHAs (use --no-allow-reused-repos to disable)")
    p_mine.add_argument("--skip-eval", action="store_true", help="Stop after Stage 2 task freeze & bucketing (great for RLVR data factories)")
    p_mine.add_argument("--split", default="train_build", choices=["train_build", "held_out_eval"])
    p_mine.add_argument("--coevolution-rounds", type=int, default=0, help="Enable Stage 4 Verifier-Solver co-evolution rounds (train_build only)")
    p_mine.add_argument("--coevolution-auto-augment", action="store_true", help="Auto-synthesize gap tests for escaped defects in Stage 4")
    p_mine.add_argument("--coevolution-apply-to-task", action="store_true", help="Promote converged evolved suite into task tests/test_suite.py")
    p_mine.add_argument("--experience-bank", default=None, help="Path to experience_bank.jsonl for blind Solver injection in Stage 3")
    p_mine.add_argument("--failure-cards", action="append", default=[], help="JSON/JSONL failure-pattern cards (e.g. experience_bank.jsonl) to guide targeted Stage 1A mining")
    p_mine.add_argument("--enable-plugin", action="append", default=[], help="Enable an external plugin by name (repeatable)")
    p_mine.add_argument("--disable-plugin", action="append", default=[], help="Disable an external plugin by name (repeatable)")

    p_eval = sub.add_parser("eval", help="Evaluate coding agents in --network none Docker containers")
    p_eval.add_argument("--run-dir", required=True, help="Pipeline run directory containing stage2_report.json")
    p_eval.add_argument("--profile", default="general_tiered")
    p_eval.add_argument("--driver", default=None, choices=["auto", "builtin_python", "claude_cli", "codex_cli", "custom_cmd"])
    p_eval.add_argument("--drivers", nargs="+", default=None, help="Multi-harness trajectory mixing (e.g. --drivers builtin_python claude_cli)")
    p_eval.add_argument("--experience-bank", default=None, help="Inject distilled cross-task rules from experience_bank.jsonl")
    p_eval.add_argument("--max-turns", type=int, default=55)
    p_eval.add_argument("--include-bucketed", action="store_true", help="Evaluate all tiered-bucketed tasks in addition to strict FROZEN_PASS")

    p_evo = sub.add_parser("evolve", help="Run Stage 4 Verifier-Solver Co-Evolution Flywheel on Stage 3 rollouts")
    p_evo.add_argument("--task-dir", required=True, help="Frozen task directory containing model_trials/")
    p_evo.add_argument("--max-rounds", type=int, default=2)
    p_evo.add_argument("--split", default="train_build", choices=["train_build", "held_out_eval"])
    p_evo.add_argument("--profile", default="general_tiered")
    p_evo.add_argument("--auto-augment", action=argparse.BooleanOptionalAction, default=True, help="Synthesize gap tests for escaped defects (use --no-auto-augment to disable)")
    p_evo.add_argument("--regrade", action=argparse.BooleanOptionalAction, default=True, help="Re-grade rollouts in Docker with rollback guard (use --no-regrade to disable)")
    p_evo.add_argument("--apply-to-task", action="store_true", help="Overwrite tests/test_suite.py once converged")
    p_evo.add_argument("--bank-dir", default=None, help="Directory to store experience_bank.jsonl and hard_negatives.jsonl")

    p_exp = sub.add_parser("export", help="Export frozen tasks to standard Harbor Task or DPO JSONL format")
    p_exp.add_argument("--format", choices=["harbor", "dpo-jsonl"], default="harbor")
    p_exp.add_argument("--task-dir", default=None, help="Single frozen task directory")
    p_exp.add_argument("--run-dir", default=None, help="Pipeline run directory (batch export)")
    p_exp.add_argument("--source", default=None, help="Source hard_negatives.jsonl or run_dir (for dpo-jsonl)")
    p_exp.add_argument("--out", required=True, help="Output directory (harbor) or .jsonl file (dpo-jsonl)")
    p_exp.add_argument("--reward-mode", choices=["binary", "fractional"], default="binary")
    p_exp.add_argument("--no-evolved", action="store_true", help="Ignore Stage 4 evolved suite and export Stage 2 suite")
    p_exp.add_argument("--no-copy-workspace", action="store_true", help="Skip copying workspace/repo")
    p_exp.add_argument("--randomize-workspace", action="store_true", help="Use randomized container path (/workspace/ws_<hash>) to prevent path overfitting")
    p_exp.add_argument("--bucket", action="append", default=[], help="Filter by bucket name when batch-exporting")

    p_snap = sub.add_parser("snapshot", help="Package a local Git workspace failure snapshot + fix diff into a replayable task")
    p_snap.add_argument("repo_dir", help="Path to local Git repository")
    p_snap.add_argument("--out-dir", default="runs/snapshots", help="Destination directory for <task_id>/")
    p_snap.add_argument("--task-id", default=None, help="Custom task ID")
    p_snap.add_argument("--base-ref", default="HEAD", help="Baseline Git ref before the fix (e.g. HEAD or HEAD~1)")
    p_snap.add_argument("--fix-ref", default=None, help="Fixed Git ref (omit to capture working-tree diff)")
    p_snap.add_argument("--query", default="", help="Natural-language problem description")
    p_snap.add_argument("--query-file", default=None, help="Read problem description from a file")
    p_snap.add_argument("--test-file", default=None, help="Custom pytest verifier file to bundle")
    p_snap.add_argument("--repro-file", default=None, help="Optional reproduce_issue.py script")
    p_snap.add_argument("--bucket", default="rlvr_train")
    p_snap.add_argument("--deidentify-query", action="store_true")
    p_snap.add_argument("--export-harbor", default=None, help="Also export directly to Harbor format in this directory")

    p_rev = sub.add_parser("review", help="Run Oracle-Free Adversarial Reviewer Mill on a task (Spec / FN / FP audit)")
    p_rev.add_argument("--task-dir", required=True, help="Frozen or snapshot task directory")
    p_rev.add_argument("--use-llm", action="store_true", help="Enable optional LLM Reviewer pass alongside static AST audit")
    p_rev.add_argument("--run-mechanical-gate", action="store_true", help="Run Agent-Free Mechanical Gate in Docker (golden 2x, nop, traps/, alternatives/)")

    sub.add_parser("verify", help="Run the 5-gate zero-network self-test suite")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, passthrough = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.command in ("doctor", "init", "profiles", "verify") and passthrough:
        parser.error(f"unrecognized arguments for '{args.command}': {' '.join(passthrough)}")
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "init":
        return cmd_init(args)
    if args.command == "profiles":
        return cmd_profiles(args)
    if args.command == "mine":
        return cmd_mine(args, passthrough)
    if args.command == "eval":
        return cmd_eval(args, passthrough)
    if args.command == "evolve":
        return cmd_evolve(args, passthrough)
    if args.command == "export":
        return cmd_export(args, passthrough)
    if args.command == "snapshot":
        return cmd_snapshot(args, passthrough)
    if args.command == "review":
        return cmd_review(args, passthrough)
    if args.command == "verify":
        return cmd_verify(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
