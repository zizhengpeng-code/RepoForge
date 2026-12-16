<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="RepoToTask" height="54" />
</picture>

<br/>

**Turn any Python repository into verified Docker coding tasks, anti-cheat blind tests, and RLVR / DPO training data — in one command.**

[![CI](https://github.com/zizhengpeng-code/RepoToTask/actions/workflows/ci.yml/badge.svg)](https://github.com/zizhengpeng-code/RepoToTask/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker Isolated](https://img.shields.io/badge/docker-air--gapped%20sandbox-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Host Deps: Zero](https://img.shields.io/badge/host%20deps-stdlib%20only-059669)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Live Studio UI](https://img.shields.io/badge/Studio_UI-Live_Demo-385ec6)](https://zizhengpeng-code.github.io/RepoToTask/)

**English** · [简体中文](README_CN.md) · [▶ Live Studio UI](https://zizhengpeng-code.github.io/RepoToTask/) · [Studio UI Guide](docs/studio_ui.md) · [Architecture](docs/architecture.md) · [External Plug-ins](docs/profiles_and_plugins.md) · [Providers](docs/providers.md) · [Examples](examples/README.md)

</div>

---

<p align="center">
  <img src="docs/assets/architecture.svg" alt="RepoToTask Pipeline Architecture & External Plugin Slots" width="100%" />
</p>

## Why RepoToTask?

If you are **training coding agents (RLVR / GRPO / DPO)** or **building contamination-free SWE benchmarks**, you hit the same three walls:

1. **Manual curation doesn't scale.** Turning real GitHub PRs into reproducible Docker tasks with clean dependencies takes days per repo — and breaks constantly due to `pytest` plugin conflicts.
2. **Naive LLM tests leak or get reward-hacked.** Generated tests either reject valid fixes (**false positives** from brittle assertions) or let buggy patches sneak through (**false negatives / reward hacking**).
3. **Mutation testing is painfully slow.** Running 30–100 AST mutants per task burns compute before you even evaluate an agent.

**RepoToTask automates the entire lifecycle — and lets you plug in only the pieces you need:**

| Capability | Typical Manual / Naive Setup | RepoToTask |
| :--- | :--- | :--- |
| **Repo → Docker Environment** | Hand-written Dockerfiles, `dev` dependency conflicts | Zero-pollution `minimal` base + auto `test`-group deps + external `uv` / Wheelhouse cache |
| **Test Selection & Eval Speed** | 34–100 cold Docker containers (~60–180s / task) | Bitmask and CELF selection, parallel warm workers and a fresh workspace for each patch. |
| **Rule checks** | Inconsistent rules across modules | Shared rules in `rules_registry.py`, regression cases, state enumeration and optional Z3 checks in Gate 6. |
| **Private / No-Issue Repos** | Fails when GitHub Issues or OSI licenses are missing | Optional `commit_issue_fallback` plugin + `--skip-license-audit` for private repos, with strict de-identification & provenance tags |
| **Agent Sandboxing** | Full network access or hardwired to one CLI | `--network none --cap-drop ALL` + local dual-protocol proxy + **92% prompt cache** built-in agent |
| **Reward-Hacking Defense** | Static tests stay broken forever | **Stage 4 Mill (`Author ↔ Solver ↔ Reviewer`)** + Mechanical Gate (`traps/` & `alternatives/`) auto-prunes brittle tests & catches escapes (**0% → 100%** live on `poetry #7088`) |
| **Ecosystem Interop & Local Replay** | Custom internal folder format; GitHub PRs only | **`repototask export --format harbor \| dpo-jsonl`** (Terminal-Bench / Harbor / verl drop-in) + **`repototask snapshot`** (zero-PR local workspace replay) + **`--failure-cards`** targeted mining loop |

---

## 30-Second Quickstart

### 1. Install & Build the Universal Base Image (zero host dependencies)

```bash
git clone https://github.com/zizhengpeng-code/RepoToTask.git
cd RepoToTask
pip install -e .
docker build --platform linux/amd64 -t repototask-base:v1 .
# Apple Silicon (arm64): keep `--platform linux/amd64` above, or build native arm64 and set `REPOTOTASK_DOCKER_PLATFORM=linux/arm64` in `.env`.
```

### 2. Connect Any LLM Provider (OpenAI, OpenRouter, DeepSeek, Qwen, vLLM, Ollama)

```bash
repototask init --provider openai   # or: openrouter | deepseek | qwen | ollama | custom
# Edit .env and paste your OPENAI_API_KEY (one key works across all 4 stages)
repototask doctor
```

### 3. Pick Your Workflow (1 Command)

```bash
# A) RLVR / GRPO Data Factory — mine deterministic tasks from any Python repo (skip slow model eval)
repototask mine python-poetry/poetry --profile data_factory_tiered --skip-eval --max-tasks 4

# B) Contamination-Free Benchmark — mine multi-trap tasks, freeze 3x zero-FNR suites, and eval agents
repototask mine pallets/click --profile general_tiered --prompt-lang en --max-tasks 4 --workers 2

# B2) Private / Internal Repo (skip OSI license audit, store runs in custom folder)
repototask mine /path/to/private-repo --profile data_factory_tiered --skip-license-audit --runs-dir ./runs --skip-eval

# C) Self-Evolving Verifier, Reviewer Mill & DPO Hard Negatives
repototask evolve --task-dir cs_auto_pipeline/runs/<run_id>/tasks/<task_id> \
  --max-rounds 2 --split train_build --auto-augment --regrade
repototask review --task-dir cs_auto_pipeline/runs/<run_id>/tasks/<task_id> --run-mechanical-gate

# D) Close the Data-Driven Loop: Feed Failure Cards Back Into Stage 1A Targeted Mining
repototask mine python-poetry/poetry \
  --failure-cards cs_auto_pipeline/runs/<run_id>/coevolution/experience_bank.jsonl \
  --enable-plugin failure_pattern_targeting

# E) Export Standard Harbor Tasks (Terminal-Bench / Harbor / verl) or TRL DPO JSONL
repototask export --format harbor --run-dir cs_auto_pipeline/runs/<run_id> --out ./harbor_tasks --randomize-workspace
repototask export --format dpo-jsonl --run-dir cs_auto_pipeline/runs/<run_id> --out ./dpo_pairs.jsonl

# F) Local Workspace Snapshot Replay (Zero GitHub PR Required!)
repototask snapshot /path/to/local/repo --base-ref HEAD \
  --query "Empty input crashes parser; return [] without changing non-empty behavior." \
  --proof-dir ./proofs --export-harbor ./harbor_tasks

# G) Launch the Zero-Dependency Local Studio UI (Interactive Pipeline & 4 Flywheels, Task Inspector, Experience Bank, Live SSE Runner)
repototask ui --runs-dir ./pilot_runs/ext_stage01
# Or use the one-command launcher script (no Node.js required at runtime)
./scripts/start_ui.sh
```

> See [Studio UI Guide (`docs/studio_ui.md`)](docs/studio_ui.md) for architecture, screenshots/views, local REST/SSE endpoints, and frontend dev commands.

### Verified export and offline preview

A plain `review` performs static checks. Tasks that clear those checks remain `pending`. For training and standard Harbor export, provide at least one independently written valid patch in `alternatives/` and one known incorrect patch in `traps/`, each relative to the original baseline. Stage 4 can supply these files. Run `repototask review --task-dir <task_dir> --run-mechanical-gate`. The baseline and traps must fail actual tests. The reference must pass twice and all alternatives must pass. Skips, patch application errors and missing evidence block approval.

- `snapshot --proof-dir ./proofs --export-harbor ./harbor_tasks` imports both patch directories and runs the gate.
- Review and export select the same active suite. Pass `--no-evolved` to both commands for the frozen suite. Re-run review after changing any inputs. Batch export records blocked tasks in its manifest and exits with a nonzero status.
- Add `--preview` to Harbor export or snapshot export for an offline preview. The `.preview` directory contains `task.preview.toml`, which Harbor will not automatically discover.
- The proxy binds to `127.0.0.1` and checks a per-run credential. If Docker cannot reach loopback, set `REPOTOTASK_PROXY_BIND_HOST` to a host interface reachable only from the containers.
- Run `repototask verify` without Docker. It lists skipped solver checks when `z3-solver` is absent. After building the image, run `python cs_auto_pipeline/test_docker_verification.py -v` for Docker grading tests.

---

## External Plug-ins & Extension Architecture

RepoToTask separates **what never changes** (Docker air-gapping, 3× zero-FNR verification, anti-leak boundaries) from **everything you want to customize**. Every strategy is exposed as a hot-swappable external plug-in across **4 Pipeline Slots** and **4 Runtime Plug-ins**.

Run `repototask profiles` at any time to inspect the live registry.

### A. The 4 External Pipeline Plug-in Slots

Toggle any plug-in per run via `--enable-plugin <name>` / `--disable-plugin <name>`:

| Slot | Where It Hooks In | Built-in External Plug-ins | What Problem It Solves |
| :--- | :--- | :--- | :--- |
| **Slot 1 · `candidate`** | Stage 1A / 1A.5 (Mining) | `deep_single_pr`<br>`anti_symmetry` / `anti_symmetry_v2_gate`<br>`weakness_hunter`<br>`failure_pattern_targeting` *(v2.2)*<br>`issue_diff_precheck` / `issue_diff_precheck_gate` | Mines multi-file / multi-hunk bugfix PRs, dynamically boosts commits matching Stage 4 `--failure-cards`, and drops mismatched Issue↔PR pairs *before* Docker build. |
| **Slot 2 · `prompt_repro`** | Stage 2 (Packaging) | `commit_issue_fallback`<br>`dynamic_blind_stems`<br>`abl1_onduty_memo`<br>`surface_decouple_gate`<br>`surface_lazy_hard_gate` | Enables private/no-issue repos via de-identified commits (`issue_source` tagged), auto-extracts domain stems from `base_sha`, and blocks surface-patch shortcuts. |
| **Slot 3 · `selector`** | Stage 2 & 4 (Test Panel) | `branchcov_reset_k16` *(default)*<br>`branchcov_reset_k8`<br>`cs_k16_per_trap_cap` / `trap_diversity_gate` | Selects compact `K`-test blind verifiers via zero-mutant `coverage.py` branch arcs (3× weight on modified functions) or legacy Patch-AST v3 mutants. |
| **Slot 4 · `eval`** | Stage 3 & 4 (Screening & Mill) | `tiered_1plus1` *(default)*<br>`rlvr_skip_screen`<br>`reviewer_mill` *(v2.2)*<br>`behavioral_penalty_filter` *(v2.2)*<br>`cheap_first_1plus1` / `formal_5x5_diversity` | Routes frozen tasks into difficulty buckets, mixes multi-harness trajectories (`--drivers`), scores process behavioral penalties (`shaped_reward`), and runs the Reviewer Mill. |

```bash
# Example: enable commit fallback on a strict benchmark profile, or switch to fast K=8 RLVR selector
repototask mine beartype/beartype \
  --profile code_sense \
  --enable-plugin commit_issue_fallback \
  --enable-plugin branchcov_reset_k8
```

### B. The 4 External Runtime Plug-ins (Zero Code Changes)

| Runtime Plug-in | How to Plug It In | Supported Backends |
| :--- | :--- | :--- |
| **1. LLM Provider & Role Routing** | `.env` or `runtime.json` (`role_models`) | OpenAI, OpenRouter, DeepSeek, Qwen/DashScope, vLLM, Ollama, or any `/v1/chat/completions` & `/v1/responses` gateway. Assign strong/cheap/flash models per role, or mix providers across gateways in Stage 3 via `REPOTOTASK_CHEAP_BASE_URL` / `REPOTOTASK_CHEAP_API_MODE` / `REPOTOTASK_CHEAP_API_KEY`. |
| **2. Coding Agent Driver** | `REPOTOTASK_AGENT_DRIVER=...` or `--driver` | `auto` (prefers CLI if installed in image, otherwise mounts zero-dep `builtin_python` agent with write-guards, sliding-window compaction, and **92% prompt cache**), `claude_cli`, `codex_cli`, or `custom_cmd` for your own agent. |
| **3. External Dependency Caches** | `REPOTOTASK_WHEELHOUSE_DIR` & `REPOTOTASK_UV_CACHE_DIR` | Mounts host wheelhouse and BuildKit `uv` cache into repo builds — zero container bloat, dramatic speedup on repeated runs. Pair with `--base-env-profile minimal \| web_async \| scientific`. |
| **4. Blind Experience Bank** | `repototask eval --experience-bank experience_bank.jsonl` | Injects de-identified cross-task L1/L2/L3 debugging checklists distilled by Stage 4 into any Stage 3 Solver on `held_out_eval` — zero oracle leakage, clean A/B benchmarking. |

<details>
<summary><strong>View Copy-Pasteable Mermaid Architecture Diagram</strong></summary>

```mermaid
flowchart LR
    subgraph PLUGINS["External Plug-in Rail (--enable-plugin / --disable-plugin & Runtime Plug-ins)"]
        direction LR
        P1["Slot 1 · Candidate<br/>deep_single_pr · failure_pattern_targeting · issue_diff_precheck"]
        P2["Slot 2 · Prompt & Repro<br/>commit_issue_fallback · dynamic_blind_stems"]
        P3["Slot 3 · Test Selector<br/>branchcov_reset_k16 · k8 · cs_k16_per_trap_cap"]
        P4["Slot 4 · Eval & Runtime<br/>reviewer_mill · behavioral_penalty_filter · Drivers · Caches"]
    end

    SNAP["Local Snapshot<br/>repototask snapshot"] --> S2
    S0["Stage 0 · Repo Gate<br/>License · Scale · pythonpath"] --> S1["Stage 1 · Multi-Trap Mining<br/>1A Static → 1A.5 Precheck → 1B Docker F2P"]
    S1 --> S2["Stage 2 · Blind Verifier & Freeze<br/>Zero-Leak Brief · BranchCov-Reset · Buckets"]
    S2 --> S3["Stage 3 · Isolated Agent Eval<br/>--network none · --drivers · Telemetry"]

    P1 -.-> S1
    P2 -.-> S2
    P3 -.-> S2
    P4 -.-> S3

    subgraph S4["Stage 4 · Co-Evolution Mill & Closed Loop (train_build only)"]
        O["Offline Oracle 4-Quadrant Audit<br/>TP · TN · FP_BRITTLE · FN_ESCAPED<br/>traps/ & alternatives/"]
        V["Verifier Evolution & Reviewer Mill<br/>Prune FP · Augment FN · Mechanical Gate"]
        D["Export & Feedback Artifacts<br/>Harbor Tasks · dpo.jsonl · experience_bank.jsonl"]
        O --> V
        O --> D
    end

    S3 -->|"Rollouts (train_build)"| O
    V -->|"Stronger Evolved Suite"| S2
    D -.->|"--failure-cards Targeted Mining"| S1
    D -.->|"Blind Checklist Injection (held_out_eval)"| S3
```

</details>

---

## Real Output Showcase

Everything RepoToTask produces is plain JSON, JSONL, diffs, and standalone `pytest` files — ready to drop into your eval harness or RL trainer.

### 1. Live Stage 4 Reward-Hacking Catch (`python-poetry/poetry #7088`)

In our real Docker end-to-end smoke run on `python-poetry/poetry`:
- A solver patch passed **16/16 (100%)** of the initial blind tests, yet silently broke Poetry's official test suite on non-editable packages (`FN_ESCAPED_DEFECT`).
- Stage 4's `--auto-augment` synthesized this standalone L3 regression test, verified it in offline Docker (`golden=PASS`, `nop=PASS`, `escaped=FAIL`), measured **36/36 real `reg_bcov` branch arcs**, and raised verifier accuracy from **0% → 100%** in 1 round:

```python
def test_coevo_r1_1_ignore_develop_for_non_editable_sources():
    from poetry.core.packages.package import Package
    from poetry.puzzle.transaction import Transaction

    for source_type, source_url in (
        (None, None),
        ("file", "/path/to/package.whl"),
        ("url", "https://example.org/package.whl"),
    ):
        for old_develop, new_develop in ((False, True), (True, False)):
            installed = Package("package", "1.0.0", source_type=source_type, source_url=source_url)
            installed.develop = old_develop
            desired = installed.clone()
            desired.develop = new_develop
            operations = Transaction([installed], [desired], [installed]).calculate_operations()
            assert len(operations) == 1 and operations[0].skipped
```

### 2. Ready-to-Train RLVR / DPO Hard Negatives (`hard_negatives.jsonl`)

Deduplicated across co-evolution rounds and `dpo-jsonl` exports by normalized `(task_id, instruction, chosen_patch, rejected_patch)` SHA-256 `content_fingerprint` (round/rollout-agnostic, preserving exact diff trailing spaces):

```json
{
  "pair_id": "hn_CS-AUTO-02-poetry-d447da_r1_solver_cheap_run1",
  "content_fingerprint": "9f3c7e1a4b208d6c5a1e04f2",
  "repo": "python-poetry/poetry",
  "issue_source": "github_independent_issue",
  "negative_type": "previously_escaped_newly_caught",
  "failed_layer": "L3",
  "failed_tests": ["test_coevo_r1_1_ignore_develop_for_non_editable_sources"],
  "chosen_source": "golden_patch",
  "chosen_patch": "diff --git a/src/poetry/puzzle/transaction.py ...",
  "rejected_patch": "diff --git a/src/poetry/puzzle/transaction.py ..."
}
```

### 3. Transferable Cross-Task Debugging Checklists (`experience_bank.jsonl`)

Strictly de-identified (zero file paths, zero code identifiers, zero diff leaks — safe to inject into `held_out_eval`), and deduplicated on write and `top_k` retrieval by normalized `(layer, anti_pattern, violated_contract, guardrail_check)` SHA-256 `content_fingerprint` so duplicate rules never waste prompt slots:

```json
{
  "rule_id": "exp_CS-AUTO-02-poetry-d447da_r1_solver_cheap_run1",
  "content_fingerprint": "4a8b1d9c6e2f0357b914c8de",
  "layer": "L3",
  "anti_pattern": "Modifying shared utility or state-transition logic inadvertently breaks existing behavior of sibling APIs",
  "violated_contract": "Regression introduced in untouched public sibling interfaces",
  "guardrail_check": "Before editing a shared function, enumerate all sibling callers and verify default behavior remains idempotent and backward-compatible"
}
```

### 4. Multi-Repo External Pilot Metrics (Stage 0 → Stage 4 → Detached Harbor)

End-to-end validation across three external repositories (`pallets/click`, `python-poetry/poetry`, `pallets/flask` using `--profile general_tiered`, `--depth 200`, `--min-files-caught 2`):

| Repository | Stage 0 & 1B Docker Build | Stage 1A → 1B Yield | Stage 2 Calibration | Stage 3–4 & Detached Harbor Verification (`--network none`) |
| :--- | :--- | :---: | :--- | :--- |
| **`pallets/flask`** (`#6096`) | PASS (BSD-3) · `695 MB` · `6.3s` · 0 dep repairs | `200 → 1 → 1/1` | **`FROZEN_PASS`** (`code_sense_hard`, 16 UTs, 2/2 files, 100% obs hunks) | Stage 3 strong vs. weak gap **`+87.5%`** (`100%` vs `12.5%`, 0 `infra_error`) · Mechanical Gate **`PROMOTE_TO_RL_POOL`** (3/3 traps rejected, 1/1 alt accepted) · Formal Harbor (`task.toml`): **`base=0 / solve=1`** |
| **`python-poetry/poetry`** (`#11022`) | PASS (MIT) · `784 MB` · `17.4s` · 0 dep repairs | `199 → 6 → 2/4` | **`FROZEN_BUCKETED`** (`easy_or_single_trap`, 16 UTs, 3× zero-FP) | Stage 4 2-round co-evolution: `escape_rate` **`100% → 50% → 0%`**, `verifier_accuracy` **`0% → 50% → 100%`**, `FP=0%` (`traps_rejected=2/2`) · Detached Harbor (evolved): **`base=0 / solve=1`** |
| **`pallets/click`** (`#2956`) | PASS (BSD-3) · `691 MB` · `15.0s` · 0 dep repairs | `200 → 1 → 1/1` | `REJECT` (`pair < 3`) | Filtered honestly by compositional-pair floor before Stage 3 |

- **Overall**: **3/3 (100%)** first-try isolated Docker repo builds (`0` dependency repairs), **4/6 (66.7%)** Stage 1B F2P/ablation pass rate, **2/2 (100%)** detached zero-network Harbor `base=0 / solve=1` verification pass rate, and **3** unique experience rules + **2** unique DPO hard-negative pairs distilled (deduplicated via `content_fingerprint` from 5 raw rules / 4 raw pairs across multi-round co-evolution).

---

## Built-in Profiles

| Profile | Best For | Test Selector | Eval / Bucketing | No-Issue Repos |
| :--- | :--- | :--- | :--- | :---: |
| **`general_tiered`** *(default)* | Everyday multi-repo mining + benchmark & RLVR data | `branchcov_reset_k16` (zero-mutant) | Tiered buckets + 1+1 model screen | Enabled (`commit_issue_fallback`) |
| **`data_factory_tiered`** | High-throughput RLVR / GRPO task & verifier factory | `branchcov_reset_k8` (fast) | Skip Stage 3 model screen, direct tiered export | Enabled (`commit_issue_fallback`) |
| **`code_sense`** | Strict leaderboard benchmark (independent GitHub Issues only, `K=16`) | `cs_k16_per_trap_cap` (Patch-AST v3) | Strict reject + strong/weak contrast | Disabled by default |
| **`code_sense_k24`** | High-density `K=24` benchmark w/ per-module quota + lazy-fix hard gate (`<=50%`) | `cs_k16_per_trap_cap` (`K=24`, auto-scaled pool) | Strict reject + `qwen < 60%` + strong/weak contrast | Disabled by default |

> **Tuning Knobs (Equalizer Design)**: Copy any JSON in `cs_auto_pipeline/profiles/` and tune `k` (`8`/`16`/`24`/`32`, candidate pool auto-scales), `per_module_blind_quota`, `surface_lazy_hard_gate`, `qwen_max_pass_rate`, `--mining-mode cluster`, `--coevolution-rounds`, and `REPOTOTASK_DOCKER_ISOLATION=warm-fork|cold`. See [docs/profiles_and_plugins.md](docs/profiles_and_plugins.md#4-tuning-knobs-equalizer-design--recipe-playbook) for the full 6-axis knob matrix and recipes.

---

## Use Just One Piece (Cookbook)

Don't need the whole 4-stage pipeline today? Grab a single standalone recipe from [`examples/`](examples/README.md):

- [`examples/01_rlvr_data_factory.sh`](examples/01_rlvr_data_factory.sh) — Mine deterministic RLVR tasks from any public or private Python repo.
- [`examples/02_fresh_benchmark.sh`](examples/02_fresh_benchmark.sh) — Build a contamination-free coding benchmark with concurrent Stage 2 workers.
- [`examples/03_evolve_verifier.sh`](examples/03_evolve_verifier.sh) — Run Stage 4 co-evolution to catch reward hacking and export DPO pairs + experience checklists.
- [`examples/04_branchcov_selector.py`](examples/04_branchcov_selector.py) — Use `BranchCov-Reset` directly as a fast zero-mutant Python library.
- [`examples/05_harbor_snapshot_and_reviewer.py`](examples/05_harbor_snapshot_and_reviewer.py) — Local snapshot, static review and offline Harbor preview.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `repototask doctor` | Preflight check for Python, Git, Docker, base image, LLM API key, and GitHub token |
| `repototask init --provider <name>` | Generate `.env` from a provider preset (`openai`, `openrouter`, `deepseek`, `qwen`, `ollama`, `custom`; optional `--build-image`) |
| `repototask profiles` | Display all built-in profiles and every external plug-in across the 4 slots |
| `repototask mine <repos...>` | Run Stage 0 → 1 → 2 (and optionally 3 & 4) on GitHub slugs, Git URLs, or local repos (`--runs-dir`, `--prompt-lang zh\|en`, `--exclude-benchmark-repos`, `--skip-license-audit`, `--no-allow-reused-repos`) |
| `repototask eval --run-dir <dir>` | Evaluate agents in `--network none` containers (`--drivers` multi-harness mixing, `--experience-bank`, `behavioral_penalty` & `shaped_reward`) |
| `repototask evolve --task-dir <dir>` | Run Stage 4 Verifier–Solver co-evolution loop on `train_build` rollouts (`--no-auto-augment` / `--no-regrade` to disable; `--seed-ablation-traps` to backfill empty `traps/` from Stage 2 ablations for Docker Mechanical Gate review) |
| `repototask review --task-dir <dir>` | Static review. Use `--run-mechanical-gate` to qualify for export. |
| `repototask export --format harbor\|dpo-jsonl` | Export frozen/evolved tasks to standard Harbor `(Query, World, Verifier)` (supports `--randomize-workspace`) or TRL/verl DPO JSONL |
| `repototask snapshot <local_repo>` | Package any local Git failure snapshot + fix diff into a replayable task (zero GitHub PR needed) |
| `repototask verify` | Run six quality gates and report passed, skipped and failed checks. |

---

## Security & Anti-Leak Guarantees

- **Air-gapped execution**: Every Stage 1B, Stage 2, Stage 3, and Stage 4 verification container runs with `--network none --cap-drop ALL --security-opt no-new-privileges`. Stage 3 agents communicate *only* through an internal TCP relay to the host's local dual-protocol LLM proxy — API keys never enter containers.
- **Hard train / held-out wall**: Stage 4 (`coevolution_flywheel.py`) raises `PermissionError` if ever invoked with `--split held_out_eval`.
- **Write-protected workspace**: Built-in Stage 3 agent blocks `edit_file` / `write_file` writes to `reproduce_issue.py` and existing test directories (`protected_rel`), and host-side post-run diff verification enforces zero reward if a shell command tampers with protected files.
- **Opt-in benchmark exclusions**: Stage 0 allows any Python repository by default; SWE-bench 12 and historical benchmark exclusions are opt-in via `--exclude-benchmark-repos` (enabled automatically in `code_sense` / `code_sense_k24` profiles, and overridable with `--no-exclude-benchmark-repos` or `REPOTOTASK_ALLOW_HISTORICAL_REPOS=1`).

---

## Contributing & License

Contributions (new external plug-ins, provider presets, language support) are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and run `repototask verify` before opening a PR.

Released under the [MIT License](LICENSE).
