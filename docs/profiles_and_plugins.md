# External Plug-ins & Built-in Profiles Guide

RepoToTask separates immutable safety/verification contracts from swappable mining, packaging, test-selection, and evaluation strategies.

Run `repototask profiles` (or `repototask profiles --json`) to inspect all live profiles and registered plug-ins.

---

## 1. Built-in Profiles

Profiles live in `cs_auto_pipeline/profiles/*.json`. Pick one with `--profile <name>`:

| Profile | Selector Plug-in | Eval Plug-in | Bucketing | Commit Fallback | Intended Use |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `general_tiered` *(default)* | `branchcov_reset_k16` | `tiered_1plus1` | `tiered_archive` | Yes | Multi-repo benchmark + RLVR dataset generation |
| `data_factory_tiered` | `branchcov_reset_k8` | `rlvr_skip_screen` | `tiered_archive` | Yes | High-throughput deterministic RLVR / GRPO data factory |
| `code_sense` | `cs_k16_per_trap_cap` | `cheap_first_1plus1` | `strict_reject` | No | Strict contamination-free leaderboard benchmark (`K=16`) |
| `code_sense_k24` | `cs_k16_per_trap_cap` | `cheap_first_1plus1` | `strict_reject` | No | High-density `K=24` leaderboard benchmark w/ per-module quota + lazy-fix hard gate (`<=50%`) + `qwen < 60%` |

---

## 2. The 4 External Pipeline Plug-in Slots

Override any plug-in per run without editing JSON files:

```bash
repototask mine owner/repo \
  --profile general_tiered \
  --enable-plugin <plugin_name> \
  --disable-plugin <plugin_name>
```

### Slot 1 · `candidate` (Stage 1A / 1A.5 Mining)
- `deep_single_pr` — Mines multi-file, multi-hunk single PR bugfixes while filtering out pure new-API feature additions.
- `anti_symmetry` / `anti_symmetry_v2_diagnostic` / `anti_symmetry_v2_gate` — Scores structural fix asymmetry to avoid trivial copy-paste edits.
- `weakness_hunter` — Prioritizes commit patterns historically challenging for coding agents.
- `failure_pattern_targeting` *(v2.2)* — Dynamically boosts candidate commits matching historical failure-pattern cards (`--failure-cards`, e.g., `experience_bank.jsonl` or `hard_negatives.jsonl`) fed back from Stage 4.
- `issue_diff_precheck` / `issue_diff_precheck_gate` — Cheap read-only semantic alignment gate before Docker builds.

### Slot 2 · `prompt_repro` (Stage 2 Packaging & Hygiene)
- `commit_issue_fallback` — Enables repos without GitHub Issues (direct-push open-source or private repos) by strictly de-identifying commit messages (zero diff/path/symbol leakage) and tagging `issue_source: "commit_deidentified"`.
- `dynamic_blind_stems` — Dynamically extracts English domain stems from the `base_sha` directory tree (zero hardcoded repo vocabularies).
- `abl1_onduty_memo` — Adds a realistic non-spoiling on-duty engineering memo hint.
- `surface_decouple_diagnostic` / `surface_decouple_gate` / `surface_lazy_probe_diagnostic` / `surface_lazy_hard_gate` — Decouples `reproduce_issue.py` from trivial surface fixes and enforces lazy-patch rejection.

### Slot 3 · `selector` (Stage 2 & 4 Blind Test Selection)
- `branchcov_reset_k16` *(default)* — Zero-mutant `coverage.py --branch` C-tracer with 3× `bcov_diff:*` weighting and saturation-reset greedy selection (`K=16`).
- `branchcov_reset_k8` — Faster `K=8` variant designed for RLVR data factories.
- `cs_k16_per_trap_cap` / `trap_diversity_gate` — Classic Patch-AST v3 mutant-kill selection panel with per-trap cap and trap diversity hard gate.

### Slot 4 · `eval` (Stage 3 Screening & Bucketing)
- `tiered_1plus1` — Screens frozen tasks with cheap-first model contrast while archiving every clean task into difficulty buckets (`code_sense_hard_verified`, `code_sense_hard`, `code_sense_medium`, `rlvr_train`, `easy_or_single_trap`).
- `rlvr_skip_screen` — Skips Stage 3 LLM screening completely and outputs tiered RLVR buckets directly from Stage 2.
- `cheap_first_1plus1` / `formal_5x5_diversity` — Strict leaderboard screening (`cheap < 80%`, strong contrast, and formal multi-trial diversity evaluation).
- `reviewer_mill` *(v2.2)* — Runs the context-isolated `Author ↔ Solver ↔ Reviewer` audit with the offline Docker Mechanical Gate (`traps/` & `alternatives/`) during `repototask mine`; standalone `repototask review --task-dir <dir>` runs static pre-audit only (`pending`) until `--run-mechanical-gate` is passed.
- `behavioral_penalty_filter` *(v2.2)* — Computes zero-LLM process penalties (`invalid_tool_calls`, `repeated_actions`, `broad_scans`, `protected_path_attempts`) and order-preserving `shaped_reward` across mixed agent harnesses (`--drivers`).

---

## 3. The 4 External Runtime Plug-ins

1. **LLM Provider & Per-Role Routing**: Configure `.env` or `runtime.json` (`role_models`) to route `packager`, `verifier_func`, `verifier_reg`, `precheck`, `domain_stems`, `lazy_probe`, and `reviewer` to different models/gateways. See [providers.md](providers.md).
2. **Coding Agent Driver**: Set `REPOTOTASK_AGENT_DRIVER` (`auto` | `builtin_python` | `claude_cli` | `codex_cli` | `custom_cmd`). For `custom_cmd`, set `CS_AGENT_CMD_JSON` to a JSON list of argv strings with `{model}`, `{max_turns}`, and `{instruction}` placeholders (for example: `["my-agent", "--model", "{model}", "--max-turns", "{max_turns}", "--prompt", "{instruction}"]`).
3. **External Dependency Caches**: Point `REPOTOTASK_WHEELHOUSE_DIR` to a local wheel directory and `REPOTOTASK_UV_CACHE_DIR` to a host `uv` cache folder to accelerate Stage 1B builds with BuildKit cache mounts.
4. **Blind Experience Bank**: Pass `--experience-bank path/to/experience_bank.jsonl` to `repototask eval` (or `repototask mine`) to inject de-identified cross-task checklists into Stage 3 solvers without leaking test-set oracles.

---

## 4. Tuning Knobs (Equalizer Design) & Recipe Playbook

RepoToTask is designed as a **tunable equalizer**: copy any JSON in `cs_auto_pipeline/profiles/` to `my_profile.json`, adjust the knobs below, and pass `--profile ./my_profile.json`. Every essential default and invariant lives in `cs_auto_pipeline/rules_registry.py` and is verified by Gate 6 (`cs_auto_pipeline/formal_verify.py`, covering state-machine enumeration, live regression boundaries, and optional Z3 arithmetic checks).

### Knob Matrix (6 Control Axes)

| Control Axis | Key Knobs (`profile.params` / CLI / Env) | Effect & Recommended Range |
| :--- | :--- | :--- |
| **1. Task Depth & Multi-PR Composition** | CLI `--mining-mode deep_single \| cluster \| hybrid`, `--cluster-size 2 \| 3`; Profile `stage1a_min_func_files`, `stage1a_min_func_hunks`, `min_distinct_basenames`, `stage1_min_unique_sigs`, `allow_commit_issue_fallback` | Controls whether mined tasks are high-yield single PRs (`min_func_files=2`) or hardcore multi-module / multi-PR composite traps (`min_distinct_basenames=3`, `allow_commit_issue_fallback=false`, or `--mining-mode cluster`). |
| **2. Blind UT Density & Anti-Clustering** | `k` (`8`/`16`/`24`/`32`), `alpha` (`0.15`), `min_pair` (`3`–`5`), `per_trap_cap` (`3`–`4`), `strict_per_trap_cap`, `per_module_blind_quota` (`true`/`false`), optional `synth_single_n` / `synth_pair_n` / `synth_reg_n` / `func_pool_limit` / `reg_pool_limit` | Automatically scales blind candidate generation & pool limits with `k` (`1.5× / 1.125× / 0.625×` at `k>=16`). Enable `per_module_blind_quota: true` + `trap_diversity_hard_gate: true` (`min_distinct_trap_sigs: 3–4`, `max_single_trap_sig_ratio: 0.40–0.50`) so tests spread across downstream modules instead of clustering on the reproducer entry file. |
| **3. Lazy-Fix Anti-Cheat Gate** | `surface_lazy_probe_enabled`, `surface_lazy_hard_gate`, `surface_lazy_max_ut_pass_rate` (`0.50`) | Runs a cheap Flash model to synthesize a minimal surface-only fix before freezing; rejects suites where a lazy patch passes `> 50%` of blind UTs (prevents partial-fix 90% score inflation). |
| **4. Strong/Weak Discrimination & Bucketing** | `qwen_max_pass_rate` (`0.60`–`0.80`), `min_strong_weak_gap` (`0.15`), `astra_one_shot_max_turns` (`18`), `max_turns` (`55`), `bucket_mode` (`strict_reject` vs `tiered_archive`) | Tightening `qwen_max_pass_rate` (`0.60`) guarantees cheap partial fixes cannot short-circuit strong-model screening; `strict_reject` keeps only elite tasks while `tiered_archive` preserves medium/RLVR buckets cleanly. |
| **5. Co-Evolution & Adversarial Review** | CLI `--coevolution-rounds 1..3 --coevolution-auto-augment --coevolution-apply-to-task`, `--enable-plugin reviewer_mill`, `--enable-plugin behavioral_penalty_filter`, `--failure-cards <path>` | Turns real solver failures into `traps/`, synthesizes gap tests within budget `|S| <= k` with rollback guard, filters degenerate trajectories, and feeds failure cards back into Stage 1A. |
| **6. Execution Speed, Repo Eligibility & Language** | CLI `--exclude-benchmark-repos` / `--no-exclude-benchmark-repos`, `--skip-license-audit`, `--runs-dir`, `--prompt-lang zh \| en`; Env `REPOTOTASK_DOCKER_ISOLATION=warm-fork \| cold`, `REPOTOTASK_MIN_PY_FILES=20`, `REPOTOTASK_RUNS_DIR`, `REPOTOTASK_PROMPT_LANG` | Any Python repo is allowed by default (`code_sense*` profiles opt into `--exclude-benchmark-repos`); pass `--skip-license-audit` for private repos without an OSI license file; use `--prompt-lang en` for English instructions/checklists; `warm-fork` runs patch evaluations in fresh working directories with automatic cold fallback. |

### 4 Ready-to-Use Recipes

1. **High-Throughput RLVR Data Factory** *(maximum yield, 0 Stage 3 LLM cost)*:
   ```bash
   repototask mine pallets/click tiangolo/fastapi --profile data_factory_tiered --workers 2
   ```
2. **Everyday Multi-Repo Benchmark + Co-Evolution** *(balanced yield + DPO hard negatives)*:
   ```bash
   repototask mine python-poetry/poetry robotframework/robotframework \
     --profile general_tiered --coevolution-rounds 1 --coevolution-auto-augment --coevolution-apply-to-task \
     --enable-plugin reviewer_mill --enable-plugin behavioral_penalty_filter
   ```
3. **Hardcore CodeSense `K=24` Leaderboard Benchmark** *(24 high-density UTs, lazy-fix hard gate `<=50%`, `qwen < 60%`)*:
   ```bash
   repototask mine python-poetry/poetry tiangolo/fastapi \
     --profile code_sense_k24 --coevolution-rounds 2 --coevolution-auto-augment --coevolution-apply-to-task \
     --enable-plugin reviewer_mill --enable-plugin behavioral_penalty_filter
   ```
4. **Composite Multi-PR Boss Tasks (`cluster` mode)** *(2–3 orthogonal real PRs fused into one deep multi-trap task)*:
   ```bash
   repototask mine python-poetry/poetry \
     --profile code_sense_k24 --mining-mode cluster --cluster-size 2 \
     --coevolution-rounds 2 --coevolution-auto-augment --coevolution-apply-to-task
   ```
