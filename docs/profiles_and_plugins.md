# External Plug-ins & Built-in Profiles Guide

RepoForge separates immutable safety/verification contracts from swappable mining, packaging, test-selection, and evaluation strategies.

Run `repoforge profiles` (or `repoforge profiles --json`) to inspect all live profiles and registered plug-ins.

---

## 1. Built-in Profiles

Profiles live in `cs_auto_pipeline/profiles/*.json`. Pick one with `--profile <name>`:

| Profile | Selector Plug-in | Eval Plug-in | Bucketing | Commit Fallback | Intended Use |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `general_tiered` *(default)* | `branchcov_reset_k16` | `tiered_1plus1` | `tiered_archive` | Yes | Multi-repo benchmark + RLVR dataset generation |
| `data_factory_tiered` | `branchcov_reset_k8` | `rlvr_skip_screen` | `tiered_archive` | Yes | High-throughput deterministic RLVR / GRPO data factory |
| `code_sense` | `cs_k16_per_trap_cap` | `cheap_first_1plus1` | `strict_reject` | No | Strict contamination-free leaderboard benchmark |

---

## 2. The 4 External Pipeline Plug-in Slots

Override any plug-in per run without editing JSON files:

```bash
repoforge mine owner/repo \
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
- `reviewer_mill` *(v2.2)* — Runs the context-isolated `Author ↔ Solver ↔ Reviewer` static-AST audit after Stage 4 (`coevolution_rounds`) during `repoforge mine`; run `repoforge review --task-dir <dir> --run-mechanical-gate` to execute the full offline Docker Agent-Free Mechanical Gate (`traps/` & `alternatives/`).
- `behavioral_penalty_filter` *(v2.2)* — Computes zero-LLM process penalties (`invalid_tool_calls`, `repeated_actions`, `broad_scans`, `protected_path_attempts`) and order-preserving `shaped_reward` across mixed agent harnesses (`--drivers`).

---

## 3. The 4 External Runtime Plug-ins

1. **LLM Provider & Per-Role Routing**: Configure `.env` or `runtime.json` (`role_models`) to route `packager`, `verifier_func`, `verifier_reg`, `precheck`, `domain_stems`, `lazy_probe`, and `reviewer` to different models/gateways. See [providers.md](providers.md).
2. **Coding Agent Driver**: Set `REPOFORGE_AGENT_DRIVER` (`auto` | `builtin_python` | `claude_cli` | `codex_cli` | `custom_cmd`). For `custom_cmd`, set `CS_AGENT_CMD_JSON` to a JSON list of argv strings with `{model}`, `{max_turns}`, and `{instruction}` placeholders (for example: `["my-agent", "--model", "{model}", "--max-turns", "{max_turns}", "--prompt", "{instruction}"]`).
3. **External Dependency Caches**: Point `REPOFORGE_WHEELHOUSE_DIR` to a local wheel directory and `REPOFORGE_UV_CACHE_DIR` to a host `uv` cache folder to accelerate Stage 1B builds with BuildKit cache mounts.
4. **Blind Experience Bank**: Pass `--experience-bank path/to/experience_bank.jsonl` to `repoforge eval` (or `repoforge mine`) to inject de-identified cross-task checklists into Stage 3 solvers without leaking test-set oracles.
