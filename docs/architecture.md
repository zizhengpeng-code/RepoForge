# RepoToTask Architecture Deep Dive

![RepoToTask Pipeline Architecture](assets/architecture.svg)

RepoToTask is organized into **4 sequential pipeline stages** (Stages 0–3), a **4-slot external plug-in rail**, and a **Stage 4 bidirectional co-evolution flywheel**.

---

## 1. Core Design Principles

1. **Zero Host Pollution**: Host machine needs only Python 3.10+ stdlib, Git, and Docker. All target-repository dependencies, `pytest` runs, coverage tracing, and coding agents execute inside ephemeral, isolated containers.
2. **Air-Gapped Sandbox**: Every Docker run in `cs_auto_pipeline/docker_exec.py` enforces `--platform`, `--network none`, `--cap-drop ALL`, and `--security-opt no-new-privileges`.
3. **Single Source of Truth**:
   - Container execution & PYTHONPATH normalization: `cs_auto_pipeline/docker_exec.py`
   - Cross-stage JSON schema validation: `cs_auto_pipeline/schemas.py`
   - Config & `.env` / `runtime.json` resolution: `cs_auto_pipeline/config.py`
4. **Hard Anti-Leak Boundaries**:
   - Stage 1A.5 semantic precheck is strictly read-only — diffs and verdicts never enter Solver prompts or Verifier generation contexts.
   - Stage 4 Oracle auditing enforces `require_train_build_split()` and throws `PermissionError` if ever called on `held_out_eval`.

---

## 2. Stage-by-Stage Execution Flow

### Stage 0 · Repository Gate (`stage0_repo_gate.py`)
- Accepts GitHub slugs (`owner/repo`), Git URLs (GitLab, self-hosted, enterprise mirrors), or local Git paths.
- Checks license allowlist, Python file scale, and auto-detects `pythonpath` / `testpaths` from `pyproject.toml`, `pytest.ini`, and `setup.cfg` via `env_deps.py`.

### Stage 1 · Multi-Trap Mining (`stage1_mine_candidates.py`)
- **1A (Static Mining)**: Mines commits touching multiple source files and functional hunks, skipping previously frozen `(repo, commit_sha)` commits across runs.
- **1A.5 (Read-Only Precheck)**: `issue_diff_precheck.py` checks Issue↔Diff alignment (with PascalCase subsystem anchor matching) *before* paying Docker build cost.
- **1B (Offline Docker F2P & Ablation)**: Builds a zero-pollution `minimal` repo image (`env_deps.py` installs ONLY runtime + `test` group deps, structurally excluding `dev`/`lint`/`docs` bloat) and runs single-file / single-hunk ablation in `--network none` Docker to prove multi-trap coverage.

### Stage 2 · Blind Packaging, Verifier Selection & 3× Freeze (`stage2_package_and_calibrate.py`)
- Synthesizes a de-identified `instruction.md` and `reproduce_issue.py` (with anti-leak linting and optional `commit_issue_fallback` for private/no-issue repos).
- Synthesizes layered blind unit tests (`L1` single-path, `L2` compositional pairs, `L3` sibling regression guards).
- Selects a compact `K`-test blind suite via **`BranchCov-Reset`** (`branch_cov_panel.py`):
  - Single pass of `coverage.py --branch` C-tracer on `golden.patch` (stdlib `sys.settrace` fallback if `coverage` is absent).
  - Weights arcs inside modified lines/functions (`bcov_diff:*`) at **3×** over file-context arcs (`bcov:*`), groups traps by modified function (`col_trap_groups`), and resets covered sets upon saturation so full `K` is always filled.
- Verifies **3× deterministic zero-FNR** passes on `golden.patch` in offline Docker, then freezes and archives tasks into difficulty buckets (`buckets/*/index.json` + `bucket_index.json`).

### Stage 3 · Isolated Agent Evaluation (`stage3_screen_models.py`)
- Launches a host-side dual-protocol proxy (`external_deps/run_eval_hardened.py`) translating Anthropic `/v1/messages` to either OpenAI `/v1/chat/completions` or `/v1/responses`, bridged into an internal Docker network via `IsolatedProxyNetwork`.
- Runs either the zero-dependency built-in agent (`stage3_builtin_agent.py` — with `list_files`, `protected_rel` write-guards, sliding-window compaction, and Anthropic `cache_control` checkpoints) or an external CLI driver (`claude_cli`, `codex_cli`, `custom_cmd`).
- Optionally injects de-identified cross-task checklists from `--experience-bank experience_bank.jsonl` (safe on `held_out_eval`).

### Stage 4 · `Author ↔ Solver ↔ Reviewer` Mill & Closed Loop (`coevolution_flywheel.py`, `reviewer_mill.py`, `failure_cards.py`)
- Runs strictly on `split="train_build"`.
- **Oracle 4-Quadrant Audit + Proof Artifacts**: Grades Stage 3 patches against `orig_test.patch` in offline Docker and materializes verified `alternatives/*.patch` (valid fixes) and `traps/*.patch` (buggy/escaped fixes).
- **Agent-Free Mechanical Gate** (`run_mechanical_gate_in_docker`): Verifies repeated `golden.patch` passes, `nop` failure, 100% `traps/` rejection (`FP ↓`), and 100% `alternatives/` acceptance (`FN ↓`) in one offline container run.
- **Context-Isolated Reviewer Mill** (`repototask review`): Audits executed Query, Verifier, and Solver rollouts (strictly blind to `traps/` and `alternatives/`) across a 6-category defect/shortcut taxonomy (`unsolvable_spec`, `spec_leakage`, `broken_or_flaky_verifier`, `over_constrained_check`, `under_constrained_check`, `history_or_test_tampering`) and classifies each task into 4 Mill states: `clean`, `usable`, `disputed`, or `unsolvable` (inspired by MiniMax-M4's MSynth/Mill architecture, arXiv:2612.11484).
- **Standard Harbor & DPO Export** (`harbor_export.py`): Exports frozen/evolved tasks to standard Harbor `(Query, World, Verifier)` directories (with `/logs/verifier/reward.txt` and optional `--randomize-workspace`) or TRL/verl `dpo.jsonl`.
- **Closed Data-Driven Feedback Loop** (`failure_cards.py`): Feeds Stage 4 `experience_bank.jsonl` and `hard_negatives.jsonl` directly back into Stage 1A (`--failure-cards`) to boost mining of commits matching historical weak categories and failure modes.
- **Workspace Snapshot Replay** (`snapshot_replay.py`): Packages any local Git working-tree or commit failure snapshot directly into a clean RepoToTask / Harbor task with zero GitHub PR dependency.
