# RepoForge Cookbook — Use Just One Piece

Each recipe below is standalone and copy-pasteable:

| Recipe | What It Does | Requires Docker / API? |
| :--- | :--- | :---: |
| [`01_rlvr_data_factory.sh`](01_rlvr_data_factory.sh) | Turn any public or private Python repo into verified RLVR / GRPO tasks (`data_factory_tiered`, skips slow model eval) | Docker + API Key |
| [`02_fresh_benchmark.sh`](02_fresh_benchmark.sh) | Mine fresh contamination-free coding benchmark tasks with concurrent workers and isolated model screening | Docker + API Key |
| [`03_evolve_verifier.sh`](03_evolve_verifier.sh) | Catch reward hacking on Stage 3 rollouts, auto-synthesize gap tests, and export `hard_negatives.jsonl` + `experience_bank.jsonl` | Docker + API Key |
| [`04_branchcov_selector.py`](04_branchcov_selector.py) | Standalone Python library example: run `BranchCov-Reset` (3× diff-arc weight + saturation reset) directly on your own coverage matrix | **None (runs offline in <1s)** |
| [`05_harbor_snapshot_and_reviewer.py`](05_harbor_snapshot_and_reviewer.py) | End-to-end v2.2 offline demo: local Git `snapshot` → `Reviewer Mill` 4-state audit → randomized-path `Harbor Task` export | **None (runs offline in <1s)** |
