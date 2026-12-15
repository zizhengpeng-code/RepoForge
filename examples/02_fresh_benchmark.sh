#!/usr/bin/env bash
# Recipe 2: Contamination-Free Benchmark Builder
# Mines multi-file, multi-hunk bugfix PRs, validates 3x zero-FNR blind UTs with BranchCov-Reset,
# and evaluates cheap vs strong coding agents inside --network none containers.
set -euo pipefail

REPOS=("${@:-pallets/click}")

repototask mine "${REPOS[@]}" \
  --profile general_tiered \
  --max-tasks 4 \
  --workers 2 \
  --split held_out_eval
