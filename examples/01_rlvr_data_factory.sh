#!/usr/bin/env bash
# Recipe 1: RLVR / GRPO Data Factory
# Turns any Python repo (including no-issue / private repos via `commit_issue_fallback`)
# into deterministic 3x zero-FNR Docker tasks and tiered buckets, skipping slow Stage 3 eval.
set -euo pipefail

REPOS=("${@:-python-poetry/poetry}")

repototask doctor
repototask mine "${REPOS[@]}" \
  --profile data_factory_tiered \
  --skip-eval \
  --max-tasks 6 \
  --workers 2
