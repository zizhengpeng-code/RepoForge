#!/usr/bin/env bash
# Recipe 3: Catch Reward Hacking & Export RLVR/DPO Hard Negatives + Experience Bank
# Usage: bash examples/03_evolve_verifier.sh cs_auto_pipeline/runs/<run_id>/tasks/<task_id>
set -euo pipefail

TASK_DIR="${1:?Pass path to a frozen task directory containing model_trials/}"
BANK_DIR="${2:-$(dirname "$(dirname "$TASK_DIR")")/coevolution}"

# 1) Evolve verifier on train_build (Prune FP + Augment FN + Real Branch Arcs + Rollback Guard)
repototask evolve \
  --task-dir "$TASK_DIR" \
  --max-rounds 2 \
  --split train_build \
  --auto-augment \
  --regrade \
  --bank-dir "$BANK_DIR"

echo "Done! Inspect:"
echo "  - Evolved verifier : $TASK_DIR/coevolution/coevolution_summary.json"
echo "  - DPO hard negatives: $BANK_DIR/hard_negatives.jsonl"
echo "  - Experience bank   : $BANK_DIR/experience_bank.jsonl"
