#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"

if [ "$#" -gt 0 ]; then
  TASKS=("$@")
else
  TASKS=()
  while IFS= read -r line; do
    [ -n "$line" ] && TASKS+=("$line")
  done < <("$PY" -c "import json; print('\n'.join(t['instance_id'] for t in json.load(open('$ROOT/data/mvp10_candidates.json'))['selected_mvp10']))")
fi

echo "=== Running Minimal Comp-UT vs Naive-LLM-UT MVP on ${#TASKS[@]} task(s) ==="
printf '  - %s\n' "${TASKS[@]}"

"$PY" "$ROOT/src/synthesize_uts.py" \
  --tasks "${TASKS[@]}" \
  --base-url "${OPENAI_BASE_URL:-https://api.openai.com/v1}" \
  --model "${REPOFORGE_MODEL_STRONG:-gpt-4.1}" \
  --api-mode "${REPOFORGE_LLM_API_MODE:-chat}" \
  --n-tests 16

"$PY" "$ROOT/src/report_mvp.py"

"$PY" "$ROOT/src/audit_caught_with_astra.py" \
  --tasks "${TASKS[@]}" \
  --base-url "${OPENAI_BASE_URL:-https://api.openai.com/v1}" \
  --model "${REPOFORGE_MODEL_STRONG:-gpt-4.1}"
