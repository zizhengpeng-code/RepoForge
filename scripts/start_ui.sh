#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

find_python() {
  local cand
  for cand in \
    "${REPOTOTASK_PYTHON:-}" \
    "$HOME"/.local/share/uv/python/cpython-3.12*/bin/python3 \
    "$HOME"/.local/share/uv/python/cpython-3.11*/bin/python3 \
    "$HOME"/.local/share/uv/python/cpython-3.10*/bin/python3 \
    "$(command -v python3.12 2>/dev/null || true)" \
    "$(command -v python3.11 2>/dev/null || true)" \
    "$(command -v python3.10 2>/dev/null || true)" \
    "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "${cand}" ] && [ -x "${cand}" ]; then
      if "${cand}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  return 1
}

PY_BIN="$(find_python || true)"
if [ -z "${PY_BIN}" ]; then
  echo "[ERROR] 未找到 Python >= 3.10，请安装后重试，或设置 REPOTOTASK_PYTHON。" >&2
  exit 1
fi

DEFAULT_RUNS_DIR="${REPO_ROOT}/../pilot_runs/ext_stage01"
if [ ! -d "${DEFAULT_RUNS_DIR}" ]; then
  DEFAULT_RUNS_DIR="${REPO_ROOT}/cs_auto_pipeline/runs"
fi

HAS_RUNS_DIR=0
for arg in "$@"; do
  if [ "${arg}" = "--runs-dir" ] || [[ "${arg}" == --runs-dir=* ]]; then
    HAS_RUNS_DIR=1
    break
  fi
done

cd "${REPO_ROOT}"
if [ "${HAS_RUNS_DIR}" -eq 1 ]; then
  exec "${PY_BIN}" -m repototask ui "$@"
else
  exec "${PY_BIN}" -m repototask ui --runs-dir "${DEFAULT_RUNS_DIR}" "$@"
fi
