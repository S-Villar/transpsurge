#!/bin/bash
# Script to start Jupyter Lab with optional environment setup

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v module >/dev/null 2>&1; then
  module load anaconda3/2024.10-1-gcc-13.2.0-e5yec || true
  module load mdsplus/7.142.81 || true
fi

if [[ -n "${TRANSP_ANALYSIS_ENV:-}" ]]; then
  source "${TRANSP_ANALYSIS_ENV}/bin/activate"
else
  echo "TRANSP_ANALYSIS_ENV not set; using current shell env."
  echo "Set it to your env path if needed (e.g., /path/to/conda/env)."
fi

cd "${REPO_ROOT}"

echo "Starting Jupyter Lab..."
echo "Repo: ${REPO_ROOT}"
if [[ -n "${TRANSP_ANALYSIS_ENV:-}" ]]; then
  echo "Environment: ${TRANSP_ANALYSIS_ENV}"
fi
echo ""
jupyter lab
