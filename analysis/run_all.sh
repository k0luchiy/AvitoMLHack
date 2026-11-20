#!/usr/bin/env bash
# Run the full data analysis pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
REQ="analysis/requirements.txt"

for script in \
  analysis/scripts/01_inventory.py \
  analysis/scripts/02_target.py \
  analysis/scripts/03_univariate.py \
  analysis/scripts/03b_history.py \
  analysis/scripts/04_correlations.py \
  analysis/scripts/05_shift.py \
  analysis/scripts/06_segments.py \
  analysis/scripts/07_embeddings.py \
  analysis/scripts/08_model_diagnostics.py \
  analysis/scripts/09_error_analysis.py \
  analysis/scripts/10_model_comparison.py \
  analysis/scripts/11_report.py \
  analysis/scripts/13_feature_research.py \
  analysis/scripts/14_error_anatomy.py
do
  echo "============================================================"
  echo "== $script"
  echo "============================================================"
  uv run --with-requirements "$REQ" python "$script"
done

echo
echo "Done. See analysis/outputs/report/report.md, feature_research.md and error_anatomy.md"
