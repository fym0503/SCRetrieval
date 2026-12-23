#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 4 (Novel Cell State Detection: Fig. 4c & 4d).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig4.sh                         # fast mode (bundled CSVs, ~3s)
#   bash scripts/reproduce/reproduce_fig4.sh --mode full --out-dir ./results/figures
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 4 | Full] Step 1/2: Computing AUROC benchmarks across PBMC, COVID, Pancreas, and Ionocyte..."
  for ds in PBMC COVID Pancreas Ionocyte; do
    (
      cd "${REPO_ROOT}/downstream_analysis/novel_celltype_detection/Panel_quantitative_benchmark/${ds}"
      bash run_precision_score.sh
    )
  done
  (
    cd "${REPO_ROOT}/downstream_analysis/novel_celltype_detection/Panel_statistical_testing"
    "${PY}" performance_test_heatmap_pbmc.py
    "${PY}" performance_test_heatmap_pancreas.py
  )
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 4 | ${MODE}] Rendering Fig. 4c (4-dataset AUROC) and Fig. 4d (Wilcoxon arrow heatmap)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4c_auroc_benchmarks.py" \
  --out "${OUT_DIR}/fig4/fig4c_auroc_benchmarks.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4d_wilcoxon_heatmap.py" \
  --out "${OUT_DIR}/fig4/fig4d_wilcoxon_heatmap.pdf"

echo "[Fig. 4] Done -> ${OUT_DIR}/fig4/"
