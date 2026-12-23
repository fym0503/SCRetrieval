#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 3 (Marker Gene Recovery: Fig. 3b, 3c, 3d, 3e).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig3.sh                         # fast mode (bundled CSVs: 3b, 3c, 3d)
#   bash scripts/reproduce/reproduce_fig3.sh --mode full --out-dir ./results/figures
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
FREQ_DIR="${REPO_ROOT}/downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/frequency"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --freq-dir) FREQ_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 3 | Full] Step 1/2: Computing marker recovery accuracy and DEG/marker JSS consistency..."
  (
    cd "${REPO_ROOT}/downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy"
    bash run_all.sh
  )
  (
    cd "${REPO_ROOT}/downstream_analysis/deg_detection/Panel_benchmark_marker_consistency"
    bash run_all.sh
  )
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 3 | ${MODE}] Rendering Fig. 3b (Top-100 recall), Fig. 3c (CD diagram), and Fig. 3d (JSS heatmap)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3b_top100_recall.py" \
  --out "${OUT_DIR}/fig3/fig3b_top100_recall.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3c_critical_difference.py" \
  --out "${OUT_DIR}/fig3/fig3c_critical_difference.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3d_consistency_heatmap.py" \
  --out "${OUT_DIR}/fig3/fig3d_consistency_heatmap.pdf"

if [[ -d "${FREQ_DIR}" ]]; then
  echo "[Fig. 3] Rendering Fig. 3e (DEG detection proportions) from ${FREQ_DIR}..."
  "${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3e_deg_proportions.py" \
    --freq-dir "${FREQ_DIR}" \
    --out "${OUT_DIR}/fig3/fig3e_deg_proportions.pdf"
else
  echo "[Fig. 3] Skipping Fig. 3e (${FREQ_DIR} not found; generate per-cell-type frequency CSVs via DE_genes_plots.ipynb to render 3e)."
fi

echo "[Fig. 3] Done -> ${OUT_DIR}/fig3/"
