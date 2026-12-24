#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 3 (Marker Gene Recovery: Fig. 3b, 3c, 3d, 3e).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig3.sh                         # fast mode (bundled CSVs: 3b, 3c, 3d)
#   bash scripts/reproduce/reproduce_fig3.sh --mode full \
#       --pred-deg-dir ./downstream_output/DEG_analysis/output/predicted_deg \
#       --marker-dir ./downstream_output/DEG_analysis/marker_annotations \
#       --pbmc-h5ad ./data/PBMC-Ding/PBMC-Ding.h5ad
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PRED_DEG_DIR="${SCRET_PRED_DEG_DIR:-${REPO_ROOT}/downstream_output/DEG_analysis/output/predicted_deg}"
MARKER_DIR="${SCRET_MARKER_DIR:-${REPO_ROOT}/downstream_output/DEG_analysis/marker_annotations}"
PBMC_H5AD="${SCRET_PBMC_H5AD:-${REPO_ROOT}/data/PBMC-Ding/PBMC-Ding.h5ad}"
FREQ_DIR=""
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --pred-deg-dir) PRED_DEG_DIR="$2"; shift 2 ;;
    --marker-dir) MARKER_DIR="$2"; shift 2 ;;
    --pbmc-h5ad) PBMC_H5AD="$2"; shift 2 ;;
    --freq-dir) FREQ_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SRC_DIR="${REPO_ROOT}/results/source_data/fig3"
if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 3 | Full] Step 1/2: Aggregating Top-100 recall & pairwise DEG/marker Jaccard from raw DE tests..."
  SRC_DIR="${OUT_DIR}/source_data_recomputed/fig3"
  "${PY}" "${REPO_ROOT}/scripts/aggregation/aggregate_fig3_deg.py" \
    --pred-deg-dir "${PRED_DEG_DIR}" \
    --marker-dir "${MARKER_DIR}" \
    --pbmc-h5ad "${PBMC_H5AD}" \
    --output-dir "${SRC_DIR}"
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 3 | ${MODE}] Rendering Fig. 3b (Top-100 recall), Fig. 3c (CD diagram), and Fig. 3d (JSS heatmap)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3b_top100_recall.py" \
  --input "${SRC_DIR}/fig3bc_top100_recall.csv" \
  --out "${OUT_DIR}/fig3/fig3b_top100_recall.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3c_critical_difference.py" \
  --input "${SRC_DIR}/fig3bc_top100_recall.csv" \
  --out "${OUT_DIR}/fig3/fig3c_critical_difference.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3d_consistency_heatmap.py" \
  --deg-csv "${SRC_DIR}/fig3d_deg_overlap.csv" \
  --marker-csv "${SRC_DIR}/fig3d_marker_overlap.csv" \
  --out "${OUT_DIR}/fig3/fig3d_consistency_heatmap.pdf"

if [[ -z "${FREQ_DIR}" ]]; then
  FREQ_DIR="${SRC_DIR}/frequency"
fi
if [[ -d "${FREQ_DIR}" ]]; then
  echo "[Fig. 3 | ${MODE}] Rendering Fig. 3e (DEG detection proportions) from ${FREQ_DIR}..."
  "${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3e_deg_proportions.py" \
    --freq-dir "${FREQ_DIR}" \
    --out "${OUT_DIR}/fig3/fig3e_deg_proportions.pdf"
else
  echo "[Fig. 3] Skipping Fig. 3e (${FREQ_DIR} not found)."
fi

echo "[Fig. 3] Done -> ${OUT_DIR}/fig3/"
