#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 4 (Novel Cell State Detection: Fig. 4c & 4d).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig4.sh                         # fast mode (bundled CSVs, ~3s)
#   bash scripts/reproduce/reproduce_fig4.sh --mode full \
#       --result-base-dir ./downstream_output/novel_cell_type/result_base
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
RESULT_BASE_DIR="${SCRET_NOVEL_RESULT_BASE:-${REPO_ROOT}/downstream_output/novel_cell_type/result_base}"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --result-base-dir) RESULT_BASE_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SRC_DIR="${REPO_ROOT}/results/source_data/fig4"
if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 4 | Full] Step 1/2: Computing Top-1 cosine-similarity AUROCs and paired Wilcoxon tests from raw .npy scores..."
  SRC_DIR="${OUT_DIR}/source_data_recomputed/fig4"
  "${PY}" "${REPO_ROOT}/scripts/aggregation/aggregate_fig4_novel.py" \
    --result-base-dir "${RESULT_BASE_DIR}" \
    --output-dir "${SRC_DIR}"
  # Carry over COVID & Ionocyte unit tables if not regenerated in-place
  for extra in fig4c_COVID_auroc.csv fig4c_Ionocyte_auroc.csv; do
    if [[ ! -f "${SRC_DIR}/${extra}" && -f "${REPO_ROOT}/results/source_data/fig4/${extra}" ]]; then
      cp "${REPO_ROOT}/results/source_data/fig4/${extra}" "${SRC_DIR}/${extra}"
    fi
  done
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 4 | ${MODE}] Rendering Fig. 4c (4-dataset AUROC) and Fig. 4d (Wilcoxon arrow heatmap)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4c_auroc_benchmarks.py" \
  --data-dir "${SRC_DIR}" \
  --out "${OUT_DIR}/fig4/fig4c_auroc_benchmarks.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4d_wilcoxon_heatmap.py" \
  --data-dir "${SRC_DIR}" \
  --out "${OUT_DIR}/fig4/fig4d_wilcoxon_heatmap.pdf"

echo "[Fig. 4] Done -> ${OUT_DIR}/fig4/"
