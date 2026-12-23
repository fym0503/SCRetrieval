#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 2 (Core Retrieval Benchmark: Fig. 2a & 2b).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig2.sh                         # fast mode (bundled CSV, ~3s)
#   bash scripts/reproduce/reproduce_fig2.sh --mode full --data-dir ./data --out-dir ./results/figures
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
DATA_DIR="${SCRET_DATA_DIR:-${REPO_ROOT}/data}"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

CSV_PATH="${REPO_ROOT}/results/source_data/fig2/fig2_benchmark_8ds_12methods.csv"

if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 2 | Full] Step 1/2: Running FAISS IVF-Flat retrieval and 21 official metrics from ${DATA_DIR}..."
  CSV_PATH="${OUT_DIR}/fig2/reproduced_benchmark_8ds_12methods.csv"
  mkdir -p "$(dirname "${CSV_PATH}")"
  "${PY}" "${REPO_ROOT}/scripts/reproduce_benchmark.py" \
    --data_dir "${DATA_DIR}" \
    --output_csv "${CSV_PATH}"
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 2 | ${MODE}] Rendering Fig. 2a (per-dataset bars) and Fig. 2b (overall boxplots)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig2/fig2a_dataset_bars.py" \
  --input "${CSV_PATH}" \
  --out "${OUT_DIR}/fig2/fig2a_dataset_bars.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig2/fig2b_overall_boxplots.py" \
  --input "${CSV_PATH}" \
  --out "${OUT_DIR}/fig2/fig2b_overall_boxplots.pdf"

echo "[Fig. 2] Done -> ${OUT_DIR}/fig2/"
