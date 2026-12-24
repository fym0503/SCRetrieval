#!/usr/bin/env bash
# Master end-to-end reproduction script for SCRetrieval Main Figures 2-6 + Diversity Control.
#
# Usage:
#   bash scripts/reproduce/reproduce_all.sh                          # fast mode (~25s, bundled source data)
#   bash scripts/reproduce/reproduce_all.sh --mode full --data-dir ./data --out-dir ./results/figures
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

export PYTHON="${PY}"
export SCRET_DATA_DIR="${DATA_DIR}"
export SCRET_FIGURES_DIR="${OUT_DIR}"
mkdir -p "${OUT_DIR}"

echo "================================================================="
echo " SCRetrieval End-to-End Reproduction (mode=${MODE})"
echo " Output directory: ${OUT_DIR}"
echo "================================================================="

bash "${REPO_ROOT}/scripts/reproduce/reproduce_fig2.sh" --mode "${MODE}" --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}"
bash "${REPO_ROOT}/scripts/reproduce/reproduce_fig3.sh" --mode "${MODE}" --out-dir "${OUT_DIR}"
bash "${REPO_ROOT}/scripts/reproduce/reproduce_fig4.sh" --mode "${MODE}" --out-dir "${OUT_DIR}"
bash "${REPO_ROOT}/scripts/reproduce/reproduce_fig5.sh" --mode "${MODE}" --data-dir "${DATA_DIR}" --out-dir "${OUT_DIR}"
bash "${REPO_ROOT}/scripts/reproduce/reproduce_fig6.sh" --mode "${MODE}" --out-dir "${OUT_DIR}"
bash "${REPO_ROOT}/scripts/reproduce/reproduce_supp.sh" --mode "${MODE}" --out-dir "${OUT_DIR}"

echo "[Extended] Rendering 8-dataset Diversity vs. alpha-NDCG@50 decomposition..."
"${PY}" "${REPO_ROOT}/r2_benchmarks/figures/figr5_minor4_diversity.py" \
  --out "${OUT_DIR}/extended/diversity_vs_alpha_ndcg_8ds.pdf"

echo "================================================================="
echo " Reproduction complete! Outputs saved under: ${OUT_DIR}"
echo "================================================================="
