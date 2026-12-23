#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 5 (Challenges & Optimization: Fig. 5a-5k).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig5.sh                         # fast mode (9 bundled panels, ~8s)
#   bash scripts/reproduce/reproduce_fig5.sh --mode full --data-dir ./data --out-dir ./results/figures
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

if [[ "${MODE}" == "full" ]]; then
  echo "[Fig. 5 | Full] Step 1/2: Running Compress-Adapt (FM+scVI) and scGPT fine-tuning optimization..."
  "${PY}" "${REPO_ROOT}/model_inference/FM_scvi/run_FM_scVI.py"
  "${PY}" "${REPO_ROOT}/model_inference/scgpt_finetune/run_gpt_ft.py"
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 5 | ${MODE}] Rendering Fig. 5a-5c (abundance & protocol variance)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5a_abundance_corr.py" \
  --out "${OUT_DIR}/fig5/fig5a_abundance_corr.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5b_abundance_tertiles.py" \
  --out "${OUT_DIR}/fig5/fig5b_abundance_tertiles.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5c_protocol_variance.py" \
  --out "${OUT_DIR}/fig5/fig5c_protocol_variance.pdf"

SCIPLEX_H5AD="${DATA_DIR}/sciplex3_pp_hvgenes_scFM_resplit.h5ad"
SCIPLEX_EMB="${DATA_DIR}/sciplex3_scimilarity.npy"
if [[ -f "${SCIPLEX_H5AD}" && -f "${SCIPLEX_EMB}" ]]; then
  echo "[Fig. 5] Rendering Fig. 5d (sci-Plex3 SCimilarity UMAP)..."
  "${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5d_sciplex_umap.py" \
    --h5ad "${SCIPLEX_H5AD}" \
    --embeddings "${SCIPLEX_EMB}" \
    --out "${OUT_DIR}/fig5/fig5d_sciplex_umap.pdf"
else
  echo "[Fig. 5] Skipping Fig. 5d (place sciplex3_pp_hvgenes_scFM_resplit.h5ad & sciplex3_scimilarity.npy in ${DATA_DIR} to render 5d)."
fi

echo "[Fig. 5 | ${MODE}] Rendering Fig. 5f-5h (Compress-Adapt) and Fig. 5i-5k (scGPT 3D fine-tuning)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5f_compress_adapt_acc.py" \
  --out "${OUT_DIR}/fig5/fig5f_compress_adapt_acc.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5g_compress_adapt_div.py" \
  --out "${OUT_DIR}/fig5/fig5g_compress_adapt_div.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5h_compress_adapt_fair.py" \
  --out "${OUT_DIR}/fig5/fig5h_compress_adapt_fair.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5i_finetune_acc_3d.py" \
  --out "${OUT_DIR}/fig5/fig5i_finetune_acc_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5j_finetune_div_3d.py" \
  --out "${OUT_DIR}/fig5/fig5j_finetune_div_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5k_finetune_fair_3d.py" \
  --out "${OUT_DIR}/fig5/fig5k_finetune_fair_3d.pdf"

echo "[Fig. 5] Done -> ${OUT_DIR}/fig5/"
