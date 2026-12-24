#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 5 (Challenges & Optimization: Fig. 5a-5k).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig5.sh                         # fast mode (9 bundled panels, ~8s)
#   bash scripts/reproduce/reproduce_fig5.sh --mode full \
#       --celltype-metrics ./results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv \
#       --protocol-dir ./data/PBMC-Ding/protocol_metrics
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
DATA_DIR="${SCRET_DATA_DIR:-${REPO_ROOT}/data}"
CELLTYPE_CSV="${REPO_ROOT}/results/source_data/supp/all_celltype_metrics_postfix.csv"
PROTOCOL_DIR="${SCRET_PROTOCOL_DIR:-}"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --celltype-metrics) CELLTYPE_CSV="$2"; shift 2 ;;
    --protocol-dir) PROTOCOL_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SRC_DIR="${REPO_ROOT}/results/source_data/fig5"
SUPP_SRC_DIR="${REPO_ROOT}/results/source_data/supp"
if [[ "${MODE}" == "full" ]]; then
  SRC_DIR="${OUT_DIR}/source_data_recomputed/fig5"
  SUPP_SRC_DIR="${OUT_DIR}/source_data_recomputed/supp"
  mkdir -p "${SRC_DIR}" "${SUPP_SRC_DIR}"
  if [[ -f "${CELLTYPE_CSV}" ]]; then
    echo "[Fig. 5 | Full] Step 1/3: Aggregating Fig. 5a-5b & S30-S31 from per-cell-type post-fix metrics..."
    "${PY}" "${REPO_ROOT}/scripts/aggregation/aggregate_fig5_rarity.py" \
      --celltype-metrics "${CELLTYPE_CSV}" \
      --fig5-out-dir "${SRC_DIR}" \
      --supp-out-dir "${SUPP_SRC_DIR}"
  fi
  if [[ -n "${PROTOCOL_DIR}" && -d "${PROTOCOL_DIR}" ]]; then
    echo "[Fig. 5 | Full] Step 2/3: Aggregating Fig. 5c & S32-S33 from PBMC 9-protocol tables..."
    "${PY}" "${REPO_ROOT}/scripts/aggregation/aggregate_fig5_protocol.py" \
      --protocol-dir "${PROTOCOL_DIR}" \
      --fig5-out-dir "${SRC_DIR}" \
      --supp-out-dir "${SUPP_SRC_DIR}"
  fi
  # Copy any panels whose raw training checkpoints were not re-trained in this invocation
  for f in "${REPO_ROOT}/results/source_data/fig5"/*.csv; do
    base="$(basename "$f")"
    [[ -f "${SRC_DIR}/${base}" ]] || cp "$f" "${SRC_DIR}/${base}"
  done
elif [[ "${MODE}" != "fast" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 5 | ${MODE}] Rendering Fig. 5a-5c (abundance & protocol variance)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5a_abundance_corr.py" \
  --input "${SRC_DIR}/fig5a_abundance_map_corr.csv" \
  --out "${OUT_DIR}/fig5/fig5a_abundance_corr.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5b_abundance_tertiles.py" \
  --input "${SRC_DIR}/fig5b_abundance_tertiles_map.csv" \
  --out "${OUT_DIR}/fig5/fig5b_abundance_tertiles.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5c_protocol_variance.py" \
  --input "${SRC_DIR}/fig5c_protocol_variance.csv" \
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
  --input "${SRC_DIR}/fig5f_compress_adapt_acc.csv" \
  --out "${OUT_DIR}/fig5/fig5f_compress_adapt_acc.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5g_compress_adapt_div.py" \
  --input "${SRC_DIR}/fig5g_compress_adapt_div.csv" \
  --out "${OUT_DIR}/fig5/fig5g_compress_adapt_div.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5h_compress_adapt_fair.py" \
  --input "${SRC_DIR}/fig5h_compress_adapt_fair.csv" \
  --out "${OUT_DIR}/fig5/fig5h_compress_adapt_fair.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5i_finetune_acc_3d.py" \
  --input "${SRC_DIR}/fig5i_scgpt_finetune_acc.csv" \
  --out "${OUT_DIR}/fig5/fig5i_finetune_acc_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5j_finetune_div_3d.py" \
  --input "${SRC_DIR}/fig5j_scgpt_finetune_div.csv" \
  --out "${OUT_DIR}/fig5/fig5j_finetune_div_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5k_finetune_fair_3d.py" \
  --input "${SRC_DIR}/fig5k_scgpt_finetune_fair_gini.csv" \
  --out "${OUT_DIR}/fig5/fig5k_finetune_fair_3d.pdf"

echo "[Fig. 5] Done -> ${OUT_DIR}/fig5/"
