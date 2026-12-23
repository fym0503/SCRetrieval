#!/usr/bin/env bash
# End-to-end reproduction script for Main Figure 6 (AD Atlas & 100M Scalability: Fig. 6b-6j).
#
# Usage:
#   bash scripts/reproduce/reproduce_fig6.sh                         # fast mode (6 bundled panels, ~6s)
#   bash scripts/reproduce/reproduce_fig6.sh --mode full --shared-dir ./in_house_data/shared_data --out-dir ./results/figures
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="fast"
SHARED_DIR="${SCRET_SHARED_DATA_DIR:-${REPO_ROOT}/in_house_data/shared_data}"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --shared-dir) SHARED_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "${MODE}" != "fast" && "${MODE}" != "full" ]]; then
  echo "Invalid --mode '${MODE}'. Expected 'fast' or 'full'." >&2
  exit 1
fi

echo "[Fig. 6 | ${MODE}] Rendering Fig. 6b (AD accuracy), 6c (100M Neuron), 6e-6f (scalability), 6h (volcano), 6i (pathways)..."
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6b_inhouse_accuracy.py" \
  --out "${OUT_DIR}/fig6/fig6b_inhouse_accuracy.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6c_100m_neuron_dist.py" \
  --out "${OUT_DIR}/fig6/fig6c_100m_neuron_dist.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6e_embedding_time.py" \
  --out "${OUT_DIR}/fig6/fig6e_embedding_time.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6f_faiss_100m_time.py" \
  --out "${OUT_DIR}/fig6/fig6f_faiss_100m_time.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6h_novel_volcano.py" \
  --out "${OUT_DIR}/fig6/fig6h_novel_volcano.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6i_novel_pathways.py" \
  --out "${OUT_DIR}/fig6/fig6i_novel_pathways.pdf"

if [[ -f "${SHARED_DIR}/X5704ADHC.h5ad" && -f "${SHARED_DIR}/combined_reference.h5ad" ]]; then
  echo "[Fig. 6] Rendering Fig. 6g (ADHC1 spatial similarity, Focused AD Atlas)..."
  "${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6g_spatial_sim_1m.py" \
    --h5ad "${SHARED_DIR}/X5704ADHC.h5ad" \
    --ref-h5ad "${SHARED_DIR}/combined_reference.h5ad" \
    --index-csv "${SHARED_DIR}/st_reference/scimilarity/index.csv" \
    --query-emb "${SHARED_DIR}/st_in_house_embedding/scimilarity/embeds.npy" \
    --ref-emb "${SHARED_DIR}/reference_embedding/scimilarity/embeds.npy" \
    --out "${OUT_DIR}/fig6/fig6g_spatial_sim_1m.pdf"
else
  echo "[Fig. 6] Skipping Fig. 6g (download Focused AD spatial archive into ${SHARED_DIR} to render 6g)."
fi

if [[ -f "${SHARED_DIR}/X5704ADHC.h5ad" && -f "${SHARED_DIR}/retrieval_output_50m.npy" ]]; then
  echo "[Fig. 6] Rendering Fig. 6j (ADHC1 spatial similarity, 100M Atlas)..."
  "${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6j_spatial_sim_100m.py" \
    --h5ad "${SHARED_DIR}/X5704ADHC.h5ad" \
    --distances-npy "${SHARED_DIR}/retrieval_output_50m.npy" \
    --out "${OUT_DIR}/fig6/fig6j_spatial_sim_100m.pdf"
else
  echo "[Fig. 6] Skipping Fig. 6j (download 100M spatial archive into ${SHARED_DIR} to render 6j)."
fi

echo "[Fig. 6] Done -> ${OUT_DIR}/fig6/"
