#!/usr/bin/env bash
# Reproduce all 23 main-figure quantitative subpanels backed by bundled source data.
# Usage:
#   bash scripts/figures/run_all_bundled_figures.sh [OUTPUT_DIR]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${1:-${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}}"
PY="${PYTHON:-python3}"

export SCRET_FIGURES_DIR="${OUT_DIR}"
mkdir -p "${OUT_DIR}"

echo "Running all bundled per-subpanel main-figure scripts -> ${OUT_DIR}"

# Figure 2 (2a, 2b)
"${PY}" "${REPO_ROOT}/scripts/figures/fig2/fig2a_dataset_bars.py" --out "${OUT_DIR}/fig2/fig2a_dataset_bars.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig2/fig2b_overall_boxplots.py" --out "${OUT_DIR}/fig2/fig2b_overall_boxplots.pdf"

# Figure 3 (3b, 3c, 3d, 3e)
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3b_top100_recall.py" --out "${OUT_DIR}/fig3/fig3b_top100_recall.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3c_critical_difference.py" --out "${OUT_DIR}/fig3/fig3c_critical_difference.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3d_consistency_heatmap.py" --out "${OUT_DIR}/fig3/fig3d_consistency_heatmap.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig3/fig3e_deg_proportions.py" --out "${OUT_DIR}/fig3/fig3e_deg_proportions.pdf"

# Figure 4 (4c, 4d)
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4c_auroc_benchmarks.py" --out "${OUT_DIR}/fig4/fig4c_auroc_benchmarks.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig4/fig4d_wilcoxon_heatmap.py" --out "${OUT_DIR}/fig4/fig4d_wilcoxon_heatmap.pdf"

# Figure 5 (5a, 5b, 5c, 5f, 5g, 5h, 5i, 5j, 5k) -- 5d requires raw sci-Plex3 h5ad + npy
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5a_abundance_corr.py" --out "${OUT_DIR}/fig5/fig5a_abundance_corr.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5b_abundance_tertiles.py" --out "${OUT_DIR}/fig5/fig5b_abundance_tertiles.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5c_protocol_variance.py" --out "${OUT_DIR}/fig5/fig5c_protocol_variance.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5f_compress_adapt_acc.py" --out "${OUT_DIR}/fig5/fig5f_compress_adapt_acc.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5g_compress_adapt_div.py" --out "${OUT_DIR}/fig5/fig5g_compress_adapt_div.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5h_compress_adapt_fair.py" --out "${OUT_DIR}/fig5/fig5h_compress_adapt_fair.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5i_finetune_acc_3d.py" --out "${OUT_DIR}/fig5/fig5i_finetune_acc_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5j_finetune_div_3d.py" --out "${OUT_DIR}/fig5/fig5j_finetune_div_3d.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig5/fig5k_finetune_fair_3d.py" --out "${OUT_DIR}/fig5/fig5k_finetune_fair_3d.pdf"

# Figure 6 (6b, 6c, 6e, 6f, 6h, 6i) -- 6g & 6j require raw spatial h5ad + similarity arrays
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6b_inhouse_accuracy.py" --out "${OUT_DIR}/fig6/fig6b_inhouse_accuracy.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6c_100m_neuron_dist.py" --out "${OUT_DIR}/fig6/fig6c_100m_neuron_dist.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6e_embedding_time.py" --out "${OUT_DIR}/fig6/fig6e_embedding_time.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6f_faiss_100m_time.py" --out "${OUT_DIR}/fig6/fig6f_faiss_100m_time.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6h_novel_volcano.py" --out "${OUT_DIR}/fig6/fig6h_novel_volcano.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/fig6/fig6i_novel_pathways.py" --out "${OUT_DIR}/fig6/fig6i_novel_pathways.pdf"

echo "Completed all 23 bundled main-figure subpanels successfully!"
