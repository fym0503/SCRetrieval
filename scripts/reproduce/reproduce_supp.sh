#!/usr/bin/env bash
# End-to-end reproduction script for all Supplementary Figures (per-figure / per-panel scripts).
#
# Usage:
#   bash scripts/reproduce/reproduce_supp.sh                         # fast mode (all bundled Supp CSVs)
#   bash scripts/reproduce/reproduce_supp.sh --out-dir ./results/figures
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${SCRET_FIGURES_DIR:-${REPO_ROOT}/results/figures}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SUPP_OUT="${OUT_DIR}/supp"
mkdir -p "${SUPP_OUT}"
S="${REPO_ROOT}/scripts/figures/supp"

echo "[Supp] Rendering S1, S2, S3 (all 21 metrics across 8 benchmarks, R2 post-fix)..."
"${PY}" "${S}/supp_s01_cross_platform.py" --out "${SUPP_OUT}/supp_s1_all_metrics.pdf"
"${PY}" "${S}/supp_s02_cross_species.py"  --out "${SUPP_OUT}/supp_s2_all_metrics.pdf"
"${PY}" "${S}/supp_s03_cross_tech.py"     --out "${SUPP_OUT}/supp_s3_all_metrics.pdf"

echo "[Supp] Rendering S4 (5-metric Spearman correlations across 8 benchmarks)..."
"${PY}" "${S}/supp_s04_metric_correlations.py" --out "${SUPP_OUT}/supp_s04_metric_correlations.pdf"

echo "[Supp] Rendering S5 & S6 (correctness vs. batch diversity across 8 benchmarks)..."
"${PY}" "${S}/supp_s05_correctness_diversity.py" --out "${SUPP_OUT}/supp_s5_correctness_diversity.pdf"
"${PY}" "${S}/supp_s06_correctness_diversity.py" --out "${SUPP_OUT}/supp_s6_correctness_diversity.pdf"

echo "[Supp] Rendering S7 (pairwise cross-platform retrieval heatmaps on PBMC-Ding & Pancreas)..."
"${PY}" "${S}/supp_s7_pairwise_platforms.py"     --out "${SUPP_OUT}/supp_s7_pairwise_platforms.pdf"

echo "[Supp] Rendering S11, S12, S13 (K-sensitivity on PBMC, Arterial-Aorta, Cerebellum-dev)..."
"${PY}" "${S}/supp_s11_pbmc_k_sensitivity.py"       --out "${SUPP_OUT}/supp_s11_pbmc_k_sensitivity.pdf"
"${PY}" "${S}/supp_s12_aorta_k_sensitivity.py"      --out "${SUPP_OUT}/supp_s12_aorta_k_sensitivity.pdf"
"${PY}" "${S}/supp_s13_cerebellum_k_sensitivity.py" --out "${SUPP_OUT}/supp_s13_cerebellum_k_sensitivity.pdf"

echo "[Supp] Rendering S14 (downstream classifier robustness on PBMC, Aorta, Cerebellum)..."
"${PY}" "${S}/supp_s14_classifiers.py" --out "${SUPP_OUT}/supp_s14_downstream_classifiers.pdf"

echo "[Supp] Rendering S15 (a-f query size, g-l cell-type diversity)..."
"${PY}" "${S}/supp_s15af_query_size.py"    --out "${SUPP_OUT}/supp_s15af_query_size.pdf"
"${PY}" "${S}/supp_s15gl_celltype_div.py"  --out "${SUPP_OUT}/supp_s15gl_celltype_div.pdf"

echo "[Supp] Rendering S16 (a composition, b-d SCimilarity examples, e-g 12-model rare summary)..."
"${PY}" "${S}/supp_s16a_ref_composition.py"    --out "${SUPP_OUT}/supp_s16a_ref_composition.pdf"
"${PY}" "${S}/supp_s16bcd_adaptive_examples.py" --out "${SUPP_OUT}/supp_s16bcd_adaptive_examples.pdf"
"${PY}" "${S}/supp_s16efg_rare_summary.py"     --out "${SUPP_OUT}/supp_s16efg_rare_summary.pdf"

echo "[Supp] Rendering S17 (a-f common-type curves, g-l Top-K accuracy vs. recall scatters)..."
"${PY}" "${S}/supp_s17af_common_curves.py"    --out "${SUPP_OUT}/supp_s17af_common_curves.pdf"
"${PY}" "${S}/supp_s17gl_accuracy_scatter.py" --out "${SUPP_OUT}/supp_s17gl_accuracy_scatter.pdf"

echo "[Supp] Rendering S18 & S19 (S18a curves, S18b violins, S19 Precision/F1 violins, S19 Spearman heatmaps)..."
"${PY}" "${S}/supp_s18a_topk_curves.py"        --out "${SUPP_OUT}/supp_s18a_topk_curves.pdf"
"${PY}" "${S}/supp_s18b_topk_violins.py"       --out "${SUPP_OUT}/supp_s18b_topk_violins.pdf"
"${PY}" "${S}/supp_s19_precision_f1_violins.py" --out "${SUPP_OUT}/supp_s19_precision_f1_violins.pdf"
"${PY}" "${S}/supp_s19_spearman_heatmaps.py"   --out "${SUPP_OUT}/supp_s19_spearman_heatmaps.pdf"

echo "[Supp] Rendering S20 & S21 (multi-dataset marker recovery & retrieval-marker correlation)..."
"${PY}" "${S}/supp_s20_marker_recovery_bars.py"     --out "${SUPP_OUT}/supp_s20_marker_recovery_4datasets.pdf"
"${PY}" "${S}/supp_s21_accuracy_marker_scatter.py"  --out "${SUPP_OUT}/supp_s21_accuracy_marker_correlation.pdf"

echo "[Supp] Rendering S23, S27, S28, S29 & Extended R19 (novel-cell sensitivity, adaptive thresholds & 3-dataset extension)..."
"${PY}" "${S}/supp_s23_novel_topk_auroc.py"         --out "${SUPP_OUT}/supp_s23_novel_topk_auroc.pdf"
"${PY}" "${S}/supp_s27_novel_fixed_ratios.py"       --out "${SUPP_OUT}/supp_s27_novel_fixed_ratios.pdf"
"${PY}" "${S}/supp_s28_adaptive_examples.py"        --out "${SUPP_OUT}/supp_s28_adaptive_examples.pdf"
"${PY}" "${S}/supp_s29_adaptive_delta.py"           --out "${SUPP_OUT}/supp_s29_adaptive_delta.pdf"
"${PY}" "${S}/supp_r19_novel_extension.py"          --out "${SUPP_OUT}/supp_r19_novel_extension_3ds.pdf"

echo "[Supp] Rendering S30 & S31 (5-metric abundance correlation & FM vs. TM tertiles)..."
"${PY}" "${S}/supp_s30_abundance_corr.py"     --out "${SUPP_OUT}/supp_s30_abundance_5metrics_corr.pdf"
"${PY}" "${S}/supp_s31_abundance_tertiles.py" --out "${SUPP_OUT}/supp_s31_abundance_5metrics_tertiles.pdf"

echo "[Supp] Rendering S32 & S33 (PBMC-Ding 9-protocol effect sizes & 5-metric heatmap)..."
"${PY}" "${S}/supp_s32_protocol_effect_sizes.py" --out "${SUPP_OUT}/supp_s32_protocol_effect_sizes.pdf"
"${PY}" "${S}/supp_s33_protocol_5metrics.py"     --out "${SUPP_OUT}/supp_s33_protocol_5metrics.pdf"

echo "[Supp] Rendering S39 & S40 (in-house AD scRNA-seq & ST full metrics)..."
"${PY}" "${S}/supp_s39_inhouse_sc_metrics.py" --out "${SUPP_OUT}/supp_s39_inhouse_sc_metrics.pdf"
"${PY}" "${S}/supp_s40_inhouse_st_metrics.py" --out "${SUPP_OUT}/supp_s40_inhouse_st_metrics.pdf"

echo "[Supp] Rendering R2 Supplementary Figures (End-to-End, MERFISH, Fig R5, Figs R6-R8)..."
"${PY}" "${S}/supp_r2_end2end_annotation.py"  --out "${SUPP_OUT}/supp_r2_end2end_annotation.pdf"
"${PY}" "${S}/supp_r2_merfish_control.py"     --out "${SUPP_OUT}/supp_r2_merfish_295_control.pdf"
"${PY}" "${REPO_ROOT}/r2_benchmarks/figures/figr5_minor4_diversity.py" --out "${SUPP_OUT}/figr5_minor4_diversity.pdf"
"${PY}" "${S}/supp_r2_figr6_human_45slices.py" --out "${SUPP_OUT}/supp_r2_figr6_human_45slices.pdf"
"${PY}" "${S}/supp_r2_figr7_mouse_5xfad.py"    --out "${SUPP_OUT}/supp_r2_figr7_mouse_5xfad.pdf"
"${PY}" "${S}/supp_r2_figr8_visium_spg_ihc.py" --out "${SUPP_OUT}/supp_r2_figr8_visium_spg_ihc.pdf"

echo "[Supp] Done -> ${SUPP_OUT}/"
