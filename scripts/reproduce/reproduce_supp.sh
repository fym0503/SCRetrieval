#!/usr/bin/env bash
# End-to-end reproduction script for all R2-updated & R2-new Supplementary Figures.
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

echo "[Supp] Rendering S1, S2, S3 (all 21 metrics across 8 benchmarks, R2 post-fix)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s01_s02_s03_all_metrics.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S4 (5-metric Spearman correlations across 8 benchmarks)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s04_metric_correlations.py" --out "${SUPP_OUT}/supp_s04_metric_correlations.pdf"

echo "[Supp] Rendering S5 & S6 (correctness vs. batch diversity across 8 benchmarks)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s05_s06_correctness_diversity.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S11, S12, S13 (K-sensitivity on PBMC, Arterial-Aorta, Cerebellum-dev)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s11_s12_s13_k_sensitivity.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S14 (downstream classifier robustness on PBMC, Aorta, Cerebellum)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s14_classifiers.py" --out "${SUPP_OUT}/supp_s14_downstream_classifiers.pdf"

echo "[Supp] Rendering S15 (limited query size & cell-type diversity: Fixed Top50 vs. Leiden)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s15_limited_query.py" --out "${SUPP_OUT}/supp_s15_limited_query.pdf"

echo "[Supp] Rendering S16 (adaptive local-window neighborhoods for rare Pancreas markers)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s16_adaptive_rare.py" --out "${SUPP_OUT}/supp_s16_adaptive_rare.pdf"

echo "[Supp] Rendering S17 (fixed vs. adaptive neighborhoods for 6 common Pancreas cell types)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s17_fixed_adaptive_common.py" --out "${SUPP_OUT}/supp_s17_fixed_adaptive_common.pdf"

echo "[Supp] Rendering S18 & S19 (PBMC Top-K=100..300 marker Recall, Precision, F1 & Spearman)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s18_s19_pbmc_topk_metrics.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S20 & S21 (multi-dataset marker recovery & retrieval-marker correlation)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s20_s21_marker_recovery.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S30 & S31 (5-metric cell-type abundance correlation & FM vs. TM tertiles)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s30_s31_rarity_5metrics.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S32 & S33 (PBMC-Ding 9-protocol effect sizes & 5-metric heatmap)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s32_s33_protocol_5metrics.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering S39 & S40 (in-house AD scRNA-seq & ST full metrics)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_s39_s40_inhouse_ad_metrics.py" --out-dir "${SUPP_OUT}"

echo "[Supp] Rendering R2 new Supplementary Figures (End-to-End, MERFISH Control, AD Public Validation, Fig R5)..."
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_r2_end2end_annotation.py" --out "${SUPP_OUT}/supp_r2_end2end_annotation.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_r2_merfish_control.py" --out "${SUPP_OUT}/supp_r2_merfish_295_control.pdf"
"${PY}" "${REPO_ROOT}/scripts/figures/supp/supp_r2_ad_public_validation.py" --out "${SUPP_OUT}/supp_r2_ad_public_validation.pdf"
"${PY}" "${REPO_ROOT}/r2_benchmarks/figures/figr5_minor4_diversity.py" --out "${SUPP_OUT}/figr5_minor4_diversity.pdf"

echo "[Supp] Done -> ${SUPP_OUT}/"
