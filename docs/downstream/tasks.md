# Downstream Biological Tasks

Beyond cell-type retrieval accuracy, diversity, and fairness, SCRetrieval evaluates two downstream biological applications in `downstream_analysis/` plus FAISS hyperparameter ablation.

Required upstream intermediate files can be downloaded from the [Downstream Outputs Google Drive](https://drive.google.com/drive/folders/10vaR2C0SKWZztVkGlQPF5MqEEpWwBmSq?usp=drive_link) and placed under `downstream_output/`.

---

## 1. Novel Cell State Identification

Location: `downstream_analysis/novel_celltype_detection/`

Query cells belonging to cell states absent from the reference atlas exhibit systematically lower Top-1 cosine similarity scores to their nearest reference neighbors.

### Adaptive Local-Window Thresholding (`adaptive_threshold.py`)

Given sorted Top-1 similarity scores $s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(n)}$, `adaptive_threshold.py` identifies the split index $k^*$ maximizing the drop in mean similarity between adjacent windows of width $w$:

$$
D(k) = \frac{1}{w}\sum_{j=k-w+1}^{k} s_{(j)} - \frac{1}{w}\sum_{j=k+1}^{k+w} s_{(j)}, \qquad w \le k \le n - w
$$

Cells with $s_i < \tau = \frac{1}{2}\left(s_{(k^*)} + s_{(k^*+1)}\right)$ are flagged as candidate novel cell states.

#### Configurable Rare-Population Sensitivity (Down to 0.1%)

By default, `window_fraction = 0.05` (5% of query cells) matches the main benchmark experiments. For **ultra-rare novel populations** (e.g., 0.1%–0.5% prevalence such as pulmonary ionocytes), users can lower `--window_fraction` or pass an explicit `--window_size`:

```bash
# Detect ultra-rare (~0.1%) novel states
python downstream_analysis/novel_celltype_detection/adaptive_threshold.py \
  --input_csv path/to/query_scores.csv \
  --score_col top1_similarity \
  --window_fraction 0.001 \
  --min_window 5 \
  --output_csv predicted_novel.csv
```

To run the controlled sensitivity simulation across true prevalences $\{0.1\%, 0.5\%, 1\%, 5\%\}$ and window fractions $\{0.1\%, 0.5\%, 1\%, 5\%\}$:

```bash
python r2_benchmarks/run_window_sensitivity.py
```

### Full Quantitative Benchmark & Statistical Testing

Benchmarked across **PBMC**, **Pancreas**, **Ionocyte**, and **COVID**:

```bash
cd downstream_analysis/novel_celltype_detection

# Precision / Recall / F1 across similarity cutoffs (e.g., COVID)
bash Panel_quantitative_benchmark/COVID/run_precision_score.sh

# AUROC summary
python Panel_quantitative_benchmark/COVID/submit.py

# Wilcoxon rank-sum statistical heatmaps
python Panel_statistical_testing/performance_test_heatmap_pancreas.py
python Panel_statistical_testing/performance_test_heatmap_pbmc.py
```

---

## 2. Biomarker & DEG Discovery

Location: `downstream_analysis/deg_detection/`

Evaluates how accurately retrieved reference neighborhoods preserve cell-type marker genes and differentially expressed genes (DEGs) across two complementary criteria:

1. **Cross-Method Consistency (`Panel_benchmark_marker_consistency/`)**: Computes pairwise Jaccard Similarity Scores (JSS) across methods for both DEGs and canonical marker genes.
2. **Ground-Truth Detection Accuracy (`Panel_benchmark_marker_detection_accuracy/`)**: Quantifies precision, recall, and statistical significance against ground-truth marker sets.

```bash
cd downstream_analysis/deg_detection

# Consistency (JSS) heatmaps
bash Panel_benchmark_marker_consistency/run_all.sh

# Ground-truth detection precision & recall
bash Panel_benchmark_marker_detection_accuracy/run_all.sh
```

---

## 3. FAISS Hyperparameter Ablation

Location: `downstream_analysis/ablation_study/`

Evaluates retrieval accuracy and runtime trade-offs across FAISS IVF `n_centroids` (`nlist`) and `n_probe` settings on `SCimilarity`:

```bash
cd downstream_analysis/ablation_study
python ablation_study.py
```
