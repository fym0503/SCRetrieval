# Retrieval Engine & 21 Official Metrics

All retrieval and quantitative metrics in SCRetrieval are implemented in a **single numerical source of truth**:

- **Retrieval engine**: [`retrieval/faiss_retrieval.py`](https://github.com/fym0503/SCRetrieval/blob/main/retrieval/faiss_retrieval.py)
- **Metric engine**: [`quantitative_metrics/metrics.py`](https://github.com/fym0503/SCRetrieval/blob/main/quantitative_metrics/metrics.py)

---

## 1. FAISS IVF-Flat Cosine Retrieval Engine

For all vector-embedding methods (all 7 FMs + PCA, scVI, LDVAE, CellBlast), `retrieval/faiss_retrieval.py` constructs an inverted-file cosine similarity index over L2-normalized float32 embeddings:

| Parameter | Official Value | Notes |
|---|---|---|
| Embedding dtype | `float32` (C-contiguous) | L2-normalized in-place via `faiss.normalize_L2` |
| Coarse quantizer | `faiss.IndexFlatL2(D)` (`--faiss_search L2`) | Or `IndexFlatIP(D)` for `--faiss_search cosine` |
| IVF index | `faiss.IndexIVFFlat(quantizer, D, nlist, faiss.METRIC_INNER_PRODUCT)` | Inner product on L2-normalized vectors = cosine similarity |
| `nlist` | `32` (`min(32, max(1, n_ref // 39))` if $n_{\text{ref}} < 1248$) | Guards against small reference pools |
| `nprobe` | `4` (`min(4, nlist)`) | Probes 4 Voronoi cells per query |
| Clustering seed | Default FAISS seed (`1234`) | Preserved for exact parity with published benchmark tables |
| Evaluation cutoff $K$ | `50` | Ranked lists of length $K=50$ (or $K=100$ exported by `CellFishing.jl`, truncated to top 50) |

---

## 2. Complete Eligible Reference Pool Requirement

Every corrected reference-normalized metric (**nDCG@K**, **Normalized Entropy@K**, and **$\alpha$-NDCG@K**) requires the **complete eligible reference pool** for that exact split, direction, and tissue (`reference_obs.csv`, one row per eligible reference cell, preserving duplicate cell-type/batch labels).

`retrieval/main.py` and `model_inference/cellfishing/export_retrieval_csv.py` automatically emit `reference_obs.csv` alongside `index.csv` and ranked annotation CSVs. Missing reference metadata or retrieved counts exceeding the reference pool raise an explicit `ValueError`.

---

## 3. Mathematical Definitions of the 21 Official Metrics ($K=50$, $\alpha=0.5$)

For query cell $i \in \{1, \dots, N\}$ with true cell type $y_i$, let the top-$K$ retrieved cells have cell types $(\hat{y}_{i,1}, \dots, \hat{y}_{i,K})$ and batch labels $(\hat{b}_{i,1}, \dots, \hat{b}_{i,K})$. Define binary relevance $r_{i,k} = \mathbb{I}(\hat{y}_{i,k} = y_i)$.

### Pillar 1: Retrieval Accuracy (5 Metrics + Composite)

1. **Top-$K$ Vote Accuracy (`VoteAcc@K`)**:
   $$\text{VoteAcc}_i@K = \mathbb{I}\!\left(\operatorname{mode}(\hat{y}_{i,1:K}) = y_i\right)$$
2. **Top-$K$ Average Accuracy (`AvgAcc@K`)**:
   $$\text{AvgAcc}_i@K = \frac{1}{K}\sum_{k=1}^{K} r_{i,k}$$
3. **Mean Average Precision (`MAP@K`)**:
   $$\text{AP}_i@K = \begin{cases} \dfrac{1}{\sum_{k=1}^{K} r_{i,k}} \sum_{k=1}^{K} r_{i,k}\left(\dfrac{1}{k}\sum_{j=1}^{k} r_{i,j}\right), & \sum_{k=1}^{K} r_{i,k} > 0 \\ 0, & \text{otherwise} \end{cases}$$
4. **Reference-Pool Normalized Discounted Cumulative Gain (`nDCG@K`)**:
   Let $R_i = \sum_{u \in \mathcal{R}} \mathbb{I}(y_u = y_i)$ be the number of matching cells in the **complete eligible reference pool** $\mathcal{R}$. If $R_i = 0$, $\text{nDCG}_i@K = \text{NaN}$ (excluded from the mean and reported via `nDCG_valid_fraction`):
   $$\text{nDCG}_i@K = \frac{\sum_{k=1}^{K} \dfrac{r_{i,k}}{\log_2(k+1)}}{\sum_{k=1}^{\min(K,\, R_i)} \dfrac{1}{\log_2(k+1)}}$$
5. **Mean Reciprocal Rank (`MRR@K`)**:
   $$\text{RR}_i@K = \begin{cases} \dfrac{1}{\min\{k \le K : r_{i,k}=1\}}, & \exists\, k \le K : r_{i,k}=1 \\ 0, & \text{otherwise} \end{cases}$$

**Composite Retrieval Accuracy** is the unweighted mean of the 5 query-averaged accuracy metrics:
$$\text{Accuracy Composite} = \frac{1}{5}\left(\text{VoteAcc} + \text{AvgAcc} + \text{MAP} + \text{nDCG} + \text{MRR}\right)$$

---

### Pillar 2: Retrieval Diversity (2 Metrics + Composite)

6. **Normalized Batch Entropy (`Entropy@K`)**:
   Let $B = |\{b_u : u \in \mathcal{R}\}|$ be the number of distinct batches in the **complete eligible reference pool**, and $p_{i,b} = \frac{1}{K}\sum_{k=1}^{K}\mathbb{I}(\hat{b}_{i,k} = b)$:
   $$\text{NormEntropy}_i@K = \begin{cases} \dfrac{-\sum_{b} p_{i,b}\log_2(p_{i,b})}{\log_2(B)}, & B > 1 \\ 0, & B \le 1 \end{cases}$$
   *Note:* Normalized Entropy measures batch dispersion across **all** retrieved cells regardless of cell-type correctness.

7. **Reference-Normalized $\alpha$-NDCG (`α-NDCG@K`, $\alpha = 0.5$)**:
   Rewards retrieving **correct** cells across diverse batches while penalizing repeated draws from the same batch. Incorrect cells ($r_{i,k}=0$) occupy rank positions but **never** consume batch novelty:
   $$\alpha\text{-DCG}_i@K = \sum_{k=1}^{K} \frac{r_{i,k}\,(1-\alpha)^{n_{i,\hat{b}_{i,k}}(k-1)}}{\log_2(k+1)}, \qquad n_{i,b}(k-1) = \sum_{j=1}^{k-1} r_{i,j}\,\mathbb{I}(\hat{b}_{i,j} = b)$$
   The denominator $\alpha\text{-IDCG}_i@K$ is constructed greedily from the complete eligible reference pool inventory $\{R_{i,b}\}_b$ of matching cells in each batch (selecting at each rank the available batch with the fewest previously selected cells, which is globally optimal for binary single-batch relevance). At $\alpha = 0$, $\alpha$-NDCG reduces identically to binary `nDCG@K`.

**Composite Diversity vs. Standalone $\alpha$-NDCG@50:**
$$\text{Diversity Composite} = \frac{1}{2}\left(\overline{\text{NormEntropy}} + \overline{\alpha\text{-NDCG}}\right)$$
Because Normalized Entropy is unconditioned on cell-type correctness (a noisy method returning random batches can score high entropy), SCRetrieval always reports **standalone $\alpha$-NDCG@50** alongside the Composite Diversity score.

---

### Pillar 3: Retrieval Fairness (14 Gini Indices → Composite Fairness)

For each of the **7 per-query metrics** $m \in \{\text{VoteAcc}, \text{AvgAcc}, \text{MAP}, \text{nDCG}, \text{MRR}, \text{NormEntropy}, \alpha\text{-NDCG}\}$, `metrics.py` computes two inequality measures:

8–14. **Query-level Gini index** $G_{\text{query}}(m)$ over all finite query scores $\{s_1, \dots, s_N\}$.
15–21. **Cell-type-level Gini index** $G_{\text{CT}}(m)$ over the per-cell-type mean scores $\{\bar{s}_c\}_{c \in \mathcal{C}}$.

For non-negative sorted scores $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$ with $\sum x > 0$:
$$G(x) = \frac{2 \sum_{i=0}^{n-1}\left(i\,x_{(i)} - \sum_{j=0}^{i-1} x_{(j)}\right)}{2\,n\sum_{i=0}^{n-1} x_{(i)}}$$

**Composite Retrieval Fairness** summarizes equity across all 14 Gini coefficients:
$$\text{Retrieval Fairness} = 1 - \frac{1}{14}\sum_{m=1}^{7}\left(G_{\text{query}}(m) + G_{\text{CT}}(m)\right)$$

---

## 4. Python API Example (`quantitative_metrics/metrics.py`)

```python
import sys
sys.path.insert(0, "quantitative_metrics")
from metrics import (
    load_reference_metadata,
    compute_cell_type_matching_metrics,
    compute_batch_diversity_metrics,
    compute_balanced_metrics,
)

ref_ct, ref_ba = load_reference_metadata("reference_obs.csv", "cell_type", "batch")

acc = compute_cell_type_matching_metrics(
    qry_ct, ret_ct, k=50, reference_labels=ref_ct
)
div = compute_batch_diversity_metrics(
    qry_ct, ret_ct, ret_ba, alpha=0.5, k=50,
    reference_labels=ref_ct, reference_batches=ref_ba,
)
fair = compute_balanced_metrics(
    qry_ct, ret_ct, k=50, reference_labels=ref_ct
)
```
