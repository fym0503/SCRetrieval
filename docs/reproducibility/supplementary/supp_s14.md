# Supplementary Figure S14: Downstream Classifier Robustness (R2 Post-Fix)

Comparison of FAISS Top-50 Vote, Multinomial Logistic Regression (L-BFGS, $C=1.0$), single-hidden-layer MLP (128 ReLU units, Adam $\text{lr}=10^{-3}$, $\alpha=10^{-4}$, batch size 256, 10% validation early stopping), and Nearest-Class-Prototype across PBMC-Ding, Arterial-Aorta (R2 post-fix), and Cerebellum-dev (R2 post-fix, unified mouse-query $\to$ human-reference direction across all 11 embedding models, matching Main Figure 2 and `supp_s01_s03`). All downstream classifiers are trained on each method's fixed pretrained/reference embeddings without fine-tuning the foundation models.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s14_downstream_classifiers.png
:alt: Supplementary Figure 14: Downstream Classifier Robustness (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 14: Downstream Classifier Robustness (R2 Post-Fix)
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s14_classifiers.py \
    --out results/figures/supp/supp_s14_downstream_classifiers.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Train & evaluate FAISS Top-50 Vote, Multinomial Logistic, single-hidden-layer MLP(128), and Cosine Prototype
# directly from raw .h5ad annotations and L2-normalized model embeddings:
python scripts/aggregation/aggregate_supp_s14_classifiers.py \
    --data-dir ./data \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s14_classifiers_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s14_classifiers_postfix.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s14_classifiers.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s14_classifiers.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_s14_classifiers.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s14_classifiers.py
:language: python
:linenos:
```
:::
