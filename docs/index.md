# SCRetrieval Documentation

```{image} _static/scretrieval.png
:alt: SCRetrieval Banner
:align: center
:width: 92%
```

**SCRetrieval** is a reproducible benchmarking framework evaluating **Traditional Methods (TMs)** and **Foundation Models (FMs)** for single-cell and spatial transcriptomics search and retrieval.

Across **12 algorithms** (7 foundation models and 5 traditional methods), **8 core cross-platform, cross-species, and cross-technology retrieval datasets**, a **1,035,180-cell Focused Alzheimer's Disease (AD) Atlas** validated across **135 public spatial transcriptomics sections** (including physical anti-A$\beta$ and anti-pTau immunofluorescence), a **500,000-cell multi-organ zero-leakage annotation benchmark**, and **21 official retrieval metrics** covering accuracy, batch diversity, and fairness, SCRetrieval provides an end-to-end reference standard for cell search.

---

## Explore the Documentation

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 🚀 Quickstart & 3-Step Pipeline
:link: getting_started/quickstart
:link-type: doc
Install the lightweight evaluation environment, run all 42 self-tests, and execute end-to-end retrieval and evaluation.
:::

:::{grid-item-card} ⚙️ End-to-End Reproduction Guide
:link: reproducibility/end_to_end
:link-type: doc
Choose either the 30-second Fast Track from bundled CSVs or the complete from-scratch pipeline from raw `.h5ad` datasets.
:::

:::{grid-item-card} 📊 Figure Gallery & Per-Subpanel Results
:link: reproducibility/figures
:link-type: doc
Browse every manuscript figure and subpanel with live rendered outputs, source data previews, and standalone pure-Python scripts.
:::

:::{grid-item-card} 🔬 Extended Validations
:link: reproducibility/r2_validations
:link-type: doc
Executable workflows for the 500k multi-organ annotation benchmark, MERFISH 291-gene control, and 135-section AD spatial validation.
:::

::::

---

## Benchmark at a Glance

| Benchmark Pillar | Scope | Key Highlights |
|---|---|---|
| **Core Retrieval Benchmark** | 12 methods × 8 datasets | Multi-Platform (`PBMC-Ding`, `Pancreas`), Multi-Species (`Tabula`, `Cerebellum-dev`, `Muscle-Aging`), Multi-Technology (`Arterial-Aorta`, `Arterial-RCA`, `Limb-Embryo`) |
| **Official Metric Suite** | 21 metrics (`metrics.py`) | 5 Accuracy metrics (incl. reference-pool nDCG@50), Normalized Entropy@50 + $\alpha$-NDCG@50 Diversity, 14-Gini Retrieval Fairness, Exact Eligible-Pool Random Baseline |
| **End-to-End Annotation** | 11 workflows × 5 regimes | Benchmarked against `CellTypist`, `scANVI`, `scANVI + scArches`, and fine-tuned FMs, up to 500k Tabula Sapiens → 6 unseen 2026 cohorts |
| **AD Spatial Validation** | 135 public Visium sections | 6 Human MTG (`GSE220442`) + 39 Human PFC (`GSE233208`) + 80 Mouse 5xFAD (`GSE233208`) + 10 Human ITC Visium-SPG AD with physical A$\beta$/pTau IF |
| **Downstream Tasks** | 2 biological applications | Novel Cell State Identification (`Ionocyte`, `COVID`, adaptive window down to 0.1%) and Biomarker / DEG Discovery |

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting_started/installation
getting_started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: Benchmark Design

benchmark/datasets
benchmark/methods
benchmark/metrics
```

```{toctree}
:maxdepth: 3
:caption: Reproducibility

reproducibility/end_to_end
reproducibility/figures
reproducibility/figure2/index
reproducibility/figure3/index
reproducibility/figure4/index
reproducibility/figure5/index
reproducibility/figure6/index
reproducibility/supplementary/index
reproducibility/r2_validations
```

```{toctree}
:maxdepth: 2
:caption: Downstream & Reference

downstream/tasks
cli_reference
```
