# SCRetrieval Documentation

```{image} _static/scretrieval.png
:alt: SCRetrieval Banner
:align: center
:width: 92%
```

**SCRetrieval** is a systematic, reproducible benchmarking framework evaluating **Traditional Methods (TMs)** and **Foundation Models (FMs)** for single-cell and spatial transcriptomics data search and retrieval.

Across **12 algorithms** (7 foundation models and 5 traditional methods), **8 core cross-platform, cross-species, and cross-technology retrieval datasets**, a **1,035,180-cell Focused Alzheimer's Disease (AD) Atlas** validated across **135 public spatial transcriptomics sections** (including physical anti-A$\beta$ and anti-pTau immunofluorescence), a **500,000-cell multi-organ zero-leakage annotation benchmark** (6 unseen 2026 cohorts), and **21 official retrieval metrics** covering accuracy, batch diversity, and fairness, SCRetrieval establishes a unified reference standard for cell search.

---

## Explore the Documentation

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 🚀 Quickstart & 3-Step Pipeline
:link: getting_started/quickstart
:link-type: doc
Run one-command reproduction via `reproduce_benchmark.py`, execute step-by-step retrieval and evaluation, and verify the repo with the `unittest` suite.
:::

:::{grid-item-card} 📊 Benchmark Reproduction & Parity
:link: reproducibility/end_to_end
:link-type: doc
Reproduce published results with exact FAISS IVF-Flat parity (`median |ΔAcc| = 0.0000`, `max |ΔAcc| ≤ 0.0005`) and inspect precomputed vs. post-fix runs.
:::

:::{grid-item-card} 🖼️ Figure-by-Figure Reproducibility Hub
:link: reproducibility/figures
:link-type: doc
Master mapping from Main Figures 1–6, Supplementary Figures, and Revision Figures R1–R8 & S1–S4 to their exact data inputs, scripts, and environment variables.
:::

:::{grid-item-card} 🔬 Revision Validations (`r2_benchmarks/`)
:link: reproducibility/r2_validations
:link-type: doc
5-regime end-to-end annotation (including 500k Tabula Sapiens → 6×2026), Major #2 TM fixes, MERFISH 291-gene decomposition, and 135-section public AD validation.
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
:maxdepth: 2
:caption: Reproducibility

reproducibility/end_to_end
reproducibility/figures
reproducibility/r2_validations
```

```{toctree}
:maxdepth: 2
:caption: Downstream & Reference

downstream/tasks
cli_reference
```
