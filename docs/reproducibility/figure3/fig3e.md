# Figure 3e: DEG Detection Proportions (Top-3 FMs vs. VAE-TMs)

Comparison of per-cell DEG detection proportions (mean ± SD) between the Top-3 Foundation Models (UCE, SCimilarity, scMuLan) and VAE-based Traditional Methods (scVI, LDVAE, CellBlast) across 8 cell-type marker genes in Cytotoxic T, NK, CD14+ monocyte, and B cells.

## Input Data Requirement

:::{admonition} External Raw Archive Required
:class: note
Requires the per-cell PBMC `predicted_deg/` archive from the Downstream Outputs Google Drive (processed via `DE_genes_plots.ipynb` into `frequency/{cell_type}.csv`).
:::

---

## How to Reproduce

```bash
python scripts/figures/fig3/fig3e_deg_proportions.py \
  --freq-dir downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/frequency \
  --out results/figures/fig3/fig3e_deg_proportions.pdf
```

---

## Upstream Input Preparation

```bash
Run downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/DE_genes_plots.ipynb on the PBMC predicted_deg archive to populate frequency/{cell_type}.csv.
```

---

## Standalone Plotting Script (`fig3e_deg_proportions.py`)

:::{dropdown} Expand full Python source code (`scripts/figures/fig3/fig3e_deg_proportions.py`)
```{literalinclude} ../../../scripts/figures/fig3/fig3e_deg_proportions.py
:language: python
:linenos:
```
:::
