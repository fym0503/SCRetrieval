# R2 Supplementary Figure (Fig R1): End-to-End Annotation Across 5 Regimes

Head-to-head comparison of CellTypist, scANVI, scANVI+scArches, fine-tuned FMs, and frozen retrieval FMs across Pancreas, PBMC-2026, Cerebellum-dev, Arterial-Aorta, and the 500k 6-Organ Atlas.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_end2end_annotation.png
:alt: R2 Fig R1: End-to-End Label Transfer vs. Retrieval Benchmarks
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R1: End-to-End Label Transfer vs. Retrieval Benchmarks
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_r2_end2end_annotation.py --out results/figures/supp/supp_r2_end2end_annotation.pdf
```

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_end2end_5regimes.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_end2end_5regimes.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_r2_end2end_annotation.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_end2end_annotation.py
:language: python
:linenos:
```
:::
