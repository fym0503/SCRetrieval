# R2 Supplementary Figure (Fig R4): MERFISH 295-Gene Panel Decomposition

Controlled decomposition separating targeted 291-gene panel truncation from scRNA-to-MERFISH cross-modality shift across retrieval models.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_merfish_295_control.png
:alt: R2 Fig R4: Targeted 295-Gene Panel vs. Cross-Modality Shift
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R4: Targeted 295-Gene Panel vs. Cross-Modality Shift
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_r2_merfish_control.py --out results/figures/supp/supp_r2_merfish_295_control.pdf
```

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_merfish_295_control.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_merfish_295_control.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_r2_merfish_control.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_merfish_control.py
:language: python
:linenos:
```
:::
