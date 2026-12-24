# Supplementary Figure S14: Downstream Classifier Robustness (R2 Post-Fix)

Comparison of FAISS Top-50 Vote, Multinomial Logistic Regression, MLP, and Nearest-Class-Prototype across PBMC-Ding, Arterial-Aorta (R2 post-fix), and Cerebellum-dev (R2 post-fix).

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

```bash
python scripts/figures/supp/supp_s14_classifiers.py --out results/figures/supp/supp_s14_downstream_classifiers.pdf
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s14_classifiers_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s14_classifiers_postfix.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s14_classifiers.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s14_classifiers.py
:language: python
:linenos:
```
:::
