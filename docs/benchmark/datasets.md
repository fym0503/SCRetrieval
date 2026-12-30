# Datasets & Data Organization

SCRetrieval spans **10 curated single-cell and spatial benchmark datasets** (8 core retrieval datasets + 2 novel cell-state discovery datasets), the **1,035,180-cell Focused Alzheimer's Disease (AD) Atlas**, **135 public AD Visium sections**, and a **500,000-cell multi-organ Tabula Sapiens → 6×2026 zero-leakage annotation benchmark**.

---

## Core Retrieval & Novel-Cell Datasets

| Dataset | Setting | Total Cells / Spots | Query Pool | Eligible Reference Pool | Cell-Type / Batch `obs` Columns | Exact Random Baseline |
|---|---|---:|---:|---:|---|---:|
| **PBMC-Ding** | Multi-Platform (9 LOPO splits) | 31,021 | 31,021 (1 platform held out) | Remaining 8 platforms | `CellType` / `Method` | `0.2027` |
| **Pancreas** | Multi-Platform (4 LOPO splits) | 6,321 | 6,321 (1 platform held out) | Remaining 3 platforms | `celltype` / `tech` | `0.2046` |
| **Tabula** | Multi-Species (10 tissues × 5 splits) | 107,071 | Cross-species per tissue | Cross-species per tissue | `cell_type` / `assay` | `0.3498` |
| **Cerebellum-dev** | Multi-Species (Mouse → Human) | 294,363 | 115,190 (mouse) | 179,173 (human) | `cell_type` / `assay` | `0.1524` |
| **Muscle-Aging** | Multi-Species (Mouse → Human) | 234,230 | 78,801 (mouse) | 155,429 (human) | `cell_type` / `assay` | `0.0493` |
| **Arterial-Aorta** | Multi-Technology (Slide-seq → scRNA) | 64,141 | 6,142 (Slide-seq) | 57,999 (scRNA-seq) | `cell_type` / `donor_id` (`batch`) | `0.2414` |
| **Arterial-RCA** | Multi-Technology (Slide-seq → scRNA) | 26,461 | 12,744 (Slide-seq) | 13,717 (scRNA-seq) | `cell_type` / `donor_id` (`batch`) | `0.1860` |
| **Limb-Embryo** | Multi-Technology (Visium → scRNA) | 92,664 | 14,986 (Visium spots) | 77,678 (scRNA-seq) | `cell_type` / `donor_id` (`batch`) | `0.1101` |
| **Ionocyte** | Novel Cell Discovery (Lung/Bronchus) | 92,939 | Leave-one-type-out | Remaining cell types | `cell_type` | — |
| **COVID** | Novel Cell Discovery (Blood) | 38,686 | COVID-19 query cells | Healthy blood reference | `cell_type` | — |

### Exact Eligible-Pool Random Baseline

For each split or query–reference pair, the exact random-retrieval accuracy baseline is computed from the marginal cell-type distributions of the query set ($p_q$) and the **complete eligible reference pool** ($p_r$):

$$
\text{Random Baseline} = \sum_{c \in \mathcal{C}_q \cap \mathcal{C}_r} p_q(c)\, p_r(c)
$$

For leave-one-platform-out (LOPO) datasets (`PBMC-Ding`, `Pancreas`) and multi-tissue cross-species datasets (`Tabula`), the dataset random baseline is the unweighted mean across splits/tissues, matching the exact aggregation rule of the benchmark metrics.

---

## Disease Application & Revision Validation Cohorts

| Cohort / Atlas | Scale | Assay / Modality | Usage |
|---|---|---|---|
| **Focused AD Atlas** (`AD-Atlas`) | 1,035,180 cells (429,588 healthy `NO`, 605,592 `AD`; 1,329,019 full brain atlas) | Multi-study human brain snRNA-seq | Reference atlas for AD spatial mapping & MERFISH control |
| **In-house MERFISH (`ADHC1`)** | 35,692 cells × 295 genes (+ 25,000 matched in-house snRNA-seq) | MERFISH + snRNA-seq | Main Fig. 6 & MERFISH 291-gene three-factor decomposition (Response Fig. R5) |
| **GSE220442 Human MTG** | 6 sections (3 AD vs. 3 Ctrl; 25,293 spots) | 10x Visium | Public AD spatial validation (Response Figs. R8–R9, R11) |
| **GSE233208 Human PFC** | 39 sections / 39 donors via curated Miyoshi Table S1 (10 Ctrl, 9 earlyAD, 10 AD, 10 AD-DS; 115,451 spots) | 10x Visium + Braak / Plaque + 7-CT deconv | Public AD spatial validation & Supplementary Gallery S1 |
| **GSE233208 Mouse 5xFAD** | 80 coronal sections (4/6/8/12 mo WT vs. 5xFAD; 212,249 spots) | 10x Visium (cross-species → human AD atlas) | Longitudinal AD validation & Supplementary Galleries S2–S3 |
| **Visium-SPG AD (LIBD ITC)** | 10 human ITC sections (3 Ctrl, 7 AD; 38,115 spots) | Visium-SPG + paired anti-A$\beta$ & anti-pTau IF + DAPI + cell2location | Direct physical protein-pathology validation (Response Fig. R10, S4) |
| **500k Multi-Organ Atlas** | 500,000 Tabula Sapiens ref (180 CL classes) → 6 unseen 2026 cohorts (~60k cells) | Multi-organ scRNA / snRNA / Multiome | 5-regime end-to-end annotation benchmark (Response Table R1, Fig. R1) |

---

## `.X` vs. `.raw.X` and Gene-Mapping Conventions

:::{admonition} Raw Integer Counts vs. Log-Normalized `.X`
:class: important
Several published `.h5ad` files (including CZ CELLxGENE exports and cross-species/spatial datasets) store library-size log-normalized floats in `.X` and unnormalized integer UMI counts in `.raw.X`.

- **Negative-binomial generative models (`scVI`, `LDVAE`) and `CellFishing.jl` require raw integer counts.** Passing log-normalized floats causes severe model misspecification and collapse. All patched scripts in `model_inference/` automatically inspect `.X` and fall back to `.raw.X` (preserving the exact `.var_names` subset) whenever `.X` is non-integer.
- **Cross-species orthology:** Mouse-to-human orthologous gene mappings extracted from the [Mouse Genome Informatics (MGI) database](https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt) (`HOM_MouseHumanSequence.rpt`) are supplied (`mouse_mapped_human_gene.h5ad`), and all patched paired scripts additionally perform **case-insensitive uppercase symbol alignment** (`var_names.str.upper()`) so mouse title-case symbols (`Apoe`, `Gfap`) align cleanly with human uppercase symbols (`APOE`, `GFAP`).
:::

---

## Download & Directory Layout

All benchmark datasets and precomputed embeddings are hosted on Google Drive:
[SCRetrieval Data Folder](https://drive.google.com/drive/folders/1BpVqwQc2uCDatsNCr-QTUDxt2oWbRt43?usp=sharing)

Unzip each dataset under `data/<Dataset>/` and its precomputed embeddings under `data/<Dataset>/embeddings/`:

```text
data/
├── PBMC-Ding/
│   ├── PBMC-Ding.h5ad
│   ├── split_{1..9}_query_index_method.npy
│   └── embeddings/
│       ├── embeds_{scfoundation,uce,scimilarity,cellplm,scgpt,scmulan,geneformer}.npy
│       └── {pca,scvi,linearscvi,cellblast}/method_{1..9}.npy
├── Pancreas/
│   ├── pancreas.h5ad
│   ├── split_{1..4}_query_index_method.npy
│   └── embeddings/
├── Cerebellum-dev/
│   ├── human.h5ad
│   ├── mouse.h5ad
│   ├── mouse_mapped_human_gene.h5ad
│   └── embeddings/
├── Muscle-Aging/
├── Tabula/
├── Arterial-Aortia/   # folder name preserved verbatim from Google Drive archive (Manuscript: Arterial-Aorta)
├── Arterial-RCA/
└── Limb-Embryo/
```

Downstream analysis intermediate files (DEG outputs, novel-cell similarity tables, ablation logs) are hosted in the companion [Downstream Outputs Folder](https://drive.google.com/drive/folders/10vaR2C0SKWZztVkGlQPF5MqEEpWwBmSq?usp=drive_link).
