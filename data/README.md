# 🧬 SCRetrieval Datasets & Precomputed Embeddings

## Included Datasets

```text
├─ PBMC-Ding
├─ Pancreas
├─ Cerebellum-dev
├─ Muscle-Aging
├─ Tabula
├─ Arterial-Aortia
├─ Arterial-RCA
├─ Limb-Embryo
├─ Ionocyte
└─ COVID
```

For cross-species datasets (`Tabula`, `Cerebellum-dev`, `Muscle-Aging`), mouse-to-human orthologous gene mappings extracted from the [Mouse Genome Informatics (MGI) database](https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt) (`HOM_MouseHumanSequence.rpt`) are provided.

| Dataset | Setting | Query Cells | Reference Pool | Exact Random Baseline |
|---|---|---|---|---|
| **PBMC-Ding** | Multi-Platform (9 LOPO splits) | 31,021 | Leave-one-platform-out | 0.2027 |
| **Pancreas** | Multi-Platform (4 LOPO splits) | 6,321 | Leave-one-platform-out | 0.2046 |
| **Tabula** | Multi-Species (10 tissues × 5 splits) | 107,071 | Cross-species per-tissue | 0.3498 |
| **Cerebellum-dev** | Multi-Species (Mouse → Human) | 115,190 | 179,173 | 0.1524 |
| **Muscle-Aging** | Multi-Species (Mouse → Human) | 78,801 | 155,429 | 0.0493 |
| **Arterial-Aorta** | Multi-Technology (Slide-seq → scRNA) | 6,142 | 57,999 | 0.2414 |
| **Arterial-RCA** | Multi-Technology (Slide-seq → scRNA) | 12,744 | 13,717 | 0.1860 |
| **Limb-Embryo** | Multi-Technology (Visium → scRNA) | 14,986 | 77,678 | 0.1101 |
| **Ionocyte** | Novel Cell Discovery (Lung/Bronchus) | 92,939 | Leave-one-type-out | — |
| **COVID** | Novel Cell Discovery (Blood) | 38,686 | Healthy vs. COVID | — |
| **AD-Atlas** | Disease Application (Human Brain) | — | 1,035,180 (Focused) / 1,329,019 (Full) | — |

### Dataset Descriptions

- **PBMC-Ding**: Multi-platform human blood dataset with 31,021 adult cells across 9 sequencing protocols, evaluated via leave-one-platform-out (LOPO) splits.
- **Pancreas**: Multi-platform human pancreas dataset with 6,321 adult cells across 4 protocols (`celseq`, `celseq2`, `fluidigmc1`, `smartseq2`), evaluated via LOPO splits.
- **Cerebellum-dev**: Cross-species (human/mouse) developmental cerebellum dataset with 294,363 cells (179,173 human reference + 115,190 mouse query) profiled by 10x Genomics.
- **Muscle-Aging**: Cross-species (human/mouse) skeletal muscle aging dataset with 234,230 cells (155,429 human reference + 78,801 mouse query) profiled by 10x Genomics.
- **Tabula**: Multi-organ cross-species (human/mouse) dataset with 107,071 adult cells across 10 shared tissues, evaluated across 5 random splits per tissue.
- **Arterial-Aorta**: Multi-technology human aorta dataset with 64,141 cells (57,999 scRNA-seq reference + 6,142 Slide-seq query).
- **Arterial-RCA**: Multi-technology human right coronary artery dataset with 26,461 cells (13,717 scRNA-seq reference + 12,744 Slide-seq query).
- **Limb-Embryo**: Multi-technology human developmental hindlimb dataset with 92,664 cells/spots (77,678 scRNA-seq reference cells + 14,986 Visium query spots).
- **Ionocyte**: Novel cell discovery dataset from human lung/bronchus with 92,939 adult cells (10x Genomics).
- **COVID**: Novel cell discovery dataset from human blood with 38,686 adult cells (10x Genomics).
- **AD-Atlas**: Alzheimer's disease human brain reference atlas (1,035,180-cell Focused AD Atlas with 429,588 healthy `NO` cells; 1,329,019-cell full multi-cohort atlas).

---

## Precomputed Embeddings Parity & R2 Traditional-Method Bug-Fix Runs

To ensure transparent, exact reproducibility across both Round 1 (R1) unchanged pairs and Round 2 (R2) post-fix traditional-method re-evaluations:

1. **Unchanged R1/R2 Pairs (All 7 Foundation Models across all 8 datasets + unaffected Traditional Methods)**:
   - Re-running [`scripts/reproduce_benchmark.py`](../scripts/reproduce_benchmark.py) directly on the precomputed `.npy` embeddings downloaded from Google Drive reproduces the published manuscript metrics to **exact FAISS IVF-Flat parity** (`median |ΔAcc| = 0.0000`, `max |ΔAcc| ≤ 0.0005` verified across `Pancreas`, `Arterial-RCA`, and `Cerebellum-dev` using FAISS's deterministic default clustering seed `1234`).
   - Note that `.h5ad` files in cross-species/multi-tech datasets may store log-normalized floats in `.X` and raw counts in `.raw.X`; all patched inference scripts inspect `.X` and automatically fall back to `.raw.X` when raw integer counts are required.

2. **R2 Post-Fix Traditional-Method Runs (16 updated dataset × method pairs)**:
   - All 16 traditional-method pairs affected by preprocessing bugs during Round 2 (fixing gene-symbol casing mismatches, log-normalized floats passed into negative-binomial VAEs / CellFishing LSH, and unsorted SciPy CSR indices in Julia `SparseMatrixCSC`) are regenerated directly from the `.h5ad` files using the patched scripts in `model_inference/`:
     - **CellFishing.jl** (5 datasets: `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA`): run [`model_inference/cellfishing/run_cellfishing.jl`](../model_inference/cellfishing/run_cellfishing.jl) and convert TSVs via [`model_inference/cellfishing/export_retrieval_csv.py`](../model_inference/cellfishing/export_retrieval_csv.py).
     - **scVI** (5 datasets: `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA`): run [`model_inference/scvi/train_scvi_paired.py`](../model_inference/scvi/train_scvi_paired.py).
     - **LDVAE** (5 datasets: `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA`): run [`model_inference/linearscvi/train_linearscvi_paired.py`](../model_inference/linearscvi/train_linearscvi_paired.py).
     - **CellBlast** (1 dataset: `Muscle-Aging`): run [`model_inference/cellblast/embeddings_paired.py`](../model_inference/cellblast/embeddings_paired.py).
   - Once regenerated, place the resulting embeddings or `neighbors_index_100.tsv` into `data/<Dataset>/embeddings/` (or `SCRET_FIXED_TM_DIR`) and evaluate with `scripts/reproduce_benchmark.py` or `r2_benchmarks/run_cpu_fixes_major2_ad.py`.

---

## Steps to Download and Organize Data

1. Download the datasets and precomputed embeddings from Google Drive: [SCRetrieval Data Folder](https://drive.google.com/drive/folders/1BpVqwQc2uCDatsNCr-QTUDxt2oWbRt43?usp=sharing).

2. Unzip each dataset archive into `data/<Dataset>/` and its embeddings archive into `data/<Dataset>/embeddings/`:

```bash
# Example: PBMC-Ding
unzip PBMC-Ding.zip
cd PBMC-Ding
mkdir -p embeddings && cd embeddings
unzip PBMC-Ding_embeddings.zip
```
