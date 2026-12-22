## Retrieval

Run the retrieval experiments for datasets and models included in the benchmark.

Please generate models' embeddings before running the retrieval scripts. You can also use the raw data and embeddings provided by us, following the setup instructions in **data** directory.

To obtain the retrieval results for all models in PBMC-Ding dataset, run:

```bash
bash PBMC-Ding_retrieval.sh
```

Different settings are applied to different datasets, we provide retrieval scripts based on the settings defined in our benchmark:

| **Setting**              | **Dataset(s)**                          |
|-------------------------------------|-----------------------------------------|
| Multiple Splits by Platforms, Multi-Platform | PBMC-Ding, Pancreas                    |
| Multiple Random Splits Evaluations, Multi-Species  | Tabula                                 |
| Multi-Species                       | Cerebellum-dev, Muscle-aging           |
| Multi-Technologies                  | Arterial-Aorta, Arterial-RCA, Limb-Embryo |
| Novel Cell Discovery           | Ionocyte, COVID                        |

#### Multiple Splits by Platform

One platform is excluded as the query dataset, while the others are used as the reference for retrieval evaluation.

#### Multiple Random Splits Evaluations

For each cross-species retrieval task, we designate one species as the query set and another as the reference set, then randomly sample to create splits, repeating this process five times for evaluation.

## Retrieval For Customized Dataset

Read the template provided in **Retrieval_Template.sh** to run retrieval on different settings, inlcuding single query setting, explicit query and reference setting and multiple datasets setting.

## Evaluation

To obtain the metrics, Retrieval Accuracy, Retrieval Diversity and Retrieval Fairness, run:

```bash
bash run_metric.sh
```

## Unified End-to-End Reproduction & Parity Check

To reproduce retrieval and all 21 official metrics (5 accuracy metrics, normalized entropy, $\alpha$-NDCG, 14 Gini fairness indices, and exact eligible-pool random baselines) in a single deterministic pass using `quantitative_metrics/metrics.py`:

```bash
python reproduce_benchmark.py --data_dir ../data --output_csv ./reproduced_benchmark.csv
```

For `CellFishing.jl` outputs (`neighbors_index_100.tsv`), export standard ranked CSVs and `reference_obs.csv` via:

```bash
python ../model_inference/cellfishing/export_retrieval_csv.py \
  --neighbors_tsv <path/to/neighbors_index_100.tsv> \
  --ref_adata <ref.h5ad> --qry_adata <qry.h5ad> \
  --obs cell_type,donor_id --output_dir <out_dir>
```
