# Pure-Python Per-Subpanel Figure Suite (`scripts/figures/`)

Every quantitative subpanel in Main Figures 2–6—including all panels originally styled in GraphPad Prism—now has its own standalone, deterministic pure-Python (`matplotlib`) script organized by figure and subpanel (`fig2/`, `fig3/`, `fig4/`, `fig5/`, `fig6/`) and backed by verified intermediate source data under `results/source_data/`.

## Instant Reproduction (22 Bundled Main-Figure Subpanels + Response Fig. R5)

Run directly from the repository root with zero external downloads:

```bash
# Reproduce all 22 bundled main-figure quantitative subpanels in ~25 seconds
bash scripts/figures/run_all_bundled_figures.sh

# Reproduce Revision Response Figure R5 (8-dataset composite diversity vs alpha-NDCG@50)
python r2_benchmarks/figures/figr5_minor4_diversity.py
```

## Subpanel Directory Layout

| Figure | Subpanel Scripts | Bundled Source Data (`results/source_data/`) |
|---|---|---|
| **Figure 2** | `fig2/fig2a_dataset_bars.py`, `fig2/fig2b_overall_boxplots.py` | `fig2/fig2_benchmark_8ds_12methods.csv` |
| **Figure 3** | `fig3/fig3b_top100_recall.py`, `fig3/fig3c_critical_difference.py`, `fig3/fig3d_consistency_heatmap.py`, `fig3/fig3e_deg_proportions.py` | `fig3/fig3bc_top100_recall.csv`, `fig3/fig3d_{deg,marker}_overlap.csv` (`3e` reads PBMC DEG `frequency/*.csv`) |
| **Figure 4** | `fig4/fig4c_auroc_benchmarks.py`, `fig4/fig4d_wilcoxon_heatmap.py` | `fig4/fig4c_{PBMC,COVID,Pancreas,Ionocyte}_auroc.csv`, `fig4/fig4d_{PBMC,Pancreas}_{p_raw,symbols}_matrix.csv` |
| **Figure 5** | `fig5/fig5a_abundance_corr.py`, `fig5/fig5b_abundance_tertiles.py`, `fig5/fig5c_protocol_variance.py`, `fig5/fig5d_sciplex_umap.py`, `fig5/fig5f_compress_adapt_acc.py`, `fig5/fig5g_compress_adapt_div.py`, `fig5/fig5h_compress_adapt_fair.py`, `fig5/fig5i_finetune_acc_3d.py`, `fig5/fig5j_finetune_div_3d.py`, `fig5/fig5k_finetune_fair_3d.py` | `fig5/fig5a_abundance_{map,ndcg}_corr.csv`, `fig5/fig5b_abundance_tertiles_{map,ndcg}.csv`, `fig5/fig5c_protocol_variance.csv`, `fig5/fig5{f,g,h}_compress_adapt_*.csv`, `fig5/fig5{i,j,k}_scgpt_finetune_*.csv` (`5d` reads Zenodo sci-Plex3 `.h5ad`/`.npy`) |
| **Figure 6** | `fig6/fig6b_inhouse_accuracy.py`, `fig6/fig6c_100m_neuron_dist.py`, `fig6/fig6e_embedding_time.py`, `fig6/fig6f_faiss_100m_time.py`, `fig6/fig6g_spatial_sim_1m.py`, `fig6/fig6h_novel_volcano.py`, `fig6/fig6i_novel_pathways.py`, `fig6/fig6j_spatial_sim_100m.py` | `fig6/fig6b_inhouse_{sc,st}_acc.csv`, `fig6/fig6c_100m_neuron_{sc,st}.csv`, `fig6/fig6e_embedding_time_scale.csv`, `fig6/fig6f_faiss_build_search_time.csv`, `fig6/fig6h_novel_group_deg.csv`, `fig6/fig6i_hypergeometric_scimilarity.csv` (`6g` & `6j` read Zenodo AD spatial `.h5ad`/`.npy` or `--coords-csv`) |

See `docs/reproducibility/figures.md` (and the Read the Docs site) for the complete subpanel-by-subpanel documentation covering Main Figures 1–6, Supplementary Figures 1–57, and Revision Response Figures R1–R10 & S1–S4.
