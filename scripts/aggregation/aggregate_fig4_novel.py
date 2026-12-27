#!/usr/bin/env python3
"""Aggregate raw Figure 4 novel cell type detection similarity arrays into source CSVs.

Supports BOTH input formats:
  1. ``--novel-data-dir``: consolidated ``experiments.csv`` + ``<dataset>_<model>.npz``
     score archives covering all four benchmarks (PBMC, Pancreas, COVID, Ionocyte).
  2. ``--result-base-dir``: legacy ``result_base/`` per-experiment ``.npy`` folders
     (``model_seen_unseen_result``, ``novel_discovery_pancreas``, ``novel_discovery_covid``,
     ``novel_discovery_ionocyte``).

Computes Top-1 similarity AUROC per unit and experiment (inverting native CellFishing.jl
LSH distances ``1.0 / d``), runs two-sided paired Wilcoxon signed-rank tests, and writes all
10 CSVs used by ``fig4c_auroc_benchmarks.py`` and ``fig4d_wilcoxon_heatmap.py``.

Note on PBMC-Ding Fig 4c vs. Fig 4d:
  Manuscript Figure 4c displays the 6 primary PBMC-Ding immune populations
  (``FIG4C_PBMC_CELLTYPES``), while Figure 4d and S23 evaluate all 9 cell types
  (74 paired experiments). Pass ``--all-pbmc-celltypes`` to include all 9 rows in
  ``fig4c_PBMC_auroc.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

MODEL_MAP = {
    "scimilarity": "SCimilarity",
    "scgpt": "scGPT",
    "scfoundation": "scFoundation",
    "scMulan": "scMuLan",
    "scmulan": "scMuLan",
    "cellplm": "CellPLM",
    "uce": "UCE",
    "geneformer": "Geneformer",
    "scvi": "scVI",
    "cellblast": "CellBlast",
    "linearscvi": "LDVAE",
    "cellfishing": "CellFishing.jl",
    "pca": "PCA",
}

FIG4C_PBMC_CELLTYPES = [
    "CD16+ monocyte",
    "CD4+ T cell",
    "Dendritic cell",
    "Cytotoxic T cell",
    "CD14+ monocyte",
    "Plasmacytoid dendritic cell",
]
FIG4C_COVID_CELLTYPES = [
    "DC_c3-LAMP3",
    "Macro_c3-EREG",
    "Macro_c4-DNAJB1",
    "Neu_c4-RSAD2",
    "Neu_c6-FGF23",
]


def top1_auroc(seen_sim: np.ndarray, unseen_sim: np.ndarray, is_distance: bool = False) -> float:
    s1 = seen_sim[:, 0] if seen_sim.ndim == 2 else seen_sim
    u1 = unseen_sim[:, 0] if unseen_sim.ndim == 2 else unseen_sim
    s1 = np.asarray(s1, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    if is_distance:
        s1 = 1.0 / np.maximum(s1, 1e-12)
        u1 = 1.0 / np.maximum(u1, 1e-12)
    y = np.concatenate([np.ones(len(u1), dtype=np.int32), np.zeros(len(s1), dtype=np.int32)])
    scores = np.concatenate([-u1, -s1])
    return float(roc_auc_score(y, scores))


def collect_seen_unseen_folder(folder: Path) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        parts = sub.name.split("_", 2)
        if len(parts) < 3:
            continue
        raw_m, split_id, cell_type = parts
        model = MODEL_MAP.get(raw_m) or MODEL_MAP.get(raw_m.lower())
        if model is None:
            continue
        sp = sub / "seen_cosine_similarity.npy"
        up = sub / "unseen_cosine_similarity.npy"
        if not (sp.exists() and up.exists()):
            continue
        sn = np.load(sp)
        un = np.load(up)
        if len(sn) == 0 or len(un) == 0:
            continue
        rows.setdefault(f"{cell_type} | {split_id}", {})[model] = top1_auroc(
            sn, un, is_distance=(model == "CellFishing.jl")
        )
    df = pd.DataFrame.from_dict(rows, orient="index").dropna()
    df.index.name = "experiment"
    order = df.mean(axis=0).sort_values(ascending=False).index.tolist()
    return df[order]


def collect_from_novel_npz(novel_dir: Path) -> dict[str, pd.DataFrame]:
    """Load Top-1 per-experiment AUROCs for all 4 benchmarks from ``<dataset>_<model>.npz``."""
    exp_df = pd.read_csv(novel_dir / "experiments.csv")
    per_ds: dict[str, list[dict[str, object]]] = {}
    for (ds, raw_m), grp in exp_df.groupby(["dataset", "model"]):
        npz_path = novel_dir / f"{ds}_{raw_m}.npz"
        if not npz_path.is_file():
            continue
        disp_m = MODEL_MAP.get(str(raw_m).lower(), str(raw_m))
        is_cf = str(raw_m).lower() == "cellfishing"
        with np.load(npz_path, allow_pickle=False) as z:
            for row in grp.itertuples(index=False):
                known = z[f"{row.experiment_id}_known"]
                novel = z[f"{row.experiment_id}_novel"]
                val = top1_auroc(known, novel, is_distance=is_cf)
                unit = str(row.platform).replace(" / ", "_") if ds == "Ionocyte" else str(row.held_out_type)
                per_ds.setdefault(ds, []).append({
                    "experiment": f"{row.held_out_type} | {row.platform}",
                    "unit": unit,
                    "model": disp_m,
                    "auroc": val,
                })
    out: dict[str, pd.DataFrame] = {}
    for ds, rlist in per_ds.items():
        out[ds] = pd.DataFrame(rlist)
    return out


def build_wilcoxon_matrices(paired_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = list(paired_df.columns)
    pmat = pd.DataFrame(1.0, index=models, columns=models)
    smat = pd.DataFrame("−", index=models, columns=models)
    for i, m1 in enumerate(models):
        smat.loc[m1, m1] = "1.0"
        for j, m2 in enumerate(models):
            if i == j:
                continue
            a = paired_df[m1].to_numpy(dtype=float)
            b = paired_df[m2].to_numpy(dtype=float)
            diff = a - b
            if np.allclose(diff, 0.0):
                pval = 1.0
            else:
                _, pval = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            pmat.loc[m1, m2] = float(pval)
            star = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
            if star:
                if i < j:
                    arrow = "→" if np.median(a) >= np.median(b) else "←"
                else:
                    arrow = "↑" if np.median(b) >= np.median(a) else "↓"
                smat.loc[m1, m2] = f"{star}{arrow}"
    pmat.index.name = "model"
    smat.index.name = "model"
    return pmat, smat


def _write_unit_table(unit_df: pd.DataFrame, out_path: Path, unit_subset: list[str] | None = None) -> None:
    if unit_subset is not None:
        keep = [u for u in unit_subset if u in unit_df.index]
        if keep:
            unit_df = unit_df.loc[keep]
    unit_df = unit_df[unit_df.mean().sort_values(ascending=True).index]
    unit_df.index.name = "unit"
    unit_df.to_csv(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Figure 4 novel cell-type AUROCs.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--novel-data-dir", type=Path, help="Directory with experiments.csv and <dataset>_<model>.npz")
    src.add_argument("--result-base-dir", type=Path, help="Legacy result_base/ containing per-dataset folders")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Figure 4 source CSVs")
    parser.add_argument("--all-pbmc-celltypes", action="store_true",
                        help="Include all 9 PBMC cell types in fig4c_PBMC_auroc.csv instead of the 6 displayed in Fig 4c")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.novel_data_dir:
        ds_tables = collect_from_novel_npz(args.novel_data_dir)
        for ds in ("PBMC", "Pancreas", "COVID", "Ionocyte"):
            if ds not in ds_tables:
                continue
            raw = ds_tables[ds]
            paired = raw.pivot(index="experiment", columns="model", values="auroc").dropna()
            paired = paired[paired.mean(axis=0).sort_values(ascending=False).index]
            if ds in ("PBMC", "Pancreas"):
                paired.to_csv(args.output_dir / f"fig4d_{ds}_paired_input.csv")
                pmat, smat = build_wilcoxon_matrices(paired)
                pmat.to_csv(args.output_dir / f"fig4d_{ds}_p_raw_matrix.csv")
                smat.to_csv(args.output_dir / f"fig4d_{ds}_symbols_matrix.csv")
            unit_df = raw.pivot_table(index="unit", columns="model", values="auroc", aggfunc="mean")
            subset = None
            if ds == "PBMC" and not args.all_pbmc_celltypes:
                subset = FIG4C_PBMC_CELLTYPES
            elif ds == "COVID":
                subset = FIG4C_COVID_CELLTYPES
            _write_unit_table(unit_df, args.output_dir / f"fig4c_{ds}_auroc.csv", subset)
            print(f"Wrote {ds}: fig4c ({len(subset) if subset else len(unit_df)} units), paired ({paired.shape})")
        return

    # Legacy result_base/ folder mode (all 4 datasets)
    folder_specs = [
        ("PBMC", "model_seen_unseen_result", True, None if args.all_pbmc_celltypes else FIG4C_PBMC_CELLTYPES),
        ("Pancreas", "novel_discovery_pancreas", True, None),
        ("COVID", "novel_discovery_covid", False, FIG4C_COVID_CELLTYPES),
        ("Ionocyte", "novel_discovery_ionocyte", False, None),
    ]
    for ds, subname, write_4d, subset in folder_specs:
        dpath = args.result_base_dir / subname
        if not dpath.is_dir():
            continue
        paired = collect_seen_unseen_folder(dpath)
        if write_4d:
            paired.to_csv(args.output_dir / f"fig4d_{ds}_paired_input.csv")
            pmat, smat = build_wilcoxon_matrices(paired)
            pmat.to_csv(args.output_dir / f"fig4d_{ds}_p_raw_matrix.csv")
            smat.to_csv(args.output_dir / f"fig4d_{ds}_symbols_matrix.csv")
        ct_df = paired.copy()
        ct_df["unit"] = [idx.split(" | ")[0] if ds != "Ionocyte" else idx.split(" | ")[-1] for idx in ct_df.index]
        unit_df = ct_df.groupby("unit").mean()
        _write_unit_table(unit_df, args.output_dir / f"fig4c_{ds}_auroc.csv", subset)
        print(f"Wrote {ds}: paired ({paired.shape}) and unit ({unit_df.shape})")


if __name__ == "__main__":
    main()
