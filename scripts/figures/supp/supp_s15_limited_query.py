#!/usr/bin/env python3
"""Reproduce Supplementary Figure S15: Marker recovery with limited query numbers or diversity.

Reads:
  - ``results/source_data/supp/supp_s15_query_size.csv``
  - ``results/source_data/supp/supp_s15_celltype_div.csv``

Renders a 4 x 3 Nature-grade grid comparing Fixed Top-50 retrieval against query-pool
Leiden clustering (resolution=1.0 in each model's embedding space) across 11 embedding
models on PBMC-Ding and Pancreas for query pool sizes N in {5, 10, 20, 50, 100, 200}
(a-f) and 200-cell pools with 1 to 4 cell types (g-l).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

COLOR_FIXED = "#1F5A8A"
COLOR_CLUSTER = "#D97724"


def plot_s15(df_size: pd.DataFrame, df_div: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 10.6), dpi=300)

    metrics = [
        ("recall", "Marker recall"),
        ("precision", "Marker precision"),
        ("f1", "Marker F1"),
    ]
    row_specs = [
        ("PBMC", "size", "PBMC · Query size", [5, 10, 20, 50, 100, 200], "Query pool size", ["a", "b", "c"]),
        ("Pancreas", "size", "Pancreas · Query size", [5, 10, 20, 50, 100, 200], "Query pool size", ["d", "e", "f"]),
        ("PBMC", "div", "PBMC · 200 query cells", [1, 2, 3, 4], "Number of cell types", ["g", "h", "i"]),
        ("Pancreas", "div", "Pancreas · 200 query cells", [1, 2, 3, 4], "Number of cell types", ["j", "k", "l"]),
    ]

    rng = np.random.default_rng(0)

    for r, (ds, kind, row_title, x_vals, xlabel, letters) in enumerate(row_specs):
        df = df_size if kind == "size" else df_div
        xcol = "query_size" if kind == "size" else "n_celltypes"
        sub_ds = df[df["dataset"] == ds]
        x_pos = np.arange(len(x_vals), dtype=float)

        for c, (mcol, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            ymax = 0.0
            for approach, col, marker, offset in [
                ("Fixed Top50", COLOR_FIXED, "o", -0.08),
                ("Query clustering", COLOR_CLUSTER, "s", 0.08),
            ]:
                sub_a = sub_ds[sub_ds["approach"] == approach]
                means = []
                for xi, xv in zip(x_pos, x_vals):
                    vals = sub_a[sub_a[xcol] == xv][mcol].to_numpy(dtype=float)
                    if len(vals) > 0:
                        jitter = rng.uniform(-0.06, 0.06, size=len(vals))
                        ax.scatter(
                            np.full(len(vals), xi + offset) + jitter,
                            vals,
                            s=11,
                            color=col,
                            alpha=0.28,
                            edgecolors="none",
                            zorder=2,
                        )
                        means.append(float(np.mean(vals)))
                        ymax = max(ymax, float(np.max(vals)))
                    else:
                        means.append(np.nan)
                ax.plot(
                    x_pos + offset * 0.35,
                    means,
                    color=col,
                    marker=marker,
                    markersize=4.4,
                    linewidth=1.8,
                    markeredgecolor="#FFFFFF",
                    markeredgewidth=0.5,
                    zorder=4,
                )

            ax.set_xticks(x_pos)
            ax.set_xticklabels([str(v) for v in x_vals], fontsize=7.0)
            ax.set_xlabel(xlabel, fontsize=7.4)
            ax.set_ylabel(mlabel, fontsize=7.4)
            upper = max(0.24 if mcol == "recall" else 0.18, np.ceil(ymax * 20.0) / 20.0 + 0.02)
            ax.set_ylim(-0.008, upper)
            ax.grid(axis="y", linestyle=":", alpha=0.35)
            ax.text(
                -0.20, 1.06, letters[c],
                transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left",
            )
            if c == 0:
                ax.set_title(row_title, fontsize=8.4, fontweight="bold", loc="left", pad=6)

    handles = [
        Line2D([0], [0], color=COLOR_FIXED, marker="o", lw=1.8, markersize=5, label="Fixed Top50 retrieval"),
        Line2D([0], [0], color=COLOR_CLUSTER, marker="s", lw=1.8, markersize=5, label="Query clustering (Leiden res=1.0)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.954), ncol=2, frameon=False, fontsize=8.2)
    fig.suptitle(
        "Supplementary Figure 15: Marker Recovery with Limited Query Numbers or Cell-Type Diversity",
        fontsize=10.2, fontweight="bold", y=0.986,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.902, bottom=0.055, wspace=0.28, hspace=0.45)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure S15.")
    parser.add_argument("--size-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s15_query_size.csv")
    parser.add_argument("--div-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s15_celltype_div.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s15_limited_query.pdf")
    args = parser.parse_args()
    df_size = pd.read_csv(args.size_csv)
    df_div = pd.read_csv(args.div_csv)
    print("Saved", plot_s15(df_size, df_div, args.out))


if __name__ == "__main__":
    main()
