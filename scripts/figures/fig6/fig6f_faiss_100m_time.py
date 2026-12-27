#!/usr/bin/env python3
"""Reproduce Main Figure 6f: 100M Atlas FAISS index building and query time.

Reads ``results/source_data/fig6/fig6f_faiss_build_search_time.csv`` (NLIST in
{1024, 2048, 8192} x N_PROBE in {16, 32, 64, 128} x 5 runs) and plots dashed index
building time and solid query time matching Manuscript Figure 6f.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_fig6f(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.5)
    df = pd.read_csv(input_csv)
    df = df[df["N_PROBE"] < 256].copy()

    fig, ax = plt.subplots(figsize=(4.4, 3.4), dpi=300)
    nlists = sorted(df["NLIST"].unique())
    alphas = np.linspace(0.32, 1.0, len(nlists))
    base_col = "#08519C"

    for idx, nlist in enumerate(nlists):
        sub = df[df["NLIST"] == nlist]
        build_mean = float(sub["build_time"].mean())
        build_std = float(sub["build_time"].std(ddof=1))
        grouped = sub.groupby("N_PROBE").agg(
            search_mean=("search_time", "mean"),
            search_std=("search_time", "std"),
        )
        x = grouped.index.to_numpy(dtype=float)

        ax.errorbar(
            x,
            np.full(len(x), build_mean),
            yerr=build_std,
            color=base_col,
            linestyle="--",
            marker="s",
            markersize=3.4,
            linewidth=1.25,
            capsize=2.2,
            alpha=float(alphas[idx]),
        )
        ax.errorbar(
            x,
            grouped["search_mean"].to_numpy(dtype=float),
            yerr=grouped["search_std"].to_numpy(dtype=float),
            color=base_col,
            linestyle="-",
            marker="o",
            markersize=3.4,
            linewidth=1.25,
            capsize=2.2,
            alpha=float(alphas[idx]),
        )

    ax.set_xlabel("N_PROBE", fontsize=8.8)
    ax.set_ylabel("Time (s)", fontsize=8.8)
    ax.set_title("(2,3) Building and Query Time", fontsize=9.0, pad=5)
    ax.set_xticks([25, 50, 75, 100, 125])
    ax.set_ylim(0, 1450)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=4.0, colors="#000000")

    handles = [
        Line2D([0], [0], color=base_col, alpha=float(a), lw=1.4, label=f"N_LIST={nl}")
        for nl, a in zip(nlists, alphas)
    ] + [
        Line2D([0], [0], color="#222222", ls="--", lw=1.2, label="Index Building"),
        Line2D([0], [0], color="#222222", ls="-", lw=1.2, label="Query"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.90), ncol=2, frameon=False, fontsize=7.0)

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6f (FAISS 100M build & query time).")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6f_faiss_build_search_time.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6f_faiss_100m_time.pdf")
    args = parser.parse_args()
    saved = plot_fig6f(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
