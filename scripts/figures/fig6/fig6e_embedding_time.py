#!/usr/bin/env python3
"""Reproduce Main Figure 6e: Log-log embedding extraction time across 7 foundation models.

Reads ``results/source_data/fig6/fig6e_embedding_time_scale.csv`` (8 atlas scales from
10K to 50M cells x 5 replicates per model) and renders the log-log scaling curve with
mean +/- SD error bars matching Manuscript Figure 6e.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODELS = ["CellPLM", "Geneformer", "scGPT", "SCimilarity", "scMuLan", "UCE", "scFoundation"]


def plot_fig6e(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.5)
    df = pd.read_csv(input_csv).set_index("Scale")

    fig, ax = plt.subplots(figsize=(5.0, 3.4), dpi=300)
    colors = plt.cm.tab20(np.arange(len(MODELS)))

    for idx, model in enumerate(MODELS):
        rep_cols = [c for c in df.columns if c.startswith(f"{model}-Rep")]
        means = df[rep_cols].mean(axis=1)
        stds = df[rep_cols].std(axis=1, ddof=1)
        ax.errorbar(
            df.index.to_numpy(dtype=float),
            means.to_numpy(dtype=float),
            yerr=stds.to_numpy(dtype=float),
            label=model,
            color=colors[idx],
            marker="o",
            markersize=3.2,
            linewidth=1.2,
            capsize=2.0,
            capthick=0.8,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(plt.LogLocator(base=10, numticks=12))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_major_locator(plt.LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Scale (Cell Number)", fontsize=8.8)
    ax.set_ylabel("Time (s)", fontsize=8.8)
    ax.set_title("(1) Embedding Time", fontsize=9.0, pad=5)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=4.0, colors="#000000")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8.2, labelspacing=0.9)

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6e (FM embedding scaling time).")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6e_embedding_time_scale.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6e_embedding_time.pdf")
    args = parser.parse_args()
    saved = plot_fig6e(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
