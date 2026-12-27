#!/usr/bin/env python3
"""Reproduce Main Figure 5k: scGPT fine-tuning 3D scatter cube for Retrieval Fairness.

Reads ``results/source_data/fig5/fig5k_scgpt_finetune_fair_gini.csv``, converts Gini
inequality to Retrieval Fairness (``1 - Gini``), and renders the 3D objective cube
with the Pre-trained baseline badge (0.80) matching Manuscript Figure 5k.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def _parse_cfg(name: str) -> tuple[float | None, float | None, int | None]:
    m = re.search(r"ECS([0-9.]+)_DAB([0-9.]+)_DSBN(True|False)", str(name))
    if not m:
        return (None, None, None)
    return (1.0 if float(m.group(1)) > 0 else 0.0, float(m.group(2)), 1 if m.group(3) == "True" else 0)


def plot_fig5k(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=9.0)
    df = pd.read_csv(input_csv)
    score_col = df.columns[1]
    # Convert Gini coefficient to Retrieval Fairness = 1 - Gini
    fairness = 1.0 - df[score_col].to_numpy(dtype=float)
    baseline = float(fairness[0])

    sub = df.iloc[1:].copy()
    coords = np.array(sub.iloc[:, 0].apply(_parse_cfg).tolist(), dtype=float)
    vals = fairness[1:]

    sizes = 40.0 + (vals - vals.min()) / max(vals.max() - vals.min(), 1e-9) * 260.0
    cmap = plt.get_cmap("Blues")
    norm = plt.Normalize(vals.min(), vals.max())

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(4.2, 4.3), dpi=300)
    sc = ax.scatter(
        coords[:, 0], coords[:, 1], coords[:, 2],
        c=vals, s=sizes, cmap=cmap, norm=norm, alpha=0.92, edgecolors="#111111", linewidths=0.75,
    )
    for i in range(len(vals)):
        ax.plot([coords[i, 0], coords[i, 0]], [coords[i, 1], coords[i, 1]], [0, coords[i, 2]],
                linestyle="--", color="#64748B", alpha=0.35, lw=0.8)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0", "0.8"], fontsize=8.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"], fontsize=8.5)
    ax.set_zticks([0, 1])
    ax.set_zticklabels(["0", "1"], fontsize=8.5)
    ax.set_xlabel("ECS", fontsize=8.8, labelpad=5)
    ax.set_ylabel("DAB", fontsize=8.8, labelpad=5)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("DSBN", fontsize=8.8, rotation=90, labelpad=4)
    ax.dist = 11.2
    fig.subplots_adjust(left=0.04, right=0.84, top=0.88, bottom=0.14)

    cb = fig.colorbar(sc, orientation="horizontal", pad=0.095, aspect=30, shrink=0.82)
    cb.set_ticks([0.700, 0.725, 0.750, 0.775, 0.800])
    cb.set_ticklabels(["0.700", "0.725", "0.750", "0.775", "0.800"])
    cb.set_label("Retrieval Fairness", fontsize=8.8)
    cb.ax.tick_params(labelsize=7.5)

    rect = Rectangle(
        (0.30, 0.91), 0.035, 0.035,
        edgecolor="#111111", linewidth=0.7,
        facecolor=cmap(norm(baseline)), transform=fig.transFigure, clip_on=False,
    )
    fig.add_artist(rect)
    fig.text(0.355, 0.927, f"Pre-trained: {baseline:.2f}", ha="left", va="center", fontsize=9.0)
    return save_figure(fig, out_path, pad_inches=0.28)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5k (scGPT fine-tuning fairness 3D).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig5" / "fig5k_scgpt_finetune_fair_gini.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5k_finetune_fair_3d.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig5k(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
