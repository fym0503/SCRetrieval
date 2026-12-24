#!/usr/bin/env python3
"""Reproduce Main Figure 2a: Per-dataset retrieval accuracy, diversity, and fairness bars.

Reads ``results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`` (96 method x dataset
rows reflecting the R2 bug-fixed benchmark) and renders the exact manuscript-style 2x4
horizontal bar layout (Cross Platforms, Cross Technologies, Cross Species) with warm
taupe sidebars, soft neutral group cards, and Red/Blue/Orange metric gradients.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, FM_METHODS, SOURCE_DATA_DIR, save_figure

CMAP_ACC = LinearSegmentedColormap.from_list("rank_red", ["#FAECE8", "#C23742"])
CMAP_DIV = LinearSegmentedColormap.from_list("rank_blue", ["#F2FFE7", "#4167A4"])
CMAP_FAIR = LinearSegmentedColormap.from_list("rank_orange", ["#E5E7C9", "#CA6D0E"])

COL_SIDEBAR = "#CFC4A8"
COL_CARDBG = "#F5F3EE"
COL_FM_TXT = "#1F1D1C"
COL_TM_TXT = "#757575"


def plot_fig2a(input_csv: Path, out_path: Path) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )
    df = pd.read_csv(input_csv)

    acc_col = next(c for c in ("r2_accuracy_official", "r2_accuracy_composite", "accuracy_composite") if c in df.columns)
    div_col = next(c for c in ("r2_diversity_official", "r2_diversity_composite", "diversity_composite") if c in df.columns)
    fair_col = next(c for c in ("r2_fairness_official", "r2_fairness", "fairness_composite") if c in df.columns)

    # Exact Manuscript Page 7 coordinate frame for Panel a
    x0_pdf, x1_pdf = 72.0, 522.0
    y0_pdf, y1_pdf = 96.0, 428.0
    w_pdf = x1_pdf - x0_pdf
    h_pdf = y1_pdf - y0_pdf

    fig = plt.figure(figsize=(8.60, 6.35), dpi=300, facecolor="#FFFFFF")

    def fx(x: float) -> float:
        return (x - x0_pdf) / w_pdf

    def fy(y: float) -> float:
        return 1.0 - (y - y0_pdf) / h_pdf

    def fw(w: float) -> float:
        return w / w_pdf

    def fh(h: float) -> float:
        return h / h_pdf

    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.set_xlim(0.0, 1.0)
    bg_ax.set_ylim(0.0, 1.0)
    bg_ax.axis("off")

    # 1. Soft beige-gray scenario cards (#F5F3EE)
    cards = [
        (82.7, 128.1, 290.0 - 82.7, 272.1 - 128.1),
        (303.0, 128.1, 519.5 - 303.0, 272.1 - 128.1),
        (412.6, 272.1, 519.5 - 412.6, 422.8 - 272.1),
        (82.7, 277.8, 408.8 - 82.7, 422.8 - 277.8),
    ]
    for x, y_top, w, h in cards:
        bg_ax.add_patch(
            Rectangle((fx(x), fy(y_top + h)), fw(w), fh(h), facecolor=COL_CARDBG, edgecolor="none", zorder=1)
        )

    # 2. Vertical warm-taupe scenario sidebars (#CFC4A8)
    sidebars = [
        (73.5, 128.1, 9.2, 272.1 - 128.1, "Cross Platforms"),
        (293.8, 128.1, 9.2, 272.1 - 128.1, "Cross Technologies"),
        (73.5, 277.8, 9.2, 422.8 - 277.8, "Cross Species"),
    ]
    for x, y_top, w, h, lbl in sidebars:
        bg_ax.add_patch(
            Rectangle((fx(x), fy(y_top + h)), fw(w), fh(h), facecolor=COL_SIDEBAR, edgecolor="none", zorder=2)
        )
        bg_ax.text(
            fx(x + w / 2.0),
            fy(y_top + h / 2.0),
            lbl,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.4,
            color="#221815",
            zorder=3,
        )

    # 3. Top model-class legend & 3 gradient metric swatches
    bg_ax.add_patch(Rectangle((fx(95.0), fy(112.5)), fw(12.5), fh(5.4), facecolor=COL_TM_TXT, edgecolor="none", zorder=3))
    fig.text(fx(110.5), fy(109.8), "Traditional models", fontsize=8.8, va="center", ha="left", color="#221815")
    bg_ax.add_patch(Rectangle((fx(190.0), fy(112.5)), fw(12.5), fh(5.4), facecolor=COL_FM_TXT, edgecolor="none", zorder=3))
    fig.text(fx(205.5), fy(109.8), "Foundation models", fontsize=8.8, va="center", ha="left", color="#221815")

    cb_specs = [
        (336.0, CMAP_ACC, "Retrieval Accuracy"),
        (400.0, CMAP_DIV, "Retrieval Diversity"),
        (464.0, CMAP_FAIR, "Retrieval Fairness"),
    ]
    for cx, cmap, label in cb_specs:
        cax = fig.add_axes([fx(cx), fy(112.0), fw(46.0), fh(5.8)], zorder=4)
        cax.imshow(np.linspace(0.0, 1.0, 256).reshape(1, -1), aspect="auto", cmap=cmap)
        cax.set_xticks([])
        cax.set_yticks([])
        for sp in cax.spines.values():
            sp.set_linewidth(0.5)
            sp.set_edgecolor("#333333")
        fig.text(fx(cx + 23.0), fy(116.2), label, fontsize=7.8, ha="center", va="top", color="#000000")

    # 4. 8 datasets x 3 horizontal ranked bar tracks
    ds_specs = [
        ("Pancreas", "Pancreas", 128.2, 148.2, 168.2, 149.0, 259.6, 135.5),
        ("PBMC-Ding", "PBMC", 229.6, 249.6, 269.6, 149.0, 259.6, 135.5),
        ("Arterial-Aorta", "Arterial-Aorta", 348.5, 368.5, 388.5, 149.0, 259.6, 135.5),
        ("Arterial-RCA", "Arterial-RCA", 458.1, 478.1, 498.1, 149.0, 259.6, 135.5),
        ("Tabula-Sapiens", "Tabula", 128.2, 148.2, 168.2, 297.5, 408.1, 284.5),
        ("Cerebellum-dev", "Cerebellum-dev", 229.6, 249.6, 269.6, 297.5, 408.1, 284.5),
        ("Muscle-Aging", "Muscle-Aging", 348.5, 368.5, 388.5, 297.5, 408.1, 284.5),
        ("Limb-Embryo", "Limb-Embryo", 458.1, 478.1, 498.1, 297.5, 408.1, 284.5),
    ]
    bar_ax_w = 16.4
    metric_cols = [(acc_col, CMAP_ACC), (div_col, CMAP_DIV), (fair_col, CMAP_FAIR)]

    for ds_key, ds_title, x0, x1, x2, y_top, y_bot, y_tit in ds_specs:
        sub = df[df["dataset"] == ds_key].sort_values(acc_col, ascending=False).reset_index(drop=True)
        methods = sub["method"].tolist()
        y_pos = np.arange(len(methods))

        fig.text(
            fx((x0 + x2 + bar_ax_w) / 2.0),
            fy(y_tit),
            ds_title,
            ha="center",
            va="top",
            fontsize=9.4,
            color="#000000",
        )

        for col_i, (cx, (mcol, cmap)) in enumerate(zip([x0, x1, x2], metric_cols)):
            ax = fig.add_axes([fx(cx), fy(y_bot), fw(bar_ax_w), fh(y_bot - y_top)], zorder=3)
            ax.set_facecolor("none")
            vals = sub[mcol].to_numpy(dtype=float)
            vmin, vmax = float(vals.min()), float(vals.max())
            if vmax - vmin < 1e-6:
                vmax = vmin + 1e-6
            norm = Normalize(vmin=vmin, vmax=vmax)
            colors = [cmap(norm(v)) for v in vals]

            ax.barh(y_pos, vals, height=0.78, color=colors, edgecolor="#222222", linewidth=0.35)
            ax.set_xlim(0.0, 1.05)
            ax.set_ylim(-0.6, len(methods) - 0.4)
            ax.invert_yaxis()
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.55)
            ax.spines["bottom"].set_linewidth(0.55)
            ax.spines["left"].set_color("#221815")
            ax.spines["bottom"].set_color("#221815")

            ax.set_xticks([0.0, 1.0])
            ax.set_xticklabels(["0", "1"], fontsize=6.8, color="#221815")
            xtl = ax.get_xticklabels()
            xtl[0].set_ha("left")
            xtl[1].set_ha("right")
            ax.tick_params(axis="x", width=0.55, length=2.0, pad=1.4)

            if col_i == 0:
                ax.set_yticks(y_pos)
                ax.set_yticklabels(methods, fontsize=8.0)
                ax.tick_params(axis="y", width=0.55, length=1.8, pad=1.8)
                for lbl_obj, mname in zip(ax.get_yticklabels(), methods):
                    lbl_obj.set_color(COL_FM_TXT if mname in FM_METHODS else COL_TM_TXT)
            else:
                ax.set_yticks([])

    return save_figure(fig, out_path, pad_inches=0.06)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 2a (per-dataset benchmark bars).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig2" / "fig2_benchmark_8ds_12methods.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig2" / "fig2a_dataset_bars.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig2a(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
