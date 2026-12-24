#!/usr/bin/env python3
"""Reproduce Supplementary Figures S5 and S6: Retrieval correctness vs. batch diversity.

Reads ``results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv`` (R2 post-fix)
and ``results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`` and renders 4-dataset
scatter panels comparing AvgAcc@50 against Unconditional Normalized Batch Entropy,
colored by alpha-NDCG@50 (showing that high entropy alone can occur at low accuracy,
whereas alpha-NDCG jointly reflects relevance and diversity):
  - S5: PBMC-Ding, Pancreas, Tabula, Muscle-Aging
  - S6: Cerebellum-dev, Arterial-Aorta, Arterial-RCA, Limb-Embryo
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

RANDOM_BASELINES = {
    "PBMC-Ding": 0.2027,
    "Pancreas": 0.2046,
    "Tabula": 0.3498,
    "Muscle-Aging": 0.0493,
    "Cerebellum-dev": 0.1524,
    "Arterial-Aorta": 0.2414,
    "Arterial-RCA": 0.1860,
    "Limb-Embryo": 0.1101,
}

GROUPS = {
    "S5": ("PBMC-Ding, Pancreas, Tabula, Muscle-Aging", ["PBMC-Ding", "Pancreas", "Tabula", "Muscle-Aging"]),
    "S6": ("Cerebellum-dev, Arterial-Aorta, Arterial-RCA, Limb-Embryo", ["Cerebellum-dev", "Arterial-Aorta", "Arterial-RCA", "Limb-Embryo"]),
}


def plot_group(df: pd.DataFrame, key: str, subtitle: str, datasets: list[str], out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2), dpi=300)
    sc = None
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df["dataset"] == ds].copy()
        x = sub["Top-K Average Accuracy"].to_numpy(dtype=float)
        y = sub["Average Entropy"].to_numpy(dtype=float)
        c = sub["Average α-NDCG"].to_numpy(dtype=float)
        sc = ax.scatter(x, y, c=c, cmap="viridis", vmin=0.0, vmax=0.85, s=62, edgecolors="#1F2933", linewidths=0.6, zorder=4)
        # Greedy 2D label placement to eliminate overlaps in tight clusters
        placed = []
        order_idx = np.argsort(y)[::-1]
        for idx_i in order_idx:
            xi, yi, m = float(x[idx_i]), float(y[idx_i]), str(sub["method"].iloc[idx_i])
            best = (xi + 0.025, yi + 0.02)
            cand_offsets = [
                (0.025, 0.02), (-0.025, 0.02), (0.025, -0.04), (-0.025, -0.04),
                (0.055, 0.045), (-0.055, 0.045), (0.055, -0.065), (-0.055, -0.065),
                (0.085, 0.075), (-0.085, 0.075), (0.085, -0.095), (-0.085, -0.095),
                (0.0, 0.075), (0.0, -0.095), (0.12, 0.0), (-0.12, 0.0),
            ]
            for ox, oy in cand_offsets:
                tx, ty = xi + ox, yi + oy
                if not (0.02 <= tx <= 0.90 and 0.04 <= ty <= 0.96):
                    continue
                if all(abs(tx - px) > 0.145 or abs(ty - py) > 0.055 for px, py in placed):
                    best = (tx, ty)
                    break
            placed.append(best)
            ha = "right" if best[0] < xi else "left"
            ax.annotate(
                m, (xi, yi), xytext=best, textcoords="data", ha=ha, va="center",
                fontsize=6.0, color="#1F2933",
                arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.45, "shrinkA": 0, "shrinkB": 3.5},
                zorder=5,
            )
        rb = RANDOM_BASELINES.get(ds)
        if rb is not None:
            ax.axvline(rb, color="#C0392B", linestyle="--", linewidth=0.9, alpha=0.85, label=f"Random baseline ({rb:.3f})")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Correct-match fraction@50 (AvgAcc)")
        ax.set_ylabel("Normalized Batch Entropy")
        ax.set_title(ds, fontsize=9.0, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.legend(loc="lower right", frameon=False, fontsize=6.5)

    fig.suptitle(f"Supplementary Figure {key[1:]}: Correctness vs. Batch Diversity — {subtitle} (R2 Post-Fix)", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.25, hspace=0.30, top=0.91, bottom=0.08, left=0.08, right=0.88)
    cax = fig.add_axes([0.90, 0.10, 0.018, 0.79])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("α-NDCG@50 (α = 0.5)", fontsize=8.0)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S5 and S6.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s01_s03_all21_metrics_postfix.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    for key, (subtitle, datasets) in GROUPS.items():
        out = plot_group(df, key, subtitle, datasets, args.out_dir / f"supp_{key.lower()}_correctness_diversity.pdf")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
