#!/usr/bin/env python3
"""Reproduce Supplementary Figure S16a: Pancreas reference cell-type composition across excluded platforms."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

PLAT_COLORS = {"celseq": "#2B5B84", "celseq2": "#5BA3C9", "fluidigmc1": "#D98A4E", "smartseq2": "#2E7D6F"}
PLAT_DISPLAY = {"celseq": "CEL-Seq", "celseq2": "CEL-Seq2", "fluidigmc1": "Fluidigm C1", "smartseq2": "Smart-seq2"}


def plot_s16a(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.6)
    fig, ax = plt.subplots(figsize=(5.6, 6.2), dpi=300)
    ct_order = df.groupby("celltype")["ref_count"].mean().sort_values(ascending=True).index.tolist()
    tags = df.drop_duplicates("celltype").set_index("celltype")["label_tag"].to_dict()
    y_base, bar_h = np.arange(len(ct_order), dtype=float), 0.19

    for pi, pl in enumerate(["celseq", "celseq2", "fluidigmc1", "smartseq2"]):
        sub = df[df["excluded_platform"] == pl].set_index("celltype")
        vals = [max(float(sub.loc[ct, "ref_count"]), 0.8) if ct in sub.index else 0.8 for ct in ct_order]
        ax.barh(y_base + (pi - 1.5) * bar_h, vals, height=bar_h * 0.92, color=PLAT_COLORS[pl], edgecolor="#1F2933", lw=0.25, alpha=0.88, label=PLAT_DISPLAY[pl])

    ax.set_xscale("log"); ax.set_xlim(1, 3500)
    ax.set_yticks(y_base)
    ax.set_yticklabels([f"{ct.replace('_', ' ')} {tags[ct]}" for ct in ct_order], fontsize=7.2)
    ax.set_xlabel("Reference cells (log scale)", fontsize=8.0)
    ax.set_title("Pancreas Reference Composition", fontsize=9.2, fontweight="normal", loc="left", pad=8)
    ax.grid(axis="x", ls=":", alpha=0.35)
    ax.legend(title="Excluded query platform", title_fontsize=7.0, fontsize=6.8, loc="lower right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S16a.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16a_ref_composition.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s16a_ref_composition.pdf")
    args = p.parse_args()
    print("Saved", plot_s16a(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
