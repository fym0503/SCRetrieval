#!/usr/bin/env python3
"""Reproduce R2 Figure R8: Visium-SPG Physical Aβ/pTau Immunofluorescence & PIG Coupling (10 Slices)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_figr8(spg: dict, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    models = [k for k in ["scimilarity", "cellplm", "scgpt", "geneformer"] if k in spg]
    disp = {"scimilarity": "SCimilarity", "cellplm": "CellPLM", "scgpt": "scGPT", "geneformer": "Geneformer"}
    x, w = np.arange(len(models)), 0.25
    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=300)
    ax.bar(x - w, [float(spg[m]["sim_vs_PIG_dom_rho"]) for m in models], width=w, color="#1F4E79", label="vs. PIG (domain-resid.)")
    ax.bar(x, [float(spg[m]["pooled_sim_dom_vs_PAbeta"]["rho"]) for m in models], width=w, color="#D98A4E", label="vs. Aβ IHC (domain-resid.)")
    ax.bar(x + w, [float(spg[m]["pooled_sim_dadj_vs_PAbeta"]["rho"]) for m in models], width=w, color="#93B8D7", label="vs. Aβ IHC (depth-adj.)")
    ax.axhline(0.0, color="#111827", lw=0.75)
    ax.set_xticks(x); ax.set_xticklabels([disp[m] for m in models], rotation=18, ha="right", fontsize=7.6)
    ax.set_ylabel("Pooled Spearman ρ")
    ax.set_ylim(-0.185, 0.115)
    ax.set_title("R2 Fig R8: Visium-SPG Physical Aβ IHC & PIG Coupling (10 Slices)", fontsize=8.9, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=6.8)
    ax.grid(axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot R2 Figure R8 (Visium-SPG IHC validation).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_visium_spg_ihc.json")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_figr8_visium_spg_ihc.pdf")
    args = p.parse_args()
    print("Saved", plot_figr8(json.load(args.input.open()), args.out))


if __name__ == "__main__":
    main()
