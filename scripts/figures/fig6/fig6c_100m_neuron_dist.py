#!/usr/bin/env python3
"""Reproduce Main Figure 6c: Integrated 100M Atlas retrieved cell-type proportions (Neuron).

Reads ``results/source_data/fig6/fig6c_100m_neuron_sc.csv`` and
``results/source_data/fig6/fig6c_100m_neuron_st.csv`` and renders stacked horizontal
proportion bars for top-5 retrieved annotations plus ``Others`` with collision-free
callout labels matching Manuscript Figure 6c.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

SEGMENT_COLORS = ["#1F77B4", "#AEC7E8", "#FF7F0E", "#FFBB78", "#2CA02C", "#94A3B8"]


def _top5_plus_others(csv_path: Path, query_ct: str = "Neuron") -> pd.Series:
    df = pd.read_csv(csv_path)
    sub = df[df["Query"] == query_ct]
    grouped = sub.groupby("Result_Value")["Percentage"].sum().sort_values(ascending=False)
    top5 = grouped.head(5)
    others = float(grouped.iloc[5:].sum())
    if others > 0:
        return pd.concat([top5, pd.Series({"Others": others})])
    return top5


def _short_label(raw: str) -> str:
    repl = {
        "L2/3-6 intratelencephalic projecting glutamatergic neuron": "L2/3-6 intratelencephalic projecting\nglutamatergic neuron",
        "L2/3 intratelencephalic projecting glutamatergic neuron": "L2/3 intratelencephalic projecting\nglutamatergic neuron",
        "VIP GABAergic cortical interneuron": "VIP GABAergic\ncortical interneuron",
        "oligodendrocyte precursor cell": "oligodendrocyte precursor cell",
    }
    return repl.get(raw, raw if len(raw) <= 32 else raw[:30] + "...")


def _spread_x(xs: list[float], min_gap: float = 24.0, lo: float = 6.0, hi: float = 96.0) -> list[float]:
    if not xs:
        return []
    out = list(xs)
    for _ in range(12):
        for i in range(1, len(out)):
            if out[i] - out[i - 1] < min_gap:
                shift = (min_gap - (out[i] - out[i - 1])) / 2.0
                out[i - 1] -= shift
                out[i] += shift
        if out[-1] > hi:
            excess = out[-1] - hi
            out = [v - excess for v in out]
        if out[0] < lo:
            deficit = lo - out[0]
            out = [v + deficit for v in out]
    return out


def _draw_stacked(ax: plt.Axes, series: pd.Series, title: str) -> None:
    left = 0.0
    above_items: list[tuple[int, str, float, float, str]] = []
    below_items: list[tuple[int, str, float, float, str]] = []

    for idx, (label, pct) in enumerate(series.items()):
        col = SEGMENT_COLORS[idx % len(SEGMENT_COLORS)]
        ax.barh([0], [pct], left=left, height=0.38, color=col, edgecolor="#FFFFFF", linewidth=0.6)
        cx = left + pct / 2.0
        item = (idx, _short_label(str(label)), float(pct), cx, col if idx < 5 else "#475569")
        if idx % 2 == 0:
            above_items.append(item)
        else:
            below_items.append(item)
        left += pct

    above_tx = _spread_x([it[3] for it in above_items], min_gap=26.0, lo=10.0, hi=93.0)
    below_tx = _spread_x([it[3] for it in below_items], min_gap=26.0, lo=10.0, hi=93.0)

    for (idx, lbl, pct, cx, col), tx in zip(above_items, above_tx):
        ax.annotate(
            f"{lbl}\n{pct:.1f}%",
            xy=(cx, 0.20),
            xytext=(tx, 0.56),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.55, "connectionstyle": "arc3,rad=0.0"},
        )
    for (idx, lbl, pct, cx, col), tx in zip(below_items, below_tx):
        ax.annotate(
            f"{lbl}\n{pct:.1f}%",
            xy=(cx, -0.20),
            xytext=(tx, -0.58),
            ha="center",
            va="top",
            fontsize=6.5,
            color=col,
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.55, "connectionstyle": "arc3,rad=0.0"},
        )

    ax.set_xlim(0, max(100.0, left))
    ax.set_ylim(-1.18, 1.18)
    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.4, pad=2)


def plot_fig6c(sc_csv: Path, st_csv: Path, out_path: Path, query_ct: str = "Neuron") -> Path:
    apply_nature_style(base_font=8.0)
    sc_ser = _top5_plus_others(sc_csv, query_ct=query_ct)
    st_ser = _top5_plus_others(st_csv, query_ct=query_ct)

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 4.1), dpi=300)
    _draw_stacked(axes[0], sc_ser, "In-house snRNA-seq")
    _draw_stacked(axes[1], st_ser, "In-house Spatial Transcriptomics")
    fig.suptitle(f"Query Cell Type: {query_ct}", fontsize=9.2, fontweight="normal", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=0.7)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6c (100M Atlas Neuron proportions).")
    parser.add_argument("--sc-csv", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6c_100m_neuron_sc.csv")
    parser.add_argument("--st-csv", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6c_100m_neuron_st.csv")
    parser.add_argument("--query-cell-type", type=str, default="Neuron")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6c_100m_neuron_dist.pdf")
    args = parser.parse_args()
    saved = plot_fig6c(args.sc_csv, args.st_csv, args.out, query_ct=args.query_cell_type)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
