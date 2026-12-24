"""Shared compact plotting primitives for homomorphic Supplementary Figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import FM_METHODS, apply_nature_style, save_figure

METRIC_GROUPS = [
    ("Accuracy", ["Top-K Vote Accuracy", "Top-K Average Accuracy", "Mean Average Precision (MAP)", "Normalized Discounted Cumulative Gain (nDCG)", "Mean Reciprocal Rank (MRR)"]),
    ("Diversity", ["Average Entropy", "Average α-NDCG"]),
    ("Fairness", [
        "Top-K Vote Accuracy_gini", "Top-K Vote Accuracy_celltype_gini",
        "Top-K Average Accuracy_gini", "Top-K Average Accuracy_celltype_gini",
        "MAP_gini", "MAP_celltype_gini", "nDCG_gini", "nDCG_celltype_gini",
        "MRR_gini", "MRR_celltype_gini", "Entropy_gini", "Entropy_cell_type_gini",
        "α-NDCG_gini", "α-NDCG_cell_type_gini",
    ]),
]
SHORT_LABEL = {
    "Top-K Vote Accuracy": "VoteAcc", "Top-K Average Accuracy": "AvgAcc",
    "Mean Average Precision (MAP)": "MAP", "Normalized Discounted Cumulative Gain (nDCG)": "nDCG",
    "Mean Reciprocal Rank (MRR)": "MRR", "Average Entropy": "Norm. Entropy", "Average α-NDCG": "α-NDCG",
    "Top-K Vote Accuracy_gini": "1 − Gini(Vote)", "Top-K Vote Accuracy_celltype_gini": "1 − CT-Gini(Vote)",
    "Top-K Average Accuracy_gini": "1 − Gini(Avg)", "Top-K Average Accuracy_celltype_gini": "1 − CT-Gini(Avg)",
    "MAP_gini": "1 − Gini(MAP)", "MAP_celltype_gini": "1 − CT-Gini(MAP)",
    "nDCG_gini": "1 − Gini(nDCG)", "nDCG_celltype_gini": "1 − CT-Gini(nDCG)",
    "MRR_gini": "1 − Gini(MRR)", "MRR_celltype_gini": "1 − CT-Gini(MRR)",
    "Entropy_gini": "1 − Gini(Ent)", "Entropy_cell_type_gini": "1 − CT-Gini(Ent)",
    "α-NDCG_gini": "1 − Gini(α-NDCG)", "α-NDCG_cell_type_gini": "1 − CT-Gini(α-NDCG)",
}
RANDOM_BASELINES = {
    "PBMC-Ding": 0.2027, "Pancreas": 0.2046, "Tabula": 0.3498, "Muscle-Aging": 0.0493,
    "Cerebellum-dev": 0.1524, "Arterial-Aorta": 0.2414, "Arterial-RCA": 0.1860, "Limb-Embryo": 0.1101,
}


def plot_21metric_scenario(df: pd.DataFrame, fig_num: str, title: str, datasets: list[str], out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    mcols = [m for _, ms in METRIC_GROUPS for m in ms if m in df.columns]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets) + 1.2, 5.4), dpi=300, sharey=True)
    axes = [axes] if len(datasets) == 1 else list(axes)
    im = None
    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds].copy()
        acc_cols = [m for m in METRIC_GROUPS[0][1] if m in sub.columns]
        sub = sub.assign(_s=sub[acc_cols].mean(axis=1)).sort_values("_s", ascending=False).reset_index(drop=True)
        methods = sub["method"].tolist()
        mat = np.array([np.clip(1.0 - sub[m].to_numpy(float) if "gini" in m.lower() else sub[m].to_numpy(float), 0, 1) for m in mcols])
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.3, color="white" if v > 0.62 else "#1F2933")
        ax.axhline(4.5, color="#FFFFFF", lw=1.6); ax.axhline(6.5, color="#FFFFFF", lw=1.6)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=42, ha="right", fontsize=6.8)
        ax.set_title(ds, fontsize=9.0, fontweight="bold", pad=6)
    axes[0].set_yticks(range(len(mcols))); axes[0].set_yticklabels([SHORT_LABEL.get(m, m) for m in mcols], fontsize=6.8)
    fig.suptitle(f"Supplementary Figure {fig_num}: {title} (R2 Post-Fix)", fontsize=10.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.08, top=0.90, bottom=0.22, left=0.14, right=0.90)
    cbar = fig.colorbar(im, cax=fig.add_axes([0.915, 0.22, 0.015, 0.68]))
    cbar.set_label("Score (higher = better)", fontsize=7.5)
    return save_figure(fig, out_path)


def plot_correctness_diversity_group(df: pd.DataFrame, fig_num: str, subtitle: str, datasets: list[str], out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2), dpi=300)
    sc = None
    cands = [(0.025, 0.02), (-0.025, 0.02), (0.025, -0.04), (-0.025, -0.04), (0.055, 0.045), (-0.055, 0.045), (0.055, -0.065), (-0.055, -0.065), (0.085, 0.075), (-0.085, 0.075), (0.085, -0.095), (-0.085, -0.095), (0.0, 0.075), (0.0, -0.095)]
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df["dataset"] == ds]
        x, y, c = sub["Top-K Average Accuracy"].to_numpy(float), sub["Average Entropy"].to_numpy(float), sub["Average α-NDCG"].to_numpy(float)
        sc = ax.scatter(x, y, c=c, cmap="viridis", vmin=0.0, vmax=0.85, s=62, edgecolors="#1F2933", linewidths=0.6, zorder=4)
        placed = []
        for idx_i in np.argsort(y)[::-1]:
            xi, yi, m = float(x[idx_i]), float(y[idx_i]), str(sub["method"].iloc[idx_i])
            best = (xi + 0.025, yi + 0.02)
            for ox, oy in cands:
                tx, ty = xi + ox, yi + oy
                if 0.02 <= tx <= 0.90 and 0.04 <= ty <= 0.96 and all(abs(tx - px) > 0.145 or abs(ty - py) > 0.055 for px, py in placed):
                    best = (tx, ty); break
            placed.append(best)
            ax.annotate(m, (xi, yi), xytext=best, textcoords="data", ha="right" if best[0] < xi else "left", va="center", fontsize=6.0, arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.45, "shrinkA": 0, "shrinkB": 3.5}, zorder=5)
        if ds in RANDOM_BASELINES:
            ax.axvline(RANDOM_BASELINES[ds], color="#C0392B", ls="--", lw=0.9, label=f"Random baseline ({RANDOM_BASELINES[ds]:.3f})")
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Correct-match fraction@50 (AvgAcc)"); ax.set_ylabel("Normalized Batch Entropy")
        ax.set_title(ds, fontsize=9.0, fontweight="bold"); ax.grid(True, ls=":", alpha=0.35); ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    fig.suptitle(f"Supplementary Figure {fig_num}: Correctness vs. Batch Diversity — {subtitle} (R2 Post-Fix)", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.25, hspace=0.30, top=0.91, bottom=0.08, left=0.08, right=0.88)
    fig.colorbar(sc, cax=fig.add_axes([0.90, 0.10, 0.018, 0.79])).set_label("α-NDCG@50 (α = 0.5)", fontsize=8.0)
    return save_figure(fig, out_path)


def plot_k_sensitivity_dataset(df: pd.DataFrame, fig_num: str, dataset: str, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    ks, kcols = [10, 20, 30, 50, 100], ["#DCE8F5", "#A9CBE8", "#6EA4D6", "#3575B5", "#18467A"]
    sub = df[df["dataset"] == dataset]
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.0), dpi=300, gridspec_kw={"width_ratios": [3.3, 1.0]})
    for r, (col, label) in enumerate([("accuracy", "Retrieval Accuracy"), ("diversity", "Retrieval Diversity"), ("fairness", "Retrieval Fairness")]):
        ax_b, ax_h = axes[r, 0], axes[r, 1]
        piv = sub.pivot(index="method", columns="k", values=col)
        order = piv[50].sort_values(ascending=False).index.tolist()
        piv = piv.loc[order, ks]
        x, w = np.arange(len(order)), 0.155
        for idx, (k, c) in enumerate(zip(ks, kcols)):
            ax_b.bar(x + (idx - 2) * w, piv[k].to_numpy(float), width=w, color=c, edgecolor="#1F2933", lw=0.35, label=f"K={k}")
        ax_b.set_xticks(x); ax_b.set_xticklabels(order, rotation=32, ha="right", fontsize=6.8)
        ax_b.set_ylim(0, 1.05); ax_b.set_ylabel(label, fontsize=8.0); ax_b.grid(axis="y", ls=":", alpha=0.4)
        if r == 0: ax_b.legend(ncol=5, loc="upper right", frameon=False, fontsize=6.8)
        corr = np.array([[1.0 if i == j else float(spearmanr(piv[k1], piv[k2]).statistic) for j, k2 in enumerate(ks)] for i, k1 in enumerate(ks)])
        ax_h.imshow(corr, cmap="Blues", vmin=0.75, vmax=1.0)
        for i in range(len(ks)):
            for j in range(len(ks)):
                ax_h.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6.0, color="white" if corr[i, j] > 0.90 else "#111827")
        ax_h.set_xticks(range(len(ks))); ax_h.set_yticks(range(len(ks)))
        ax_h.set_xticklabels([str(k) for k in ks], fontsize=6.5); ax_h.set_yticklabels([str(k) for k in ks], fontsize=6.5)
        ax_h.set_title("Rank ρ across K", fontsize=7.5)
    fig.suptitle(f"Supplementary Figure {fig_num}: Sensitivity to Retrieval Depth K on {dataset} (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.22, hspace=0.45, top=0.92, bottom=0.10, left=0.07, right=0.97)
    return save_figure(fig, out_path)


def plot_inhouse_ad_modality(csv_path: Path, fig_num: str, modality: str, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=300)
    for r, (mk, mt) in enumerate([("celltype", "Cell Type Only"), ("celltype_disease", "Cell Type + Condition")]):
        sub = df[df["mode"] == mk]
        for c, (col, title, color) in enumerate([("accuracy_composite", "Retrieval Accuracy", "#2B5B84"), ("diversity_composite", "Retrieval Diversity", "#2D8A68"), ("fairness_composite", "Retrieval Fairness", "#C46D28")]):
            ax = axes[r, c]
            s = sub.sort_values(col, ascending=True).reset_index(drop=True)
            y, vals = np.arange(len(s)), s[col].to_numpy(float)
            ax.barh(y, vals, color=color, alpha=0.82, edgecolor="#1F2933", lw=0.4)
            for yi, v in zip(y, vals): ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.0)
            ax.set_yticks(y); ax.set_yticklabels(s["method"], fontsize=6.8); ax.set_xlim(0, 1.05)
            ax.grid(axis="x", ls=":", alpha=0.35); ax.set_title(f"{mt} — {title}", fontsize=8.0, fontweight="bold")
    fig.suptitle(f"Supplementary Figure {fig_num}: In-House AD {modality} Benchmark (R1-Corrected + CellFishing.jl Fix)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.40, hspace=0.34, top=0.90, bottom=0.07, left=0.11, right=0.98)
    return save_figure(fig, out_path)


def draw_ranked_violins(ax: plt.Axes, sub: pd.DataFrame, metric: str, ylabel: str, ylim: tuple[float, float], panel_label: str, title: str) -> None:
    order = sub.groupby("method")[metric].mean().sort_values(ascending=False).index.tolist()
    data = [sub[sub["method"] == m][metric].to_numpy(dtype=float) for m in order]
    pos = np.arange(len(order), dtype=float)
    parts = ax.violinplot(data, positions=pos, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, m in zip(parts["bodies"], order):
        body.set_facecolor("#B0BEC5" if m == "Random" else ("#5BA3C9" if m in FM_METHODS else "#E6A87C"))
        body.set_edgecolor("#1F2933"); body.set_linewidth(0.55); body.set_alpha(0.72)
    rng = np.random.default_rng(7)
    for xi, (vals, m) in enumerate(zip(data, order)):
        ax.scatter(np.full(len(vals), xi) + rng.uniform(-0.14, 0.14, len(vals)), vals, s=7.5, color="#1F2933", alpha=0.55, edgecolors="none", zorder=3)
        ax.hlines(float(np.mean(vals)), xi - 0.24, xi + 0.24, colors="#B83A2D" if m == "Random" else "#111111", lw=1.35, zorder=4)
    ax.set_xticks(pos); ax.set_xticklabels(order, rotation=42, ha="right", fontsize=6.2)
    ax.set_ylabel(ylabel, fontsize=7.0); ax.set_ylim(*ylim); ax.set_xlim(-0.65, len(order) - 0.35)
    ax.grid(axis="y", ls=":", alpha=0.35); ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=4)
    if panel_label:
        ax.text(-0.14, 1.04, panel_label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")
