"""Shared publication-grade Matplotlib styling and path defaults for SCRetrieval figures."""

from __future__ import annotations

import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DATA_DIR = Path(
    os.environ.get("SCRET_SOURCE_DATA_DIR", str(REPO_ROOT / "results" / "source_data"))
)
DEFAULT_OUT_DIR = Path(
    os.environ.get("SCRET_FIGURES_DIR", str(REPO_ROOT / "results" / "figures"))
)

FM_METHODS = {
    "SCimilarity",
    "scFoundation",
    "UCE",
    "scGPT",
    "scMuLan",
    "CellPLM",
    "Geneformer",
}
TM_METHODS = {"PCA", "scVI", "LDVAE", "CellBlast", "CellFishing.jl"}

# Muted Nature-style quantitative palette aligned with Manuscript Figures 2–6
NAVY = "#1F5A8A"
BLUE = "#2B6CB0"
SKY = "#5BA3C9"
ICE = "#A9CBE8"
PALE_BLUE = "#D7E8F5"
BEIGE = "#E3DED4"
SLATE = "#64748B"
BRICK = "#B83A2D"
TEAL = "#2E7D6F"
OCHRE = "#C4732A"

# Prism-matching blue gradient used in Fig 2 / Fig 4 / Fig 5 / Fig 6
CMAP_PRISM_BLUE = LinearSegmentedColormap.from_list(
    "scret_prism_blue",
    ["#DFF0F2", "#C3E5EC", "#9BD3E1", "#4FADD0", "#139AC4", "#0092C1"],
)


def apply_nature_style(base_font: float = 8.0) -> None:
    """Configure clean TrueType vector Arial styling for Nature-grade figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
            "font.size": base_font,
            "axes.titlesize": base_font + 1.0,
            "axes.titleweight": "normal",
            "axes.labelsize": base_font + 0.5,
            "axes.labelweight": "normal",
            "xtick.labelsize": base_font - 0.5,
            "ytick.labelsize": base_font - 0.5,
            "legend.fontsize": base_font - 0.5,
            "axes.edgecolor": "#111111",
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, out_path: Path, dpi: int = 300, pad_inches: float = 0.12) -> Path:
    """Save a Matplotlib figure, creating parent directories if needed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    return out_path
