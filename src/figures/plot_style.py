import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---------- PATHS ----------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without ever writing to the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
PAPER_FIG_DIR = Path(os.environ.get(
    "ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")
))
SUPP_FIG_DIR = Path(os.environ.get(
    "ZAMBIA_TRANCHING_SUPP_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "supplementary")
))

PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
SUPP_FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- GLOBAL STYLE ----------
METHOD_COLORS = {
    "kmeans": "#4C78A8",
    "costbin": "#F58518",
    "vgae": "#54A24B",
}

METHOD_LABELS = {
    "kmeans": "k-means",
    "costbin": "cost-bin",
    "vgae": "VGAE",
}

# Internal GEP technology codes, retained for data lookup.
TECH_COLORS = {
    "Grid2030": "#1f77b4",
    "SA_PV2030": "#ff7f0e",
    "MG_PV_Hybrid2030": "#2ca02c",
    "MG_Hydro2030": "#d62728",
}

# Public-facing technology labels and colours (central contract).
TECHNOLOGY_COLORS = {
    "Grid extension": "#4C78A8",
    "Stand-alone solar PV": "#F58518",
    "Solar PV hybrid mini-grid": "#54A24B",
    "Hydro mini-grid": "#72B7B2",
}

# Maps internal GEP technology codes to public-facing labels.
TECHNOLOGY_LABELS = {
    "Grid2030": "Grid extension",
    "SA_PV2030": "Stand-alone solar PV",
    "MG_PV_Hybrid2030": "Solar PV hybrid mini-grid",
    "MG_Hydro2030": "Hydro mini-grid",
}

PLANNING_LABEL_COLORS = {
    "Grid-favourable": "#4C78A8",
    "Off-grid solar-favourable": "#F58518",
    "Mini-grid candidate": "#54A24B",
    "Mixed transition": "#B279A2",
}

REVIEW_COLOR = "#E45756"

FIG_DPI = 300
SAVE_KWARGS = {"dpi": FIG_DPI, "bbox_inches": "tight"}

def apply_paper_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.8,
        "savefig.dpi": FIG_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

def save_figure(fig, out_base_path: Path):
    fig.savefig(str(out_base_path.with_suffix(".png")), **SAVE_KWARGS)
    fig.savefig(str(out_base_path.with_suffix(".pdf")), bbox_inches="tight")

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def add_panel_label(ax, label):
    ax.text(
        0.01, 0.99, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold"
    )