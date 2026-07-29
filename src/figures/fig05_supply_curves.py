import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without overwriting the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUPPLY_CURVE_FILE = TABLE_DIR / "all_methods_supply_curves.csv"
SUMMARY_FILE = TABLE_DIR / "supply_curve_summary.csv"

OUT_PNG = FIG_DIR / "fig05_supply_curves.png"
OUT_PDF = FIG_DIR / "fig05_supply_curves.pdf"

# -----------------------------
# Load data
# -----------------------------
curves = pd.read_csv(SUPPLY_CURVE_FILE)
summary = pd.read_csv(SUMMARY_FILE)

# -----------------------------
# Detect LCOE column robustly
# -----------------------------
possible_lcoe_cols = [
    "weighted_gep_lcoe",
    "mean_gep_lcoe",
    "avg_gep_lcoe",
    "gep_lcoe",
]
lcoe_col = None
for c in possible_lcoe_cols:
    if c in curves.columns:
        lcoe_col = c
        break

if lcoe_col is None:
    raise ValueError(
        f"No LCOE column found in {SUPPLY_CURVE_FILE.name}. "
        f"Checked: {possible_lcoe_cols}"
    )

# -----------------------------
# Style
# -----------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 10.5,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

method_order = ["kmeans", "costbin", "vgae"]
method_labels = {
    "kmeans": "k-means",
    "costbin": "cost-bin",
    "vgae": "VGAE",
}
method_colors = {
    "kmeans": "#4C78A8",   # blue
    "costbin": "#F58518",  # orange
    "vgae": "#54A24B",     # green
}

# neutral colors for panel (b)
bar_colors = {
    "max_lcoe_jump": "#5B84B1",   # darker muted blue
    "std_lcoe_jump": "#A8C0D8",   # pale blue-grey
}

# -----------------------------
# Create figure
# -----------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=200)
ax1, ax2 = axes

# =========================================================
# Panel (a): Supply curves
# =========================================================
for method in method_order:
    dfm = curves[curves["method"] == method].copy()
    dfm = dfm.sort_values("tranche_rank")

    x = dfm["cum_new_connections"].values / 1e6  # million
    y = dfm[lcoe_col].values

    # prepend zero so step starts cleanly
    x_plot = np.insert(x, 0, 0.0)
    y_plot = np.insert(y, 0, y[0])

    ax1.step(
        x_plot,
        y_plot,
        where="post",
        linewidth=2.0,
        color=method_colors[method],
        zorder=3
    )

    # dots at actual tranche points
    ax1.scatter(
        x,
        y,
        s=22,
        color=method_colors[method],
        edgecolor="white",
        linewidth=0.4,
        zorder=4
    )

ax1.set_xlabel("Cumulative projected new connections (million)")
ax1.set_ylabel("Weighted tranche LCOE (USD/kWh)")
ax1.grid(True, alpha=0.25, zorder=0)
ax1.text(
    0.01, 0.98, "(a)",
    transform=ax1.transAxes,
    ha="left", va="top",
    fontsize=13, fontweight="bold"
)

# legend above panel (a), not centered across whole figure
method_handles = [
    Line2D([0], [0], color=method_colors[m], lw=2.5, marker='o',
           markersize=5, label=method_labels[m])
    for m in method_order
]

ax1.legend(
    handles=method_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=3,
    frameon=True,
    borderpad=0.4,
    handlelength=2.0,
    columnspacing=1.2
)

# =========================================================
# Panel (b): Smoothness metrics
# =========================================================
summary = summary.copy()
summary["method"] = pd.Categorical(summary["method"], categories=method_order, ordered=True)
summary = summary.sort_values("method")

xpos = np.arange(len(summary))
width = 0.28

bars1 = ax2.bar(
    xpos - width / 2,
    summary["max_lcoe_jump"],
    width=width,
    color=bar_colors["max_lcoe_jump"],
    label="Max LCOE jump",
    zorder=3
)

bars2 = ax2.bar(
    xpos + width / 2,
    summary["std_lcoe_jump"],
    width=width,
    color=bar_colors["std_lcoe_jump"],
    label="Std. dev. of LCOE jumps",
    zorder=3
)

ax2.set_xticks(xpos)
ax2.set_xticklabels([method_labels[m] for m in summary["method"]])
ax2.set_ylabel("LCOE-jump metric (USD/kWh)")
ax2.grid(True, axis="y", alpha=0.25, zorder=0)
ax2.text(
    0.01, 0.98, "(b)",
    transform=ax2.transAxes,
    ha="left", va="top",
    fontsize=13, fontweight="bold"
)

# panel (b) local legend
ax2.legend(
    loc="upper right",
    frameon=True,
    borderpad=0.4,
    handlelength=1.5
)

# -----------------------------
# Annotation: pathological jumps + monotonicity
# -----------------------------
ymax = max(summary["max_lcoe_jump"].max(), summary["std_lcoe_jump"].max())
ax2.set_ylim(0, ymax * 1.32)

for i, (_, row) in enumerate(summary.iterrows()):
    x_annot = xpos[i] - width / 2
    y_annot = row["max_lcoe_jump"]

    txt = f"Pathological jumps: {int(row['pathological_lcoe_jumps'])}"

    extra_offset = 14 if i == 0 else 10

    ax2.annotate(
        txt,
        xy=(x_annot, y_annot),
        xytext=(0, extra_offset),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="white",
            edgecolor="none",
            alpha=0.85
        )
    )

# -----------------------------
# Layout + save
# -----------------------------
plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
plt.savefig(OUT_PDF, bbox_inches="tight")
plt.close()

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")
print(f"Used LCOE column: {lcoe_col}")