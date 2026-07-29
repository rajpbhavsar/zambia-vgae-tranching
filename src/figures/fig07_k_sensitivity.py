import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.figures.plot_style import METHOD_COLORS, METHOD_LABELS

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

IN_FILE = TABLE_DIR / "k_sensitivity_metrics.csv"
OUT_PNG = FIG_DIR / "fig07_k_sensitivity.png"
OUT_PDF = FIG_DIR / "fig07_k_sensitivity.pdf"

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(IN_FILE)

# -----------------------------
# Style
# -----------------------------
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

method_order = ["kmeans", "costbin", "vgae"]
method_labels = METHOD_LABELS
method_colors = METHOD_COLORS

k_order = [6, 8, 10, 12]

# -----------------------------
# Figure and axes
# -----------------------------
fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.1), dpi=200)
axes = axes.flatten()

metrics = [
    ("weighted_largest_component_share", "Weighted largest-component share", False),
    ("mean_connected_components", "Mean connected components per tranche", True),
    ("max_lcoe_jump", "Maximum adjacent LCOE jump (USD/kWh)", False),
    ("std_lcoe_jump", "LCOE-jump standard deviation (USD/kWh)", False),
]

panel_labels = ["(a)", "(b)", "(c)", "(d)"]

# -----------------------------
# Helper for clean panel labels
# -----------------------------
def add_panel_label(ax, label):
    ax.text(
        0.02, 0.96, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=13,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.9
        ),
        zorder=10,
        clip_on=False,
    )

# -----------------------------
# Plot each panel
# -----------------------------
for ax, (metric, ylabel, log_y), panel in zip(axes, metrics, panel_labels):
    for method in method_order:
        dfi = df[df["method"] == method].copy().sort_values("K")

        ax.plot(
            dfi["K"],
            dfi[metric],
            marker="o",
            linewidth=1.8,
            markersize=4.2,
            color=method_colors[method],
            label=method_labels[method],
            zorder=3,
        )

    ax.set_xlabel("Number of tranches, K")
    ax.set_ylabel(ylabel)
    ax.set_xticks(k_order)
    ax.grid(True, alpha=0.25, zorder=0)

    if log_y:
        ax.set_yscale("log")

    add_panel_label(ax, panel)

# -----------------------------
# Common legend
# -----------------------------
legend_handles = [
    Line2D(
        [0], [0],
        color=method_colors[m],
        marker="o",
        linewidth=1.8,
        markersize=4.2,
        label=method_labels[m]
    )
    for m in method_order
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    ncol=3,
    frameon=True,
    bbox_to_anchor=(0.5, 0.99),
)

# -----------------------------
# Layout + save
# -----------------------------
plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
plt.savefig(OUT_PDF, bbox_inches="tight")
plt.close()

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")
print(f"Loaded metrics from: {IN_FILE}")
print("\nK-sensitivity metrics:")
print(df.sort_values(["K", "method"]).to_string(index=False))