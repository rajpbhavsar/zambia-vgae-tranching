import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.figures.plot_style import TECHNOLOGY_COLORS, TECHNOLOGY_LABELS

# =========================================================
# Paths
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without overwriting the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUPPLY_FILE = TABLE_DIR / "vgae_supply_curve.csv"
VGAE_BASELINE_FILE = DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv"

OUT_PNG = FIG_DIR / "fig06_vgae_tranche_profiles.png"
OUT_PDF = FIG_DIR / "fig06_vgae_tranche_profiles.pdf"

# =========================================================
# Style
# =========================================================
plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "legend.fontsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

TECH_ORDER = ["Grid2030", "SA_PV2030", "MG_PV_Hybrid2030", "MG_Hydro2030"]

# Public-facing labels/colours come from the central style contract.
TECH_LABELS = TECHNOLOGY_LABELS
TECH_COLORS = {code: TECHNOLOGY_COLORS[label] for code, label in TECHNOLOGY_LABELS.items()}

HEATMAP_COLS = [
    "total_population",
    "total_demand",
    "mean_solar_ghi",
    "mean_dist_grid_km",
    "weighted_gep_lcoe",
    "total_gep_investment_cost",
    "total_new_connections",
]

# The internal solar_ghi column is the DRE pv_value field (confirmed
# exact row-wise match) and represents PV output potential, not
# horizontal irradiance, so it is labelled as PVOUT here. The internal
# column name solar_ghi is unchanged.
HEATMAP_LABELS = [
    "Population",
    "Demand",
    "PVOUT (kWh/kWp/day)",
    "Dist. to grid",
    "Tranche LCOE (USD/kWh)",
    "Total investment",
    "New conn.",
]

# =========================================================
# Load data
# =========================================================
supply = pd.read_csv(SUPPLY_FILE)
vgae_nodes = pd.read_csv(VGAE_BASELINE_FILE)

if "method" in supply.columns:
    supply = supply[supply["method"].str.lower() == "vgae"].copy()

# =========================================================
# Robust column checks
# =========================================================
required_supply_cols = {
    "cluster_id",
    "tranche_rank",
    "weighted_gep_lcoe",
    "total_gep_investment_cost",
    "total_new_connections",
    "total_demand",
    "total_population",
}
missing_supply = required_supply_cols - set(supply.columns)
if missing_supply:
    raise ValueError(f"Missing columns in {SUPPLY_FILE.name}: {missing_supply}")

if "vgae_cluster" not in vgae_nodes.columns:
    raise ValueError(f"'vgae_cluster' not found in {VGAE_BASELINE_FILE.name}")

if "gep_technology" not in vgae_nodes.columns:
    raise ValueError(f"'gep_technology' not found in {VGAE_BASELINE_FILE.name}")

if "mean_solar_ghi" not in supply.columns:
    if "solar_ghi" in vgae_nodes.columns:
        solar_map = vgae_nodes.groupby("vgae_cluster")["solar_ghi"].mean()
        supply["mean_solar_ghi"] = supply["cluster_id"].map(solar_map)
    else:
        raise ValueError("Could not find PV output potential information.")

if "mean_dist_grid_km" not in supply.columns:
    if "dist_grid_km" in vgae_nodes.columns:
        dist_map = vgae_nodes.groupby("vgae_cluster")["dist_grid_km"].mean()
        supply["mean_dist_grid_km"] = supply["cluster_id"].map(dist_map)
    else:
        raise ValueError("Could not find dist_grid_km information.")

# =========================================================
# Build tranche table
# Internal ranking stays 1..8
# Display labels become 0..7
# =========================================================
tranche_table = supply.copy()
tranche_table = tranche_table.sort_values("tranche_rank").reset_index(drop=True)
tranche_table["display_tranche"] = tranche_table["tranche_rank"] - 1

cluster_to_rank = dict(zip(tranche_table["cluster_id"], tranche_table["tranche_rank"]))
cluster_to_display = dict(zip(tranche_table["cluster_id"], tranche_table["display_tranche"]))

vgae_nodes["tranche_rank_internal"] = vgae_nodes["vgae_cluster"].map(cluster_to_rank)
vgae_nodes["tranche_id"] = vgae_nodes["vgae_cluster"].map(cluster_to_display)

# =========================================================
# Heatmap table
# =========================================================
heatmap_df = tranche_table[[
    "display_tranche",
    "total_population",
    "total_demand",
    "mean_solar_ghi",
    "mean_dist_grid_km",
    "weighted_gep_lcoe",
    "total_gep_investment_cost",
    "total_new_connections",
]].copy()

heatmap_print_df = heatmap_df.rename(columns={
    "display_tranche": "tranche_id",
    "total_population": "population",
    "total_demand": "demand",
    "mean_solar_ghi": "solar_ghi",
    "mean_dist_grid_km": "dist_grid_km",
    "weighted_gep_lcoe": "tranche_lcoe",
    "total_gep_investment_cost": "tranche_total_inv_cost",
    "total_new_connections": "tranche_total_new_conn",
})

heatmap_vals = heatmap_df[[
    "total_population",
    "total_demand",
    "mean_solar_ghi",
    "mean_dist_grid_km",
    "weighted_gep_lcoe",
    "total_gep_investment_cost",
    "total_new_connections",
]].copy()

heatmap_norm = heatmap_vals.copy()
for col in heatmap_norm.columns:
    col_min = heatmap_norm[col].min()
    col_max = heatmap_norm[col].max()
    if np.isclose(col_max, col_min):
        heatmap_norm[col] = 0.5
    else:
        heatmap_norm[col] = (heatmap_norm[col] - col_min) / (col_max - col_min)

# =========================================================
# Technology composition table
# =========================================================
tech_counts = (
    vgae_nodes.groupby(["tranche_id", "gep_technology"])
    .size()
    .unstack(fill_value=0)
)

for tech in TECH_ORDER:
    if tech not in tech_counts.columns:
        tech_counts[tech] = 0

tech_counts = tech_counts[TECH_ORDER]
tech_shares = tech_counts.div(tech_counts.sum(axis=1), axis=0).reset_index()
tech_shares = tech_shares.sort_values("tranche_id").reset_index(drop=True)

# =========================================================
# Plot
# Stacked full-width panels (rather than side-by-side) so the figure
# stays readable at final single-column print width: a wide two-panel
# row shrinks fonts far below Elsevier's ~6pt artwork minimum once
# scaled to \textwidth, whereas a narrower stacked layout does not.
# =========================================================
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(8.6, 12.6), dpi=200,
    gridspec_kw={"height_ratios": [1.0, 1.05]},
)

# Panel (a): Heatmap
im = ax1.imshow(
    heatmap_norm.values,
    aspect="auto",
    cmap="viridis",
    vmin=0,
    vmax=1
)

ax1.set_xticks(np.arange(len(HEATMAP_LABELS)))
ax1.set_xticklabels(HEATMAP_LABELS, rotation=30, ha="right", fontsize=13)

ax1.set_yticks(np.arange(len(heatmap_print_df)))
ax1.set_yticklabels([f"T{i}" for i in heatmap_print_df["tranche_id"]])

ax1.set_ylabel("VGAE tranche ID")

ax1.set_xticks(np.arange(-0.5, len(HEATMAP_LABELS), 1), minor=True)
ax1.set_yticks(np.arange(-0.5, len(heatmap_print_df), 1), minor=True)
ax1.grid(which="minor", color="white", linestyle="-", linewidth=0.8, alpha=0.6)
ax1.tick_params(which="minor", bottom=False, left=False)

ax1.set_title("(a)", loc="left", fontweight="bold", fontsize=17, pad=12)

cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
cbar.set_label("Within-figure normalized value", fontsize=13)
cbar.ax.tick_params(labelsize=12)

# Panel (b): Technology composition
x = np.arange(len(tech_shares))
bottom = np.zeros(len(tech_shares))

for tech in TECH_ORDER:
    values = tech_shares[tech].values
    ax2.bar(
        x,
        values,
        bottom=bottom,
        color=TECH_COLORS[tech],
        width=0.72,
        label=TECH_LABELS[tech]
    )
    bottom += values

ax2.set_xticks(x)
ax2.set_xticklabels([f"T{i}" for i in tech_shares["tranche_id"]])
ax2.set_xlabel("VGAE tranche ID")
ax2.set_ylabel("Technology share")
ax2.set_title("Technology composition by tranche", loc="center", fontsize=14, pad=14)
ax2.set_title("(b)", loc="left", fontweight="bold", fontsize=17, pad=14)
ax2.set_ylim(0, 1.06)
ax2.grid(True, axis="y", alpha=0.25)

ax2.legend(
    loc="lower center",
    ncol=2,
    frameon=True,
    fontsize=12.5,
    columnspacing=1.2,
    handletextpad=0.5,
    bbox_to_anchor=(0.5, 1.14)
)

fig.subplots_adjust(left=0.11, right=0.99, top=0.97, bottom=0.06, hspace=0.62)

plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
plt.close()

# =========================================================
# Console output
# =========================================================
tranche_print = tranche_table[[
    "display_tranche",
    "cluster_id",
    "weighted_gep_lcoe",
    "total_gep_investment_cost",
    "total_new_connections",
    "total_demand",
    "total_population",
]].copy()

tranche_print = tranche_print.rename(columns={
    "display_tranche": "tranche_id",
    "cluster_id": "vgae_cluster",
})

tech_print = tech_shares.copy()
tech_print = tech_print.rename(columns=TECH_LABELS)

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_PDF}")

print("\nTranche ordering table:")
print(tranche_print.to_string(index=False))

print("\nHeatmap raw values by tranche:")
print(heatmap_print_df.to_string(index=False))

print("\nTechnology composition by tranche:")
print(tech_print.to_string(index=False))
