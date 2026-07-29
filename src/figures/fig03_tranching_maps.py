import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

from src.figures.plot_style import apply_paper_style, save_figure, PAPER_FIG_DIR
from src.figures.map_utils import load_zambia_boundary, dataframe_to_geodf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KMEANS_FILE = PROJECT_ROOT / "data" / "processed" / "zambia_feature_table_2030_kmeans_baseline.csv"
COSTBIN_FILE = PROJECT_ROOT / "data" / "processed" / "zambia_feature_table_2030_costbin_baseline.csv"
VGAE_FILE = PROJECT_ROOT / "data" / "processed" / "zambia_feature_table_2030_vgae_baseline.csv"

OUT_BASE = PAPER_FIG_DIR / "Figure_3_tranching_maps"

# consistent colors across all methods
CLUSTER_COLORS = {
    0: "#4C78A8",  # blue
    1: "#F58518",  # orange
    2: "#54A24B",  # green
    3: "#E45756",  # red
    4: "#72B7B2",  # teal
    5: "#B279A2",  # purple
    6: "#FF9DA6",  # pink
    7: "#9D755D",  # brown
}

# visual tuning
MARKER_SIZE = 6
MARKER_ALPHA = 0.55
BOUNDARY_LINEWIDTH = 0.8


def plot_panel(ax, zambia, gdf, cluster_col, panel_title):
    # Zambia base
    zambia.plot(ax=ax, color="#fbfbfb", edgecolor="black", linewidth=BOUNDARY_LINEWIDTH, zorder=1)

    # plot each tranche
    for cid in sorted(CLUSTER_COLORS.keys()):
        subset = gdf[gdf[cluster_col] == cid]
        if len(subset) == 0:
            continue

        subset.plot(
            ax=ax,
            markersize=MARKER_SIZE,
            color=CLUSTER_COLORS[cid],
            alpha=MARKER_ALPHA,
            linewidth=0,
            zorder=2,
            rasterized=True,
        )

    # redraw boundary on top
    zambia.boundary.plot(ax=ax, color="black", linewidth=BOUNDARY_LINEWIDTH, zorder=3)

    # panel label
    ax.text(
        0.02, 0.98, panel_title,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=13, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.5)
    )

    minx, miny, maxx, maxy = zambia.total_bounds
    ax.set_xlim(minx - 0.3, maxx + 0.3)
    ax.set_ylim(miny - 0.3, maxy + 0.3)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    apply_paper_style()

    zambia = load_zambia_boundary()

    kmeans = pd.read_csv(KMEANS_FILE, low_memory=False)
    costbin = pd.read_csv(COSTBIN_FILE, low_memory=False)
    vgae = pd.read_csv(VGAE_FILE, low_memory=False)

    kmeans = kmeans.dropna(subset=["lat", "lon", "kmeans_cluster"]).copy()
    costbin = costbin.dropna(subset=["lat", "lon", "costbin_cluster"]).copy()
    vgae = vgae.dropna(subset=["lat", "lon", "vgae_cluster"]).copy()

    kmeans_gdf = dataframe_to_geodf(kmeans, lon_col="lon", lat_col="lat")
    costbin_gdf = dataframe_to_geodf(costbin, lon_col="lon", lat_col="lat")
    vgae_gdf = dataframe_to_geodf(vgae, lon_col="lon", lat_col="lat")

    # Landscape 2x2 layout matching the published paper figure: (a) k-means
    # and (b) cost-bin on the upper row, (c) VGAE on the lower-left, and a
    # shared tranche legend in the lower-right cell.
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.9), constrained_layout=False)

    plot_panel(axes[0, 0], zambia, kmeans_gdf, "kmeans_cluster", "(a) k-means")
    plot_panel(axes[0, 1], zambia, costbin_gdf, "costbin_cluster", "(b) cost-bin")
    plot_panel(axes[1, 0], zambia, vgae_gdf, "vgae_cluster", "(c) VGAE")

    legend_ax = axes[1, 1]
    legend_ax.axis("off")

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor=CLUSTER_COLORS[cid],
            markeredgewidth=0,
            alpha=0.9,
            label=str(cid)
        )
        for cid in sorted(CLUSTER_COLORS.keys())
    ]

    legend_ax.legend(
        handles=legend_handles,
        title="Tranche ID",
        loc="center",
        ncol=2,
        frameon=True,
        fontsize=11,
        title_fontsize=12,
        borderpad=1.4,
        labelspacing=1.0,
        columnspacing=1.6,
        handletextpad=0.8,
    )

    plt.subplots_adjust(
        left=0.015,
        right=0.985,
        top=0.98,
        bottom=0.02,
        wspace=0.12,
        hspace=0.05
    )

    save_figure(fig, OUT_BASE)
    plt.close(fig)

    print("Saved:")
    print(OUT_BASE.with_suffix(".png"))
    print(OUT_BASE.with_suffix(".pdf"))


if __name__ == "__main__":
    main()