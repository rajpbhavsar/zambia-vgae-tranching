from __future__ import annotations

import os
from pathlib import Path
import textwrap

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    import geopandas as gpd
except ImportError:
    gpd = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without overwriting the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

NODE_FILE = TABLE_DIR / "planning_units_node_level.csv"
CANDIDATE_FILE = TABLE_DIR / "planning_units_review_candidates.csv"
SUMMARY_FILE = TABLE_DIR / "planning_units_review_candidate_summary.csv"

OUT_PNG = FIG_DIR / "fig08_planning_units_map.png"
OUT_PDF = FIG_DIR / "fig08_planning_units_map.pdf"

BOUNDARY_CANDIDATES = [
    PROJECT_ROOT / "data" / "external" / "natural_earth" / "ne_10m_admin_0_countries.shp",
    PROJECT_ROOT / "data" / "external" / "natural_earth" / "ne_110m_admin_0_countries.shp",
]

TECH_COLORS = {
    "Grid2030": "#4C78A8",
    "SA_PV2030": "#F58518",
    "MG_PV_Hybrid2030": "#54A24B",
    "MG_Hydro2030": "#D62728",
}

TECH_NAMES = {
    "Grid2030": "Grid extension",
    "SA_PV2030": "Stand-alone solar PV",
    "MG_PV_Hybrid2030": "Solar PV hybrid mini-grid",
    "MG_Hydro2030": "Hydro mini-grid",
}

LABEL_COLORS = {
    "grid_favourable": "#4C78A8",
    "offgrid_solar_favourable": "#F58518",
    "mini_grid_candidate": "#54A24B",
    "mixed_transition": "#7F7F7F",
}

LABEL_NAMES = {
    "grid_favourable": "Grid-favourable",
    "offgrid_solar_favourable": "Off-grid solar-favourable",
    "mini_grid_candidate": "Mini-grid candidate",
    "mixed_transition": "Mixed transition",
}

# Diagnostic review categories: original point-level technology observed
# within a connected planning unit dominated by a different technology.
# Wording avoids "->"/"to" phrasing that would imply automatic
# reassignment (raw codes come from the "<original> -> <dominant>"
# review_transition values in planning_units_review_candidate_summary.csv).
REVIEW_CATEGORY_NAMES = {
    "SA_PV2030 -> Grid2030": "Stand-alone solar PV within grid-dominant units",
    "MG_PV_Hybrid2030 -> Grid2030": "Solar PV hybrid mini-grid within grid-dominant units",
    "Grid2030 -> SA_PV2030": "Grid extension within stand-alone-solar-dominant units",
    "MG_PV_Hybrid2030 -> SA_PV2030": "Solar PV hybrid mini-grid within stand-alone-solar-dominant units",
    "SA_PV2030 -> MG_PV_Hybrid2030": "Stand-alone solar PV within mini-grid-dominant units",
    "MG_Hydro2030 -> Grid2030": "Hydro mini-grid within grid-dominant units",
}


def pretty_transition(value: str) -> str:
    """Convert a raw review_transition code into a descriptive review category."""
    if not isinstance(value, str):
        return str(value)

    if value in REVIEW_CATEGORY_NAMES:
        return REVIEW_CATEGORY_NAMES[value]

    # Fallback for any transition not in the known set: still avoid
    # arrow/"to" notation that implies reassignment.
    if " -> " in value:
        original, dominant = value.split(" -> ", 1)
        original_name = TECH_NAMES.get(original, original)
        dominant_name = TECH_NAMES.get(dominant, dominant)
        return f"{original_name} within {dominant_name}-dominant units"

    return value


def load_zambia_boundary():
    if gpd is None:
        return None

    for path in BOUNDARY_CANDIDATES:
        if not path.exists():
            continue

        world = gpd.read_file(path)
        name_col = "ADMIN" if "ADMIN" in world.columns else "NAME"
        zambia = world[world[name_col].astype(str).str.lower() == "zambia"]

        if len(zambia) > 0:
            return zambia

    return None


def plot_boundary(ax, boundary) -> None:
    if boundary is not None:
        boundary.boundary.plot(ax=ax, color="black", linewidth=0.6, zorder=5)


def set_map_limits(ax, df: pd.DataFrame) -> None:
    xmin = float(df["lon"].min()) - 0.5
    xmax = float(df["lon"].max()) + 0.5
    ymin = float(df["lat"].min()) - 0.5
    ymax = float(df["lat"].max()) + 0.5

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)


def scatter_by_category(
    ax,
    df: pd.DataFrame,
    column: str,
    color_map: dict[str, str],
    size: float = 2.0,
    alpha: float = 0.75,
) -> None:
    for category, color in color_map.items():
        sub = df[df[column] == category]
        if len(sub) == 0:
            continue

        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=size,
            c=color,
            alpha=alpha,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    nodes = pd.read_csv(NODE_FILE, low_memory=False)
    nodes = nodes[nodes["method"] == "vgae"].copy()

    candidates = pd.read_csv(CANDIDATE_FILE, low_memory=False)
    candidates = candidates[candidates["method"] == "vgae"].copy() if len(candidates) > 0 else candidates

    summary = pd.read_csv(SUMMARY_FILE, low_memory=False)
    summary = summary[summary["method"] == "vgae"].copy() if len(summary) > 0 else summary

    boundary = load_zambia_boundary()

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.3), dpi=200)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    scatter_by_category(ax_a, nodes, "gep_technology", TECH_COLORS, size=2.0, alpha=0.70)
    plot_boundary(ax_a, boundary)
    set_map_limits(ax_a, nodes)
    ax_a.set_title("(a) Original technology assignment", loc="left", fontweight="bold")

    scatter_by_category(ax_b, nodes, "planning_label", LABEL_COLORS, size=2.0, alpha=0.75)
    plot_boundary(ax_b, boundary)
    set_map_limits(ax_b, nodes)
    ax_b.set_title("(b) VGAE connected planning-unit label", loc="left", fontweight="bold")

    ax_c.scatter(
        nodes["lon"],
        nodes["lat"],
        s=1.4,
        c="lightgrey",
        alpha=0.35,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )

    if len(candidates) > 0:
        ax_c.scatter(
            candidates["lon"],
            candidates["lat"],
            s=8,
            c="black",
            marker="x",
            linewidths=0.5,
            alpha=0.85,
            rasterized=True,
            zorder=4,
        )

    plot_boundary(ax_c, boundary)
    set_map_limits(ax_c, nodes)
    ax_c.set_title("(c) Review candidate nodes", loc="left", fontweight="bold")

    if len(summary) > 0:
        h = summary.sort_values("total_new_connections", ascending=True).copy()
        if len(h) > 10:
            h = h.tail(10)

        h["transition_display"] = h["review_transition"].apply(pretty_transition)
        h["transition_display_wrapped"] = h["transition_display"].apply(
            lambda x: "\n".join(textwrap.wrap(x, width=34))
        )

        y = range(len(h))
        xvals = h["total_new_connections"] / 1e6

        ax_d.barh(
            list(y),
            xvals,
            color="#6B6B6B",
            alpha=0.85,
            zorder=3,
        )
        ax_d.set_yticks(list(y))
        ax_d.set_yticklabels(h["transition_display_wrapped"])
        ax_d.set_xlabel("Candidate new connections (million)")
        ax_d.grid(True, axis="x", alpha=0.25, zorder=0)
        ax_d.set_title("(d) Candidate review volume by transition", loc="left", fontweight="bold")

        max_x = float(xvals.max()) if len(xvals) > 0 else 0.0
        ax_d.set_xlim(0, max_x * 1.42)

        label_offset = max(max_x * 0.025, 0.0004)
        for i, (_, row) in enumerate(h.iterrows()):
            xpos = (row["total_new_connections"] / 1e6) + label_offset
            ax_d.text(
                xpos,
                i,
                f"n={int(row['n_nodes'])}",
                va="center",
                ha="left",
                fontsize=8,
                clip_on=False,
            )

        ax_d.tick_params(axis="y", pad=3)

    else:
        ax_d.text(
            0.5,
            0.5,
            "No candidates under current thresholds",
            ha="center",
            va="center",
            transform=ax_d.transAxes,
        )
        ax_d.set_axis_off()
        ax_d.set_title("(d) Candidate review volume by transition", loc="left", fontweight="bold")

    tech_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markersize=5,
            label=TECH_NAMES[label],
        )
        for label, color in TECH_COLORS.items()
    ]

    label_handles = [
        Patch(facecolor=color, edgecolor="none", label=LABEL_NAMES[label])
        for label, color in LABEL_COLORS.items()
    ]

    review_handle = [
        Line2D(
            [0],
            [0],
            marker="x",
            color="black",
            linestyle="none",
            markersize=5,
            label="Review candidate nodes",
        )
    ]

    ax_a.legend(handles=tech_handles, loc="upper left", frameon=True)
    ax_b.legend(handles=label_handles, loc="upper left", frameon=True)
    ax_c.legend(handles=review_handle, loc="upper left", frameon=True)

    plt.tight_layout()
    fig.subplots_adjust(left=0.10, right=0.98, wspace=0.36, hspace=0.25)

    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    main()
