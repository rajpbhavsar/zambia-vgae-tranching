from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without overwriting the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

NODE_FILE = TABLE_DIR / "planning_units_node_level.csv"
UNIT_FILE = TABLE_DIR / "planning_units_connected_units.csv"
CANDIDATE_FILE = TABLE_DIR / "planning_units_review_candidates.csv"

OUT_PNG = FIG_DIR / "fig10_local_planning_examples.png"
OUT_PDF = FIG_DIR / "fig10_local_planning_examples.pdf"

N_CASES = 2
MIN_CASE_NODES = 30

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


def scatter_category(
    ax,
    df: pd.DataFrame,
    column: str,
    color_map: dict[str, str],
    size: float = 16,
    alpha: float = 0.88,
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


def set_window(ax, xmin: float, xmax: float, ymin: float, ymax: float) -> None:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.18, zorder=0)


def choose_text_corner(
    dfs: list[pd.DataFrame],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    frac: float = 0.55,
) -> tuple[float, float, str, str]:
    """Pick the axes corner with the fewest plotted points, so the summary
    text box does not sit on top of map markers."""
    xspan = xmax - xmin
    yspan = ymax - ymin
    options = {
        (0.03, 0.97, "left", "top"): (xmin, xmin + frac * xspan, ymax - frac * yspan, ymax),
        (0.97, 0.97, "right", "top"): (xmax - frac * xspan, xmax, ymax - frac * yspan, ymax),
        (0.03, 0.03, "left", "bottom"): (xmin, xmin + frac * xspan, ymin, ymin + frac * yspan),
        (0.97, 0.03, "right", "bottom"): (xmax - frac * xspan, xmax, ymin, ymin + frac * yspan),
    }

    best_key = None
    best_count = None
    for key, (x0, x1, y0, y1) in options.items():
        count = 0
        for df in dfs:
            if len(df) == 0:
                continue
            count += int(
                ((df["lon"] >= x0) & (df["lon"] <= x1) & (df["lat"] >= y0) & (df["lat"] <= y1)).sum()
            )
        if best_count is None or count < best_count:
            best_count = count
            best_key = key

    return best_key


def select_cases(units: pd.DataFrame, candidates: pd.DataFrame) -> list[str]:
    selected: list[str] = []

    if len(candidates) > 0:
        ranked_candidates = (
            candidates.groupby("planning_unit_id", as_index=False)
            .agg(
                n_candidates=("settlement_id", "count"),
                candidate_new_connections=("gep_new_connections", "sum"),
                candidate_demand=("demand", "sum"),
            )
            .sort_values(
                ["candidate_new_connections", "n_candidates"],
                ascending=False,
            )
        )

        for uid in ranked_candidates["planning_unit_id"]:
            if uid not in selected:
                selected.append(uid)
            if len(selected) >= N_CASES:
                return selected

    priority = units[
        (units["n_settlements"] >= MIN_CASE_NODES)
        & (units["planning_label"].isin(["mixed_transition", "mini_grid_candidate", "grid_favourable"]))
    ].copy()

    priority = priority.sort_values(
        ["n_settlements", "total_new_connections"],
        ascending=False,
    )

    for uid in priority["planning_unit_id"]:
        if uid not in selected:
            selected.append(uid)
        if len(selected) >= N_CASES:
            break

    return selected


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 8,
            "axes.titlesize": 10,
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

    units = pd.read_csv(UNIT_FILE, low_memory=False)
    units = units[units["method"] == "vgae"].copy()

    candidates = pd.read_csv(CANDIDATE_FILE, low_memory=False)
    candidates = candidates[candidates["method"] == "vgae"].copy() if len(candidates) > 0 else candidates

    selected_ids = select_cases(units, candidates)

    if len(selected_ids) == 0:
        raise ValueError("No local planning-unit examples could be selected.")

    fig, axes = plt.subplots(
        len(selected_ids),
        3,
        figsize=(12.8, 4.5 * len(selected_ids)),
        dpi=200,
    )

    if len(selected_ids) == 1:
        axes = np.array([axes])

    for row_idx, unit_id in enumerate(selected_ids):
        unit_nodes = nodes[nodes["planning_unit_id"] == unit_id].copy()
        unit_info = units[units["planning_unit_id"] == unit_id].iloc[0]

        xmin = float(unit_nodes["lon"].min())
        xmax = float(unit_nodes["lon"].max())
        ymin = float(unit_nodes["lat"].min())
        ymax = float(unit_nodes["lat"].max())

        xpad = max((xmax - xmin) * 0.45, 0.20)
        ypad = max((ymax - ymin) * 0.45, 0.20)

        xmin -= xpad
        xmax += xpad
        ymin -= ypad
        ymax += ypad

        local_nodes = nodes[
            (nodes["lon"] >= xmin)
            & (nodes["lon"] <= xmax)
            & (nodes["lat"] >= ymin)
            & (nodes["lat"] <= ymax)
        ].copy()

        local_candidates = candidates[
            (candidates["lon"] >= xmin)
            & (candidates["lon"] <= xmax)
            & (candidates["lat"] >= ymin)
            & (candidates["lat"] <= ymax)
        ].copy()

        ax1, ax2, ax3 = axes[row_idx]

        ax1.scatter(
            local_nodes["lon"],
            local_nodes["lat"],
            s=5,
            c="lightgrey",
            alpha=0.28,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        scatter_category(ax1, unit_nodes, "gep_technology", TECH_COLORS, size=18, alpha=0.90)
        set_window(ax1, xmin, xmax, ymin, ymax)
        ax1.set_title(f"Case {row_idx + 1}a: original technology", loc="left", fontweight="bold")

        ax2.scatter(
            local_nodes["lon"],
            local_nodes["lat"],
            s=5,
            c="lightgrey",
            alpha=0.28,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        scatter_category(ax2, unit_nodes, "planning_label", LABEL_COLORS, size=18, alpha=0.90)
        set_window(ax2, xmin, xmax, ymin, ymax)
        ax2.set_title(f"Case {row_idx + 1}b: connected planning unit", loc="left", fontweight="bold")

        ax3.scatter(
            local_nodes["lon"],
            local_nodes["lat"],
            s=5,
            c="lightgrey",
            alpha=0.28,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        ax3.scatter(
            unit_nodes["lon"],
            unit_nodes["lat"],
            s=13,
            c="#BDBDBD",
            alpha=0.70,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

        unit_candidates = local_candidates[local_candidates["planning_unit_id"] == unit_id].copy()

        if len(unit_candidates) > 0:
            ax3.scatter(
                unit_candidates["lon"],
                unit_candidates["lat"],
                s=32,
                c="black",
                marker="x",
                linewidths=0.8,
                alpha=0.95,
                rasterized=True,
                zorder=4,
            )

        set_window(ax3, xmin, xmax, ymin, ymax)

        unit_label = LABEL_NAMES.get(unit_info["planning_label"], str(unit_info["planning_label"]))
        dominant_tech = TECH_NAMES.get(
            unit_info["dominant_technology"],
            str(unit_info["dominant_technology"]),
        )

        # Raw planning-unit ID is kept internal only; the figure shows a
        # sequential display name (Planning unit N) instead.
        display_name = f"Planning unit {row_idx + 1}"
        mg_share = unit_info["share_MG_PV_Hybrid2030"] + unit_info.get("share_MG_Hydro2030", 0.0)

        summary_text = (
            f"{display_name}\n"
            f"Label: {unit_label}\n"
            f"Dominant technology: {dominant_tech} "
            f"({unit_info['dominant_technology_share']:.2f})\n"
            f"Technology shares:\n"
            f"Grid {unit_info['share_Grid2030']:.2f} | "
            f"Stand-alone solar {unit_info['share_SA_PV2030']:.2f} | "
            f"Mini-grid {mg_share:.2f}\n"
            f"Settlements: {int(unit_info['n_settlements'])}\n"
            f"Projected connections: {unit_info['total_new_connections'] / 1e3:.1f}k\n"
            f"Weighted LCOE: {unit_info['weighted_lcoe']:.3f} USD/kWh\n"
            f"Mean grid distance: {unit_info['mean_dist_grid_km']:.1f} km"
        )

        text_x, text_y, text_ha, text_va = choose_text_corner(
            [local_nodes, unit_candidates], xmin, xmax, ymin, ymax
        )

        ax3.text(
            text_x,
            text_y,
            summary_text,
            transform=ax3.transAxes,
            ha=text_ha,
            va=text_va,
            fontsize=6.6,
            linespacing=1.35,
            clip_on=True,
            zorder=5,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="white",
                edgecolor="0.70",
                alpha=1.0,
            ),
        )

        ax3.set_title(f"Case {row_idx + 1}c: review candidate nodes", loc="left", fontweight="bold")

    tech_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markersize=6,
            label=TECH_NAMES[label],
        )
        for label, color in TECH_COLORS.items()
    ]

    label_handles = [
        Patch(facecolor=color, edgecolor="none", label=LABEL_NAMES[label])
        for label, color in LABEL_COLORS.items()
    ]

    candidate_handle = [
        Line2D(
            [0],
            [0],
            marker="x",
            color="black",
            linestyle="none",
            markersize=6,
            label="Review candidate nodes",
        )
    ]

    fig.legend(
        handles=tech_handles + label_handles + candidate_handle,
        loc="upper center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 1.02),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")
    print("\nSelected local planning-unit examples (raw ID -> display name):")
    for i, uid in enumerate(selected_ids):
        print(f"Planning unit {i + 1}: {uid}")


if __name__ == "__main__":
    main()
