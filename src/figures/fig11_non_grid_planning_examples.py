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

OUT_PNG = FIG_DIR / "fig11_non_grid_planning_examples.png"
OUT_PDF = FIG_DIR / "fig11_non_grid_planning_examples.pdf"

OLD_CASE3_TO_EXCLUDE = "vgae_t4_u3"
PREFERRED_CASE4_TO_RETAIN = "vgae_t7_u78"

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


def add_mg_share(units: pd.DataFrame) -> pd.DataFrame:
    units = units.copy()
    hydro_col = "share_MG_Hydro2030"
    if hydro_col not in units.columns:
        units[hydro_col] = 0.0

    units["share_mg_total"] = (
        pd.to_numeric(units["share_MG_PV_Hybrid2030"], errors="coerce").fillna(0)
        + pd.to_numeric(units[hydro_col], errors="coerce").fillna(0)
    )
    units["share_grid"] = pd.to_numeric(units["share_Grid2030"], errors="coerce").fillna(0)
    units["share_sa"] = pd.to_numeric(units["share_SA_PV2030"], errors="coerce").fillna(0)
    units["n_settlements"] = pd.to_numeric(units["n_settlements"], errors="coerce").fillna(0)
    units["total_new_connections"] = pd.to_numeric(units["total_new_connections"], errors="coerce").fillna(0)
    return units


def choose_case3_mini_grid_relevant(units: pd.DataFrame, exclude_ids: set[str]) -> str:
    base = units[
        (units["n_settlements"] >= MIN_CASE_NODES)
        & (~units["planning_unit_id"].isin(exclude_ids))
    ].copy()

    if len(base) == 0:
        raise ValueError("No candidate planning units available for Case 3.")

    p1 = base[
        (base["dominant_technology"].isin(["MG_PV_Hybrid2030", "MG_Hydro2030"]))
        & (base["share_mg_total"] >= 0.25)
    ].copy()

    if len(p1) > 0:
        p1 = p1.sort_values(
            ["share_mg_total", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p1.iloc[0]["planning_unit_id"])

    p2 = base[
        (base["planning_label"] == "mini_grid_candidate")
        & (base["share_mg_total"] >= 0.25)
        & (base["share_grid"] < 0.50)
    ].copy()

    if len(p2) > 0:
        p2 = p2.sort_values(
            ["share_mg_total", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p2.iloc[0]["planning_unit_id"])

    p3 = base[
        (base["planning_label"] == "mixed_transition")
        & (base["share_mg_total"] >= 0.20)
    ].copy()

    if len(p3) > 0:
        p3 = p3.sort_values(
            ["share_mg_total", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p3.iloc[0]["planning_unit_id"])

    p4 = base[
        base["planning_label"].isin(
            ["mini_grid_candidate", "mixed_transition", "offgrid_solar_favourable"]
        )
    ].copy()

    if len(p4) > 0:
        p4 = p4.sort_values(
            ["share_mg_total", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p4.iloc[0]["planning_unit_id"])

    fallback = base.sort_values(
        ["share_mg_total", "total_new_connections", "n_settlements"],
        ascending=False,
    )
    return str(fallback.iloc[0]["planning_unit_id"])


def choose_case4_offgrid(units: pd.DataFrame, exclude_ids: set[str]) -> str:
    preferred = units[units["planning_unit_id"] == PREFERRED_CASE4_TO_RETAIN]
    if len(preferred) > 0 and PREFERRED_CASE4_TO_RETAIN not in exclude_ids:
        return PREFERRED_CASE4_TO_RETAIN

    base = units[
        (units["n_settlements"] >= MIN_CASE_NODES)
        & (~units["planning_unit_id"].isin(exclude_ids))
    ].copy()

    p1 = base[
        (base["planning_label"] == "offgrid_solar_favourable")
        & (base["dominant_technology"] == "SA_PV2030")
    ].copy()

    if len(p1) > 0:
        p1 = p1.sort_values(
            ["share_sa", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p1.iloc[0]["planning_unit_id"])

    p2 = base[base["planning_label"] == "offgrid_solar_favourable"].copy()

    if len(p2) > 0:
        p2 = p2.sort_values(
            ["share_sa", "total_new_connections", "n_settlements"],
            ascending=False,
        )
        return str(p2.iloc[0]["planning_unit_id"])

    raise ValueError("No off-grid solar case found for Case 4.")


def plot_case(
    axes_row,
    case_no: int,
    unit_id: str,
    nodes: pd.DataFrame,
    units: pd.DataFrame,
    review_candidates: pd.DataFrame,
) -> None:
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

    local_review = review_candidates[
        (review_candidates["lon"] >= xmin)
        & (review_candidates["lon"] <= xmax)
        & (review_candidates["lat"] >= ymin)
        & (review_candidates["lat"] <= ymax)
    ].copy()

    unit_review = local_review[local_review["planning_unit_id"] == unit_id].copy()

    ax1, ax2, ax3 = axes_row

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
    ax1.set_title(f"Case {case_no}a: original technology", loc="left", fontweight="bold")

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
    ax2.set_title(f"Case {case_no}b: connected planning unit", loc="left", fontweight="bold")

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

    if len(unit_review) > 0:
        ax3.scatter(
            unit_review["lon"],
            unit_review["lat"],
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
    display_name = f"Planning unit {case_no}"

    summary_text = (
        f"{display_name}\n"
        f"Label: {unit_label}\n"
        f"Dominant technology: {dominant_tech} "
        f"({unit_info['dominant_technology_share']:.2f})\n"
        f"Technology shares:\n"
        f"Grid {unit_info['share_Grid2030']:.2f} | "
        f"Stand-alone solar {unit_info['share_SA_PV2030']:.2f} | "
        f"Mini-grid {unit_info['share_mg_total']:.2f}\n"
        f"Settlements: {int(unit_info['n_settlements'])}\n"
        f"Projected connections: {unit_info['total_new_connections'] / 1e3:.1f}k\n"
        f"Weighted LCOE: {unit_info['weighted_lcoe']:.3f} USD/kWh\n"
        f"Mean grid distance: {unit_info['mean_dist_grid_km']:.1f} km"
    )

    text_x, text_y, text_ha, text_va = choose_text_corner(
        [local_nodes, unit_review], xmin, xmax, ymin, ymax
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

    ax3.set_title(f"Case {case_no}c: review candidate nodes", loc="left", fontweight="bold")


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
    units = add_mg_share(units)

    review_candidates = pd.read_csv(CANDIDATE_FILE, low_memory=False)
    review_candidates = (
        review_candidates[review_candidates["method"] == "vgae"].copy()
        if len(review_candidates) > 0
        else review_candidates
    )

    exclude_ids = {OLD_CASE3_TO_EXCLUDE}

    case3_id = choose_case3_mini_grid_relevant(units, exclude_ids=exclude_ids)
    exclude_ids.add(case3_id)

    case4_id = choose_case4_offgrid(units, exclude_ids=exclude_ids)

    selected_ids = [case3_id, case4_id]
    case_numbers = [3, 4]

    fig, axes = plt.subplots(
        len(selected_ids),
        3,
        figsize=(12.8, 4.5 * len(selected_ids)),
        dpi=200,
    )

    if len(selected_ids) == 1:
        axes = np.array([axes])

    for row_idx, unit_id in enumerate(selected_ids):
        plot_case(
            axes_row=axes[row_idx],
            case_no=case_numbers[row_idx],
            unit_id=unit_id,
            nodes=nodes,
            units=units,
            review_candidates=review_candidates,
        )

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

    print("\nSelected non-grid planning-unit examples (raw ID -> display name):")
    for uid, case_no in zip(selected_ids, case_numbers):
        info = units[units["planning_unit_id"] == uid].iloc[0]
        dominant_tech = TECH_NAMES.get(info["dominant_technology"], info["dominant_technology"])
        print(
            f"Planning unit {case_no}: {uid} | {info['planning_label']} | "
            f"dominant={dominant_tech} "
            f"({info['dominant_technology_share']:.2f}) | "
            f"grid={info['share_grid']:.2f} | "
            f"SA={info['share_sa']:.2f} | "
            f"MG={info['share_mg_total']:.2f} | "
            f"n={int(info['n_settlements'])} | "
            f"connections={info['total_new_connections']:.1f}"
        )


if __name__ == "__main__":
    main()
