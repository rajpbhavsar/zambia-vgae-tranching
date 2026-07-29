from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without overwriting the frozen
# reference figures under results/figures/paper/. Unset -> unchanged default behaviour.
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUPPLY_FILE = TABLE_DIR / "planning_unit_supply_curve_vgae.csv"

OUT_PNG = FIG_DIR / "fig09_planning_unit_supply_curve.png"
OUT_PDF = FIG_DIR / "fig09_planning_unit_supply_curve.pdf"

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


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce").fillna(0).clip(lower=0)

    mask = values.notna()
    if mask.sum() == 0:
        return np.nan

    values = values[mask]
    weights = weights[mask]

    if weights.sum() <= 0:
        return float(values.mean())

    return float(np.average(values, weights=weights))


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    df = pd.read_csv(SUPPLY_FILE, low_memory=False)
    df = df[df["total_new_connections"] > 0].copy()
    df = df.sort_values("weighted_lcoe").reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No planning units with positive new connections found.")

    df["cum_new_connections"] = df["total_new_connections"].cumsum()
    df["cum_new_connections_m"] = df["cum_new_connections"] / 1e6

    size_raw = np.sqrt(df["total_new_connections"].clip(lower=1))
    marker_size = 8 + 90 * (size_raw - size_raw.min()) / (size_raw.max() - size_raw.min() + 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=200)
    ax1, ax2 = axes

    # Panel (a): planning-unit supply curve
    ax1.step(
        df["cum_new_connections_m"],
        df["weighted_lcoe"],
        where="post",
        color="0.35",
        linewidth=1.1,
        alpha=0.65,
        zorder=1,
    )

    for label, color in LABEL_COLORS.items():
        sub = df[df["planning_label"] == label]
        if len(sub) == 0:
            continue

        ax1.scatter(
            sub["cum_new_connections_m"],
            sub["weighted_lcoe"],
            s=marker_size[sub.index],
            c=color,
            alpha=0.80,
            edgecolor="white",
            linewidth=0.25,
            label=LABEL_NAMES[label],
            zorder=3,
        )

    ax1.set_xlabel("Cumulative projected new connections (million)")
    ax1.set_ylabel("Weighted LCOE (USD/kWh)")
    ax1.set_title("(a) Supply curve from connected planning units", loc="left", fontweight="bold")
    ax1.grid(True, alpha=0.25, zorder=0)

    # Panel (b): connection potential by planning label
    summary_rows = []
    for label, group in df.groupby("planning_label"):
        summary_rows.append(
            {
                "planning_label": label,
                "total_new_connections": float(group["total_new_connections"].sum()),
                "weighted_mean_lcoe": weighted_mean(group["weighted_lcoe"], group["total_new_connections"]),
                "mean_dist_grid_km": weighted_mean(group["mean_dist_grid_km"], group["total_new_connections"]),
            }
        )

    summary = pd.DataFrame(summary_rows)
    order = [label for label in LABEL_COLORS if label in set(summary["planning_label"])]
    summary["planning_label"] = pd.Categorical(summary["planning_label"], categories=order, ordered=True)
    summary = summary.sort_values("planning_label").reset_index(drop=True)

    x = np.arange(len(summary))
    colors = [LABEL_COLORS[str(label)] for label in summary["planning_label"]]

    ax2.bar(
        x,
        summary["total_new_connections"] / 1e6,
        color=colors,
        alpha=0.88,
        zorder=3,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [LABEL_NAMES[str(label)] for label in summary["planning_label"]],
        rotation=22,
        ha="right",
    )
    ax2.set_ylabel("Projected new connections (million)")
    ax2.set_title("(b) Potential represented by planning label", loc="left", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25, zorder=0)

    ymax = float((summary["total_new_connections"] / 1e6).max())
    ax2.set_ylim(0, ymax * 1.20)

    for i, row in summary.iterrows():
        ax2.text(
            i,
            row["total_new_connections"] / 1e6,
            f"LCOE={row['weighted_mean_lcoe']:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=7,
            label=LABEL_NAMES[label],
        )
        for label, color in LABEL_COLORS.items()
        if label in set(df["planning_label"])
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.03),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")

    print("\nPlanning-unit supply-curve summary without unit counts:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
