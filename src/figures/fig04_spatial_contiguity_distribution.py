from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.figures.plot_style import (
    apply_paper_style,
    save_figure,
    PAPER_FIG_DIR,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "results" / "tables"

KMEANS_FILE = TABLE_DIR / "kmeans_spatial_contiguity.csv"
COSTBIN_FILE = TABLE_DIR / "costbin_spatial_contiguity.csv"
VGAE_FILE = TABLE_DIR / "vgae_spatial_contiguity.csv"

# New output name. The former Figure 4 files remain untouched.
OUT_BASE = PAPER_FIG_DIR / "Figure_4_spatial_contiguity_distribution"

METHODS = ["kmeans", "costbin", "vgae"]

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


def load_contiguity_tables() -> pd.DataFrame:
    tables = [
        ("kmeans", KMEANS_FILE),
        ("costbin", COSTBIN_FILE),
        ("vgae", VGAE_FILE),
    ]

    frames: list[pd.DataFrame] = []

    for method, path in tables:
        if not path.exists():
            raise FileNotFoundError(f"Missing contiguity table: {path}")

        frame = pd.read_csv(path)
        frame["method"] = method
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)

    required = {
        "method",
        "cluster_id",
        "n_nodes",
        "largest_component_share",
        "n_components",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns in contiguity tables: {sorted(missing)}"
        )

    numeric_cols = [
        "n_nodes",
        "largest_component_share",
        "n_components",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[numeric_cols].isna().any().any():
        raise ValueError("Contiguity tables contain invalid numeric values.")

    return df.sort_values(["method", "cluster_id"]).reset_index(drop=True)


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for method in METHODS:
        group = df[df["method"] == method].copy()

        if len(group) == 0:
            raise ValueError(f"No rows found for method: {method}")

        weighted_lcs = np.average(
            group["largest_component_share"],
            weights=group["n_nodes"],
        )

        rows.append(
            {
                "method": method,
                "weighted_largest_component_share": weighted_lcs,
                "mean_components": group["n_components"].mean(),
                "median_components": group["n_components"].median(),
                "n_tranches": len(group),
            }
        )

    return pd.DataFrame(rows)


def add_distribution(
    ax,
    df: pd.DataFrame,
    summary: pd.DataFrame,
    value_column: str,
    summary_column: str,
    summary_format: str,
) -> None:
    summary_lookup = summary.set_index("method")
    x_positions = np.arange(len(METHODS))

    for x_pos, method in zip(x_positions, METHODS):
        group = (
            df[df["method"] == method]
            .sort_values("cluster_id")
            .reset_index(drop=True)
        )

        values = group[value_column].to_numpy(dtype=float)

        # Deterministic horizontal spread only for visibility.
        # Point order has no cross-method interpretation.
        if len(values) == 1:
            jitter = np.array([0.0])
        else:
            jitter = np.linspace(-0.12, 0.12, len(values))

        ax.scatter(
            np.full(len(values), x_pos) + jitter,
            values,
            s=48,
            marker="o",
            color=METHOD_COLORS[method],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.82,
            zorder=3,
        )

        summary_value = float(summary_lookup.loc[method, summary_column])

        ax.scatter(
            x_pos,
            summary_value,
            s=105,
            marker="D",
            color=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=1.1,
            zorder=5,
        )

        ax.annotate(
            format(summary_value, summary_format),
            xy=(x_pos, summary_value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_xlabel("Aggregation method")
    ax.set_xlim(-0.45, len(METHODS) - 0.55)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def main() -> None:
    apply_paper_style()

    df = load_contiguity_tables()
    summary = compute_summary(df)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Panel (a): tranche-level LCS distribution and weighted method summary
    ax = axes[0]

    add_distribution(
        ax=ax,
        df=df,
        summary=summary,
        value_column="largest_component_share",
        summary_column="weighted_largest_component_share",
        summary_format=".3f",
    )

    max_lcs = max(
        float(df["largest_component_share"].max()),
        float(summary["weighted_largest_component_share"].max()),
    )

    ax.set_ylabel("Largest connected component share")
    ax.set_ylim(0, max(0.7, max_lcs * 1.22))
    ax.text(
        0.01,
        0.98,
        "(a)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    # Panel (b): tranche-level component-count distribution and method mean
    ax = axes[1]

    add_distribution(
        ax=ax,
        df=df,
        summary=summary,
        value_column="n_components",
        summary_column="mean_components",
        summary_format=".1f",
    )

    ax.set_ylabel("Number of connected components")
    ax.set_yscale("log")

    min_components = float(df["n_components"].min())
    max_components = max(
        float(df["n_components"].max()),
        float(summary["mean_components"].max()),
    )

    ax.set_ylim(
        max(1.0, min_components * 0.65),
        max_components * 1.65,
    )

    ax.text(
        0.01,
        0.98,
        "(b)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="0.55",
            markeredgecolor="white",
            markersize=7,
            label="Individual tranche",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor="0.55",
            markeredgecolor="black",
            markersize=8,
            label="Method-level summary",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
    )

    plt.subplots_adjust(
        top=0.82,
        bottom=0.16,
        left=0.09,
        right=0.98,
        wspace=0.28,
    )

    save_figure(fig, OUT_BASE)
    plt.close(fig)

    print("Saved new Figure 4:")
    print(OUT_BASE.with_suffix(".png"))
    print(OUT_BASE.with_suffix(".pdf"))

    print("\nMethod-level summary:")
    print(summary.to_string(index=False))

    print(
        "\nThe former Figure_4_spatial_contiguity files and script "
        "have not been modified."
    )


if __name__ == "__main__":
    main()
