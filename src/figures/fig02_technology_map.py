from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.figures.plot_style import apply_paper_style

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "processed" / "zambia_feature_table_2030_cluster_ready.csv",
    PROJECT_ROOT / "data" / "processed" / "zambia_feature_table_2030_model_input.csv",
]
# ZAMBIA_TRANCHING_FIG02_INPUT lets the exact-reproduction wrapper explicitly and
# deterministically supply the Figure 2 input file, instead of relying on
# pick_existing()'s first-match search. Unset -> unchanged default behaviour.
EXPLICIT_DATA_PATH = os.environ.get("ZAMBIA_TRANCHING_FIG02_INPUT")
# ZAMBIA_TRANCHING_FIGURES_DIR lets the reproduction wrapper redirect regenerated
# figures under results/reproduced/figures/ without ever writing to the frozen
# reference figures under results/figures/paper/. Its mere presence (release
# mode) also means only the canonical fig02_technology_map output is written --
# not the older Figure_2_zambia_settlement_technology_map.* alias, which is a
# development-only convenience name and not part of the canonical release
# figure set. Unset -> unchanged default (development) behaviour, aliases included.
RELEASE_MODE = "ZAMBIA_TRANCHING_FIGURES_DIR" in os.environ
FIG_DIR = Path(os.environ.get("ZAMBIA_TRANCHING_FIGURES_DIR", str(PROJECT_ROOT / "results" / "figures" / "paper")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG_1 = FIG_DIR / "Figure_2_zambia_settlement_technology_map.png"
OUT_PDF_1 = FIG_DIR / "Figure_2_zambia_settlement_technology_map.pdf"
OUT_PNG_2 = FIG_DIR / "fig02_technology_map.png"
OUT_PDF_2 = FIG_DIR / "fig02_technology_map.pdf"

TECH_ORDER = [
    "Grid2030",
    "SA_PV2030",
    "MG_PV_Hybrid2030",
    "MG_Hydro2030",
]

TECH_LABELS = {
    "Grid2030": "Grid extension",
    "SA_PV2030": "Stand-alone solar PV",
    "MG_PV_Hybrid2030": "Solar PV hybrid mini-grid",
    "MG_Hydro2030": "Hydro mini-grid",
}

TECH_COLORS = {
    "Grid2030": "#4C78A8",
    "SA_PV2030": "#F58518",
    "MG_PV_Hybrid2030": "#54A24B",
    "MG_Hydro2030": "#D62728",
}


def pick_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find a processed Zambia feature table. Checked:\n"
        + "\n".join(str(p) for p in paths)
    )


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"Could not find any of these columns: {candidates}\n"
        f"Available columns are: {list(df.columns)}"
    )


def plot_zambia_boundary(ax, strict: bool = False) -> None:
    """Draw the Zambia country-boundary outline on top of the technology
    scatter. In exact release reproduction (strict=True, i.e. RELEASE_MODE),
    Cartopy/GeoPandas and successful boundary rendering are mandatory: any
    failure raises instead of being silently skipped, so exact reproduction
    cannot succeed with a missing boundary. Outside release mode (direct,
    exploratory use), a missing optional dependency degrades gracefully with
    a printed notice, unchanged from prior behaviour."""
    try:
        import geopandas as gpd
        import cartopy.io.shapereader as shpreader

        shp_path = shpreader.natural_earth(
            resolution="10m",
            category="cultural",
            name="admin_0_countries",
        )
        world = gpd.read_file(shp_path)
        zambia = world[world["ADMIN"].str.lower() == "zambia"]
        if len(zambia) == 0:
            raise RuntimeError("Zambia not found in the Natural Earth admin_0_countries dataset")
        zambia.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=5)
    except Exception as exc:
        if strict:
            raise RuntimeError(
                "Zambia boundary rendering failed during exact release reproduction "
                "(ZAMBIA_TRANCHING_FIGURES_DIR is set). The release must not silently "
                f"omit the Zambia boundary from Figure 2. Underlying error: {exc}"
            ) from exc
        print(f"Boundary plotting skipped: {exc}")


def main() -> None:
    apply_paper_style()

    data_path = Path(EXPLICIT_DATA_PATH) if EXPLICIT_DATA_PATH else pick_existing(DATA_CANDIDATES)
    df = pd.read_csv(data_path, low_memory=False)

    lat_col = pick_column(df, ["lat", "latitude", "y"])
    lon_col = pick_column(df, ["lon", "longitude", "x"])
    tech_col = pick_column(
        df,
        [
            "gep_technology",
            "technology",
            "selected_technology",
            "dominant_technology",
            "final_technology",
        ],
    )

    df = df[[lat_col, lon_col, tech_col]].copy()
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=[lat_col, lon_col, tech_col])

    fig, ax = plt.subplots(figsize=(7.8, 7.0), dpi=200)

    for tech in TECH_ORDER:
        sub = df[df[tech_col] == tech]
        if len(sub) == 0:
            continue

        ax.scatter(
            sub[lon_col],
            sub[lat_col],
            s=4,
            c=TECH_COLORS[tech],
            alpha=0.82,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )

    plot_zambia_boundary(ax, strict=RELEASE_MODE)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(21.5, 34.0)
    ax.set_ylim(-18.5, -7.8)
    ax.grid(False)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TECH_COLORS[tech],
            markersize=6,
            label=TECH_LABELS[tech],
        )
        for tech in TECH_ORDER
        if (df[tech_col] == tech).any()
    ]

    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        borderpad=0.5,
        handletextpad=0.6,
    )

    plt.tight_layout()

    out_paths = [OUT_PNG_2, OUT_PDF_2] if RELEASE_MODE else [OUT_PNG_1, OUT_PDF_1, OUT_PNG_2, OUT_PDF_2]
    for out_path in out_paths:
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {out_path}")

    plt.close()

    print("\nTechnology counts:")
    counts = df[tech_col].value_counts().reindex(TECH_ORDER).fillna(0).astype(int)
    for tech, count in counts.items():
        print(f"{TECH_LABELS[tech]}: {count}")


if __name__ == "__main__":
    main()
