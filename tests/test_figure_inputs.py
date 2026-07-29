from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"

FIGURE_ROLE_A_INPUTS = {
    "Figure 2": [DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv"],
    "Figure 3": [
        DATA_DIR / "zambia_feature_table_2030_kmeans_baseline.csv",
        DATA_DIR / "zambia_feature_table_2030_costbin_baseline.csv",
        DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv",
    ],
    "Figure 4": [
        TABLES_DIR / "kmeans_spatial_contiguity.csv",
        TABLES_DIR / "costbin_spatial_contiguity.csv",
        TABLES_DIR / "vgae_spatial_contiguity.csv",
    ],
    "Figure 5": [
        TABLES_DIR / "all_methods_supply_curves.csv",
        TABLES_DIR / "supply_curve_summary.csv",
    ],
    "Figure S1": [
        TABLES_DIR / "vgae_supply_curve.csv",
        DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv",
    ],
    "Figure S2": [TABLES_DIR / "k_sensitivity_metrics.csv"],
    "Figure 6": [
        TABLES_DIR / "planning_units_node_level.csv",
        TABLES_DIR / "planning_units_review_candidates.csv",
        TABLES_DIR / "planning_units_review_candidate_summary.csv",
    ],
    "Figure 7": [TABLES_DIR / "planning_unit_supply_curve_vgae.csv"],
    "Figure 8": [
        TABLES_DIR / "planning_units_node_level.csv",
        TABLES_DIR / "planning_units_connected_units.csv",
        TABLES_DIR / "planning_units_review_candidates.csv",
    ],
    "Figure 9": [
        TABLES_DIR / "planning_units_node_level.csv",
        TABLES_DIR / "planning_units_connected_units.csv",
        TABLES_DIR / "planning_units_review_candidates.csv",
    ],
}


def test_all_declared_figure_inputs_exist():
    missing = []
    for fig, paths in FIGURE_ROLE_A_INPUTS.items():
        for p in paths:
            if not p.exists():
                missing.append(f"{fig}: {p.relative_to(REPO_ROOT)}")
    assert not missing, f"Missing declared figure inputs: {missing}"


def test_natural_earth_files_present_for_basemap_figures():
    ne_dir = REPO_ROOT / "data" / "external" / "natural_earth"
    for ext in ("shp", "shx", "dbf", "prj", "cpg"):
        assert (ne_dir / f"ne_10m_admin_0_countries.{ext}").exists()


def test_solar_ghi_metadata_is_pvout_daily_scale():
    """solar_ghi (PVOUT) values fall in the documented 4-5 kWh/kWp/day daily
    specific-yield range, not the ~1400-1800 kWh/kWp/year annual range.
    See data/source_attribution.md."""
    df = pd.read_csv(DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv")
    assert df["solar_ghi"].min() >= 3.5
    assert df["solar_ghi"].max() <= 6.0
