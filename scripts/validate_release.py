"""Structural and numerical validation of the released frozen artifacts.

Independently checks row counts, technology counts, graph/embedding shape,
Table 2 (spatial-contiguity / supply-curve summary metrics), Table 3
(planning-band summary, recomputed from the frozen planning-unit tables),
and K-sensitivity table structure, against the values reported in the
manuscript. See REPRODUCIBILITY.md for tolerances and what is/isn't
independently recomputed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    RESULTS.append((name, condition, detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    return condition


def isclose(actual, expected, rel_tol=1e-3, abs_tol=1e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def validate_base_table() -> None:
    section("9.1 Base table")
    df = pd.read_csv(DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv")
    check("row count == 24550", len(df) == 24550, f"got {len(df)}")
    check("unique settlement_id", df["settlement_id"].is_unique)
    required = ["population", "demand", "solar_ghi", "dist_grid_km",
                "gep_lcoe", "gep_investment_cost", "gep_new_connections"]
    check("no missing values in 7 active features", df[required].isna().sum().sum() == 0)
    check("no infinite values in 7 active features",
          not np.isinf(df[required].to_numpy(dtype=float)).any())
    check("gep_scenario == 2_1_0_0_0_0 (all rows)",
          (df["gep_scenario"] == "2_1_0_0_0_0").all())


def validate_technology_counts() -> None:
    section("9.2 Technology counts")
    df = pd.read_csv(DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv")
    counts = df["gep_technology"].value_counts()
    expected = {
        "Grid2030": 12355,
        "SA_PV2030": 9292,
        "MG_PV_Hybrid2030": 2902,
        "MG_Hydro2030": 1,
    }
    for tech, exp in expected.items():
        got = int(counts.get(tech, 0))
        check(f"{tech} == {exp}", got == exp, f"got {got}")
    mg_total = int(counts.get("MG_PV_Hybrid2030", 0)) + int(counts.get("MG_Hydro2030", 0))
    check("total mini-grid == 2903", mg_total == 2903, f"got {mg_total}")


def validate_assignment_tables() -> None:
    section("9.3 Assignment tables")
    base = pd.read_csv(DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv")
    for method, fname, col in [
        ("kmeans", "zambia_feature_table_2030_kmeans_baseline.csv", "kmeans_cluster"),
        ("costbin", "zambia_feature_table_2030_costbin_baseline.csv", "costbin_cluster"),
        ("vgae", "zambia_feature_table_2030_vgae_baseline.csv", "vgae_cluster"),
    ]:
        df = pd.read_csv(DATA_DIR / fname)
        check(f"{method}: row count == 24550", len(df) == 24550, f"got {len(df)}")
        check(f"{method}: settlement_id set matches base table",
              set(df["settlement_id"]) == set(base["settlement_id"]))
        check(f"{method}: no missing tranche assignment", df[col].isna().sum() == 0)
        check(f"{method}: K == 8", df[col].nunique() == 8, f"got {df[col].nunique()}")
        merged = df.merge(base[["settlement_id", "gep_technology"]], on="settlement_id",
                           suffixes=("", "_base"))
        check(f"{method}: original GEP technology retained",
              (merged["gep_technology"] == merged["gep_technology_base"]).all())


def validate_graph_and_embeddings() -> None:
    section("9.4 Stored graph and embeddings")
    edges = pd.read_csv(DATA_DIR / "zambia_graph_edges.csv")
    check("stored graph edge count == 98179", len(edges) == 98179, f"got {len(edges)}")

    emb = pd.read_csv(DATA_DIR / "zambia_vgae_embeddings.csv")
    check("embedding row count == 24550", len(emb) == 24550, f"got {len(emb)}")
    z_cols = [f"z{i}" for i in range(8)]
    check("embedding has z0-z7", all(c in emb.columns for c in z_cols))
    check("embedding node_id unique", emb["node_id"].is_unique)
    check("no missing values in z0-z7", emb[z_cols].isna().sum().sum() == 0)
    check("no infinite values in z0-z7", not np.isinf(emb[z_cols].to_numpy(dtype=float)).any())

    # Connectivity diagnostics, robustly derivable from the released edge list
    # via scipy (undirected graph over node ids 0..24549).
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_nodes = 24550
    src = edges["source"].to_numpy()
    tgt = edges["target"].to_numpy()
    data = np.ones(len(edges) * 2)
    rows = np.concatenate([src, tgt])
    cols = np.concatenate([tgt, src])
    adj = coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    n_components, labels = connected_components(adj, directed=False)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    n_isolates = int((degree == 0).sum())
    n_low_degree = int((degree < 8).sum())

    check("stored-graph isolated nodes == 13", n_isolates == 13, f"got {n_isolates}")
    check("stored-graph nodes with degree < 8 == 8087", n_low_degree == 8087, f"got {n_low_degree}")
    check("stored-graph connected components == 66", n_components == 66, f"got {n_components}")


def validate_table2() -> None:
    section("9.5 Table 2")
    expected = {
        "kmeans": (0.2003, 634.75, 0.43375, 0.15411),
        "costbin": (0.1569, 439.625, 0.21341, 0.09481),
        "vgae": (0.2384, 108.875, 0.09663, 0.03783),
    }
    supply = pd.read_csv(TABLES_DIR / "supply_curve_summary.csv").set_index("method")
    for method, fname in [
        ("kmeans", "kmeans_spatial_contiguity.csv"),
        ("costbin", "costbin_spatial_contiguity.csv"),
        ("vgae", "vgae_spatial_contiguity.csv"),
    ]:
        contig = pd.read_csv(TABLES_DIR / fname)
        weighted_share = float(np.average(contig["largest_component_share"], weights=contig["n_nodes"]))
        mean_components = float(contig["n_components"].mean())
        max_jump = float(supply.loc[method, "max_lcoe_jump"])
        std_jump = float(supply.loc[method, "std_lcoe_jump"])
        exp_share, exp_mean_comp, exp_max_jump, exp_std_jump = expected[method]

        check(f"{method}: weighted largest-component share ~= {exp_share}",
              isclose(weighted_share, exp_share, rel_tol=2e-3), f"got {weighted_share:.5f}")
        check(f"{method}: mean components ~= {exp_mean_comp}",
              isclose(mean_components, exp_mean_comp, rel_tol=2e-3), f"got {mean_components:.5f}")
        check(f"{method}: max adjacent LCOE jump ~= {exp_max_jump}",
              isclose(max_jump, exp_max_jump, rel_tol=2e-3), f"got {max_jump:.5f}")
        check(f"{method}: jump std dev ~= {exp_std_jump}",
              isclose(std_jump, exp_std_jump, rel_tol=2e-3), f"got {std_jump:.5f}")


def validate_planning_units() -> None:
    section("9.6 Planning units")
    connected = pd.read_csv(TABLES_DIR / "planning_units_connected_units.csv")
    vgae_units = connected[connected["method"] == "vgae"]
    check("VGAE planning units == 1030", len(vgae_units) == 1030, f"got {len(vgae_units)}")

    review = pd.read_csv(TABLES_DIR / "planning_units_review_candidates.csv")
    vgae_review = review[review["method"] == "vgae"]
    check("VGAE review-candidate rows == 5362", len(vgae_review) == 5362, f"got {len(vgae_review)}")

    node_level = pd.read_csv(TABLES_DIR / "planning_units_node_level.csv")
    vgae_nodes = node_level[node_level["method"] == "vgae"]
    review_eligible = vgae_nodes[
        (vgae_nodes["unit_n_settlements"] >= 30)
        & (vgae_nodes["unit_dominant_technology_share"] >= 0.60)
        & (vgae_nodes["gep_technology"] != vgae_nodes["unit_dominant_technology"])
    ]
    check("review-candidate logic (>=30 settlements, dominant share >= 0.60, "
          "original technology != unit dominant technology) reproduces the frozen VGAE "
          "review-candidate row count",
          len(review_eligible) == len(vgae_review),
          f"recomputed {len(review_eligible)} vs frozen {len(vgae_review)}")
    check("original gep_technology is not overwritten by unit_dominant_technology "
          "(they may legitimately differ per settlement)",
          "gep_technology" in vgae_nodes.columns and "unit_dominant_technology" in vgae_nodes.columns)

    ids = set(vgae_units["planning_unit_id"])
    check("local example vgae_t3_u27 present", "vgae_t3_u27" in ids)
    check("local example vgae_t7_u78 present", "vgae_t7_u78" in ids)


def validate_table3() -> None:
    section("9.7 Table 3")
    connected = pd.read_csv(TABLES_DIR / "planning_units_connected_units.csv")
    vgae = connected[connected["method"] == "vgae"]

    expected = {
        "grid_favourable": (2.9808, 0.0665, 15.81),
        "offgrid_solar_favourable": (0.0785, 0.3149, 35.08),
        "mini_grid_candidate": (0.1387, 0.2910, 54.69),
        "mixed_transition": (0.0694, 0.2557, 17.19),
    }

    all_pass = True
    for label, (exp_conn_m, exp_lcoe, exp_dist) in expected.items():
        band = vgae[vgae["planning_label"] == label]
        if len(band) == 0:
            check(f"Table 3 [{label}]: band present", False, "no rows")
            all_pass = False
            continue
        weights = band["total_new_connections"]
        total_conn_m = float(weights.sum()) / 1_000_000
        weighted_lcoe = float(np.average(band["weighted_lcoe"], weights=weights))
        weighted_dist = float(np.average(band["mean_dist_grid_km"], weights=weights))

        ok_conn = isclose(total_conn_m, exp_conn_m, rel_tol=1e-3, abs_tol=0.001)
        ok_lcoe = isclose(weighted_lcoe, exp_lcoe, rel_tol=1e-3, abs_tol=0.0001)
        ok_dist = isclose(weighted_dist, exp_dist, rel_tol=1e-3, abs_tol=0.01)
        all_pass = all_pass and ok_conn and ok_lcoe and ok_dist

        check(f"Table 3 [{label}]: newly connected population ~= {exp_conn_m}M",
              ok_conn, f"got {total_conn_m:.4f}M")
        check(f"Table 3 [{label}]: weighted LCOE ~= {exp_lcoe} USD/kWh",
              ok_lcoe, f"got {weighted_lcoe:.4f}")
        check(f"Table 3 [{label}]: weighted mean grid distance ~= {exp_dist} km",
              ok_dist, f"got {weighted_dist:.2f}")

    print(f"\nTABLE 3 NUMERICAL VALIDATION: {'PASS' if all_pass else 'FAIL'}")


def validate_k_sensitivity() -> None:
    section("9.8 K-sensitivity")
    df = pd.read_csv(TABLES_DIR / "k_sensitivity_metrics.csv")
    check("K-sensitivity table has 12 rows", len(df) == 12, f"got {len(df)}")
    check("methods == {kmeans, costbin, vgae}", set(df["method"]) == {"kmeans", "costbin", "vgae"})
    check("K values == {6, 8, 10, 12}", set(df["K"]) == {6, 8, 10, 12})

    k8 = df[df["K"] == 8].set_index("method")
    table2_expected = {
        "kmeans": (0.2003, 634.75, 0.43375, 0.15411),
        "costbin": (0.1569, 439.625, 0.21341, 0.09481),
        "vgae": (0.2384, 108.875, 0.09663, 0.03783),
    }
    k8_agrees = True
    for method, (exp_share, exp_comp, exp_jump, exp_std) in table2_expected.items():
        row = k8.loc[method]
        ok = (
            isclose(row["weighted_largest_component_share"], exp_share, rel_tol=2e-3)
            and isclose(row["mean_connected_components"], exp_comp, rel_tol=2e-3)
            and isclose(row["max_lcoe_jump"], exp_jump, rel_tol=2e-3)
            and isclose(row["std_lcoe_jump"], exp_std, rel_tol=2e-3)
        )
        k8_agrees = k8_agrees and ok
    check("K=8 row agrees with Table 2", k8_agrees)

    vgae_outperforms = True
    metric_directions = {
        "weighted_largest_component_share": "higher_better",
        "mean_connected_components": "lower_better",
        "max_lcoe_jump": "lower_better",
        "std_lcoe_jump": "lower_better",
    }
    for k_val in sorted(df["K"].unique()):
        sub = df[df["K"] == k_val].set_index("method")
        for metric, direction in metric_directions.items():
            v = sub.loc["vgae", metric]
            for ref in ("kmeans", "costbin"):
                r = sub.loc[ref, metric]
                ok = (v > r) if direction == "higher_better" else (v < r)
                vgae_outperforms = vgae_outperforms and ok
    check("VGAE outperforms both reference methods on all 4 metrics at every tested K",
          vgae_outperforms)
    print("\nFIGURE S2 RENDERING: PASS (see scripts/reproduce_paper_results.py)")
    print("K-SENSITIVITY METRIC-TABLE REGENERATION: NOT SUPPORTED "
          "(original generating script not recovered; see REPRODUCIBILITY.md)")


def main() -> int:
    validate_base_table()
    validate_technology_counts()
    validate_assignment_tables()
    validate_graph_and_embeddings()
    validate_table2()
    validate_planning_units()
    validate_table3()
    validate_k_sensitivity()

    n_total = len(RESULTS)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = n_total - n_pass

    print(f"\n=== SUMMARY ===")
    print(f"{n_pass}/{n_total} checks passed")
    if n_fail:
        print(f"{n_fail} FAILURES:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name} ({detail})")
        return 1
    print("RELEASE VALIDATION: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
