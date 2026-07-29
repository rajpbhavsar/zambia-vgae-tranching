from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

NODE_CANDIDATES = [
    PROCESSED_DIR / "zambia_graph_nodes.csv",
    PROCESSED_DIR / "zambia_feature_table_2030_model_input.csv",
    PROCESSED_DIR / "zambia_feature_table_2030_clean.csv",
    PROCESSED_DIR / "Zambia_feature_table_2030_clean.csv",
    INTERIM_DIR / "Zambia_feature_table_2030_clean.csv",
    INTERIM_DIR / "zambia_feature_table_2030_clean.csv",
]

EDGE_CANDIDATES = [
    PROCESSED_DIR / "zambia_graph_edges.csv",
    PROCESSED_DIR / "zambia_knn_edges.csv",
    INTERIM_DIR / "zambia_graph_edges.csv",
    INTERIM_DIR / "zambia_knn_edges.csv",
]

METHOD_FILE_CANDIDATES = {
    "kmeans_cluster": [
        PROCESSED_DIR / "zambia_feature_table_2030_kmeans_baseline.csv",
        PROCESSED_DIR / "kmeans_baseline.csv",
        TABLE_DIR / "kmeans_baseline.csv",
    ],
    "costbin_cluster": [
        PROCESSED_DIR / "zambia_feature_table_2030_costbin_baseline.csv",
        PROCESSED_DIR / "costbin_baseline.csv",
        PROCESSED_DIR / "cost_bin_baseline.csv",
        TABLE_DIR / "costbin_baseline.csv",
    ],
    "vgae_cluster": [
        PROCESSED_DIR / "zambia_feature_table_2030_vgae_baseline.csv",
        PROCESSED_DIR / "vgae_baseline.csv",
        TABLE_DIR / "vgae_baseline.csv",
    ],
}

OUT_NODE_LEVEL = TABLE_DIR / "planning_units_node_level.csv"
OUT_CONNECTED_UNITS = TABLE_DIR / "planning_units_connected_units.csv"
OUT_METHOD_SUMMARY = TABLE_DIR / "planning_units_method_summary.csv"
OUT_EDGE_DIAGNOSTICS = TABLE_DIR / "planning_units_edge_diagnostics.csv"
OUT_REVIEW_CANDIDATES = TABLE_DIR / "planning_units_review_candidates.csv"
OUT_REVIEW_SUMMARY = TABLE_DIR / "planning_units_review_candidate_summary.csv"
OUT_SUPPLY_ALL = TABLE_DIR / "planning_unit_supply_curve_all_methods.csv"
OUT_SUPPLY_VGAE = TABLE_DIR / "planning_unit_supply_curve_vgae.csv"

METHODS = {
    "kmeans": "kmeans_cluster",
    "costbin": "costbin_cluster",
    "vgae": "vgae_cluster",
}

TECH_ORDER = [
    "Grid2030",
    "SA_PV2030",
    "MG_PV_Hybrid2030",
    "MG_Hydro2030",
]

DOMINANT_THRESHOLD = 0.60
SA_THRESHOLD = 0.50
MG_THRESHOLD = 0.25
MIN_COMPONENT_NODES_FOR_REVIEW = 30
K_NEIGHBORS = 8

STANDARD_ALIASES = {
    "settlement_id": ["settlement_id", "Settlement_ID", "settlement", "id", "ID", "fid", "FID"],
    "node_id": ["node_id", "Node_ID", "graph_node_id", "node"],
    "lat": ["lat", "latitude", "Latitude", "y", "Y"],
    "lon": ["lon", "longitude", "Longitude", "x", "X"],
    "population": ["population", "pop", "Population"],
    "demand": ["demand", "electricity_demand", "Demand"],
    "solar_ghi": ["solar_ghi", "ghi", "GHI", "solar_GHI"],
    "dist_grid_km": ["dist_grid_km", "grid_dist_km", "distance_to_grid_km", "dist_to_grid_km", "dist_grid"],
    "gep_lcoe": ["gep_lcoe", "lcoe", "LCOE", "weighted_gep_lcoe"],
    "gep_investment_cost": ["gep_investment_cost", "investment_cost", "InvestmentCost", "inv_cost"],
    "gep_new_connections": ["gep_new_connections", "new_connections", "NewConnections"],
    "gep_technology": ["gep_technology", "technology", "Technology", "dominant_technology"],
}

CLUSTER_ALIASES = {
    "kmeans_cluster": ["kmeans_cluster", "cluster_kmeans", "kmeans_label", "kmeans_tranche", "kmeans"],
    "costbin_cluster": ["costbin_cluster", "cost_bin_cluster", "costbin_label", "cost_bin", "lcoe_bin", "costbin"],
    "vgae_cluster": ["vgae_cluster", "cluster_vgae", "vgae_label", "vgae_tranche", "vgae"],
}

EDGE_ALIASES = [
    ("source", "target"),
    ("src", "dst"),
    ("u", "v"),
    ("node_i", "node_j"),
    ("from", "to"),
]


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def standardize_columns(df: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.DataFrame:
    rename = {}
    existing = set(df.columns)
    for standard, candidates in aliases.items():
        if standard in existing:
            continue
        for col in candidates:
            if col in existing:
                rename[col] = standard
                existing.add(standard)
                break
    return df.rename(columns=rename)


def require_columns(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}\nAvailable columns: {list(df.columns)}")


def normalize_technology(value: object) -> str:
    text = str(value).strip()

    if text in TECH_ORDER:
        return text

    lower = text.lower()

    if "hydro" in lower:
        return "MG_Hydro2030"
    if "hybrid" in lower or "mg_pv" in lower or "mini" in lower or "mini-grid" in lower or "minigrid" in lower:
        return "MG_PV_Hybrid2030"
    if "stand" in lower or "sa_pv" in lower or "sapv" in lower or "sa pv" in lower or "solar home" in lower:
        return "SA_PV2030"
    if "grid" in lower:
        return "Grid2030"

    return text


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce").fillna(0).clip(lower=0)
    mask = v.notna()

    if mask.sum() == 0:
        return float("nan")

    v = v[mask]
    w = w[mask]

    if w.sum() <= 0:
        return float(v.mean())

    return float(np.average(v, weights=w))


def normalized_entropy(shares: list[float]) -> float:
    arr = np.asarray(shares, dtype=float)
    arr = arr[arr > 0]
    if len(arr) <= 1:
        return 0.0
    return float(-(arr * np.log(arr)).sum() / np.log(len(TECH_ORDER)))


def weighted_technology_shares(group: pd.DataFrame) -> dict[str, float]:
    weights = pd.to_numeric(group["gep_new_connections"], errors="coerce").fillna(0).clip(lower=0)
    total_weight = float(weights.sum())

    shares = {}
    for tech in TECH_ORDER:
        mask = group["gep_technology"] == tech
        if total_weight > 0:
            shares[tech] = float(weights[mask].sum() / total_weight)
        else:
            shares[tech] = float(mask.mean())

    return shares


def planning_label_from_shares(shares: dict[str, float]) -> str:
    grid = shares.get("Grid2030", 0.0)
    sa = shares.get("SA_PV2030", 0.0)
    mg = shares.get("MG_PV_Hybrid2030", 0.0) + shares.get("MG_Hydro2030", 0.0)

    if grid >= DOMINANT_THRESHOLD:
        return "grid_favourable"
    if mg >= MG_THRESHOLD:
        return "mini_grid_candidate"
    if sa >= SA_THRESHOLD:
        return "offgrid_solar_favourable"

    return "mixed_transition"


def summarize_unit(group: pd.DataFrame) -> dict[str, object]:
    shares = weighted_technology_shares(group)
    dominant_technology = max(shares, key=shares.get)
    dominant_share = shares[dominant_technology]
    entropy = normalized_entropy([shares[tech] for tech in TECH_ORDER])
    planning_label = planning_label_from_shares(shares)

    return {
        "n_settlements": int(len(group)),
        "total_population": float(pd.to_numeric(group["population"], errors="coerce").fillna(0).sum()),
        "total_demand": float(pd.to_numeric(group["demand"], errors="coerce").fillna(0).sum()),
        "total_new_connections": float(pd.to_numeric(group["gep_new_connections"], errors="coerce").fillna(0).sum()),
        "total_investment_cost": float(pd.to_numeric(group["gep_investment_cost"], errors="coerce").fillna(0).sum()),
        "mean_dist_grid_km": float(pd.to_numeric(group["dist_grid_km"], errors="coerce").mean()),
        "weighted_lcoe": weighted_mean(group["gep_lcoe"], group["gep_new_connections"]),
        "weighted_investment_cost": weighted_mean(group["gep_investment_cost"], group["gep_new_connections"]),
        "dominant_technology": dominant_technology,
        "dominant_technology_share": float(dominant_share),
        "technology_entropy": float(entropy),
        "planning_label": planning_label,
        **{f"share_{tech}": float(shares[tech]) for tech in TECH_ORDER},
    }


def detect_edge_cols(edges: pd.DataFrame) -> tuple[str, str]:
    for left, right in EDGE_ALIASES:
        if left in edges.columns and right in edges.columns:
            return left, right
    raise ValueError(f"Could not detect edge columns. Available: {list(edges.columns)}")


def build_knn_edges_from_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError as exc:
        raise ImportError("scikit-learn is required to build fallback 8-NN graph edges.") from exc

    coords_rad = np.radians(df[["lat", "lon"]].astype(float).to_numpy())
    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, metric="haversine")
    nn.fit(coords_rad)
    _, indices = nn.kneighbors(coords_rad)

    rows = []
    for i in range(len(df)):
        for j in indices[i, 1:]:
            a = int(min(i, j))
            b = int(max(i, j))
            if a != b:
                rows.append((a, b))

    edges = pd.DataFrame(rows, columns=["source", "target"]).drop_duplicates().reset_index(drop=True)
    out_path = PROCESSED_DIR / "zambia_graph_edges.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edges.to_csv(out_path, index=False)

    print(f"No graph edge file found. Built fallback {K_NEIGHBORS}-NN graph and saved: {out_path}")
    return edges


def load_method_labels_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    for cluster_col, paths in METHOD_FILE_CANDIDATES.items():
        if cluster_col in df.columns:
            continue

        method_path = first_existing(paths)

        if method_path is None:
            raise FileNotFoundError(
                f"Could not find labels for {cluster_col}. Checked:\n"
                + "\n".join(str(path) for path in paths)
            )

        method_df = pd.read_csv(method_path, low_memory=False)
        method_df = standardize_columns(method_df, STANDARD_ALIASES)
        method_df = standardize_columns(method_df, CLUSTER_ALIASES)

        require_columns(method_df, ["settlement_id", cluster_col], method_path.name)

        df = df.merge(
            method_df[["settlement_id", cluster_col]].drop_duplicates("settlement_id"),
            on="settlement_id",
            how="left",
        )

        print(f"Merged {cluster_col} from: {method_path}")

    return df


def main() -> None:
    node_path = first_existing(NODE_CANDIDATES)
    if node_path is None:
        raise FileNotFoundError(
            "Could not find a node or feature table. Checked:\n"
            + "\n".join(str(path) for path in NODE_CANDIDATES)
        )

    df = pd.read_csv(node_path, low_memory=False)
    df = standardize_columns(df, STANDARD_ALIASES)
    df = standardize_columns(df, CLUSTER_ALIASES)

    if "node_id" not in df.columns:
        df["node_id"] = np.arange(len(df), dtype=int)

    if "settlement_id" not in df.columns:
        df["settlement_id"] = df["node_id"].astype(str)

    required_cols = [
        "node_id",
        "settlement_id",
        "lat",
        "lon",
        "population",
        "demand",
        "solar_ghi",
        "dist_grid_km",
        "gep_lcoe",
        "gep_investment_cost",
        "gep_new_connections",
        "gep_technology",
    ]
    require_columns(df, required_cols, node_path.name)

    df["gep_technology"] = df["gep_technology"].map(normalize_technology)

    df = load_method_labels_if_needed(df)

    for method, cluster_col in METHODS.items():
        require_columns(df, [cluster_col], f"method labels for {method}")
        if df[cluster_col].isna().any():
            n_missing = int(df[cluster_col].isna().sum())
            raise ValueError(f"{cluster_col} has {n_missing} missing values after merge.")
        df[cluster_col] = df[cluster_col].astype(int)

    df = df.sort_values("node_id").reset_index(drop=True)
    df["row_pos"] = np.arange(len(df), dtype=int)

    if not np.array_equal(df["row_pos"].to_numpy(), np.arange(len(df))):
        raise RuntimeError("row_pos construction failed.")

    edge_path = first_existing(EDGE_CANDIDATES)

    if edge_path is not None:
        edges = pd.read_csv(edge_path, low_memory=False)
        left, right = detect_edge_cols(edges)
        edges = edges[[left, right]].rename(columns={left: "source", right: "target"})
        print(f"Loaded graph edges from: {edge_path}")
    else:
        edges = build_knn_edges_from_coordinates(df)

    node_id_to_pos = dict(zip(df["node_id"].astype(int), df["row_pos"].astype(int)))

    raw_source = edges["source"].astype(int).to_numpy()
    raw_target = edges["target"].astype(int).to_numpy()

    if raw_source.max(initial=0) < len(df) and raw_target.max(initial=0) < len(df):
        source = raw_source
        target = raw_target
    else:
        source = np.array([node_id_to_pos.get(x, -1) for x in raw_source], dtype=int)
        target = np.array([node_id_to_pos.get(x, -1) for x in raw_target], dtype=int)

    valid = (source >= 0) & (target >= 0) & (source < len(df)) & (target < len(df))
    if valid.sum() < len(source):
        print(f"Warning: dropped {len(source) - int(valid.sum())} invalid graph edges.")

    source = source[valid]
    target = target[valid]

    n = len(df)
    graph = coo_matrix(
        (
            np.ones(len(source) * 2, dtype=np.int8),
            (
                np.concatenate([source, target]),
                np.concatenate([target, source]),
            ),
        ),
        shape=(n, n),
    ).tocsr()

    unit_rows = []
    node_rows = []

    for method, cluster_col in METHODS.items():
        labels = df[cluster_col].to_numpy()

        for cluster_id in sorted(df[cluster_col].unique()):
            idx = np.where(labels == cluster_id)[0]
            subgraph = graph[idx][:, idx]
            n_components, comp_labels = connected_components(subgraph, directed=False)

            for component_id in range(n_components):
                local_idx = idx[comp_labels == component_id]
                group = df.iloc[local_idx].copy()
                summary = summarize_unit(group)
                planning_unit_id = f"{method}_t{int(cluster_id)}_u{int(component_id)}"

                unit_rows.append(
                    {
                        "method": method,
                        "cluster_id": int(cluster_id),
                        "component_id": int(component_id),
                        "planning_unit_id": planning_unit_id,
                        **summary,
                    }
                )

                for pos in local_idx:
                    row = df.iloc[pos]
                    node_rows.append(
                        {
                            "method": method,
                            "row_pos": int(row["row_pos"]),
                            "node_id": int(row["node_id"]),
                            "settlement_id": row["settlement_id"],
                            "lat": row["lat"],
                            "lon": row["lon"],
                            "population": row["population"],
                            "demand": row["demand"],
                            "solar_ghi": row["solar_ghi"],
                            "dist_grid_km": row["dist_grid_km"],
                            "gep_lcoe": row["gep_lcoe"],
                            "gep_investment_cost": row["gep_investment_cost"],
                            "gep_new_connections": row["gep_new_connections"],
                            "gep_technology": row["gep_technology"],
                            "cluster_id": int(cluster_id),
                            "component_id": int(component_id),
                            "planning_unit_id": planning_unit_id,
                            "unit_dominant_technology": summary["dominant_technology"],
                            "unit_dominant_technology_share": summary["dominant_technology_share"],
                            "unit_technology_entropy": summary["technology_entropy"],
                            "planning_label": summary["planning_label"],
                            "unit_n_settlements": summary["n_settlements"],
                        }
                    )

    connected_units = pd.DataFrame(unit_rows).sort_values(
        ["method", "cluster_id", "n_settlements"],
        ascending=[True, True, False],
    )
    node_level = pd.DataFrame(node_rows)

    connected_units.to_csv(OUT_CONNECTED_UNITS, index=False)
    node_level.to_csv(OUT_NODE_LEVEL, index=False)

    method_summary_rows = []
    for method, group in connected_units.groupby("method"):
        weights = group["total_new_connections"].clip(lower=0)
        if weights.sum() <= 0:
            weights = pd.Series(np.ones(len(group)), index=group.index)

        method_summary_rows.append(
            {
                "method": method,
                "n_tranches": int(group["cluster_id"].nunique()),
                "n_connected_planning_units": int(len(group)),
                "weighted_mean_dominant_technology_share": float(
                    np.average(group["dominant_technology_share"], weights=weights)
                ),
                "weighted_mean_technology_entropy": float(
                    np.average(group["technology_entropy"], weights=weights)
                ),
                "n_grid_favourable_units": int((group["planning_label"] == "grid_favourable").sum()),
                "n_offgrid_solar_favourable_units": int((group["planning_label"] == "offgrid_solar_favourable").sum()),
                "n_mini_grid_candidate_units": int((group["planning_label"] == "mini_grid_candidate").sum()),
                "n_mixed_transition_units": int((group["planning_label"] == "mixed_transition").sum()),
                "total_new_connections": float(group["total_new_connections"].sum()),
                "weighted_mean_lcoe": float(np.average(group["weighted_lcoe"], weights=weights)),
            }
        )

    method_summary = pd.DataFrame(method_summary_rows)
    method_summary.to_csv(OUT_METHOD_SUMMARY, index=False)

    edge_rows = []
    source_tech = df.iloc[source]["gep_technology"].to_numpy()
    target_tech = df.iloc[target]["gep_technology"].to_numpy()
    same_technology = source_tech == target_tech
    different_technology = ~same_technology

    for method, cluster_col in METHODS.items():
        source_cluster = df.iloc[source][cluster_col].to_numpy()
        target_cluster = df.iloc[target][cluster_col].to_numpy()
        same_tranche = source_cluster == target_cluster
        boundary = ~same_tranche

        edge_rows.append(
            {
                "method": method,
                "n_edges": int(len(source)),
                "share_edges_with_same_technology": float(same_technology.mean()),
                "share_edges_within_same_tranche": float(same_tranche.mean()),
                "within_tranche_technology_conflict_rate": float(different_technology[same_tranche].mean()) if same_tranche.any() else np.nan,
                "boundary_technology_conflict_rate": float(different_technology[boundary].mean()) if boundary.any() else np.nan,
                "same_technology_edge_retention_rate": float(same_tranche[same_technology].mean()) if same_technology.any() else np.nan,
                "different_technology_edge_boundary_rate": float(boundary[different_technology].mean()) if different_technology.any() else np.nan,
            }
        )

    edge_diagnostics = pd.DataFrame(edge_rows)
    edge_diagnostics.to_csv(OUT_EDGE_DIAGNOSTICS, index=False)

    review_candidates = node_level[
        (node_level["unit_n_settlements"] >= MIN_COMPONENT_NODES_FOR_REVIEW)
        & (node_level["unit_dominant_technology_share"] >= DOMINANT_THRESHOLD)
        & (node_level["gep_technology"] != node_level["unit_dominant_technology"])
    ].copy()

    review_candidates["review_transition"] = (
        review_candidates["gep_technology"].astype(str)
        + " -> "
        + review_candidates["unit_dominant_technology"].astype(str)
    )

    review_candidates.to_csv(OUT_REVIEW_CANDIDATES, index=False)

    if len(review_candidates) > 0:
        review_summary = (
            review_candidates.groupby(["method", "review_transition"], as_index=False)
            .agg(
                n_nodes=("settlement_id", "count"),
                total_new_connections=("gep_new_connections", "sum"),
                total_demand=("demand", "sum"),
                mean_dist_grid_km=("dist_grid_km", "mean"),
                mean_lcoe=("gep_lcoe", "mean"),
            )
            .sort_values(["method", "total_new_connections"], ascending=[True, False])
        )
    else:
        review_summary = pd.DataFrame(
            columns=[
                "method",
                "review_transition",
                "n_nodes",
                "total_new_connections",
                "total_demand",
                "mean_dist_grid_km",
                "mean_lcoe",
            ]
        )

    review_summary.to_csv(OUT_REVIEW_SUMMARY, index=False)

    supply_rows = []
    for method, group in connected_units.groupby("method"):
        ordered = group[group["total_new_connections"] > 0].copy()
        ordered = ordered.sort_values("weighted_lcoe").reset_index(drop=True)
        ordered["planning_unit_rank"] = np.arange(len(ordered))
        ordered["cum_new_connections"] = ordered["total_new_connections"].cumsum()
        ordered["cum_demand"] = ordered["total_demand"].cumsum()

        for _, row in ordered.iterrows():
            supply_rows.append(row.to_dict())

    supply_all = pd.DataFrame(supply_rows)
    supply_all.to_csv(OUT_SUPPLY_ALL, index=False)
    supply_all[supply_all["method"] == "vgae"].to_csv(OUT_SUPPLY_VGAE, index=False)

    print("\nPlanning-unit outputs saved:")
    for path in [
        OUT_NODE_LEVEL,
        OUT_CONNECTED_UNITS,
        OUT_METHOD_SUMMARY,
        OUT_EDGE_DIAGNOSTICS,
        OUT_REVIEW_CANDIDATES,
        OUT_REVIEW_SUMMARY,
        OUT_SUPPLY_ALL,
        OUT_SUPPLY_VGAE,
    ]:
        print(path)

    print("\nMethod-level planning-unit summary:")
    print(method_summary.to_string(index=False))

    print("\nEdge-level diagnostics:")
    print(edge_diagnostics.to_string(index=False))

    print("\nTechnology re-evaluation candidate summary:")
    print(review_summary.to_string(index=False))

    print("\nTop 15 largest VGAE connected planning units:")
    cols = [
        "planning_unit_id",
        "cluster_id",
        "component_id",
        "n_settlements",
        "planning_label",
        "dominant_technology",
        "dominant_technology_share",
        "technology_entropy",
        "share_Grid2030",
        "share_SA_PV2030",
        "share_MG_PV_Hybrid2030",
        "mean_dist_grid_km",
        "weighted_lcoe",
        "total_new_connections",
    ]
    top_vgae = (
        connected_units[connected_units["method"] == "vgae"]
        .sort_values("n_settlements", ascending=False)
        .head(15)
    )
    print(top_vgae[cols].to_string(index=False))


if __name__ == "__main__":
    main()
