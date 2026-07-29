import pandas as pd
from src.config import PROCESSED_DATA_DIR, TABLES_DIR

METHODS = {
    "kmeans": {
        "file": PROCESSED_DATA_DIR / "zambia_feature_table_2030_kmeans_baseline.csv",
        "cluster_col": "kmeans_cluster",
    },
    "costbin": {
        "file": PROCESSED_DATA_DIR / "zambia_feature_table_2030_costbin_baseline.csv",
        "cluster_col": "costbin_cluster",
    },
    "vgae": {
        "file": PROCESSED_DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv",
        "cluster_col": "vgae_cluster",
    },
}


def weighted_mean(series, weights):
    if weights.sum() == 0:
        return series.mean()
    return (series * weights).sum() / weights.sum()


def build_curve(df: pd.DataFrame, cluster_col: str, method_name: str) -> pd.DataFrame:
    rows = []

    for cluster_id, g in df.groupby(cluster_col):
        w = g["gep_new_connections"].clip(lower=0)

        rows.append(
            {
                "method": method_name,
                "cluster_id": int(cluster_id),
                "n_settlements": len(g),
                "total_population": g["population"].sum(),
                "total_demand": g["demand"].sum(),
                "total_new_connections": g["gep_new_connections"].sum(),
                "mean_solar_ghi": g["solar_ghi"].mean(),
                "mean_dist_grid_km": g["dist_grid_km"].mean(),
                "weighted_gep_lcoe": weighted_mean(g["gep_lcoe"], w),
                "weighted_gep_investment_cost": weighted_mean(g["gep_investment_cost"], w),
                "total_gep_investment_cost": g["gep_investment_cost"].sum(),
            }
        )

    out = pd.DataFrame(rows).sort_values("weighted_gep_lcoe").reset_index(drop=True)
    out["tranche_rank"] = range(1, len(out) + 1)
    out["cum_new_connections"] = out["total_new_connections"].cumsum()
    out["cum_demand"] = out["total_demand"].cumsum()

    return out


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    all_curves = []

    for method_name, meta in METHODS.items():
        df = pd.read_csv(meta["file"], low_memory=False)
        curve = build_curve(df, meta["cluster_col"], method_name)

        out_file = TABLES_DIR / f"{method_name}_supply_curve.csv"
        curve.to_csv(out_file, index=False)

        print(f"\n===== {method_name.upper()} =====")
        print(curve)

        print("\nSaved:")
        print(out_file)

        all_curves.append(curve)

    combined = pd.concat(all_curves, ignore_index=True)
    combined_file = TABLES_DIR / "all_methods_supply_curves.csv"
    combined.to_csv(combined_file, index=False)

    print("\nCombined saved:")
    print(combined_file)


if __name__ == "__main__":
    main()