import pandas as pd
from src.config import PROCESSED_DATA_DIR

INFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv"
OUTFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_costbin_baseline.csv"

K = 8


def main():
    df = pd.read_csv(INFILE, low_memory=False)

    ranked_lcoe = df["gep_lcoe"].rank(method="first")
    df["costbin_cluster"] = pd.qcut(ranked_lcoe, q=K, labels=False)

    df.to_csv(OUTFILE, index=False)

    print("Saved:", OUTFILE)
    print("Shape:", df.shape)

    print("\nCluster counts:")
    print(df["costbin_cluster"].value_counts().sort_index())

    print("\nCluster means:")
    print(
        df.groupby("costbin_cluster")[
            [
                "population",
                "demand",
                "solar_ghi",
                "dist_grid_km",
                "gep_lcoe",
                "gep_investment_cost",
                "gep_new_connections",
            ]
        ].mean().round(3)
    )


if __name__ == "__main__":
    main()