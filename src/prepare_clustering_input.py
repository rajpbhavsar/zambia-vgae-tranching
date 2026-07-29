import pandas as pd
from src.config import PROCESSED_DATA_DIR

INFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_model_input.csv"
OUTFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv"


def main():
    df = pd.read_csv(INFILE, low_memory=False)

    # keep the actual columns that exist in your file
    keep_cols = [
        "settlement_id",
        "lat",
        "lon",
        "population",
        "demand",
        "solar_ghi",
        "dist_grid_km",
        "urban_rural",
        "admin_1",
        "admin_2",
        "gep_technology",
        "gep_lcoe",
        "gep_investment_cost",
        "gep_new_connections",
        "gep_scenario",
        "match_distance_km",
        "source_check",
    ]

    df = df[keep_cols].copy()

    # urban_rural is fully missing, keep it explicit for now
    df["urban_rural"] = df["urban_rural"].fillna("unknown")

    # keep only reliable matched rows
    df = df[df["source_check"] == "OK"].copy()

    df.to_csv(OUTFILE, index=False)

    print("Saved:", OUTFILE)
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nTechnology counts:")
    print(df["gep_technology"].value_counts())


if __name__ == "__main__":
    main()