import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.config import PROCESSED_DATA_DIR

INFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv"
OUTFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_kmeans_baseline.csv"

RAW_FEATURES = [
    "population",
    "demand",
    "solar_ghi",
    "dist_grid_km",
    "gep_lcoe",
    "gep_investment_cost",
    "gep_new_connections",
]

LOG_FEATURES = [
    "population",
    "demand",
    "dist_grid_km",
    "gep_investment_cost",
    "gep_new_connections",
]

K = 8


def main():
    df = pd.read_csv(INFILE, low_memory=False)

    X = df[RAW_FEATURES].copy()

    for col in LOG_FEATURES:
        X[col] = np.log1p(X[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=K, random_state=42, n_init=20)
    df["kmeans_cluster"] = km.fit_predict(X_scaled)

    df.to_csv(OUTFILE, index=False)

    print("Saved:", OUTFILE)
    print("Shape:", df.shape)

    print("\nCluster counts:")
    print(df["kmeans_cluster"].value_counts().sort_index())

    print("\nCluster means:")
    print(df.groupby("kmeans_cluster")[RAW_FEATURES].mean().round(3))


if __name__ == "__main__":
    main()