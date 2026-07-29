import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from src.config import PROCESSED_DATA_DIR

INFILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_cluster_ready.csv"
NODE_OUT = PROCESSED_DATA_DIR / "zambia_graph_nodes.csv"
EDGE_OUT = PROCESSED_DATA_DIR / "zambia_graph_edges.csv"

FEATURES = [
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

K_NEIGHBORS = 8


def main():
    df = pd.read_csv(INFILE, low_memory=False).copy()

    df = df.reset_index(drop=True)
    df["node_id"] = df.index

    X = df[FEATURES].copy()

    for col in LOG_FEATURES:
        X[col] = np.log1p(X[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scaled_cols = [f"{c}_scaled" for c in FEATURES]
    scaled_df = pd.DataFrame(X_scaled, columns=scaled_cols)

    nodes = pd.concat(
        [
            df[
                [
                    "node_id",
                    "settlement_id",
                    "lat",
                    "lon",
                    "population",
                    "demand",
                    "solar_ghi",
                    "dist_grid_km",
                    "gep_technology",
                    "gep_lcoe",
                    "gep_investment_cost",
                    "gep_new_connections",
                ]
            ].reset_index(drop=True),
            scaled_df.reset_index(drop=True),
        ],
        axis=1,
    )

    coords_rad = np.radians(df[["lat", "lon"]].to_numpy())

    nn = NearestNeighbors(
        n_neighbors=K_NEIGHBORS + 1,
        metric="haversine",
        algorithm="ball_tree",
    )
    nn.fit(coords_rad)

    distances_rad, indices = nn.kneighbors(coords_rad)
    distances_km = distances_rad[:, 1:] * 6371.0
    neighbor_ids = indices[:, 1:]

    edge_rows = []
    for src in range(len(df)):
        for j in range(K_NEIGHBORS):
            dst = int(neighbor_ids[src, j])
            dist_km = float(distances_km[src, j])

            if src < dst:
                edge_rows.append(
                    {
                        "source": src,
                        "target": dst,
                        "distance_km": dist_km,
                    }
                )

    edges = pd.DataFrame(edge_rows).drop_duplicates().reset_index(drop=True)

    nodes.to_csv(NODE_OUT, index=False)
    edges.to_csv(EDGE_OUT, index=False)

    print("Saved nodes:", NODE_OUT)
    print("Saved edges:", EDGE_OUT)
    print("\nNodes shape:", nodes.shape)
    print("Edges shape:", edges.shape)
    print("\nNode preview:")
    print(nodes.head())
    print("\nEdge preview:")
    print(edges.head())


if __name__ == "__main__":
    main()