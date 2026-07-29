import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.config import PROCESSED_DATA_DIR, TABLES_DIR

VGAE_FILE = PROCESSED_DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv"
OUT_VGAE = TABLES_DIR / "vgae_spatial_contiguity.csv"

N_NEIGHBORS = 8


def build_knn_graph(df: pd.DataFrame, lat_col: str = "lat", lon_col: str = "lon", k: int = 8):
    coords_rad = np.radians(df[[lat_col, lon_col]].to_numpy())

    nn = NearestNeighbors(n_neighbors=k + 1, metric="haversine", algorithm="ball_tree")
    nn.fit(coords_rad)

    distances, indices = nn.kneighbors(coords_rad)

    row_idx = np.repeat(np.arange(len(df)), k)
    col_idx = indices[:, 1:].reshape(-1)

    data = np.ones(len(row_idx), dtype=int)

    graph = coo_matrix((data, (row_idx, col_idx)), shape=(len(df), len(df)))
    graph = graph.maximum(graph.T).tocsr()

    return graph


def evaluate_contiguity(df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
    graph = build_knn_graph(df, k=N_NEIGHBORS)

    rows = []

    for cluster_id in sorted(df[cluster_col].dropna().unique()):
        mask = (df[cluster_col] == cluster_id).to_numpy()
        subgraph = graph[mask][:, mask]

        n_nodes = int(mask.sum())

        n_components, labels = connected_components(subgraph, directed=False)

        component_sizes = pd.Series(labels).value_counts().sort_values(ascending=False)
        largest_component_size = int(component_sizes.iloc[0])
        largest_component_share = largest_component_size / n_nodes

        sub_df = df.loc[mask, ["lat", "lon"]]
        lat_std = sub_df["lat"].std()
        lon_std = sub_df["lon"].std()

        rows.append({
            "cluster_id": int(cluster_id),
            "n_nodes": n_nodes,
            "n_components": int(n_components),
            "largest_component_size": largest_component_size,
            "largest_component_share": largest_component_share,
            "lat_std": lat_std,
            "lon_std": lon_std,
        })

    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    vgae = pd.read_csv(VGAE_FILE, low_memory=False)
    out = evaluate_contiguity(vgae, "vgae_cluster")
    out.to_csv(OUT_VGAE, index=False)

    print(out)

    print("\nSummary:")
    print("Mean components:", round(out["n_components"].mean(), 3))
    print("Median components:", round(out["n_components"].median(), 3))
    print("Mean largest component share:", round(out["largest_component_share"].mean(), 3))
    print("Weighted largest component share:", round(
        (out["largest_component_share"] * out["n_nodes"]).sum() / out["n_nodes"].sum(), 3
    ))

    print("\nSaved:")
    print(OUT_VGAE)


if __name__ == "__main__":
    main()