import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.cluster import KMeans
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, VGAE
from torch_geometric.utils import to_undirected

from src.config import PROCESSED_DATA_DIR

NODES_FILE = PROCESSED_DATA_DIR / "zambia_graph_nodes.csv"
EDGES_FILE = PROCESSED_DATA_DIR / "zambia_graph_edges.csv"

OUT_EMBED = PROCESSED_DATA_DIR / "zambia_vgae_embeddings.csv"
OUT_CLUSTER = PROCESSED_DATA_DIR / "zambia_feature_table_2030_vgae_baseline.csv"

SCALED_FEATURES = [
    "population_scaled",
    "demand_scaled",
    "solar_ghi_scaled",
    "dist_grid_km_scaled",
    "gep_lcoe_scaled",
    "gep_investment_cost_scaled",
    "gep_new_connections_scaled",
]

K = 8
HIDDEN_DIM = 32
LATENT_DIM = 8
EPOCHS = 150
LR = 0.01
SEED = 42


torch.manual_seed(SEED)
np.random.seed(SEED)


class VariationalGCNEncoder(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv_mu = GCNConv(hidden_channels, out_channels)
        self.conv_logstd = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        return self.conv_mu(x, edge_index), self.conv_logstd(x, edge_index)


def load_graph():
    nodes = pd.read_csv(NODES_FILE, low_memory=False)
    edges = pd.read_csv(EDGES_FILE, low_memory=False)

    x = torch.tensor(nodes[SCALED_FEATURES].values, dtype=torch.float)

    edge_index = torch.tensor(edges[["source", "target"]].values.T, dtype=torch.long)
    edge_index = to_undirected(edge_index)

    data = Data(x=x, edge_index=edge_index)
    return nodes, edges, data


def train_vgae(data: Data):
    device = torch.device("cpu")
    data = data.to(device)

    model = VGAE(
        VariationalGCNEncoder(
            in_channels=data.num_features,
            hidden_channels=HIDDEN_DIM,
            out_channels=LATENT_DIM,
        )
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()

        z = model.encode(data.x, data.edge_index)
        recon_loss = model.recon_loss(z, data.edge_index)
        kl_loss = (1 / data.num_nodes) * model.kl_loss()
        loss = recon_loss + kl_loss

        loss.backward()
        optimizer.step()

        if epoch % 25 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | total={loss.item():.4f} | "
                f"recon={recon_loss.item():.4f} | kl={kl_loss.item():.4f}"
            )

    model.eval()
    with torch.no_grad():
        z = model.encode(data.x, data.edge_index)

    return z.cpu().numpy()


def main():
    nodes, edges, data = load_graph()

    print("Nodes:", nodes.shape)
    print("Edges:", edges.shape)
    print("Feature matrix:", data.x.shape)
    print("Edge index:", data.edge_index.shape)

    z = train_vgae(data)

    emb_cols = [f"z{i}" for i in range(z.shape[1])]
    emb_df = pd.DataFrame(z, columns=emb_cols)
    emb_df["node_id"] = nodes["node_id"].values

    km = KMeans(n_clusters=K, random_state=SEED, n_init=20)
    clusters = km.fit_predict(z)

    out_df = nodes.copy()
    out_df["vgae_cluster"] = clusters

    emb_df.to_csv(OUT_EMBED, index=False)
    out_df.to_csv(OUT_CLUSTER, index=False)

    print("\nSaved embeddings:", OUT_EMBED)
    print("Saved clustered output:", OUT_CLUSTER)

    print("\nCluster counts:")
    print(out_df["vgae_cluster"].value_counts().sort_index())

    print("\nCluster means:")
    print(
        out_df.groupby("vgae_cluster")[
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