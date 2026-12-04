"""Order-invariant geographic proximity graphs over GEP clusters.

The graph is a geographic approximation of local proximity between cluster centroids (great-circle
distance). It is not a road, river-crossing or electricity-network routing representation.
Nodes are always ordered by ascending GEP id before construction, so results do not depend on input row order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from revision.config import EARTH_RADIUS_KM


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2) - np.radians(lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def union_knn(nodes: pd.DataFrame, k: int, cap_km: float | None = None) -> pd.DataFrame:
    """Symmetric-union k-NN edges between nodes, identified by GEP id. Returns columns gep_a < gep_b, length_km."""
    n = nodes.sort_values("gep_id").reset_index(drop=True)
    if not n.gep_id.is_unique:
        raise ValueError("gep_id must be unique")
    pts = np.radians(n[["lat_deg", "lon_deg"]].to_numpy())
    dist, idx = NearestNeighbors(n_neighbors=k + 1, metric="haversine", algorithm="ball_tree").fit(pts).kneighbors(pts)
    if not (idx[:, 0] == np.arange(len(n))).all():
        raise ValueError("a node's nearest neighbour is not itself (duplicate coordinates)")
    s = np.repeat(np.arange(len(n)), k)
    t = idx[:, 1:].ravel()
    ids = n.gep_id.to_numpy()
    a, b = np.minimum(ids[s], ids[t]), np.maximum(ids[s], ids[t])
    e = pd.DataFrame({"gep_a": a, "gep_b": b}).drop_duplicates().reset_index(drop=True)
    pos = pd.Series(np.arange(len(n)), index=ids)
    ia, ib = pos.loc[e.gep_a].to_numpy(), pos.loc[e.gep_b].to_numpy()
    e["length_km"] = haversine_km(n.lat_deg.values[ia], n.lon_deg.values[ia], n.lat_deg.values[ib], n.lon_deg.values[ib])
    if cap_km is not None:
        e = e[e.length_km <= cap_km].reset_index(drop=True)
    return e.sort_values(["gep_a", "gep_b"]).reset_index(drop=True)


def kth_distance_ties(nodes: pd.DataFrame, k: int) -> int:
    """Number of nodes whose k-th and (k+1)-th neighbour distances tie (would make k-NN selection order-dependent)."""
    pts = np.radians(nodes.sort_values("gep_id")[["lat_deg", "lon_deg"]].to_numpy())
    d, _ = NearestNeighbors(n_neighbors=k + 2, metric="haversine", algorithm="ball_tree").fit(pts).kneighbors(pts)
    return int(np.isclose(d[:, k], d[:, k + 1], rtol=0, atol=1e-15).sum())


def adjacency(edges: pd.DataFrame, gep_ids: np.ndarray):
    """CSR adjacency aligned to the given gep_id order (no self-loops, symmetric, binary)."""
    pos = pd.Series(np.arange(len(gep_ids)), index=gep_ids)
    a, b = pos.loc[edges.gep_a].to_numpy(), pos.loc[edges.gep_b].to_numpy()
    n = len(gep_ids)
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return ((A + A.T) > 0).astype(np.float64).tocsr()


def validate(edges: pd.DataFrame, gep_ids: np.ndarray) -> dict:
    A = adjacency(edges, gep_ids)
    nc, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    report = {
        "nodes": int(len(gep_ids)), "edges": int(len(edges)),
        "self_loops": int((edges.gep_a == edges.gep_b).sum()),
        "duplicate_edges": int(edges.duplicated(["gep_a", "gep_b"]).sum()),
        "unordered_pairs": int((edges.gep_a > edges.gep_b).sum()),
        "components": int(nc), "component_sizes": sorted(sizes.tolist(), reverse=True)[:12],
        "isolates": int((np.asarray(A.sum(1)).ravel() == 0).sum()),
        "edge_km": {q: float(edges.length_km.quantile(v)) for q, v in [("median", .5), ("p90", .9), ("p99", .99)]} | {"max": float(edges.length_km.max())},
    }
    return report
