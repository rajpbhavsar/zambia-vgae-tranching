"""Final graph specification and verification (protocol §4). Output: ZVR_OUT/graph/*.parquet, graph_spec.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from revision import config as C
from revision import graph as G


def main():
    out = C.output_dir() / "graph"; out.mkdir(parents=True, exist_ok=True)
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    spec = {"nodes": "active F clusters (C1+C2), ordered by GEP id", "distance": "great-circle (haversine), R = 6371.0 km, cluster centroids"}
    graphs = {"primary_union8": (8, None), "sens_union4": (4, None), "sens_union16": (16, None), "sens_union8_cap20km": (8, C.EDGE_CAP_KM)}
    for name, (k, cap) in graphs.items():
        e = G.union_knn(a, k, cap)
        e.to_parquet(out / f"{name}.parquet", index=False)
        spec[name] = G.validate(e, a.gep_id.values) | {"k": k, "cap_km": cap, "kth_distance_ties": G.kth_distance_ties(a, k)}
    # verification of the primary graph
    e = pd.read_parquet(out / "primary_union8.parquet")
    perm = G.union_knn(a.sample(frac=1, random_state=C.MASTER_SEED), 8)
    spec["primary_row_order_invariant"] = bool(perm.equals(e))
    pts = np.radians(a[["lat_deg", "lon_deg"]].to_numpy())
    d, idx = NearestNeighbors(n_neighbors=9, metric="haversine", algorithm="ball_tree").fit(pts).kneighbors(pts)
    pos = pd.Series(np.arange(len(a)), index=a.gep_id.values)
    ia, ib = pos.loc[e.gep_a].values, pos.loc[e.gep_b].values
    src, dst, dkm = np.repeat(np.arange(len(a)), 8), idx[:, 1:].ravel(), d[:, 1:].ravel() * C.EARTH_RADIUS_KM
    knn_dist = {}
    for x, y, v in zip(src.tolist(), dst.tolist(), dkm.tolist()):
        knn_dist[(min(x, y), max(x, y))] = v
    edge_pairs = list(zip(np.minimum(ia, ib).tolist(), np.maximum(ia, ib).tolist()))
    spec["primary_every_edge_is_a_knn_relation"] = all(p in knn_dist for p in edge_pairs)
    spec["primary_every_knn_relation_is_an_edge"] = len(knn_dist) == len(e)
    spec["primary_max_abs_balltree_vs_haversine_km"] = float(max(abs(knn_dist[p] - L) for p, L in zip(edge_pairs, e.length_km.tolist())))
    top = e.nlargest(10, "length_km").merge(a[["gep_id", "lat_deg", "lon_deg", "Admin1", "fe_technology"]].add_suffix("_a"), left_on="gep_a", right_on="gep_id_a") \
        .merge(a[["gep_id", "lat_deg", "lon_deg", "Admin1", "fe_technology"]].add_suffix("_b"), left_on="gep_b", right_on="gep_id_b")
    spec["primary_longest_edges"] = top[["gep_a", "gep_b", "length_km", "Admin1_a", "Admin1_b", "fe_technology_a", "fe_technology_b",
                                         "lat_deg_a", "lon_deg_a", "lat_deg_b", "lon_deg_b"]].round(4).to_dict("records")
    comp_sizes = spec["primary_union8"]["component_sizes"]
    spec["primary_small_components_nodes"] = int(sum(comp_sizes[1:]))
    (out / "graph_spec.json").write_text(json.dumps(spec, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in spec.items() if k != "primary_longest_edges"}, indent=1, default=float))
    print(pd.DataFrame(spec["primary_longest_edges"]).to_string(index=False))


if __name__ == "__main__":
    main()
