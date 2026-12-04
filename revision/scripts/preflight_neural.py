"""Technical preflight: ONE complete R6 VGAE run (reference architecture, 150 epochs) on the production F/Q2 data,
then downstream k-means bands, connected units and the common metrics. Output: ZVR_OUT/preflight/neural/"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from revision import config as C
from revision import graph as G
from revision.evaluate import evaluate
from revision.features import feature_matrix
from revision.methods.neural import train
from revision.methods.nonspatial import kmeans_bands
from revision.metrics import ari
from revision.protocol_seeds import seeds
from revision.units import units_from_bands


def main():
    out = C.output_dir() / "preflight" / "neural"; out.mkdir(parents=True, exist_ok=True)
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = pd.read_parquet(C.output_dir() / "graph" / "primary_union8.parquet")
    A = G.adjacency(e, a.gep_id.values)
    pos = pd.Series(np.arange(len(a)), index=a.gep_id.values)
    edges_idx = np.vstack([pos.loc[e.gep_a].values, pos.loc[e.gep_b].values])
    X, names = feature_matrix(a, C.PRIMARY_FEATURES, tier=C.PRIMARY_TIER_CODING, solar=C.PRIMARY_SOLAR)
    checks = {"X_shape": list(X.shape), "feature_names": names, "X_means_abs_max": float(np.abs(X.mean(0)).max()),
              "X_sd": X.std(0).round(4).tolist(), "edges_undirected": int(edges_idx.shape[1]), "nodes": int(len(a))}
    seed = seeds("vgae_R6")[0]
    mu, summary = train("vgae", X, edges_idx, len(a), seed, out / "vgae_R6_seed0_log.jsonl")
    np.save(out / "vgae_R6_seed0_mu.npy", mu)
    t = time.perf_counter()
    km_seeds = seeds("downstream_kmeans")[:5]
    band_runs = [kmeans_bands(mu, C.BAND_K_REFERENCE, s) for s in km_seeds]
    downstream_s = time.perf_counter() - t
    bands = band_runs[0]
    units = units_from_bands(bands, A)
    t = time.perf_counter(); metrics = evaluate(a, units, A, X, names, bands); eval_s = time.perf_counter() - t
    report = {"checks": checks, "training": summary, "downstream_kmeans_seconds_5_seeds": downstream_s, "evaluation_seconds": eval_s,
              "downstream_kmeans_pairwise_ARI": [ari(band_runs[0], b) for b in band_runs[1:]], "metrics_seed0_kmeans0": metrics,
              "band_sizes": np.bincount(bands).tolist()}
    (out / "preflight_neural.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    pd.DataFrame({"gep_id": a.gep_id, "band": bands, "unit": units}).to_parquet(out / "vgae_R6_seed0_partition.parquet", index=False)
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
