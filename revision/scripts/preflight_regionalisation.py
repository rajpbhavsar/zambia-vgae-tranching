"""Benchmark preflight: ONE pygeoda REDCAP (full-order Ward) and ONE SKATER execution on the production F/Q2 data,
R6 features, primary graph, at the unit budget produced by the neural preflight (matched count).
Output: ZVR_OUT/preflight/regionalisation/"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil

from revision import config as C
from revision import graph as G
from revision.evaluate import evaluate
from revision.features import feature_matrix
from revision.methods.regionalisation import regionalise


def main():
    out = C.output_dir() / "preflight" / "regionalisation"; out.mkdir(parents=True, exist_ok=True)
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = pd.read_parquet(C.output_dir() / "graph" / "primary_union8.parquet")
    A = G.adjacency(e, a.gep_id.values)
    X, names = feature_matrix(a, C.PRIMARY_FEATURES, tier=C.PRIMARY_TIER_CODING, solar=C.PRIMARY_SOLAR)
    neural = json.loads((C.output_dir() / "preflight" / "neural" / "preflight_neural.json").read_text())
    budget = int(neural["metrics_seed0_kmeans0"]["units"])
    report = {"budget_units": budget, "budget_source": "VGAE R6 preflight native unit count (K=8)"}
    proc = psutil.Process()
    for method in ("redcap", "skater"):
        rss0 = proc.memory_info().rss; t = time.perf_counter()
        labels, rep = regionalise(method, X, a.lat_deg.to_numpy(), a.lon_deg.to_numpy(), A, budget)
        secs = time.perf_counter() - t
        rep["seconds"], rep["rss_after_mb"], rep["rss_increase_mb"] = secs, proc.memory_info().rss / 1e6, (proc.memory_info().rss - rss0) / 1e6
        rep["metrics"] = evaluate(a, labels, A, X, names)
        report[method] = rep
        pd.DataFrame({"gep_id": a.gep_id, "unit": labels}).to_parquet(out / f"{method}_partition.parquet", index=False)
    (out / "preflight_regionalisation.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
