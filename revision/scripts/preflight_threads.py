"""pygeoda thread-count determinism check on a connected 5,000-node subgraph of the primary graph (R6, 126 units).

Technical check only (PREFLIGHT_REPORT §6): labels must be identical at every thread count; wall times are recorded.
Output: ZVR_OUT/preflight/regionalisation/thread_determinism.json"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import breadth_first_order, connected_components

from revision import config as C
from revision import graph as G
from revision.features import feature_matrix
import revision.methods.regionalisation as R

N_SUB, UNITS, THREADS = 5000, 126, (1, 4, 4, 8)


def main():
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = pd.read_parquet(C.output_dir() / "graph" / "primary_union8.parquet")
    A = G.adjacency(e, a.gep_id.values)
    X, _ = feature_matrix(a, C.PRIMARY_FEATURES, tier=C.PRIMARY_TIER_CODING, solar=C.PRIMARY_SOLAR)
    _, comp = connected_components(A, directed=False)
    big = np.where(comp == np.argmax(np.bincount(comp)))[0]
    # connected subgraph: BFS from the first node of the largest component
    idx = np.sort(breadth_first_order(A, big[0], directed=False, return_predecessors=False)[:N_SUB])
    Asub = A[idx][:, idx].tocsr()
    assert connected_components(Asub, directed=False)[0] == 1
    protocol_threads = R.PYGEODA_THREADS
    out = {"n_nodes": int(idx.size), "units": UNITS, "protocol_threads": protocol_threads, "runs": {}}
    try:
        for method in ("redcap", "skater"):
            base = None
            for threads in THREADS:
                R.PYGEODA_THREADS = threads
                t = time.perf_counter()
                lab = R._pygeoda_component(method, X[idx], a.lat_deg.values[idx], a.lon_deg.values[idx], Asub, UNITS)
                secs = time.perf_counter() - t
                base = lab if base is None else base
                out["runs"].setdefault(method, []).append({"threads": threads, "seconds": secs, "identical_to_1_thread": bool(np.array_equal(lab, base)),
                                                           "n_labels": int(np.unique(lab).size)})
    finally:
        R.PYGEODA_THREADS = protocol_threads
    path = C.output_dir() / "preflight" / "regionalisation" / "thread_determinism.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for m, runs in out["runs"].items():
        print(m, [(r["threads"], round(r["seconds"], 1), r["identical_to_1_thread"], r["n_labels"]) for r in runs])


if __name__ == "__main__":
    main()
