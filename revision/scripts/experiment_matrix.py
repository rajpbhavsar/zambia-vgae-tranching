"""Enumerate the pre-specified experiment matrix (no execution). Output: ZVR_OUT/matrix/experiment_matrix.csv

The matrix is run with run_matrix.py after the preflight checks (PROTOCOL.md §10)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from revision import config as C
from revision.protocol_seeds import STREAM_SIZES, seeds

NEURAL = [("vgae", "R6", "primary_union8", "vgae_R6"), ("vgae", "R5", "primary_union8", "vgae_R5"), ("vgae", "X4", "primary_union8", "vgae_X4"),
          ("vgae_topology", "none", "primary_union8", "vgae_topology"), ("gae", "R6", "primary_union8", "gae_R6"),
          ("vgae", "R6", "sens_union4", "vgae_R6_k4"), ("vgae", "R6", "sens_union16", "vgae_R6_k16"), ("vgae", "R6", "sens_union8_cap20km", "vgae_R6_cap20"),
          ("vgae", "R6|tier=exclude", "primary_union8", "vgae_R6_tierExclude"), ("vgae", "R6|tier=zscore", "primary_union8", "vgae_R6_tierZ"),
          ("vgae", "R6|solar=ghi", "primary_union8", "vgae_R6_ghi"), ("vgae", "R6|solar=none", "primary_union8", "vgae_R6_noSolar")]
FEATURE_SENSITIVITIES = ("R6|tier=exclude", "R6|tier=zscore", "R6|solar=ghi", "R6|solar=none")


def rows():
    for kind, feats, graph, stream in NEURAL:
        for i, s in enumerate(seeds(stream)):
            yield {"family": "neural", "method": kind, "features": feats, "graph": graph, "seed_stream": stream, "seed_index": i, "seed": s,
                   "K_grid": "4,6,8,12,16", "downstream_kmeans_seeds": STREAM_SIZES["downstream_kmeans"]}
    for feats in ("R6", "R5", "X4") + FEATURE_SENSITIVITIES:
        for i, s in enumerate(seeds("kmeans_features")):
            yield {"family": "btu_baseline", "method": "kmeans", "features": feats, "graph": "primary_union8", "seed_stream": "kmeans_features", "seed_index": i, "seed": s, "K_grid": "4,6,8,12,16"}
    for rule in ("historical", "tie_aware"):
        yield {"family": "btu_baseline", "method": f"costbins_{rule}", "features": "fe_lcoe", "graph": "primary_union8", "K_grid": "4,6,8,12,16"}
    for h, feats in [(1, "R6"), (2, "R6"), (4, "R6")] + [(2, f) for f in FEATURE_SENSITIVITIES]:
        for i, s in enumerate(seeds("smoothing")):
            yield {"family": "btu_baseline", "method": f"smoothing_h{h}", "features": feats, "graph": "primary_union8", "seed_stream": "smoothing", "seed_index": i, "seed": s, "K_grid": "4,6,8,12,16"}
    budgets = "500,1000,2000,4000,+native BTU counts at K=8"
    for m in ("redcap", "skater"):
        yield {"family": "utb", "method": m, "features": "R6", "graph": "primary_union8", "budgets": budgets}
        for feats in ("R5", "X4") + FEATURE_SENSITIVITIES:
            yield {"family": "utb", "method": m, "features": feats, "graph": "primary_union8", "budgets": "VGAE R6 median native count at K=8"}
        for g in ("sens_union4", "sens_union16", "sens_union8_cap20km"):
            yield {"family": "utb", "method": m, "features": "R6", "graph": g, "budgets": "VGAE R6 median native count at K=8 on that graph"}
    for m in ("coordinate", "random"):
        for i, s in enumerate(seeds("bounds")):
            yield {"family": "diagnostic_bound", "method": m, "features": "-", "graph": "primary_union8", "seed_stream": "bounds", "seed_index": i, "seed": s, "K_grid": "8"}


def main():
    out = C.output_dir() / "matrix"; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows()))
    df.to_csv(out / "experiment_matrix.csv", index=False)
    print(df.groupby(["family", "method", "features", "graph"]).size().to_string())
    print("neural training runs:", int((df.family == "neural").sum()))


if __name__ == "__main__":
    main()
