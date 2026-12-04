"""Read-only diagnostic (connectivity floor): decompose tranche fragments into (tranche, graph-component) pairs and repeated same-tranche fragments.

Why: a graph G with c(G) connected components forces fragments under ANY partition. The raw fragment ratios of stage12_adjacency_sensitivity.py on the sparse radius
graphs (5 km: 2,133 components; 10 km: 384) therefore depend strongly on graph connectivity.
Wording: X is NOT the number of pieces created by assigning different labels. A path A-A-B-B is divided into two regions
yet has X = 0. X counts only the additional disconnected fragments of the same tranche inside one graph component.

Exact identities (proved in the docstring of floor_terms; checked numerically on every row):
- T = total tranche fragments = number of connected components of H, the spanning subgraph of G keeping only edges whose endpoints share
  a tranche. H is a spanning subgraph of G, so T >= c(G); every non-empty tranche has >= 1 fragment, so T >= K. Graph-level floor:
  F_G = max(c(G), K).
- P = number of distinct (tranche, G-component) pairs. Clusters of one tranche in different G-components cannot be joined in H, so T >= P,
  and P >= max(c(G), K). X = T - P >= 0 counts repeated same-tranche fragments: fragments of a tranche beyond the first inside one G-component.
Diagnostics reported per tranche (divide by K): T/K (adjacency-sensitivity metric), (T - F_G)/K (excess over the graph-level floor), P/K, X/K.
These are diagnostics for interpreting the adjacency-sensitivity ratios, not a new headline metric.

Read-only: saved band labels (downstream seed 0) of the adjacency-sensitivity configurations; the stored k-NN graphs; radius graphs rebuilt exactly as in
stage12_adjacency_sensitivity.py. T is required to equal the adjacency-sensitivity output for every row.

  python revision/scripts/stage12b_connectivity_floor.py [OUT_DIR]
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_stage12b_floor_<UTC>/
  floor_rows.csv, floor_summary.csv, summary.json, MANIFEST_sha256.csv
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision" / "scripts"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from audit_r1 import KS, PRIMARY, SENS, Campaign
from stage12_adjacency_sensitivity import CFG, RADII_KM, radius_edges
from revision.analysis import independent as I


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def graph_components(ei, ej, n):
    return connected_components(sparse.coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n)), directed=False)


def floor_terms(lab, ei, ej, comp_g, c_g):
    """Return T, P, X, F_G for one partition.

    T: components of H (edges of G whose endpoints share a label). H spans the same vertices with a subset of G's edges, so every
    component of H lies inside one component of G; hence T >= c(G). Each non-empty label class contributes >= 1 component; hence T >= K.
    P: |{(label, G-component) : the label occurs in that G-component}|. Each H-component lies inside one G-component and carries one label,
    so it is counted under exactly one pair, and every pair contains at least one H-component; hence T >= P. Every G-component contains at
    least one label and every label occurs in at least one G-component; hence P >= max(c(G), K).
    """
    lab = I.canonical(lab); K = int(lab.max() + 1)
    T = int(len(np.unique(I.units_from_labels(lab, ei, ej))))
    P = int(len(np.unique(lab.astype(np.int64) * (int(comp_g.max()) + 1) + comp_g)))
    F = max(int(c_g), K)
    assert T >= P >= F, (T, P, F)
    return T, P, T - P, F, K


def main():
    c = Campaign()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else c.O / "stage4_2" / "analysis" / f"R1-matrix_stage12b_floor_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"),
         "analysis_uncommitted": git("status", "--porcelain")}
    n = len(c.nodes)
    graphs = {g: c.E[g] for g in (PRIMARY,) + SENS}
    for r in RADII_KM:
        graphs[f"radius_{int(r)}km"] = radius_edges(c.nodes, r)
    gc = {g: graph_components(ei, ej, n) for g, (ei, ej) in graphs.items()}
    S["graph_components"] = {g: int(v[0]) for g, v in gc.items()}
    S["graph_edges"] = {g: int(len(e[0])) for g, e in graphs.items()}

    s12 = sorted((c.O / "stage4_2" / "analysis").glob("R1-matrix_stage12_adjacency_*"))[-1]
    ref = pd.read_csv(s12 / "band_fragmentation_rows.csv").set_index(["job_id", "K", "graph"]).band_mean_components
    rows = []
    for fam, meth, feat in CFG:
        jobs = c.jobs[(c.jobs.family == fam) & (c.jobs.method == meth) & (c.jobs.features == feat) & (c.jobs.graph == PRIMARY)]
        for jid, job in jobs.iterrows():
            Pt = c.part(jid)
            for K in KS:
                col = f"label_K{K}_d0"
                if col not in Pt:
                    continue
                lab = Pt[col].to_numpy()
                for g, (ei, ej) in graphs.items():
                    T, P, X, F, k = floor_terms(lab, ei, ej, gc[g][1], gc[g][0])
                    rows.append({"job_id": jid, "config": f"{meth}|{feat}", "K": K, "graph": g, "c_G": int(gc[g][0]), "T": T, "P": P, "X": X, "F_G": F,
                                 "T_per_tranche": T / k, "excess_over_graph_floor_per_tranche": (T - F) / k, "P_per_tranche": P / k, "X_per_tranche": X / k,
                                 "matches_stage12": bool(abs(T / k - ref.loc[(jid, K, g)]) <= 1e-12)})
        print(meth, feat, len(jobs), flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "floor_rows.csv", index=False)
    S["validation"] = {"rows": int(len(R)), "T_equals_stage12": int(R.matches_stage12.sum()), "identity_T_eq_P_plus_X": bool((R["T"] == R.P + R.X).all()),
                       "bounds_T_ge_P_ge_FG": bool(((R["T"] >= R.P) & (R.P >= R.F_G)).all()), "stage12_source": s12.name}

    m = ["T_per_tranche", "excess_over_graph_floor_per_tranche", "P_per_tranche", "X_per_tranche"]
    agg = R.groupby(["K", "graph", "config"])[m].median().reset_index()
    agg["n"] = R.groupby(["K", "graph", "config"]).size().to_numpy()
    v = agg[agg.config == "vgae|R6"].set_index(["K", "graph"])
    for col in m:
        agg[f"ratio_{col}_to_vgae"] = agg.apply(lambda r: r[col] / v.loc[(r.K, r.graph), col] if v.loc[(r.K, r.graph), col] > 0 else np.nan, axis=1)
    agg.to_csv(out / "floor_summary.csv", index=False)
    ns = ["kmeans|R6", "costbins_tie_aware|fe_lcoe", "costbins_historical|fe_lcoe"]
    k8 = agg[agg.K == 8].set_index(["graph", "config"])
    S["K8"] = {g: {cf: {"raw_ratio": round(float(k8.loc[(g, cf), "ratio_T_per_tranche_to_vgae"]), 2),
                        "excess_over_floor_ratio": round(float(k8.loc[(g, cf), "ratio_excess_over_graph_floor_per_tranche_to_vgae"]), 2),
                        "within_component_split_ratio": round(float(k8.loc[(g, cf), "ratio_X_per_tranche_to_vgae"]), 2)} for cf in ns}
               | {"vgae": {"T_per_tranche": round(float(k8.loc[(g, "vgae|R6"), "T_per_tranche"]), 1), "floor_per_tranche": round(max(S["graph_components"][g], 8) / 8, 3),
                           "excess_per_tranche": round(float(k8.loc[(g, "vgae|R6"), "excess_over_graph_floor_per_tranche"]), 1),
                           "P_per_tranche": round(float(k8.loc[(g, "vgae|R6"), "P_per_tranche"]), 1), "X_per_tranche": round(float(k8.loc[(g, "vgae|R6"), "X_per_tranche"]), 1)}}
               for g in graphs}
    a = agg[agg.config.isin(ns)]
    for col in ("ratio_T_per_tranche_to_vgae", "ratio_excess_over_graph_floor_per_tranche_to_vgae", "ratio_X_per_tranche_to_vgae"):
        S[f"range_{col}"] = {g: [round(float(x[col].min()), 2), round(float(x[col].max()), 2)] for g, x in a.groupby("graph")}
    S["ordering_vgae_lowest_X_vs_nonspatial_all_K_graphs"] = bool((a.ratio_X_per_tranche_to_vgae > 1).all())
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out / "MANIFEST_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path,bytes,sha256\n")
        for p in sorted(out.glob("*")):
            if p.name != "MANIFEST_sha256.csv":
                fh.write(f"{p.name},{p.stat().st_size},{sha(p)}\n")
    print(f"out {out}")


if __name__ == "__main__":
    main()
