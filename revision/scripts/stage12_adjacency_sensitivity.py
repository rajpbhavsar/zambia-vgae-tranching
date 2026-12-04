"""Read-only check: sensitivity of tranche (band) fragmentation to the adjacency definition used to evaluate it.

Question: is the lower band fragmentation of the VGAE pipeline relative
to k-means and cost bins specific to the 8-NN graph the VGAE was trained on? This is a sensitivity test to the adjacency definition. All graphs
are built from the same cluster coordinates, so it is not independent physical validation of the bands.

Fixed before running:
- Saved band labels only (no training, no new partitions): every band-producing job on the primary graph, downstream seed 0, all K in
  {4, 6, 8, 12, 16}, for the E2 configurations (VGAE R6, GAE R6, topology-only VGAE, A^hX h = 1, 2, 4, k-means R6, historical and tie-aware
  cost bins, coordinate and random bounds).
- Evaluation graphs:
  - the four stored k-NN graphs (union 8 primary, union 4, union 16, union 8 capped at 20 km), recomputed here and required to equal the
    stored campaign metrics;
  - two radius graphs, every pair of active clusters within 5 km and within 10 km (haversine), as in the initial data audit (E2). These are
    independent of the k-NN topology.
- Metrics, as stored for E2: mean connected components per band; band largest-component share (sum over bands of the largest component's
  cluster count / all clusters). Also the mean components per band excluding clusters with no neighbour in that graph (graph isolates are
  singleton components under every method).
- Summary: per K, graph and configuration, the median over seeds (min, max), and the ratio of each comparator's median to the VGAE median.
- Part B (what the tranches encode): band-level eta^2 of each R6 feature (cluster-count weighted, PROTOCOL §6 family 3; the
  independent R6 construction of evidence_s7.py), per configuration and K, from the same saved band labels.

  python revision/scripts/stage12_adjacency_sensitivity.py [OUT_DIR]
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_stage12_adjacency_<UTC>/
  graph_stats.csv, band_fragmentation_rows.csv, band_fragmentation_summary.csv, band_eta2_rows.csv, band_eta2_summary.csv, summary.json,
  MANIFEST_sha256.csv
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
from sklearn.neighbors import BallTree

from audit_r1 import KS, PRIMARY, SENS, Campaign
from evidence_s7 import FEATS, eta2, features_r6
from revision import config as C
from revision.analysis import independent as I

RADII_KM = (5.0, 10.0)
CFG = [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"),
       ("btu", "smoothing_h4", "R6"), ("btu", "kmeans", "R6"), ("btu", "costbins_historical", "fe_lcoe"), ("btu", "costbins_tie_aware", "fe_lcoe"),
       ("bound", "coordinate", "-"), ("bound", "random", "-")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def radius_edges(nodes: pd.DataFrame, r_km: float):
    X = np.radians(nodes[["lat_deg", "lon_deg"]].to_numpy(float))
    nb = BallTree(X, metric="haversine").query_radius(X, r=r_km / C.EARTH_RADIUS_KM)
    ei = np.concatenate([np.full(len(v), i) for i, v in enumerate(nb)]); ej = np.concatenate(nb)
    keep = ei < ej
    return ei[keep].astype(np.int64), ej[keep].astype(np.int64)


def graph_stats(name, ei, ej, n, w):
    A = sparse.coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n))
    ncomp = connected_components(A, directed=False)[0]
    deg = np.bincount(ei, minlength=n) + np.bincount(ej, minlength=n)
    return {"graph": name, "edges": int(len(ei)), "components": int(ncomp), "isolates": int((deg == 0).sum()),
            "fe_pop_share_isolates": float(w[deg == 0].sum() / w.sum()), "mean_degree": float(2 * len(ei) / n)}, deg > 0


def band_stats(lab, ei, ej, connected):
    units = I.units_from_labels(lab, ei, ej)
    b = I.canonical(lab); u = I.canonical(units); n = len(b)
    pb = pd.DataFrame({"b": b, "u": u}).groupby("b").u.agg(["nunique", lambda s: s.value_counts().iloc[0]])
    pc = pd.DataFrame({"b": b[connected], "u": u[connected]}).groupby("b").u.nunique()
    return float(pb["nunique"].mean()), float(pb.iloc[:, 1].sum() / n), float(pc.reindex(range(b.max() + 1)).fillna(0).mean())


def main():
    c = Campaign()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else c.O / "stage4_2" / "analysis" / f"R1-matrix_stage12_adjacency_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"),
         "analysis_uncommitted": git("status", "--porcelain"), "radii_km": RADII_KM}
    n = len(c.nodes); w = c.w
    graphs = {g: c.E[g] for g in (PRIMARY,) + SENS}
    for r in RADII_KM:
        graphs[f"radius_{int(r)}km"] = radius_edges(c.nodes, r)
    stats, conn = [], {}
    for g, (ei, ej) in graphs.items():
        s, conn[g] = graph_stats(g, ei, ej, n, w); stats.append(s)
    pd.DataFrame(stats).to_csv(out / "graph_stats.csv", index=False)

    M = c.M; rows = []; erows = []; X = features_r6(c.nodes)
    for fam, meth, feat in CFG:
        jobs = c.jobs[(c.jobs.family == fam) & (c.jobs.method == meth) & (c.jobs.features == feat) & (c.jobs.graph == PRIMARY)]
        for jid, job in jobs.iterrows():
            P = c.part(jid)
            for K in KS:
                col = f"label_K{K}_d0"
                if col not in P:
                    continue
                lab = P[col].to_numpy()
                erows.append({"job_id": jid, "config": f"{meth}|{feat}", "K": K} | {f"band_eta2_{f}": float(v) for f, v in zip(FEATS, eta2(lab, X))})
                for g, (ei, ej) in graphs.items():
                    mc, lcs, mc_conn = band_stats(lab, ei, ej, conn[g])
                    r = {"job_id": jid, "family": fam, "method": meth, "features": feat, "seed_index": job.seed_index, "K": K, "graph": g,
                         "band_mean_components": mc, "band_weighted_largest_component_share": lcs, "band_mean_components_excl_isolates": mc_conn}
                    an = "own_graph" if g == PRIMARY else ("fixed_label" if g in SENS else None)
                    if an:                                                           # validate against the stored campaign metrics
                        st = M[(M.job_id == jid) & (M.K == K) & (M.ds_index == 0) & (M.analysis == an) & ((M.eval_graph == g) | (an == "own_graph"))]
                        if len(st):
                            st = st.iloc[0]
                            r["stored_match"] = bool(abs(mc - st.band_mean_components) <= 1e-12 and abs(lcs - st.band_weighted_largest_component_share) <= 1e-12)
                    rows.append(r)
        print(meth, feat, len(jobs), "jobs", flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "band_fragmentation_rows.csv", index=False)
    chk = R.dropna(subset=["stored_match"]) if "stored_match" in R else R.iloc[0:0]
    S["validation_vs_stored"] = {"compared": int(len(chk)), "matched": int(chk.stored_match.astype(bool).sum()) if len(chk) else 0,
                                 "by_graph": chk.groupby("graph").stored_match.apply(lambda s: f"{int(s.astype(bool).sum())}/{len(s)}").to_dict() if len(chk) else {}}

    key = lambda r: f"{r.method}|{r.features}"
    R["config"] = R.apply(key, axis=1)
    agg = R.groupby(["K", "graph", "config"]).agg(n=("job_id", "size"), median_components=("band_mean_components", "median"),
                                                  min_components=("band_mean_components", "min"), max_components=("band_mean_components", "max"),
                                                  median_components_excl_isolates=("band_mean_components_excl_isolates", "median"),
                                                  median_lcs=("band_weighted_largest_component_share", "median")).reset_index()
    v = agg[agg.config == "vgae|R6"].set_index(["K", "graph"])
    agg["ratio_components_to_vgae"] = agg.apply(lambda r: r.median_components / v.loc[(r.K, r.graph), "median_components"], axis=1)
    agg["ratio_components_excl_isolates_to_vgae"] = agg.apply(lambda r: r.median_components_excl_isolates / v.loc[(r.K, r.graph), "median_components_excl_isolates"], axis=1)
    agg.to_csv(out / "band_fragmentation_summary.csv", index=False)

    nonspatial = ["kmeans|R6", "costbins_historical|fe_lcoe", "costbins_tie_aware|fe_lcoe"]
    head = {}
    for g in graphs:
        t = agg[(agg.graph == g) & (agg.K == 8)].set_index("config")
        head[g] = {"vgae_median_components": round(float(t.loc["vgae|R6", "median_components"]), 2),
                   "ratios_to_vgae": {cfg: round(float(t.loc[cfg, "ratio_components_to_vgae"]), 2) for cfg in nonspatial + ["gae|R6", "smoothing_h2|R6"]},
                   "ratios_excl_isolates": {cfg: round(float(t.loc[cfg, "ratio_components_excl_isolates_to_vgae"]), 2) for cfg in nonspatial},
                   "lcs": {cfg: round(float(t.loc[cfg, "median_lcs"]), 3) for cfg in ["vgae|R6"] + nonspatial}}
    S["K8"] = head
    allk = agg[agg.config.isin(nonspatial)]
    S["min_ratio_any_K_graph"] = {cfg: {"ratio": round(float(g.ratio_components_to_vgae.min()), 2),
                                        "at": g.loc[g.ratio_components_to_vgae.idxmin(), ["K", "graph"]].astype(str).tolist()} for cfg, g in allk.groupby("config")}
    S["vgae_fewer_components_than_all_nonspatial_every_K_graph"] = bool((allk.ratio_components_to_vgae > 1).all())
    lcs = agg.pivot_table(index=["K", "graph"], columns="config", values="median_lcs")
    S["vgae_highest_lcs_vs_nonspatial"] = {f"K{k}|{g}": bool(lcs.loc[(k, g), "vgae|R6"] > lcs.loc[(k, g), nonspatial].max()) for k, g in lcs.index}
    E = pd.DataFrame(erows); E.to_csv(out / "band_eta2_rows.csv", index=False)
    es = E.groupby(["K", "config"])[[f"band_eta2_{f}" for f in FEATS]].median().reset_index(); es.to_csv(out / "band_eta2_summary.csv", index=False)
    S["band_eta2_K8_median"] = {r.config: {f: round(getattr(r, f"band_eta2_{f}"), 3) for f in FEATS} for r in es[es.K == 8].itertuples()}
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out / "MANIFEST_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path,bytes,sha256\n")
        for p in sorted(out.glob("*")):
            if p.name != "MANIFEST_sha256.csv":
                fh.write(f"{p.name},{p.stat().st_size},{sha(p)}\n")
    print(f"out {out}")


if __name__ == "__main__":
    main()
