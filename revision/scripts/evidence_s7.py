"""Supplementary evidence for questions left open by the post-run audit (audit_r1.py).

  python revision/scripts/evidence_s7.py
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_s7_<UTC time>/
  E1_* feature homogeneity (eta^2) validated independently; embedding feature-preservation probes
  E2_* band-level cost reconstruction and decision checks; descriptive adjacent-LCOE-jump statistics
  E3_* historical nearest-centroid matching distances (release v1.0.0 analysis) and polygon-overlap support of the corrected universe F
  summary.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision" / "scripts"))

import numpy as np
import pandas as pd
from scipy.sparse import identity
from sklearn.neighbors import NearestNeighbors

from audit_r1 import KS, PRIMARY, Campaign, dist, q
from revision import config as C
from revision import graph as G
from revision.analysis import independent as I
from revision.features import feature_matrix              # compared with, not used for, the independent construction
from revision.methods.smoothing import smoothed_features  # the Â^hX control's own operator, used as a probe baseline

FEATS = ["log1p_pop2020", "demand_tier_binary01", "solar_pvout", "log1p_mv_dist", "fe_lcoe", "log_investment_per_person"]
RELEASE = ROOT                                            # v1.0.0 release files (data/processed) in this repository
STAGE1 = Path(os.environ["ZVR_STAGE1_AUDIT"]) if os.environ.get("ZVR_STAGE1_AUDIT") else None   # optional: settlement re-match of the initial audit (E3)
THRESHOLDS = (0.10, 0.20, 0.30)
PROBE_SEED, FOLDS, KNN = 20261106, 5, 10


def features_r6(n: pd.DataFrame) -> np.ndarray:
    """R6 from FEATURE_GRAPH_SPEC §1 written out independently (population z-score, ddof = 0; tier coded 0/1, not z-scored)."""
    z = lambda v: (v - v.mean()) / v.std()
    f = lambda c: n[c].to_numpy(float)
    return np.column_stack([z(np.log1p(f("pop2020_people"))), (f("demand_tier_kwh_per_person_yr") > 400).astype(float), z(f("pvout_kwh_kwp_day")),
                            z(np.log1p(f("mv_dist_km_gep"))), z(f("fe_lcoe_usd_per_kwh")), z(np.log(f("investment_per_fe_person_usd")))])


def eta2(units, X) -> np.ndarray:
    """Per-feature eta^2 = 1 - within-group SS / total SS, cluster-count weighted (PROTOCOL §6 family 3)."""
    u = I.canonical(units); k = u.max() + 1; n_u = np.bincount(u, minlength=k)
    m = np.column_stack([np.bincount(u, X[:, j], k) / n_u for j in range(X.shape[1])])
    return 1 - ((X - m[u]) ** 2).sum(0) / ((X - X.mean(0)) ** 2).sum(0)


def curve(groups, l, w) -> dict:
    """Ordered supply-curve steps (FE-weighted group mean LCOE, ascending) and adjacent jumps, as in the submitted
    src/evaluate_supply_curves.py (max, mean, SD with ddof = 1), here with FE-population weights. Descriptive only."""
    g = I.canonical(groups); k = g.max() + 1; m = np.sort(np.bincount(g, w * l, k) / np.bincount(g, w, k)); d = np.diff(m)
    return {"steps": int(k), "max_jump": float(d.max()) if len(d) else np.nan, "mean_jump": float(d.mean()) if len(d) else np.nan,
            "sd_jump": float(d.std(ddof=1)) if len(d) > 1 else np.nan}


def reconstruction(groups, l, w) -> dict:
    g = I.canonical(groups); k = g.max() + 1; W = w.sum(); m = (np.bincount(g, w * l, k) / np.bincount(g, w, k))[g]
    mu = (w * l).sum() / W; within = (w * (l - m) ** 2).sum() / W
    r = {"wRMSE": np.sqrt(within), "wMAE": (w * np.abs(l - m)).sum() / W, "R2_between": 1 - within / ((w * (l - mu) ** 2).sum() / W),
         "W1": I.w1_quantile(l, m, w)}
    for c in THRESHOLDS:
        r[f"abs_error_le_{c:.2f}"] = abs(w[m <= c].sum() - w[l <= c].sum()) / W
    return r


# ------------------------------------------------------------------------------------------------------------ E1 + E2 (one pass)
def e1_e2_pass(c: Campaign, X: np.ndarray, out: Path, S: dict):
    l, w = c.l, c.w; n = len(l)
    eta_rows, band_rows, bad_eta = [], [], []
    for jid, job in c.jobs.iterrows():
        P = c.part(jid); utb = job.family == "utb"
        for st in c.M[c.M.job_id == jid].to_dict("records"):
            if utb:
                lab = P["label"].to_numpy(); bands = None
            else:
                lab = P[f"label_K{int(st['K'])}_d{int(st['ds_index'])}"].to_numpy(); bands = lab
            g = job.graph if st["analysis"] == "own_graph" else st["eval_graph"]
            units = I.units_from_labels(lab, *c.E[g])
            e = eta2(units, X)
            for j, f in enumerate(FEATS):
                d = abs(e[j] - st[f"unit_eta2_{f}"]); eta_rows.append((f, d))
                if d > 1e-9:
                    bad_eta.append((jid, st["K"], st["ds_index"], st["analysis"], st["eval_graph"], f, st[f"unit_eta2_{f}"], e[j]))
            if st["analysis"] != "own_graph" or (not utb and int(st["ds_index"]) != 0):
                continue
            r = {"job_id": jid, "family": job.family, "method": job.method, "features": job.features, "graph": job.graph, "seed_index": job.seed_index,
                 "K": st["K"], "budget": job.budget, "units": int(st["units"])}
            ur = reconstruction(units, l, w); uc = curve(units, l, w)
            r |= {f"unit_{k}": v for k, v in ur.items()} | {f"unit_curve_{k}": v for k, v in uc.items()}
            if bands is not None:
                br = reconstruction(bands, l, w); bc = curve(bands, l, w)
                b = I.canonical(bands); u = I.canonical(units)
                per_band = pd.DataFrame({"b": b, "u": u}).groupby("b").u.agg(["nunique", lambda s: s.value_counts().iloc[0]])
                r |= {f"band_{k}": v for k, v in br.items()} | {f"band_curve_{k}": v for k, v in bc.items()}
                r |= {"band_mean_components": float(per_band["nunique"].mean()), "band_weighted_largest_component_share": float(per_band.iloc[:, 1].sum() / n)}
                for k in ("wRMSE", "wMAE", "R2_between", "W1"):                      # cross-check the stored band metrics
                    r[f"check_band_{k}"] = abs(br[k] - st[f"band_{k}"]) <= 1e-9 * max(1, abs(st[f"band_{k}"]))
                for k in ("band_mean_components", "band_weighted_largest_component_share"):
                    r[f"check_{k}"] = abs(r[k] - st[k]) <= 1e-12
                r["check_unit_refines_band"] = ur["wRMSE"] <= br["wRMSE"] + 1e-15 and ur["W1"] <= br["W1"] + 1e-12
            band_rows.append(r)
    ed = pd.DataFrame(eta_rows, columns=["feature", "abs_diff"])
    ea = ed.groupby("feature").abs_diff.agg(["size", "max"]).reset_index().rename(columns={"size": "values", "max": "max_abs_diff"})
    ea.to_csv(out / "E1_eta2_independent_check.csv", index=False)
    pd.DataFrame(bad_eta[:200], columns=["job_id", "K", "ds_index", "analysis", "eval_graph", "feature", "stored", "independent"]).to_csv(
        out / "E1_eta2_mismatches.csv", index=False)
    br = pd.DataFrame(band_rows); br.to_csv(out / "E2_band_unit_rows.csv", index=False)
    checks = [x for x in br.columns if x.startswith("check_")]
    S["E1_eta2"] = {"values_compared": len(ed), "mismatches": len(bad_eta), "max_abs_diff": float(ed.abs_diff.max())}
    S["E2_checks"] = {x: f"{int(br[x].dropna().astype(bool).sum())}/{int(br[x].notna().sum())}" for x in checks}
    return br


def e2_summaries(c: Campaign, br: pd.DataFrame, out: Path, S: dict):
    node = curve(np.arange(len(c.l)), c.l, c.w)
    cfg = [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural", "vgae", "R5"), ("neural", "vgae", "X4"),
           ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6"), ("btu", "kmeans", "R6"),
           ("btu", "costbins_historical", "fe_lcoe"), ("btu", "costbins_tie_aware", "fe_lcoe"), ("bound", "coordinate", "-"), ("bound", "random", "-")]
    cols = ["units", "band_wRMSE", "unit_wRMSE", "band_R2_between", "unit_R2_between", "band_W1", "unit_W1", "band_abs_error_le_0.10", "unit_abs_error_le_0.10",
            "band_abs_error_le_0.20", "unit_abs_error_le_0.20", "band_abs_error_le_0.30", "unit_abs_error_le_0.30", "band_curve_max_jump", "band_curve_sd_jump",
            "unit_curve_max_jump", "unit_curve_sd_jump", "band_mean_components", "band_weighted_largest_component_share"]
    rows = []
    for K in KS:
        for fam, meth, feat in cfg:
            s = br[(br.family == fam) & (br.method == meth) & (br.features == feat) & (br.graph == PRIMARY) & (br.K == K)]
            if not len(s):
                continue
            rows.append({"K": K, "config": f"{meth}|{feat}", "n": len(s)} | {k: float(s[k].median()) for k in cols} |
                        {f"{k}_min": float(s[k].min()) for k in ("band_curve_max_jump", "unit_curve_max_jump")} |
                        {f"{k}_max": float(s[k].max()) for k in ("band_curve_max_jump", "unit_curve_max_jump")})
        b = c.budgets["R6_primary"][f"vgae_R6_K{K}"]
        for meth in ("redcap", "skater"):
            s = br[(br.method == meth) & (br.features == "R6") & (br.graph == PRIMARY) & (br.budget == b)]
            rows.append({"K": K, "config": f"{meth}|R6 U{b}", "n": len(s)} | {k: float(s[k].iat[0]) if k in s and pd.notna(s[k].iat[0]) else np.nan for k in cols})
    sm = pd.DataFrame(rows); sm.to_csv(out / "E2_band_vs_unit_summary.csv", index=False)
    S["E2_node_level_curve"] = node
    # band vs unit gap for VGAE R6 (the units refine the bands)
    v = br[(br.family == "neural") & (br.method == "vgae") & (br.features == "R6") & (br.graph == PRIMARY)]
    S["E2_vgae_band_vs_unit"] = {f"K{K}": {"bands_wRMSE": dist(v[v.K == K].band_wRMSE), "units_wRMSE": dist(v[v.K == K].unit_wRMSE),
                                           "bands_W1": dist(v[v.K == K].band_W1), "units_W1": dist(v[v.K == K].unit_W1)} for K in KS}


# ------------------------------------------------------------------------------------------------------------ E1 probes
def e1_probes(c: Campaign, X: np.ndarray, out: Path, S: dict):
    n = len(c.l); ids = c.nodes.gep_id.to_numpy()
    A = G.adjacency(pd.read_parquet(c.O / "graph" / f"{PRIMARY}.parquet"), ids)
    nb = A + identity(n, format="csr")
    nbm = np.asarray(nb @ X) / np.asarray(nb.sum(1))                                  # neighbourhood mean (node and its graph neighbours)
    xy = np.column_stack([c.nodes.lon_deg * 111.32 * np.cos(np.radians(c.lat0)), c.nodes.lat_deg * 110.57])
    Y = np.column_stack([X, nbm, (xy - xy.mean(0)) / xy.std(0)])
    tnames = [f"own:{f}" for f in FEATS] + [f"neighbourhood_mean:{f}" for f in FEATS] + ["coord:x_km", "coord:y_km"]
    fold = np.random.default_rng(PROBE_SEED).permutation(n) % FOLDS
    deg = np.asarray(A.sum(1)).ravel()

    def probe(Z):
        Z = np.asarray(Z, float); pl, pk = np.empty_like(Y), np.empty_like(Y)
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            D = np.c_[np.ones(tr.sum()), Z[tr]]; beta = np.linalg.lstsq(D, Y[tr], rcond=None)[0]
            pl[te] = np.c_[np.ones(te.sum()), Z[te]] @ beta
            idx = NearestNeighbors(n_neighbors=KNN).fit(Z[tr]).kneighbors(Z[te], return_distance=False)
            pk[te] = Y[tr][idx].mean(1)
        r2 = lambda p: 1 - ((Y - p) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
        nn = NearestNeighbors(n_neighbors=9).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
        prec = float(np.asarray(A[np.repeat(np.arange(n), 8), nn.ravel()]).ravel().mean())
        return r2(pl), r2(pk), prec

    reps = []
    for fam, meth, feat in [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural", "vgae", "R5"),
                            ("neural", "vgae", "X4"), ("neural_sens_epochs", "vgae", "R6")]:
        for jid in c.job_of(fam, meth, feat):
            reps.append((f"{meth}|{feat}" + ("|300 epochs" if fam == "neural_sens_epochs" else ""), int(c.jobs.loc[jid].seed_index),
                         lambda jid=jid: np.load(c.run / "jobs" / jid / "embedding_mu.npy")))
    reps += [("input R6 features (6-d)", 0, lambda: X)] + [(f"untrained Â^{h}X (6-d)", 0, lambda h=h: smoothed_features(A, X, h)) for h in (1, 2, 4)]
    reps += [("coordinates (2-d)", 0, lambda: xy), ("random Gaussian (8-d, null)", 0, lambda: np.random.default_rng(PROBE_SEED).standard_normal((n, 8)))]
    rows = []
    for name, seed, get in reps:
        lin, knn, prec = probe(get())
        for t, a, b in zip(tnames, lin, knn):
            rows.append({"representation": name, "seed_index": seed, "target": t, "linear_R2": float(a), "knn10_R2": float(b), "graph_neighbour_precision_at8": prec})
    d = pd.DataFrame(rows); d.to_csv(out / "E1_probes_long.csv", index=False)
    sm = d.groupby(["representation", "target"]).agg(n=("seed_index", "size"), linear_R2=("linear_R2", "median"), linear_R2_min=("linear_R2", "min"),
                                                    linear_R2_max=("linear_R2", "max"), knn10_R2=("knn10_R2", "median"), knn10_R2_min=("knn10_R2", "min"),
                                                    knn10_R2_max=("knn10_R2", "max"), graph_neighbour_precision_at8=("graph_neighbour_precision_at8", "median")).reset_index()
    sm.to_csv(out / "E1_probes_summary.csv", index=False)
    S["E1_probes"] = {"targets": tnames, "folds": FOLDS, "fold_seed": PROBE_SEED, "knn_k": KNN, "random_neighbour_precision_expected": float(deg.mean() / (n - 1)),
                      "representations": int(d.representation.nunique())}
    # eta^2 of the K = 8 units (stored metrics, validated above): what the partitions keep homogeneous
    rows = []
    for fam, meth, feat in [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "kmeans", "R6")]:
        s = c.sel(fam, meth, feat, K=8)
        rows.append({"partition": f"{meth}|{feat} (K = 8)", "n": len(s)} | {f: float(s[f"unit_eta2_{f}"].median()) for f in FEATS})
    for meth in ("redcap", "skater"):
        s = c.utb(meth, c.budgets["R6_primary"]["vgae_R6_K8"])
        rows.append({"partition": f"{meth} U{c.budgets['R6_primary']['vgae_R6_K8']}", "n": 1} | {f: float(s[f"unit_eta2_{f}"]) for f in FEATS})
    pd.DataFrame(rows).to_csv(out / "E1_unit_eta2_K8.csv", index=False)


# ------------------------------------------------------------------------------------------------------------ E3
def e3_matching(c: Campaign, out: Path, S: dict):
    ft = pd.read_csv(RELEASE / "data/processed/zambia_feature_table_2030_cluster_ready.csv", usecols=["settlement_id", "match_distance_km"])
    rm = pd.read_csv(STAGE1 / "02_diagnostics/outputs/out/rematch.csv", usecols=["settlement_id", "gep_idx", "md", "gep_pop2030"])
    gep = pd.read_csv(C.gep_csv(), usecols=["id", "Pop2030"])
    rm["gep_id"] = gep.id.to_numpy()[rm.gep_idx]
    idx_ok = bool(np.allclose(gep.Pop2030.to_numpy()[rm.gep_idx], rm.gep_pop2030, rtol=1e-6))
    m = ft.merge(rm, on="settlement_id", how="outer", indicator=True)
    ov = pd.read_parquet(c.O / "data" / "dre_gep_overlaps.parquet")
    pairs = set(zip(ov.gep_id, ov.geohash)); F = set(ov.gep_id)
    m["matched_record_overlaps_settlement"] = [(g, s) in pairs for g, s in zip(m.gep_id, m.settlement_id)]
    m["matched_record_in_F"] = m.gep_id.isin(F)
    m["settlement_overlaps_any_F_cluster"] = m.settlement_id.isin(set(ov.geohash))
    d = m.match_distance_km.to_numpy(float)
    hist = {"settlements_matched": int(len(ft)), "rematch_rows": int(len(rm)), "rows_in_both": int((m._merge == "both").sum()),
            "gep_idx_maps_to_source_rows": idx_ok, "max_abs_diff_md_vs_match_distance_km": float(np.nanmax(np.abs(m.md - m.match_distance_km))),
            "unique_gep_records": int(rm.gep_id.nunique()), "gep_records_shared": int((rm.gep_id.value_counts() > 1).sum()),
            "settlements_on_shared_records": int(rm.gep_id.map(rm.gep_id.value_counts()).gt(1).sum()), "max_settlements_per_record": int(rm.gep_id.value_counts().max()),
            "distance_km": {k: float(v) for k, v in pd.Series(d).describe(percentiles=[.5, .9, .95, .99]).items()},
            "share_gt_1km": float((d > 1).mean()), "share_gt_2km": float((d > 2).mean()), "share_le_5km": float((d <= 5).mean()),
            "share_matched_record_not_overlapping_settlement": float(1 - m.matched_record_overlaps_settlement.mean()),
            "share_matched_record_in_F": float(m.matched_record_in_F.mean()), "share_settlements_overlapping_some_F_cluster": float(m.settlement_overlaps_any_F_cluster.mean()),
            "excluded_record": "kwk3dshh0n at 5.93 km (stage-1 audit E9; not in the 24,550-row table)"}
    pd.DataFrame({"match_distance_km": np.sort(d), "ecdf": np.arange(1, len(d) + 1) / len(d)}).to_csv(out / "E3_match_distance_ecdf.csv", index=False)
    nodes = pd.read_parquet(c.O / "data" / "fq2_nodes.parquet")
    dre_n = len(pd.read_csv(C.dre_csv(), usecols=[0]))
    per_cluster, per_settlement = ov.groupby("gep_id").size(), ov.groupby("geohash").size()
    fg, fd = nodes.pvout_overlap_frac_of_gep.to_numpy(float), nodes.pvout_overlap_frac_of_dre.to_numpy(float)
    rev = {"overlap_pairs": int(len(ov)), "clusters_in_F": int(ov.gep_id.nunique()), "F_nodes_table": int(len(nodes)), "F_active": int(nodes.active.sum()),
           "dre_csv_records": dre_n, "settlements_overlapping_F": int(ov.geohash.nunique()),
           "overlaps_per_cluster": {k: float(v) for k, v in per_cluster.describe(percentiles=[.5, .9, .99]).items()},
           "clusters_with_1_overlap_share": float((per_cluster == 1).mean()),
           "overlaps_per_settlement": {k: float(v) for k, v in per_settlement.describe(percentiles=[.5, .9, .99]).items()},
           "selected_pair_frac_of_gep_quantiles": {p: q(fg, p) for p in (.01, .05, .1, .25, .5, .75)},
           "selected_pair_frac_of_dre_quantiles": {p: q(fd, p) for p in (.01, .05, .1, .25, .5, .75)},
           "clusters_lt1pct_of_both": int(((fg < .01) & (fd < .01)).sum()), "clusters_lt5pct_of_gep": int((fg < .05).sum()),
           "active_lt1pct_of_both": int(((fg < .01) & (fd < .01) & nodes.active.to_numpy()).sum()),
           "active_lt5pct_of_gep": int(((fg < .05) & nodes.active.to_numpy()).sum())}
    pd.DataFrame({"frac_of_gep": np.sort(fg), "frac_of_dre": np.sort(fd), "ecdf": np.arange(1, len(fg) + 1) / len(fg)}).to_csv(out / "E3_overlap_fraction_ecdf.csv", index=False)
    S["E3"] = {"historical_matching": hist, "revised_support": rev}


def main():
    c = Campaign()
    out = c.O / "stage4_2" / "analysis" / f"R1-matrix_s7_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"), "analysis_uncommitted": git("status", "--porcelain")}
    X = features_r6(c.nodes)
    Xc, names = feature_matrix(c.nodes, "R6")
    S["E1_features_equal_campaign"] = {"names_equal": list(names) == FEATS, "max_abs_diff": float(np.abs(X - Xc).max())}
    for name, f in (("e1_e2_pass", lambda: e1_e2_pass(c, X, out, S)),):
        t = time.time(); br = f(); print(f"{name}: {time.time() - t:.0f} s", flush=True)
    steps = [lambda: e2_summaries(c, br, out, S), lambda: e1_probes(c, X, out, S)]
    if STAGE1 is not None:
        steps.append(lambda: e3_matching(c, out, S))
    else:
        S["E3"] = "not run: ZVR_STAGE1_AUDIT not set (E3 reads the settlement re-match table of the initial audit)"
    for f in steps:
        t = time.time(); f(); print(f"step: {time.time() - t:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    print(f"out {out}")


if __name__ == "__main__":
    main()
