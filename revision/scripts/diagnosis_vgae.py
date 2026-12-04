"""Read-only diagnostics for the VGAE-underperformance investigation (no training, no new partitions, no new methods).

  python revision/scripts/diagnosis_vgae.py
Output (write-once, hash-manifested): ZVR_OUT/stage4_2/analysis/R1-matrix_diagnosis_<UTC time>/
  G_* performance gap across K, features and graphs     A_* objective alignment (training objective vs economic fidelity)
  B_* feature structure and graph smoothness           C_* learning vs untrained smoothing (effect sizes, embedding spans)
  D_* band-then-unit structure across configurations   E_* instability decomposition
  F_* economic decomposition of the weighted error      summary.json, MANIFEST_sha256.csv
Every quantity is computed from saved job outputs, the F/Q2 node table and the graphs. Exploratory items are labelled.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision" / "scripts"))

import numpy as np
import pandas as pd
from scipy.sparse import identity
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from audit_r1 import KS, PRIMARY, Campaign, _structure, dist, q
from evidence_s7 import FEATS, features_r6
from revision import graph as G
from revision.analysis import independent as I
from revision.methods.smoothing import smoothed_features

MET = ["unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"]
SEED = 20261106


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ G gap
def g_gap(c: Campaign, out: Path, S: dict):
    rd = lambda f: pd.read_csv(c.res / f, low_memory=False)
    t2, t4, t10 = rd("T2_matched_comparison.csv"), rd("T4_graph_robustness.csv"), rd("T10_feature_sensitivities.csv")
    rows = []
    for setting, t, sel in [("K", t2, lambda t: t), ("graph retrain (K = 8)", t4, lambda t: t[(t.analysis == "retrain") & t.comparator_method.isin(["redcap", "skater"])]),
                            ("features (K = 8)", t10, lambda t: t[t.comparator_method.isin(["redcap", "skater"])])]:
        s = sel(t)
        for r in s[s.metric.isin(MET)].itertuples():
            key = r.K if setting == "K" else (r.graph if setting.startswith("graph") else r.features)
            rows.append({"setting": setting, "value": key, "comparator": r.comparator_method, "budget": int(r.matched_units), "metric": r.metric,
                         "vgae_median": r.seed_median, "vgae_min": r.seed_min, "vgae_max": r.seed_max, "n_seeds": r.n_seeds, "comparator_value": r.comparator,
                         "abs_diff_median_minus_comp": r.seed_median - r.comparator, "pct_diff": 100 * (r.seed_median - r.comparator) / r.comparator,
                         "seeds_better": round(r.n_seeds * r.share_seeds_better) if pd.notna(r.share_seeds_better) else np.nan})
    g = pd.DataFrame(rows); g.to_csv(out / "G_gap_K_features_graphs.csv", index=False)
    k8 = g[(g.setting == "K") & (g.value == 8)].set_index(["metric", "comparator"])
    brief = {("unit_wRMSE", "vgae"): 0.0658, ("unit_wRMSE", "redcap"): 0.05048, ("unit_wRMSE", "skater"): 0.05491, ("unit_W1", "vgae"): 0.02908,
             ("unit_W1", "redcap"): 0.01868, ("unit_W1", "skater"): 0.01975, ("unit_extent_km_median", "vgae"): 17.53, ("unit_extent_km_median", "redcap"): 39.19,
             ("unit_extent_km_median", "skater"): 28.78, ("unit_extent_km_popw_median", "vgae"): 100.9, ("unit_extent_km_popw_median", "redcap"): 74.0,
             ("unit_extent_km_popw_median", "skater"): 64.83}
    ver = {}
    for (m, who), v in brief.items():
        x = k8.loc[(m, "redcap")].vgae_median if who == "vgae" else k8.loc[(m, who)].comparator_value
        ver[f"{m}|{who}"] = {"brief": v, "source": float(x), "agrees_to_reported_precision": abs(x - v) <= 0.5 * 10 ** -(len(str(v).split(".")[1]))}
    S["G_brief_table_verified"] = ver


# ------------------------------------------------------------------------------------------------------------ A objective
def a_objective(c: Campaign, X: np.ndarray, A, out: Path, S: dict):
    n = len(c.l); rng = np.random.default_rng(SEED)
    ei, ej = c.E[PRIMARY]; pick = rng.choice(len(ei), 50_000, replace=False)
    pos = np.c_[ei[pick], ej[pick]]; neg = rng.integers(0, n, (50_000, 2)); neg = neg[neg[:, 0] != neg[:, 1]]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; pr = np.r_[pos, neg]
    def aucs(Z):
        Z = np.asarray(Z, float); ip = (Z[pr[:, 0]] * Z[pr[:, 1]]).sum(1); d = -((Z[pr[:, 0]] - Z[pr[:, 1]]) ** 2).sum(1)
        return float(roc_auc_score(y, ip)), float(roc_auc_score(y, d))
    xy = np.column_stack([c.nodes.lon_deg * 111.32 * np.cos(np.radians(c.lat0)), c.nodes.lat_deg * 110.57]); xy = (xy - xy.mean(0)) / xy.std(0)
    reps = [("coordinates", xy), ("R6 input features", X), ("untrained Â²X", smoothed_features(A, X, 2)), ("random 8-d", rng.standard_normal((n, 8)))]
    rows = [{"representation": k, "auc_inner_product": a, "auc_neg_sq_distance": b} for k, Z in reps for a, b in [aucs(Z)]]
    # learned embeddings, training logs and fidelity
    seeds = []
    for fam, meth, feat in [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural", "vgae", "R5"), ("neural", "vgae", "X4"),
                            ("neural_sens_epochs", "vgae", "R6")]:
        for jid in c.job_of(fam, meth, feat):
            j = c.jobs.loc[jid]; Z = np.load(c.run / "jobs" / jid / "embedding_mu.npy"); a, b = aucs(Z)
            log = {r["epoch"]: r for r in map(json.loads, (c.run / "jobs" / jid / "train_log.jsonl").read_text(encoding="utf-8").splitlines())}
            last = max(log)
            m = c.M[(c.M.job_id == jid) & (c.M.analysis == "own_graph") & (c.M.K == 8) & (c.M.ds_index == 0)].iloc[0]
            seeds.append({"config": f"{meth}|{feat}" + ("|300 epochs" if fam == "neural_sens_epochs" else ""), "seed_index": int(j.seed_index),
                          "auc_inner_product": a, "auc_neg_sq_distance": b, "logged_recon_auc_final": log[last].get("recon_auc"), "final_epoch": last,
                          "final_total_loss": log[last]["total"], "kl_share_final": log[last]["kl_scaled"] / log[last]["total"],
                          "pos_loss_final": log[last]["pos_loss"], "neg_loss_final": log[last]["neg_loss"],
                          "units_K8": int(m.units), "unit_wRMSE_K8": float(m.unit_wRMSE), "unit_W1_K8": float(m.unit_W1),
                          "eta2_fe_lcoe_K8": float(m.unit_eta2_fe_lcoe), "eta2_solar_pvout_K8": float(m.unit_eta2_solar_pvout)})
    sd = pd.DataFrame(seeds); sd.to_csv(out / "A_embeddings_training_and_fidelity.csv", index=False)
    rows += [{"representation": cfg, "auc_inner_product": float(g.auc_inner_product.median()), "auc_neg_sq_distance": float(g.auc_neg_sq_distance.median())}
             for cfg, g in sd.groupby("config")]
    pd.DataFrame(rows).to_csv(out / "A_adjacency_auc_by_representation.csv", index=False)
    v = sd[sd.config == "vgae|R6"]
    S["A_seed_level"] = {"spearman_auc_vs_wRMSE": float(spearmanr(v.logged_recon_auc_final, v.unit_wRMSE_K8).correlation),
                         "spearman_auc_vs_W1": float(spearmanr(v.logged_recon_auc_final, v.unit_W1_K8).correlation),
                         "spearman_loss_vs_wRMSE": float(spearmanr(v.final_total_loss, v.unit_wRMSE_K8).correlation),
                         "spearman_auc_vs_eta2_lcoe": float(spearmanr(v.logged_recon_auc_final, v.eta2_fe_lcoe_K8).correlation),
                         "logged_vs_recomputed_auc_max_abs": float((v.logged_recon_auc_final - v.auc_inner_product).abs().max())}
    p150 = v[v.seed_index < 10].set_index("seed_index"); p300 = sd[sd.config == "vgae|R6|300 epochs"].set_index("seed_index")
    pr_ = pd.DataFrame({"auc150": p150.logged_recon_auc_final, "auc300": p300.logged_recon_auc_final, "wRMSE150": p150.unit_wRMSE_K8, "wRMSE300": p300.unit_wRMSE_K8,
                        "W1_150": p150.unit_W1_K8, "W1_300": p300.unit_W1_K8, "eta2lcoe150": p150.eta2_fe_lcoe_K8, "eta2lcoe300": p300.eta2_fe_lcoe_K8})
    pr_.to_csv(out / "A_paired_150_vs_300.csv")
    S["A_paired_150_300"] = {"auc_increased": int((pr_.auc300 > pr_.auc150).sum()), "wRMSE_worse": int((pr_.wRMSE300 > pr_.wRMSE150).sum()),
                             "W1_worse": int((pr_.W1_300 > pr_.W1_150).sum()), "eta2_lcoe_lower": int((pr_.eta2lcoe300 < pr_.eta2lcoe150).sum()), "n": len(pr_)}
    # objective alignment across all K = 8 primary partitions: unweighted R6 feature homogeneity (the UTB objective family) vs FE-weighted fidelity
    M = c.M[(c.M.analysis == "own_graph") & (c.M.graph == PRIMARY) & (((c.M.K == 8) & (c.M.ds_index == 0)) | (c.M.family == "utb")) & (c.M.features == "R6")].copy()
    var = X.var(0); M["r6_within_share_unweighted"] = sum((1 - M[f"unit_eta2_{f}"]) * var[j] for j, f in enumerate(FEATS)) / var.sum()
    M["eta2_lcoe_unweighted"] = M["unit_eta2_fe_lcoe"]
    al = M[["family", "method", "seed_index", "budget", "units", "r6_within_share_unweighted", "eta2_lcoe_unweighted", "unit_R2_between", "unit_wRMSE", "unit_W1"]]
    al.to_csv(out / "A_alignment_partitions.csv", index=False)
    ac = al[(al.units >= 336) & (al.units <= 800)]                      # comparable unit counts only, so count does not drive the association
    S["A_alignment"] = {"spearman_r6_within_vs_wRMSE": float(spearmanr(ac.r6_within_share_unweighted, ac.unit_wRMSE).correlation),
                        "spearman_unweighted_lcoe_eta2_vs_weighted_R2": float(spearmanr(ac.eta2_lcoe_unweighted, ac.unit_R2_between).correlation),
                        "partitions": len(ac), "unit_range": [int(ac.units.min()), int(ac.units.max())]}
    k = al[(al.family != "utb") | (al.units == 483)]
    S["A_alignment_K8_by_method"] = k.groupby("method")[["units", "r6_within_share_unweighted", "eta2_lcoe_unweighted", "unit_R2_between"]].median().round(4).to_dict("index")


# ------------------------------------------------------------------------------------------------------------ B features
def b_features(c: Campaign, X: np.ndarray, A, out: Path, S: dict):
    n = len(c.l); deg = np.asarray(A.sum(1)).ravel(); Wr = A.multiply(1 / deg[:, None]).tocsr()
    pear = pd.DataFrame(np.corrcoef(X.T), index=FEATS, columns=FEATS); spear = pd.DataFrame(spearmanr(X).correlation, index=FEATS, columns=FEATS)
    pear.to_csv(out / "B_feature_correlation_pearson.csv"); spear.to_csv(out / "B_feature_correlation_spearman.csv")
    rows = []
    def smooth_stats(name, v):
        z = v - v.mean(); lag = Wr @ z
        moran = float(n / Wr.sum() * (z * lag).sum() / (z ** 2).sum())
        r2 = float(np.corrcoef(z, lag)[0, 1] ** 2)
        return {"variable": name, "moran_I_row_standardised": moran, "R2_own_on_neighbour_mean": r2,
                "R2_own_on_A2X": float(np.corrcoef(v, smoothed_features(A, v[:, None], 2).ravel())[0, 1] ** 2)}
    for j, f in enumerate(FEATS):
        rows.append(smooth_stats(f, X[:, j]))
    rows.append(smooth_stats("fe_lcoe (raw USD/kWh)", c.l))
    for t in ("Grid", "SA_PV", "MG_PV_Hybrid"):
        m = (c.nodes.fe_technology == t).to_numpy(); rows.append({"variable": f"fe_lcoe within {t}", "share_of_nodes": float(m.mean()),
                                                                     "lcoe_sd_within": float(c.l[m].std())})
    for coh in ("C1", "C2"):
        m = (c.nodes.cohort == coh).to_numpy(); rows.append({"variable": f"fe_lcoe within {coh}", "share_of_nodes": float(m.mean()), "lcoe_sd_within": float(c.l[m].std())})
    # how much of LCOE is explained by technology (between-technology share, FE-weighted)
    w = c.w; t = c.nodes.fe_technology.to_numpy(); mu = np.average(c.l, weights=w)
    mt = pd.Series(w * c.l).groupby(t).sum() / pd.Series(w).groupby(t).sum()
    rows.append({"variable": "share of FE-weighted LCOE variance between technologies", "value": float(np.average((mt.reindex(t).to_numpy() - mu) ** 2, weights=w) / np.average((c.l - mu) ** 2, weights=w))})
    pd.DataFrame(rows).to_csv(out / "B_graph_smoothness.csv", index=False)
    # feature sensitivity: VGAE configs at K = 8, with UTB on the same features at the same median count
    t10 = pd.read_csv(c.res / "T10_feature_sensitivities.csv"); rows = []
    feats_of = {"R6": "size, tier, PVOUT, MV distance, LCOE, investment/person", "R5": "R6 without LCOE", "X4": "size, tier, PVOUT, MV distance (exogenous only)",
                "R6|tier=exclude": "R6 without tier", "R6|tier=zscore": "R6, tier z-scored", "R6|solar=ghi": "R6 with GHI instead of PVOUT", "R6|solar=none": "R6 without solar"}
    for feat, desc in feats_of.items():
        s = c.vgae(8, features=feat); b = c.budgets["R6_primary"]["vgae_R6_K8"] if feat == "R6" else c.budgets["features_primary"][feat]
        r = {"features": feat, "content": desc, "seeds": len(s), "median_units": float(s.units.median()), "units_range": f"{int(s.units.min())}-{int(s.units.max())}", "utb_budget": b}
        for m in MET + ["unit_eta2_fe_lcoe", "unit_eta2_solar_pvout", "unit_eta2_log1p_mv_dist"]:
            r[f"vgae_{m}"] = float(s[m].median())
        for comp in ("redcap", "skater"):
            u = c.utb(comp, b, features=feat)
            for m in ("unit_wRMSE", "unit_W1", "unit_extent_km_popw_median", "unit_eta2_fe_lcoe"):
                r[f"{comp}_{m}"] = float(u[m])
            r[f"{comp}_ratio_wRMSE"] = r["vgae_unit_wRMSE"] / r[f"{comp}_unit_wRMSE"]
        rows.append(r)
    fs = pd.DataFrame(rows); base = fs.set_index("features").loc["R6"]
    for m in ("vgae_unit_wRMSE", "vgae_unit_W1", "vgae_unit_extent_km_popw_median", "median_units"):
        fs[f"delta_vs_R6_{m}"] = fs[m] - base[m]
    fs.to_csv(out / "B_feature_sensitivity_K8.csv", index=False)
    # REDCAP on X4 (no OnSSET outputs) against VGAE R6 (with LCOE)
    x4 = c.utb("redcap", c.budgets["features_primary"]["X4"], features="X4"); v6 = c.vgae(8)
    S["B_redcap_X4_vs_vgae_R6"] = {"redcap_X4_units": int(x4.units), "redcap_X4_wRMSE": float(x4.unit_wRMSE), "redcap_X4_W1": float(x4.unit_W1),
                                   "vgae_R6_best_seed_wRMSE": float(v6.unit_wRMSE.min()), "vgae_R6_best_seed_W1": float(v6.unit_W1.min()),
                                   "vgae_R6_min_units": int(v6.units.min()),
                                   "skater_X4_wRMSE": float(c.utb("skater", c.budgets["features_primary"]["X4"], features="X4").unit_wRMSE)}


# ------------------------------------------------------------------------------------------------------------ C learning vs smoothing
def c_learning(c: Campaign, X: np.ndarray, A, out: Path, S: dict):
    ctrl = [("neural", "gae", "R6"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6"), ("neural", "vgae_topology", "none"), ("btu", "kmeans", "R6")]
    rows = []
    for K in KS:
        s = c.vgae(K)
        for fam, meth, feat in ctrl:
            cr = c.sel(fam, meth, feat, K=K)
            for m in MET + ["units"]:
                low = m != "unit_R2_between"; a, b = s[m].to_numpy(float)[:, None], cr[m].to_numpy(float)[None, :]
                p = float(((a < b) if low else (a > b)).mean()) + 0.5 * float((a == b).mean())
                rows.append({"K": K, "control": f"{meth}|{feat}", "metric": m, "vgae_median": float(np.median(s[m])), "control_median": float(np.median(cr[m])),
                             "diff": float(np.median(s[m]) - np.median(cr[m])), "pct_diff": float(100 * (np.median(s[m]) - np.median(cr[m])) / np.median(cr[m])),
                             "prob_vgae_better": p if m != "units" else np.nan, "cliffs_delta_vgae_better": 2 * p - 1 if m != "units" else np.nan,
                             "vgae_units_median": float(s.units.median()), "control_units_median": float(cr.units.median())})
    pd.DataFrame(rows).to_csv(out / "C_effect_sizes_equal_K.csv", index=False)
    # how much of each learned embedding is a linear function of untrained smoothed features or of coordinates
    S_ = np.column_stack([smoothed_features(A, X, h) for h in (1, 2, 4)]); xy = np.column_stack([c.nodes.lon_deg, c.nodes.lat_deg])
    def r2(Z, B):
        D = np.c_[np.ones(len(B)), B]; beta = np.linalg.lstsq(D, Z, rcond=None)[0]; res = Z - D @ beta
        return float(1 - (res ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum())
    rows = []
    for fam, meth, feat in [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural_sens_epochs", "vgae", "R6")]:
        for jid in c.job_of(fam, meth, feat):
            Z = np.load(c.run / "jobs" / jid / "embedding_mu.npy")
            rows.append({"config": f"{meth}|{feat}" + ("|300 epochs" if fam == "neural_sens_epochs" else ""), "seed_index": int(c.jobs.loc[jid].seed_index),
                         "R2_on_A1X_A2X_A4X": r2(Z, S_), "R2_on_A2X": r2(Z, S_[:, 6:12]), "R2_on_input_X": r2(Z, X), "R2_on_coordinates": r2(Z, xy)})
    e = pd.DataFrame(rows); e.to_csv(out / "C_embedding_linear_span.csv", index=False)
    S["C_embedding_span_median"] = e.groupby("config")[["R2_on_A1X_A2X_A4X", "R2_on_A2X", "R2_on_input_X", "R2_on_coordinates"]].median().round(3).to_dict("index")


# ------------------------------------------------------------------------------------------------------------ D band-then-unit structure
def d_pipeline(c: Campaign, out: Path, S: dict):
    l, w = c.l, c.w; rows = []
    def extra(units):
        u = I.canonical(units); k = u.max() + 1; W = np.bincount(u, w, k); m = (np.bincount(u, w * l, k) / W)[u]
        sse_u = np.bincount(u, w * (l - m) ** 2, k); top = np.argsort(W)[::-1]
        p = np.sort(W); cum = np.cumsum(p); gini = float(1 - 2 * (cum / cum[-1]).sum() / len(p) + 1 / len(p))
        return {"gini_unit_fe_pop": gini, "sse_share_top10_units_by_fe": float(sse_u[top[:10]].sum() / sse_u.sum()),
                "fe_share_top10_units": float(W[top[:10]].sum() / W.sum()), "sse_share_top1pct_units": float(sse_u[top[:max(1, int(np.ceil(.01 * k)))]].sum() / sse_u.sum())}
    cfg = [("neural", "vgae", "R6"), ("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"),
           ("btu", "smoothing_h4", "R6"), ("btu", "kmeans", "R6")]
    for fam, meth, feat in cfg:
        for jid in c.job_of(fam, meth, feat):
            u = c.part(jid)["unit_K8_d0"].to_numpy()
            rows.append({"config": f"{meth}|{feat}", "seed_index": int(c.jobs.loc[jid].seed_index)} | _structure(c, u) | extra(u))
    for b in sorted({483} | {c.budgets["R6_primary"][k] for k in ("gae_R6_K8", "smoothing_h1_R6_K8", "smoothing_h2_R6_K8", "smoothing_h4_R6_K8", "vgae_topology_none_K8")}):
        for meth in ("redcap", "skater"):
            u = c.part(c.utb_job(meth, b))["unit"].to_numpy(); rows.append({"config": f"{meth}|R6 U{b}", "seed_index": np.nan} | _structure(c, u) | extra(u))
    d = pd.DataFrame(rows); d.to_csv(out / "D_structure_per_partition_K8.csv", index=False)
    cols = ["units", "singletons", "size_median", "size_max", "largest_unit_fe_pop_share", "fe_pop_share_top10pct_units", "extent_p50", "extent_median_non_singletons",
            "extent_popw_p50", "fe_pop_share_units_extent_ge100km", "gini_unit_fe_pop", "sse_share_top10_units_by_fe", "fe_share_top10_units"]
    sm = d.groupby("config")[cols].median().reset_index(); sm.to_csv(out / "D_structure_summary_K8.csv", index=False)
    # mechanism inside the VGAE pipeline: per band, the number of units and the share of the band held by its largest component
    rows = []
    for jid in c.job_of("neural", "vgae", "R6"):
        P = c.part(jid); b = P["label_K8_d0"].to_numpy(); u = P["unit_K8_d0"].to_numpy()
        for band in np.unique(b):
            m = b == band; uu, cnt = np.unique(u[m], return_counts=True); wu = pd.Series(c.w[m]).groupby(u[m]).sum()
            rows.append({"seed_index": int(c.jobs.loc[jid].seed_index), "band": int(band), "clusters": int(m.sum()), "units": len(uu), "singletons": int((cnt == 1).sum()),
                         "largest_component_cluster_share": float(cnt.max() / m.sum()), "largest_component_fe_share": float(wu.max() / wu.sum())})
    bb = pd.DataFrame(rows); bb.to_csv(out / "D_vgae_band_fragmentation.csv", index=False)
    S["D_band_fragmentation_median"] = bb[["clusters", "units", "singletons", "largest_component_cluster_share", "largest_component_fe_share"]].median().to_dict()


# ------------------------------------------------------------------------------------------------------------ E instability
def e_instability(c: Campaign, out: Path, S: dict):
    rows = []
    for jid in c.job_of("neural", "vgae", "R6"):
        P = c.part(jid); i = int(c.jobs.loc[jid].seed_index)
        for kind in ("label", "unit"):
            v = [I.ari(P[f"{kind}_K8_d{a}"], P[f"{kind}_K8_d{b}"]) for a, b in itertools.combinations(range(5), 2)]
            rows.append({"seed_index": i, "partition": "band" if kind == "label" else "unit", "within_seed_downstream_ARI_median": float(np.median(v)),
                         "min": float(np.min(v)), "max": float(np.max(v))})
    d = pd.DataFrame(rows); d.to_csv(out / "E_downstream_kmeans_ARI_within_seed.csv", index=False)
    m = c.sel("neural", "vgae", "R6", K=8, ds=None)[["seed_index", "ds_index", "unit_wRMSE", "unit_W1", "units"]]
    vc = {}
    for col in ("unit_wRMSE", "unit_W1", "units"):
        g = m.groupby("seed_index")[col]; within = float(g.var(ddof=1).mean()); between = float(g.mean().var(ddof=1))
        vc[col] = {"within_seed_var(downstream)": within, "between_seed_var(of seed means)": between, "between_share": between / (between + within)}
    S["E_variance_components_K8"] = vc
    S["E_downstream_ARI_median"] = d.groupby("partition").within_seed_downstream_ARI_median.median().to_dict()


# ------------------------------------------------------------------------------------------------------------ F economics
def f_economics(c: Campaign, out: Path, S: dict):
    l, w = c.l, c.w; n = c.nodes
    size = np.where(w < 100, "FE < 100", np.where(w < 1000, "FE 100-999", "FE >= 1000"))
    lmed = I._wquantile(l, w, .5); lcl = np.where(l <= lmed, "LCOE <= weighted median", "LCOE > weighted median")
    groups = {"cohort x technology x size": n.cohort.to_numpy() + " | " + n.fe_technology.to_numpy() + " | " + size,
              "cohort": n.cohort.to_numpy(), "technology": n.fe_technology.to_numpy(), "size": size, "LCOE class": lcl}
    parts = {f"vgae_seed{int(c.jobs.loc[j].seed_index):02d}": c.part(j)["unit_K8_d0"].to_numpy() for j in c.job_of("neural", "vgae", "R6")}
    parts |= {m: c.part(c.utb_job(m, 483))["unit"].to_numpy() for m in ("redcap", "skater")}
    sse = {}
    for name, u in parts.items():
        u = I.canonical(u); k = u.max() + 1; m = (np.bincount(u, w * l, k) / np.bincount(u, w, k))[u]; sse[name] = w * (l - m) ** 2
    rows = []
    for gname, g in groups.items():
        for gv in np.unique(g):
            msk = g == gv; r = {"grouping": gname, "group": gv, "clusters": int(msk.sum()), "fe_pop_share": float(w[msk].sum() / w.sum())}
            v = [sse[k][msk].sum() / sse[k].sum() for k in parts if k.startswith("vgae")]
            r["vgae_sse_share_median"] = float(np.median(v))
            vr = [np.sqrt(sse[k][msk].sum() / w[msk].sum()) for k in parts if k.startswith("vgae")]; r["vgae_group_rmse_median"] = float(np.median(vr))
            for comp in ("redcap", "skater"):
                r[f"{comp}_sse_share"] = float(sse[comp][msk].sum() / sse[comp].sum()); r[f"{comp}_group_rmse"] = float(np.sqrt(sse[comp][msk].sum() / w[msk].sum()))
                ex = [(sse[k][msk].sum() - sse[comp][msk].sum()) / (sse[k].sum() - sse[comp].sum()) for k in parts if k.startswith("vgae")]
                r[f"share_of_excess_sse_vs_{comp}_median"] = float(np.median(ex))
            rows.append(r)
    f = pd.DataFrame(rows); f.to_csv(out / "F_sse_decomposition_K8.csv", index=False)
    # technology mixing inside units
    rows = []
    for name, u in parts.items():
        u = I.canonical(u); sh = I.shares(u, n); mixed = (sh.dominant_share < 0.6).to_numpy()[u]
        rows.append({"partition": name, "fe_share_in_units_dominant_lt_0.6": float(w[mixed].sum() / w.sum()), "sse_share_from_those_units": float(sse[name][mixed].sum() / sse[name].sum())})
    mx = pd.DataFrame(rows); mx.to_csv(out / "F_technology_mixing_K8.csv", index=False)
    v = mx[mx.partition.str.startswith("vgae")]
    S["F_tech_mixing"] = {"vgae_median": v.drop(columns="partition").median().to_dict()} | mx.set_index("partition").loc[["redcap", "skater"]].to_dict("index")
    # graph neighbourhood of each technology, and where each partition puts its FE population
    A = G.adjacency(pd.read_parquet(c.O / "graph" / f"{PRIMARY}.parquet"), n.gep_id.to_numpy()).tocsr(); tech = n.fe_technology.to_numpy()
    deg = np.asarray(A.sum(1)).ravel(); nb_l = (A @ l) / deg; rows = []
    for t_ in ("Grid", "SA_PV", "MG_PV_Hybrid"):
        m = tech == t_; same = np.asarray(A[m] @ (tech == t_).astype(float)).ravel() / deg[m]
        r = {"technology": t_, "clusters": int(m.sum()), "fe_pop_share": float(w[m].sum() / w.sum()), "mean_share_of_graph_neighbours_same_technology": float(same.mean()),
             "fe_weighted_mean_abs_lcoe_minus_neighbour_mean": float(np.average(np.abs(l[m] - nb_l[m]), weights=w[m])), "fe_weighted_mean_lcoe": float(np.average(l[m], weights=w[m]))}
        v = []
        for name, u in parts.items():
            u = I.canonical(u); dom = I.shares(u, n).dominant.to_numpy()[u]; share = float(w[m & (dom != t_)].sum() / w[m].sum())
            if name.startswith("vgae"):
                v.append(share)
            else:
                r[f"{name}: FE share of this technology in units dominated by another"] = share
        r["vgae (30 seeds, median): FE share in units dominated by another"] = float(np.median(v))
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "F_technology_neighbourhoods_K8.csv", index=False)
    # exploratory: energy-weighted reconstruction (kWh of first-electrification demand instead of people)
    e = n.fe_energy_kwh_per_year.to_numpy(float); rows = []
    for name, u in parts.items():
        u = I.canonical(u); k = u.max() + 1; me = (np.bincount(u, e * l, k) / np.bincount(u, e, k))[u]
        rows.append({"partition": name, "energy_weighted_wRMSE": float(np.sqrt(np.average((l - me) ** 2, weights=e))), "energy_weighted_W1": I.w1_quantile(l, me, e),
                     "population_weighted_wRMSE": float(np.sqrt(sse[name].sum() / w.sum()))})
    ew = pd.DataFrame(rows); ew.to_csv(out / "F_energy_weighted_EXPLORATORY.csv", index=False)
    vv = ew[ew.partition.str.startswith("vgae")]
    S["F_energy_weighted_EXPLORATORY"] = {"vgae_median": vv[["energy_weighted_wRMSE", "energy_weighted_W1"]].median().to_dict(),
                                          "vgae_best": vv[["energy_weighted_wRMSE", "energy_weighted_W1"]].min().to_dict(),
                                          "redcap": ew[ew.partition == "redcap"].iloc[0, 1:3].to_dict(), "skater": ew[ew.partition == "skater"].iloc[0, 1:3].to_dict()}


def main():
    c = Campaign()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else c.O / "stage4_2" / "analysis" / f"R1-matrix_diagnosis_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"), "analysis_uncommitted": git("status", "--porcelain")}
    X = features_r6(c.nodes); A = G.adjacency(pd.read_parquet(c.O / "graph" / f"{PRIMARY}.parquet"), c.nodes.gep_id.to_numpy())
    for f in (lambda: g_gap(c, out, S), lambda: a_objective(c, X, A, out, S), lambda: b_features(c, X, A, out, S), lambda: c_learning(c, X, A, out, S),
              lambda: d_pipeline(c, out, S), lambda: e_instability(c, out, S), lambda: f_economics(c, out, S)):
        t = time.time(); f(); print(f"step {time.time() - t:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out / "MANIFEST_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path,bytes,sha256\n")
        for p in sorted(out.glob("*")):
            if p.name != "MANIFEST_sha256.csv":
                fh.write(f"{p.name},{p.stat().st_size},{sha(p)}\n")
    print(f"out {out}")


if __name__ == "__main__":
    main()
