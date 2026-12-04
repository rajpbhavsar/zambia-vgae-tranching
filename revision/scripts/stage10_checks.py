"""Targeted read-only checks of unit-level cost errors and planning labels (no training, no new partitions, no change to the stored outputs).

  python revision/scripts/stage10_checks.py [OUT_DIR]
Output (write-once, hash-manifested): ZVR_OUT/stage4_2/analysis/R1-matrix_stage10_checks_<UTC time>/
  A1_gep_99_semantics.csv          share of LCOE values >= 99 per technology field, chosen vs not chosen, national and F
  A5_cohort_fidelity_byK.csv       pooled and cohort-specific errors, cohort mixing, K = 4-16 (stored campaign metrics)
  A6_campaign_scope.csv            jobs, seeds and budgets per family x method x features x graph (from spec.json)
  B1_unit_error_<partition>.csv    per-unit E_u = sum w (l - mean_u)^2 with composition, extent; B1_unit_members.csv
  B1_example_overlap.csv           the clusters of one post-hoc example unit under all three partitions
  B2_weak_overlap.csv              fixed-partition materiality of weak polygon overlaps (all 30 VGAE seeds, REDCAP, SKATER)
  B3_sapv_coverage.csv             stand-alone PV coverage, recomputed from the raw GEP file with the campaign's definitions
  B4_extent_definition.csv         popw extent reproduced, plus projected-CRS and estimator sensitivities (descriptive)
  summary.json, MANIFEST_sha256.csv
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision" / "scripts"))

import numpy as np
import pandas as pd

from audit_r1 import Campaign
from revision.analysis import independent as I

TECHS = ["Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def budget(c: Campaign, K: int) -> int:
    """Median-matched REDCAP/SKATER budget for VGAE R6 at K (budgets.json, amendment 01 §1.1)."""
    return int(c.budgets["R6_primary"][f"vgae_R6_K{K}"])


def gep_raw() -> Path:
    p = os.environ.get("ZVR_GEP_CSV")
    if not p:
        raise SystemExit("set ZVR_GEP_CSV (see local_env.sh)")
    return Path(p)


# ------------------------------------------------------------------------------------------------------------ A1
def a1_sentinels(c: Campaign, out: Path, S: dict):
    cols = ["id", "MinimumOverall2025", "MinimumOverall2030"] + [f"{t}{y}" for t in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Wind_Hybrid", "MG_Hydro") for y in (2025, 2030)]
    d = pd.read_csv(gep_raw(), usecols=cols + ["ElecStart", "ElecStatusIn2025"])
    d["cohort"] = np.select([d.ElecStart == 1, d.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")   # data_fq2.py L41
    inF = d.id.isin(c.nodes.gep_id)
    rows = []
    for coh, y in (("C1", 2025), ("C2", 2030)):
        m = d.cohort == coh; win = d.loc[m, f"MinimumOverall{y}"].str.replace(str(y), "", regex=False).to_numpy()
        for t in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Wind_Hybrid", "MG_Hydro"):
            v = d.loc[m, f"{t}{y}"].to_numpy(float)
            for scope, s in (("national", np.ones(m.sum(), bool)), ("F_active", inF[m].to_numpy())):
                ch, nc = (win == t) & s, (win != t) & s
                rows.append({"cohort": coh, "step": y, "technology": t, "scope": scope, "n_chosen": int(ch.sum()),
                             "chosen_share_ge99": float((v[ch] >= 99).mean()) if ch.any() else np.nan, "n_not_chosen": int(nc.sum()),
                             "not_chosen_share_ge99": float((v[nc] >= 99).mean()) if nc.any() else np.nan,
                             "values_in_(99,100)": int(((v > 99) & (v < 100) & s).sum())})
    a = pd.DataFrame(rows); a.to_csv(out / "A1_gep_99_semantics.csv", index=False)
    S["A1"] = {"grid_not_chosen_share_ge99_F": float(a[(a.technology == "Grid") & (a.scope == "F_active")].not_chosen_share_ge99.min()),
               "sapv_not_chosen_share_ge99_F": float(a[(a.technology == "SA_PV") & (a.scope == "F_active")].not_chosen_share_ge99.max()),
               "mgpv_not_chosen_share_ge99_F": float(a[(a.technology == "MG_PV_Hybrid") & (a.scope == "F_active")].not_chosen_share_ge99.max()),
               "chosen_share_ge99_max": float(a.chosen_share_ge99.max(skipna=True))}


# ------------------------------------------------------------------------------------------------------------ A5, A6
def a5_cohorts(c: Campaign, out: Path, S: dict):
    keys = ["units", "unit_wRMSE", "unit_W1", "unit_C1_wRMSE", "unit_C2_wRMSE", "unit_cs_C1_wRMSE", "unit_cs_C2_wRMSE", "unit_C1_W1", "unit_C2_W1",
            "unit_share_between_cohort_of_within_unit", "fe_pop_share_in_cohort_mixing_units"]
    rows = []
    for K in (4, 6, 8, 12, 16):
        v = c.vgae(K); b = budget(c, K)
        rows.append({"K": K, "partition": "vgae R6 (30-seed median)", **{k: float(v[k].median()) for k in keys}})
        for meth in ("redcap", "skater"):
            r = c.utb(meth, b); rows.append({"K": K, "partition": f"{meth} U{b}", **{k: float(r[k]) for k in keys}})
    t = pd.DataFrame(rows); t.to_csv(out / "A5_cohort_fidelity_byK.csv", index=False)
    n = c.nodes; w = n.fe_weight_people.to_numpy(float)
    S["A5"] = {"clusters_by_cohort": n.cohort.value_counts().to_dict(), "fe_pop_by_cohort": n.groupby("cohort").fe_weight_people.sum().round(1).to_dict(),
               "horizon_years_by_cohort": n.groupby("cohort").fe_lcoe_horizon_years.unique().apply(lambda x: [int(i) for i in x]).to_dict(),
               "fe_weighted_mean_lcoe_by_cohort": (n.assign(wl=w * n.fe_lcoe_usd_per_kwh).groupby("cohort").wl.sum() / n.groupby("cohort").fe_weight_people.sum()).round(4).to_dict()}


def a6_scope(c: Campaign, out: Path, S: dict):
    j = c.jobs.copy()
    g = j.groupby(["family", "method", "features", "graph"], dropna=False).agg(jobs=("job_id", "size"),
        seed_indices=("seed_index", lambda s: ",".join(str(int(x)) for x in sorted(s.dropna().unique())) if s.notna().any() else ""),
        budgets=("budget", lambda s: ",".join(str(int(x)) for x in sorted(s.dropna().unique())) if s.notna().any() else "")).reset_index()
    g.to_csv(out / "A6_campaign_scope.csv", index=False)
    S["A6"] = {"K_values": sorted(int(k) for k in c.M[c.M.K.notna()].K.unique()), "jobs_total": int(len(j)), "budgets_json": c.budgets}


# ------------------------------------------------------------------------------------------------------------ B1
def partitions(c: Campaign) -> dict:
    res = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))
    med = res["medoid"]["job_id"]; b = budget(c, 8)
    return {f"redcap_U{b}": c.part(c.utb_job("redcap", b))["unit"].to_numpy(), f"skater_U{b}": c.part(c.utb_job("skater", b))["unit"].to_numpy(),
            f"vgae_medoid_{med.split('_')[-1]}_K8": c.part(med)["unit_K8_d0"].to_numpy()}, med


def b1_units(c: Campaign, out: Path, S: dict):
    n = c.nodes; l = n.fe_lcoe_usd_per_kwh.to_numpy(float); w = n.fe_weight_people.to_numpy(float); W = w.sum()
    parts, med = partitions(c); S["B1"] = {"medoid_job": med}; members = []; tables = {}
    for name, raw in parts.items():
        u = I.canonical(raw); k = u.max() + 1; t = I.unit_table(u, n, c.lat0)
        E = np.bincount(u, w * (l - t.mean_lcoe.to_numpy()[u]) ** 2, k)
        ev = I.evaluate(raw, n, c.lat0)
        recon = {"sum_E_u": float(E.sum()), "W_times_wRMSE_sq": float(W * ev["unit_wRMSE"] ** 2), "abs_diff": float(abs(E.sum() - W * ev["unit_wRMSE"] ** 2)),
                 "wRMSE": float(ev["unit_wRMSE"]), "units": int(k)}
        sh = I.shares(u, n); coh = pd.crosstab(u, n.cohort.to_numpy(), values=w, aggfunc="sum", normalize="index").reindex(columns=["C1", "C2"], fill_value=0)
        tab = pd.DataFrame({"unit_canonical": np.arange(k), "unit_label_stored": pd.Series(raw).groupby(u).first().to_numpy(),
                            "n_clusters": t.n_clusters, "fe_population": t.fe_population.round(1), "mean_lcoe": t.mean_lcoe, "lcoe_sd": t.lcoe_sd,
                            "E_u": E, "share_of_total_E": E / E.sum(), "extent_km": t.extent_km,
                            **{f"share_{x}": sh[x].to_numpy() for x in TECHS}, "dominant": sh.dominant, "dominant_share": sh.dominant_share,
                            "share_C1": coh["C1"].to_numpy(), "share_C2": coh["C2"].to_numpy()})
        tab = tab.sort_values("E_u", ascending=False).reset_index(drop=True); tab["rank"] = np.arange(1, k + 1)
        tab["cum_share_of_total_E"] = tab.share_of_total_E.cumsum()
        tab.to_csv(out / f"B1_unit_error_{name}.csv", index=False); tables[name] = (tab, u)
        members.append(pd.DataFrame({"partition": name, "unit_canonical": u, "gep_id": n.gep_id.to_numpy()}))
        ps = np.sort(E)[::-1]
        recon |= {"units_for_50pct_of_E": int(np.searchsorted(np.cumsum(ps) / ps.sum(), 0.5) + 1),
                  "share_E_top1pct_units": float(ps[:max(1, int(np.ceil(0.01 * k)))].sum() / ps.sum()),
                  "share_E_top10pct_units": float(ps[:max(1, int(np.ceil(0.10 * k)))].sum() / ps.sum()),
                  "top_unit": tab.iloc[0][["unit_canonical", "n_clusters", "fe_population", "share_of_total_E", "dominant", "dominant_share", "share_C1", "extent_km"]].to_dict()}
        S["B1"][name] = recon
    pd.concat(members).to_csv(out / "B1_unit_members.csv", index=False)
    # Post-hoc diagnostic illustration: the VGAE medoid unit with the largest E_u; the same clusters under each partition.
    vname = [k for k in tables if k.startswith("vgae")][0]; vt, vu = tables[vname]; ex = int(vt.iloc[0].unit_canonical); idx = np.where(vu == ex)[0]
    rows = []
    for name, (tab, u) in tables.items():
        m = tab.set_index("unit_canonical").mean_lcoe.to_numpy()
        means = pd.Series(np.bincount(u, w * l) / np.bincount(u, w))
        e = w[idx] * (l[idx] - means.to_numpy()[u[idx]]) ** 2
        rows.append({"partition": name, "units_touched": int(len(np.unique(u[idx]))), "E_over_example_clusters": float(e.sum()),
                     "share_of_partition_total_E": float(e.sum() / tab.E_u.sum())})
    pd.DataFrame(rows).to_csv(out / "B1_example_overlap.csv", index=False)
    S["B1"]["example"] = {"selection": "post hoc: VGAE medoid unit with the largest E_u", "partition": vname, "unit_canonical": ex,
                          "n_clusters": int(len(idx)), "fe_population": float(w[idx].sum()), "gep_ids_first10": [int(x) for x in n.gep_id.to_numpy()[idx][:10]],
                          "technology_fe_shares": {x: float(w[idx][n.fe_technology.to_numpy()[idx] == x].sum() / w[idx].sum()) for x in TECHS},
                          "cohort_fe_shares": {x: float(w[idx][n.cohort.to_numpy()[idx] == x].sum() / w[idx].sum()) for x in ("C1", "C2")},
                          "lcoe_fe_weighted_quantiles": {q: float(I._wquantile(l[idx], w[idx], q)) for q in (0.1, 0.5, 0.9)}, "overlap": rows}


# ------------------------------------------------------------------------------------------------------------ B2
def b2_overlap(c: Campaign, out: Path, S: dict):
    n = c.nodes; g, dd = n.pvout_overlap_frac_of_gep.to_numpy(float), n.pvout_overlap_frac_of_dre.to_numpy(float)
    A = (g < 0.01) & (dd < 0.01); B = g < 0.05; w = n.fe_weight_people.to_numpy(float); l = n.fe_lcoe_usd_per_kwh.to_numpy(float)
    S["B2"] = {"definition": "pvout_overlap_frac_of_gep / _of_dre: overlap area of the GEP cluster polygon and its selected DRE polygon, as a share of each",
               "A_lt1pct_both": int(A.sum()), "B_lt5pct_gep": int(B.sum()), "A_and_B": int((A & B).sum()), "A_or_B": int((A | B).sum()),
               "fe_pop_A": float(w[A].sum()), "fe_pop_B": float(w[B].sum()), "fe_pop_A_or_B": float(w[A | B].sum()), "fe_pop_share_A_or_B": float(w[A | B].sum() / w.sum()),
               "active_nodes": int(len(n))}
    parts = {f"vgae_seed{int(r.seed_index):02d}": c.part(r.job_id)["unit_K8_d0"].to_numpy() for r in c.vgae(8).itertuples()}
    b = budget(c, 8)
    parts |= {f"redcap_U{b}": c.part(c.utb_job("redcap", b))["unit"].to_numpy(), f"skater_U{b}": c.part(c.utb_job("skater", b))["unit"].to_numpy()}
    rows = []
    for name, raw in parts.items():
        for excl, mask in (("none", np.zeros(len(n), bool)), ("A", A), ("B", B), ("A_or_B", A | B)):
            keep = ~mask; u = I.canonical(raw[keep]); ww, ll = w[keep], l[keep]
            mean = np.bincount(u, ww * ll) / np.bincount(u, ww); agg = mean[u]
            rows.append({"partition": name, "excluded": excl, "n": int(keep.sum()), "wRMSE": float(np.sqrt(np.sum(ww * (ll - agg) ** 2) / ww.sum())),
                         "W1": I.w1_quantile(ll, agg, ww)})
    t = pd.DataFrame(rows); t.to_csv(out / "B2_weak_overlap.csv", index=False)
    summ = {}
    for excl in ("none", "A", "B", "A_or_B"):
        x = t[t.excluded == excl].set_index("partition"); v = x[x.index.str.startswith("vgae")]
        rc, sk = x.loc[f"redcap_U{b}"], x.loc[f"skater_U{b}"]
        summ[excl] = {"vgae_median_wRMSE": float(v.wRMSE.median()), "redcap_wRMSE": float(rc.wRMSE), "skater_wRMSE": float(sk.wRMSE),
                      "vgae_median_W1": float(v.W1.median()), "redcap_W1": float(rc.W1), "skater_W1": float(sk.W1),
                      "seeds_better_than_redcap_wRMSE": int((v.wRMSE < rc.wRMSE).sum()), "seeds_better_than_skater_wRMSE": int((v.wRMSE < sk.wRMSE).sum()),
                      "seeds_better_than_redcap_W1": int((v.W1 < rc.W1).sum()), "seeds_better_than_skater_W1": int((v.W1 < sk.W1).sum())}
    S["B2"]["fixed_partition_materiality"] = summ


# ------------------------------------------------------------------------------------------------------------ B3
def b3_sapv(c: Campaign, out: Path, S: dict):
    d = pd.read_csv(gep_raw(), usecols=["id", "ElecStart", "ElecStatusIn2025", "MinimumOverall2025", "MinimumOverall2030", "NewConnections2025", "NewConnections2030",
                                        "FinalElecCode2025", "FinalElecCode2030"])
    d["cohort"] = np.select([d.ElecStart == 1, d.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")   # data_fq2.py L41
    g = d[d.cohort != "C0"].copy(); c1 = g.cohort == "C1"
    g["fe_tech"] = np.where(c1, g.MinimumOverall2025.str.replace("2025", "", regex=False), g.MinimumOverall2030.str.replace("2030", "", regex=False))
    g["fe_pop"] = np.where(c1, g.NewConnections2025, g.NewConnections2030)
    g["final_code_at_fe_step"] = np.where(c1, g.FinalElecCode2025, g.FinalElecCode2030)
    n = c.nodes
    rows = []
    for t in TECHS + ["MG_Wind_Hybrid"]:
        nat = g.fe_tech == t; smp = n.fe_technology == t
        rows.append({"fe_technology": t, "national_clusters": int(nat.sum()), "national_fe_pop": float(g.loc[nat, "fe_pop"].sum()),
                     "sample_clusters": int(smp.sum()), "sample_fe_pop": float(n.loc[smp, "fe_weight_people"].sum()),
                     "cluster_coverage": float(smp.sum() / nat.sum()) if nat.sum() else np.nan,
                     "pop_coverage": float(n.loc[smp, "fe_weight_people"].sum() / g.loc[nat, "fe_pop"].sum()) if nat.sum() else np.nan})
    rows.append({"fe_technology": "All", "national_clusters": int(len(g)), "national_fe_pop": float(g.fe_pop.sum()), "sample_clusters": int(len(n)),
                 "sample_fe_pop": float(n.fe_weight_people.sum()), "cluster_coverage": len(n) / len(g), "pop_coverage": float(n.fe_weight_people.sum() / g.fe_pop.sum())})
    t = pd.DataFrame(rows); t.to_csv(out / "B3_sapv_coverage.csv", index=False)
    sap = g.fe_tech == "SA_PV"
    S["B3"] = {"definition": "cohort rule data_fq2.py L41; FE technology MinimumOverall{step}; FE population NewConnections{step}; identical for national and sample",
               "sample_ids_subset_of_national": bool(n.gep_id.isin(g.id).all()),
               "sample_tech_matches_national_for_sample_ids": bool((g.set_index("id").loc[n.gep_id, "fe_tech"].to_numpy() == n.fe_technology.to_numpy()).all()),
               "national_SA_PV_with_FinalElecCode2030_eq3_any_cohort": int((d.FinalElecCode2030 == 3).sum()),
               "national_SA_PV_FE_and_final_code_3_at_step": int((sap & (g.final_code_at_fe_step == 3)).sum()),
               "table": t.set_index("fe_technology").round(4).to_dict("index")}


# ------------------------------------------------------------------------------------------------------------ B4
def b4_extent(c: Campaign, out: Path, S: dict):
    n = c.nodes; parts, _ = partitions(c); rows = []
    try:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", "ESRI:102022", always_xy=True); X, Y = tr.transform(n.lon_deg.to_numpy(), n.lat_deg.to_numpy())
    except Exception as e:  # pragma: no cover
        X = Y = None; S["B4_pyproj_error"] = repr(e)
    for name, raw in parts.items():
        u = I.canonical(raw); t = I.unit_table(u, n, c.lat0); e, p = t.extent_km.to_numpy(), t.fe_population.to_numpy()
        o = np.argsort(e); cw = np.cumsum(p[o]) / p.sum()
        r = {"partition": name, "popw_lower_median_km (reported metric)": I._wquantile(e, p, .5),
             "popw_interpolated_median_km": float(np.interp(0.5, cw, e[o])), "popw_mean_km": float(np.average(e, weights=p)),
             "unweighted_median_km": float(np.median(e))}
        if X is not None:
            k = u.max() + 1; lo_x, hi_x, lo_y, hi_y = (np.full(k, np.inf), np.full(k, -np.inf), np.full(k, np.inf), np.full(k, -np.inf))
            np.minimum.at(lo_x, u, X); np.maximum.at(hi_x, u, X); np.minimum.at(lo_y, u, Y); np.maximum.at(hi_y, u, Y)
            ea = np.hypot(hi_x - lo_x, hi_y - lo_y) / 1000
            r |= {"popw_lower_median_km_ESRI102022_bbox": I._wquantile(ea, p, .5), "unweighted_median_km_ESRI102022_bbox": float(np.median(ea))}
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(out / "B4_extent_definition.csv", index=False)
    S["B4"] = {"definition": ("unit extent = diagonal of the axis-aligned bounding box of member cluster centroids (GEP lon/lat, WGS84 degrees) in a local equirectangular "
                              "approximation: x = lon*111.32*cos(mean active latitude), y = lat*110.57 km; singletons 0. 'FE-weighted extent' = lower weighted median "
                              "of unit extents, weights = unit first-electrification population (sum of NewConnections at the FE step): the smallest extent at which "
                              "the cumulative population share of units reaches 0.5 (revision/metrics.py weighted_quantile; independent.py _wquantile)"),
               "table": t.round(3).to_dict("records")}


def main():
    c = Campaign()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else c.O / "stage4_2" / "analysis" / f"R1-matrix_stage10_checks_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"), "analysis_uncommitted": git("status", "--porcelain"),
         "gep_csv_sha256": sha(gep_raw())}
    for f in (a1_sentinels, a5_cohorts, a6_scope, b1_units, b2_overlap, b3_sapv, b4_extent):
        t = time.time(); f(c, out, S); print(f.__name__, f"{time.time() - t:.0f} s", flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    with (out / "MANIFEST_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path,bytes,sha256\n")
        for p in sorted(out.glob("*")):
            if p.name != "MANIFEST_sha256.csv":
                fh.write(f"{p.name},{p.stat().st_size},{sha(p)}\n")
    print(f"out {out}")


if __name__ == "__main__":
    main()
