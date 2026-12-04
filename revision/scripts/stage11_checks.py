"""Targeted read-only checks of review-candidate nodes and unit-level errors (no training, no new partitions, no change to the stored outputs).

  python revision/scripts/stage11_checks.py [OUT_DIR]
Output (write-once, hash-manifested): ZVR_OUT/stage4_2/analysis/R1-matrix_stage11_checks_<UTC time>/
  C1_cohort_recomputation.csv     cohort metrics recomputed independently (independent.evaluate) for every K, all 30 VGAE seeds and the
                                  median-matched REDCAP/SKATER partitions, against the stored campaign metrics
  C2_example_unit.json            the F7 extreme unit: full and percentile LCOE range, label-rule trace, flags, selection-rule percentiles
  C3_weak_overlap_deltas.csv      exact wRMSE and W1 changes per partition when weak-overlap clusters are excluded (fixed partitions)
  C4_top_units.md                 the 15 largest per-unit error contributions per partition (readable summary of the stage10_checks B1 tables)
  C5_residual_and_no_lcoe.csv     share of FE-weighted LCOE variance left within units (1 - R2) and the no-LCOE comparisons (R5, X4)
  C6_flag_rule_coverage.csv       share of squared error in units that can or cannot carry technology-heterogeneity flags (descriptive)
  summary.json, MANIFEST_sha256.csv
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision" / "scripts"))

import numpy as np
import pandas as pd

from audit_r1 import Campaign
from revision.analysis import independent as I

KS = (4, 6, 8, 12, 16)
COH = ["unit_wRMSE", "unit_C1_wRMSE", "unit_C2_wRMSE", "unit_cs_C1_wRMSE", "unit_cs_C2_wRMSE", "unit_C1_W1", "unit_C2_W1",
       "fe_pop_share_in_cohort_mixing_units", "unit_share_between_cohort_of_within_unit"]
S10 = "R1-matrix_stage10_checks_20261117T200153Z"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def budget(c: Campaign, K: int) -> int:
    return int(c.budgets["R6_primary"][f"vgae_R6_K{K}"])


def c1_cohorts(c: Campaign, out: Path, S: dict):
    rows = []
    for K in KS:
        for r in c.vgae(K).itertuples():
            ev = I.evaluate(c.part(r.job_id)[f"unit_K{K}_d0"].to_numpy(), c.nodes, c.lat0)
            rows.append({"K": K, "partition": f"vgae_seed{int(r.seed_index):02d}", **{f"{k}_recomputed": ev[k] for k in COH},
                         **{f"{k}_stored": float(getattr(r, k)) for k in COH}})
        for meth in ("redcap", "skater"):
            b = budget(c, K); st = c.utb(meth, b)
            ev = I.evaluate(c.part(c.utb_job(meth, b))["unit"].to_numpy(), c.nodes, c.lat0)
            rows.append({"K": K, "partition": f"{meth}_U{b}", **{f"{k}_recomputed": ev[k] for k in COH}, **{f"{k}_stored": float(st[k]) for k in COH}})
    t = pd.DataFrame(rows)
    for k in COH:
        t[f"{k}_absdiff"] = (t[f"{k}_recomputed"] - t[f"{k}_stored"]).abs()
    t.to_csv(out / "C1_cohort_recomputation.csv", index=False)
    v = t[t.partition.str.startswith("vgae")]; cmp_ = t[~t.partition.str.startswith("vgae")]
    rank = {}
    for K in KS:
        vk = v[v.K == K]; ck = cmp_[cmp_.K == K].set_index(cmp_[cmp_.K == K].partition.str.split("_").str[0])
        rank[K] = {k: {"vgae_median": float(vk[f"{k}_recomputed"].median()), "redcap": float(ck.loc["redcap", f"{k}_recomputed"]),
                       "skater": float(ck.loc["skater", f"{k}_recomputed"]),
                       "seeds_better_than_redcap": int((vk[f"{k}_recomputed"] < ck.loc["redcap", f"{k}_recomputed"]).sum()),
                       "seeds_better_than_skater": int((vk[f"{k}_recomputed"] < ck.loc["skater", f"{k}_recomputed"]).sum())}
                   for k in ("unit_cs_C1_wRMSE", "unit_cs_C2_wRMSE", "unit_C1_wRMSE", "unit_C2_wRMSE")}
    S["C1"] = {"partitions": int(len(t)), "max_abs_diff_recomputed_vs_stored": {k: float(t[f"{k}_absdiff"].max()) for k in COH}, "by_K": rank,
               "note": "medians over seeds of cohort errors do not reconstruct the median pooled error (medians are not additive)"}


def c2_example(c: Campaign, out: Path, S: dict):
    res = json.loads((c.res / "summaries.json").read_text(encoding="utf-8")); med = res["medoid"]["job_id"]
    ex = pd.read_csv(c.res / "F7_examples.csv"); e = ex[ex.role == "spatially_economically_extreme"].iloc[0]
    raw = c.part(med)["unit_K8_d0"].to_numpy(); n = c.nodes
    members = n[raw == raw[n.gep_id.to_numpy() == int(e.min_gep_id)][0]] if "min_gep_id" in ex else None
    l, w, t = members.fe_lcoe_usd_per_kwh.to_numpy(float), members.fe_weight_people.to_numpy(float), members.fe_technology.to_numpy()
    sh = {x: float(w[t == x].sum() / w.sum()) for x in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro")}
    lab = ("grid_favourable" if sh["Grid"] >= 0.60 else "mini_grid_candidate" if sh["MG_PV_Hybrid"] + sh["MG_Hydro"] >= 0.25
           else "offgrid_solar_favourable" if sh["SA_PV"] >= 0.50 else "mixed_transition")
    rec = {"medoid_job": med, "role": e.role, "selection_rule": "amendment 01 §4: among units with >= EXAMPLE_MIN_CLUSTERS clusters, the highest mean "
           "percentile of extent and FE-weighted within-unit LCOE SD (examples.py)", "criterion": float(e.criterion),
           "pct_extent_km": float(e.pct_extent_km), "pct_lcoe_sd": float(e.pct_lcoe_sd), "n_clusters": int(len(members)), "fe_population": float(w.sum()),
           "lcoe_min": float(l.min()), "lcoe_max": float(l.max()),
           "lcoe_fe_weighted_p10_p50_p90": [float(I._wquantile(l, w, q)) for q in (0.1, 0.5, 0.9)],
           "lcoe_fe_weighted_mean": float(np.average(l, weights=w)), "lcoe_fe_weighted_sd": float(np.sqrt(np.average((l - np.average(l, weights=w)) ** 2, weights=w))),
           "technology_fe_shares": sh, "label_rule_trace": f"grid share {sh['Grid']:.3f} < 0.60; mini-grid share {sh['MG_PV_Hybrid'] + sh['MG_Hydro']:.3f} >= 0.25 -> {lab}",
           "label_recomputed": lab, "label_stored": str(e.planning_label), "flags_stored": int(e.n_flags),
           "flag_rule": "no flags because the dominant share (%.3f) is below 0.60" % max(sh.values()),
           "cohort_fe_shares": {k: float(w[members.cohort.to_numpy() == k].sum() / w.sum()) for k in ("C1", "C2")}, "extent_km_stored": float(e.extent_km)}
    (out / "C2_example_unit.json").write_text(json.dumps(rec, indent=1), encoding="utf-8"); S["C2"] = rec


def c3_overlap(c: Campaign, out: Path, S: dict):
    t = pd.read_csv(c.O / "stage4_2" / "analysis" / S10 / "B2_weak_overlap.csv")
    base = t[t.excluded == "none"].set_index("partition")
    rows = []
    for ex in ("A", "B", "A_or_B"):
        x = t[t.excluded == ex].set_index("partition")
        d = pd.DataFrame({"excluded": ex, "d_wRMSE": x.wRMSE - base.wRMSE, "d_W1": x.W1 - base.W1})
        rows.append(d.reset_index())
    d = pd.concat(rows); d.to_csv(out / "C3_weak_overlap_deltas.csv", index=False)
    v = d[d.partition.str.startswith("vgae") & (d.excluded == "A_or_B")]
    med_none = base[base.index.str.startswith("vgae")].wRMSE.median(); med_ab = t[(t.excluded == "A_or_B") & t.partition.str.startswith("vgae")].wRMSE.median()
    S["C3"] = {"vgae_median_wRMSE_change_A_or_B": float(med_ab - med_none), "max_abs_change_any_partition_wRMSE": float(d[d.excluded == "A_or_B"].d_wRMSE.abs().max()),
               "max_abs_change_any_partition_W1": float(d[d.excluded == "A_or_B"].d_W1.abs().max()),
               "redcap_change": float(d[(d.partition == "redcap_U483") & (d.excluded == "A_or_B")].d_wRMSE.iat[0]),
               "skater_change": float(d[(d.partition == "skater_U483") & (d.excluded == "A_or_B")].d_wRMSE.iat[0]), "vgae_seed_changes_range": [float(v.d_wRMSE.min()), float(v.d_wRMSE.max())]}


def c4_top_units(c: Campaign, out: Path, S: dict):
    a = c.O / "stage4_2" / "analysis" / S10; lines = ["# Largest per-unit error contributions at K = 8 (readable summary of stage-10 B1 tables)", "",
        f"Source: `{S10}/B1_unit_error_*.csv` (full tables; member cluster IDs in `B1_unit_members.csv`). E_u = sum over the unit's clusters of "
        "w (l - unit mean)^2, w = FE population, l = FE LCOE (USD/kWh). Shares are of the partition's total squared error. Selection by E_u is post hoc and "
        "identifies extreme units by construction; none is representative.", ""]
    for f in sorted(a.glob("B1_unit_error_*.csv")):
        t = pd.read_csv(f).head(15); name = f.stem.replace("B1_unit_error_", "")
        lines += [f"## {name}", "", "| Rank | Unit | Clusters | FE people | Share of E | Cum. share | Mean LCOE | LCOE SD | Extent km | Grid | SA PV | PV MG | Hydro | Dominant (share) | C1 share |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t.itertuples():
            lines.append(f"| {r.rank} | {r.unit_canonical} | {r.n_clusters} | {r.fe_population:,.0f} | {100 * r.share_of_total_E:.1f}% | {100 * r.cum_share_of_total_E:.1f}% | "
                         f"{r.mean_lcoe:.3f} | {r.lcoe_sd:.3f} | {r.extent_km:.0f} | {100 * r.share_Grid:.0f}% | {100 * r.share_SA_PV:.0f}% | {100 * r.share_MG_PV_Hybrid:.0f}% | "
                         f"{100 * r.share_MG_Hydro:.0f}% | {r.dominant} ({100 * r.dominant_share:.0f}%) | {100 * r.share_C1:.0f}% |")
        lines.append("")
    (out / "C4_top_units.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n"); S["C4"] = {"partitions": len(list(a.glob("B1_unit_error_*.csv"))), "rows_each": 15}


def c5_residual(c: Campaign, out: Path, S: dict):
    t2 = pd.read_csv(c.res / "T2_matched_comparison.csv"); t10 = pd.read_csv(c.res / "T10_feature_sensitivities.csv")
    rows = []
    for K in KS:
        r2 = t2[(t2.K == K) & (t2.metric == "unit_R2_between")]
        for meth in ("redcap", "skater"):
            v = r2[r2.comparator_method == meth].iloc[0]
            rows.append({"analysis": "residual_within_unit_variance_share", "K": K, "partition": meth, "value": 1 - float(v.comparator)})
        rows.append({"analysis": "residual_within_unit_variance_share", "K": K, "partition": "vgae_median", "value": 1 - float(r2.iloc[0].seed_median)})
    for feat in ("R5", "X4"):
        x = t10[(t10.features == feat) & (t10.metric == "unit_wRMSE")]
        for meth in ("redcap", "skater"):
            v = x[x.comparator_method == meth].iloc[0]
            rows.append({"analysis": f"no_LCOE_{feat}", "K": 8, "partition": f"{meth}_U{int(v.matched_units)}", "value": float(v.comparator)})
            rows.append({"analysis": f"no_LCOE_{feat}_seeds_better", "K": 8, "partition": meth, "value": float(v.share_seeds_better * v.n_seeds)})
        rows.append({"analysis": f"no_LCOE_{feat}", "K": 8, "partition": "vgae_median", "value": float(x.iloc[0].seed_median)})
    d = pd.DataFrame(rows); d.to_csv(out / "C5_residual_and_no_lcoe.csv", index=False)
    k8 = t2[(t2.K == 8) & (t2.metric == "unit_wRMSE")].set_index("comparator_method")
    S["C5"] = {"headline_pct_vgae_above_redcap": float(100 * (k8.loc["redcap"].seed_median / k8.loc["redcap"].comparator - 1)),
               "headline_pct_vgae_above_skater": float(100 * (k8.loc["skater"].seed_median / k8.loc["skater"].comparator - 1)),
               "residual_K8": d[(d.analysis == "residual_within_unit_variance_share") & (d.K == 8)].set_index("partition").value.round(4).to_dict(),
               "vgae_K8_unit_counts": json.loads(pd.read_csv(c.O / "stage4_2" / "analysis" / "R1-matrix_audit_20261106T043136Z" / "A4_vgae_unit_counts.csv")
                                                 .query("K == 8")[["min", "median", "max", "budget"]].iloc[0].to_json())}


def c6_flag_coverage(c: Campaign, out: Path, S: dict):
    """Where squared error sits relative to the flag rule: a unit can carry flags only if it has >= 30 clusters and a technology at >= 0.60
    (the defaults of independent.flags_of). Descriptive and post hoc; uses the stage10_checks B1 per-unit tables."""
    import inspect
    d = inspect.signature(I.flags_of).parameters; mc, dom = d["min_clusters"].default, d["dominance"].default
    a = c.O / "stage4_2" / "analysis" / S10; rows = []
    for f in sorted(a.glob("B1_unit_error_*.csv")):
        t = pd.read_csv(f); name = f.stem.replace("B1_unit_error_", "")
        cls = np.where(t.n_clusters < mc, f"fewer than {mc} clusters",
                       np.where(t.dominant_share < dom, f">= {mc} clusters, no technology at {dom:.2f}",
                                np.where(t.dominant_share >= 1 - 1e-12, "eligible, one technology (no flag possible)", "eligible, mixed (flags possible)")))
        top = t.E_u.rank(ascending=False, method="first") <= np.ceil(0.1 * len(t))
        for k in sorted(set(cls)):
            m = cls == k
            rows.append({"partition": name, "unit_class": k, "units": int(m.sum()), "share_of_E": float(t.E_u[m].sum() / t.E_u.sum()),
                         "share_of_fe_population": float(t.fe_population[m].sum() / t.fe_population.sum()),
                         "top10pct_units": int((m & top).sum()), "share_of_top10pct_E": float(t.E_u[m & top].sum() / t.E_u[top].sum()),
                         "top10_units_by_E": int((m & (t["rank"] <= 10)).sum())})
    r = pd.DataFrame(rows); r.to_csv(out / "C6_flag_rule_coverage.csv", index=False)
    S["C6"] = {"rule": {"min_clusters": mc, "dominance": dom}, "share_of_E": {f"{x.partition} | {x.unit_class}": round(x.share_of_E, 4) for x in r.itertuples()},
               "top10_units_not_flag_eligible": {p: int(g[~g.unit_class.str.startswith("eligible")].top10_units_by_E.sum()) for p, g in r.groupby("partition")}}


def main():
    c = Campaign()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else c.O / "stage4_2" / "analysis" / f"R1-matrix_stage11_checks_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    S = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "analysis_commit": git("rev-parse", "HEAD"), "analysis_uncommitted": git("status", "--porcelain")}
    for f in (c1_cohorts, c2_example, c3_overlap, c4_top_units, c5_residual, c6_flag_coverage):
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
