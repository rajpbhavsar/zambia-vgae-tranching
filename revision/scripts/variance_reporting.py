"""Within-tranche and within-unit LCOE dispersion at K = 8.

Descriptive reporting only. Reads the saved partitions and stored metrics of the R1-matrix experimental runs (code version 0c08a66). No model is
rerun, no partition is altered and no new experiment is run.

Definitions (FE-population weights w_i; cluster FE LCOE l_i in USD/kWh; group g = thematic tranche or connected unit;
group mean m_g = sum_{i in g} w_i l_i / W_g with W_g = sum_{i in g} w_i; W = sum_i w_i):
  V_total            = sum_i w_i (l_i - mu)^2 / W                         total FE-weighted LCOE variance of the sample, (USD/kWh)^2
  V_within (pooled)  = sum_i w_i (l_i - m_g(i))^2 / W                     pooled within-group variance, (USD/kWh)^2
                     = wRMSE^2 (identical definition and weights; checked against the stored campaign metrics)
                     = sum_g (W_g / W) V_g                                (checked)
  residual share     = V_within / V_total = 1 - between-group R^2         (dimensionless; checked against the stored R^2)
  V_g, SD_g          = sum_{i in g} w_i (l_i - m_g)^2 / W_g, sqrt(V_g)    individual group variance and SD
  group-SD summaries = FE-weighted lower median and 90th percentile of SD_g (weights W_g; same rule as the stored
                       unit_lcoe_sd_popw_median / _p90, checked), unweighted median, minimum and maximum of SD_g, and the
                       FE-population share in groups with zero variance (singletons or identical LCOE)
A pooled statistic is not the median of the individual group statistics; both are reported.

Seed treatment (as Tables 3-4): every statistic is computed per realisation (one training or k-means seed, downstream k-means
seed 0, own graph = primary 8-NN), then summarised as the median [min-max] over seeds; deterministic methods have one realisation.
The median over seeds of V_within is computed from the per-seed variances, so it need not equal the square of the median wRMSE.

  source local_env.sh   (ZVR_* paths)
.venv-rev/Scripts/python.exe -B revision/scripts/variance_reporting.py   (from the analysis clone)
Writes outputs/stage4_2/analysis/R1-matrix_variance_<UTC>/: V_realisations_K8.csv, V_summary_K8.csv, V_tranche_detail_K8.csv,
summary.json (definitions, checks, sources with SHA-256, code commit).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit_r1 import PRIMARY, Campaign  # noqa: E402
from revision.analysis import independent as I  # noqa: E402
from revision.metrics import weighted_quantile  # noqa: E402

K = 8
TRANCHE_CONFIGS = [("neural", "vgae", "R6", "VGAE"), ("neural", "gae", "R6", "GAE"), ("btu", "smoothing_h2", "R6", "Untrained propagation, two hops"),
                   ("btu", "kmeans", "R6", "k-means"), ("btu", "costbins_tie_aware", "fe_lcoe", "Cost bins, tie-aware"),
                   ("btu", "costbins_historical", "fe_lcoe", "Cost bins, historical"), ("bound", "coordinate", "-", "Coordinate control"),
                   ("bound", "random", "-", "Random control")]
REL = 1e-9          # relative tolerance for agreement with the stored campaign metrics


def group_stats(groups, l, w) -> dict:
    g = I.canonical(groups); n = int(g.max() + 1)
    Wg = np.bincount(g, w, n); mg = np.bincount(g, w * l, n) / Wg
    W = w.sum(); mu = (w * l).sum() / W
    Vg = np.bincount(g, w * (l - mg[g]) ** 2, n) / Wg; SDg = np.sqrt(Vg)
    v_tot = float((w * (l - mu) ** 2).sum() / W); v_in = float((w * (l - mg[g]) ** 2).sum() / W)
    # zero variance: every cluster in the group has the same LCOE (exact test; Vg can carry round-off residuals of order 1e-33)
    lmin = np.full(n, np.inf); lmax = np.full(n, -np.inf); np.minimum.at(lmin, g, l); np.maximum.at(lmax, g, l)
    return {"groups": n, "V_total": v_tot, "V_within_pooled": v_in, "SD_within_pooled": float(np.sqrt(v_in)), "residual_share": v_in / v_tot,
            "V_within_from_groups": float((Wg / W * Vg).sum()),
            "group_SD_fe_weighted_median": weighted_quantile(SDg, Wg, .5), "group_SD_fe_weighted_p90": weighted_quantile(SDg, Wg, .9),
            "group_SD_unweighted_median": float(np.median(SDg)), "group_SD_min": float(SDg.min()), "group_SD_max": float(SDg.max()),
            "fe_share_in_zero_variance_groups": float(Wg[lmax == lmin].sum() / W)}, (g, Wg, mg, Vg)


def close(a, b, rel=REL) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(b)) if np.isfinite(b) else False


def main():
    t0 = time.time(); c = Campaign(); A = c.O / "stage4_2" / "analysis"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else A / f"R1-matrix_variance_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    l, w = c.l, c.w
    med = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))["medoid"]["job_id"]
    budget = int(c.budgets["R6_primary"][f"vgae_R6_K{K}"])
    rows, checks, detail, jobs_used = [], [], [], set()

    def stored(jid):
        m = c.M[(c.M.job_id == jid) & (c.M.analysis == "own_graph")]
        if "K" in m and m.K.notna().any() and c.jobs.loc[jid].family != "utb":
            m = m[(m.K == K) & (m.ds_index == 0)]
        if len(m) != 1:
            raise RuntimeError(f"{jid}: {len(m)} stored rows")
        return m.iloc[0]

    def record(level, label, jid, groups, st, prefix):
        s, parts = group_stats(groups, l, w)
        r = {"level": level, "method": label, "job_id": jid, "seed_index": c.jobs.loc[jid].seed_index, "is_vgae_medoid": jid == med} | s
        chk = {"V_within=stored_wRMSE^2": close(s["V_within_pooled"], st[f"{prefix}_wRMSE"] ** 2),
               "V_within=stored_var_within": close(s["V_within_pooled"], st[f"{prefix}_var_within_unit"]),
               "V_total=stored_var_total": close(s["V_total"], st[f"{prefix}_var_total"]),
               "residual=1-stored_R2": close(s["residual_share"], 1 - st[f"{prefix}_R2_between"]),
               "pooled=sum_groups": close(s["V_within_pooled"], s["V_within_from_groups"], 1e-12)}
        if prefix == "unit":
            chk |= {"SD_median=stored": close(s["group_SD_fe_weighted_median"], st["unit_lcoe_sd_popw_median"]),
                    "SD_p90=stored": close(s["group_SD_fe_weighted_p90"], st["unit_lcoe_sd_popw_p90"])}
        for k, ok in chk.items():
            checks.append({"level": level, "job_id": jid, "check": k, "ok": bool(ok)})
        rows.append(r); jobs_used.add(jid)
        return parts

    for fam, meth, feat, label in TRANCHE_CONFIGS:
        jids = [j for j in c.jobs.index if c.jobs.loc[j].family == fam and c.jobs.loc[j].method == meth and c.jobs.loc[j].features == feat
                and c.jobs.loc[j].graph == PRIMARY]
        for jid in sorted(jids):
            P = c.part(jid); st = stored(jid)
            g, Wg, mg, Vg = record("tranche", label, jid, P[f"label_K{K}_d0"].to_numpy(), st, "band")
            if meth == "vgae" and feat == "R6":
                record("unit", "VGAE", jid, P[f"unit_K{K}_d0"].to_numpy(), st, "unit")
            show = (meth == "vgae" and jid == med) or (meth == "kmeans" and c.jobs.loc[jid].seed_index == 0) or meth == "costbins_tie_aware"
            if show:                                    # the three realisations mapped in Fig 3, ranked by FE-weighted mean LCOE (T1 = lowest)
                rank = np.empty(len(mg), int); rank[np.argsort(mg, kind="stable")] = np.arange(1, len(mg) + 1)
                for t in np.argsort(mg, kind="stable"):
                    detail.append({"method": label + (" (medoid, seed 24)" if meth == "vgae" else " (seed 0 of 5)" if meth == "kmeans" else ""), "job_id": jid,
                                   "tranche_rank": int(rank[t]), "clusters": int((g == t).sum()), "fe_population": float(Wg[t]),
                                   "fe_population_share": float(Wg[t] / w.sum()), "fe_weighted_mean_lcoe": float(mg[t]), "within_tranche_variance": float(Vg[t]),
                                   "within_tranche_sd": float(np.sqrt(Vg[t]))})
    for meth, label in (("redcap", "REDCAP"), ("skater", "SKATER")):
        jid = c.utb_job(meth, budget); P = c.part(jid)
        record("unit", label, jid, P["label"].to_numpy(), stored(jid), "unit")

    R = pd.DataFrame(rows); R.to_csv(out / "V_realisations_K8.csv", index=False)
    D = pd.DataFrame(detail); D.to_csv(out / "V_tranche_detail_K8.csv", index=False)
    stats = ["groups", "V_total", "V_within_pooled", "SD_within_pooled", "residual_share", "group_SD_fe_weighted_median", "group_SD_fe_weighted_p90",
             "group_SD_unweighted_median", "group_SD_min", "group_SD_max", "fe_share_in_zero_variance_groups"]
    summ = []
    for (lev, meth), s in R.groupby(["level", "method"], sort=False):
        row = {"level": lev, "method": meth, "realisations": len(s)}
        for k in stats:
            row |= {f"{k}_median": float(s[k].median()), f"{k}_min": float(s[k].min()), f"{k}_max": float(s[k].max())}
        summ.append(row)
        if lev == "unit" and meth == "VGAE":
            m = s[s.is_vgae_medoid].iloc[0]
            summ.append({"level": "unit", "method": "VGAE medoid (seed 24)", "realisations": 1} |
                        {f"{k}_{q}": float(m[k]) for k in stats for q in ("median", "min", "max")})
    S = pd.DataFrame(summ); S.to_csv(out / "V_summary_K8.csv", index=False)
    C = pd.DataFrame(checks); C.to_csv(out / "V_checks.csv", index=False)

    # consistency with the published tables (values must reproduce at their printed precision)
    sm = S.set_index(["level", "method"])
    pub = {"Table 3 R2 VGAE 0.18": (1 - R[(R.level == "tranche") & (R.method == "VGAE")].residual_share).median(),
           "Table 4a wRMSE VGAE median 0.0658": R[(R.level == "unit") & (R.method == "VGAE")].SD_within_pooled.median(),
           "Table 4a unit SD median VGAE 0.0644": sm.loc[("unit", "VGAE"), "group_SD_fe_weighted_median_median"],
           "Table 4a wRMSE REDCAP 0.0505": sm.loc[("unit", "REDCAP"), "SD_within_pooled_median"],
           "Table 4a wRMSE SKATER 0.0549": sm.loc[("unit", "SKATER"), "SD_within_pooled_median"]}
    expect = {"Table 3 R2 VGAE 0.18": (0.18, 2), "Table 4a wRMSE VGAE median 0.0658": (0.0658, 4), "Table 4a unit SD median VGAE 0.0644": (0.0644, 4),
              "Table 4a wRMSE REDCAP 0.0505": (0.0505, 4), "Table 4a wRMSE SKATER 0.0549": (0.0549, 4)}
    pubchk = {k: {"value": float(v), "printed": expect[k][0], "ok": round(float(v), expect[k][1]) == expect[k][0]} for k, v in pub.items()}
    vt = R.V_total.to_numpy()
    counts = R.groupby(["level", "method"], sort=False).size().to_dict()
    ok = bool(C.ok.all()) and all(x["ok"] for x in pubchk.values()) and np.ptp(vt) <= 1e-15 and len(D) == 24
    src = sorted({str(c.run / "jobs" / j / f) for j in jobs_used for f in ("partitions.parquet", "metrics.parquet")} |
                 {str(c.O / "data" / "fq2_nodes.parquet"), str(c.res / "summaries.json"), str(c.run / "budgets.json")})
    git = lambda *a: subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), *a], capture_output=True, text=True).stdout.strip()
    summary = {"purpose": "Descriptive within-tranche and within-unit LCOE dispersion at K = 8; no model rerun, no partition altered",
               "definitions": __doc__.split("Definitions")[1].split("Seed treatment")[0].strip(),
               "seed_treatment": "per realisation (downstream k-means seed 0, own primary 8-NN graph), then median [min-max] over seeds",
               "K": K, "comparator_budget": budget, "vgae_medoid_job": med, "realisations": {f"{a}|{b}": int(n) for (a, b), n in counts.items()},
               "V_total_sample": float(vt[0]), "SD_total_sample": float(np.sqrt(vt[0])),
               "checks_against_stored_metrics": {k: f"{int(g.ok.sum())}/{len(g)}" for k, g in C.groupby("check")},
               "checks_against_published_tables": pubchk, "tranche_detail_rows": len(D), "all_checks_passed": ok,
               "code_commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--porcelain", "--", "revision"),
               "sources_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in src}, "runtime_s": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(out.name, "all checks passed" if ok else "CHECKS FAILED", json.dumps(summary["checks_against_stored_metrics"]), json.dumps(pubchk))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
