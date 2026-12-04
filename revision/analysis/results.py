"""Output-plan tables T2-T11 from a collected campaign. Reporting rules: amendment 01 §1.2 (per metric,
seed distribution vs comparator, Pareto status; no composite, no winner), amendment 02 §1-§4. Read-only on the campaign."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from revision import comparison as CMP
from revision import config as C
from revision import planning_layer as P
from revision.metrics import ari, medoid_realisation

PRIMARY = "primary_union8"
SENS = ("sens_union4", "sens_union16", "sens_union8_cap20km")
EXCLUDE = {"unit_conservation_fe_pop_abs_diff", "unit_decomposition_rel_error", "unit_var_total"}
LOWER = ("unit_wRMSE", "unit_wMAE", "unit_W1", "unit_abs_error_le_", "unit_extent_km_", "unit_lcoe_sd_popw_", "unit_C1_", "unit_C2_",
         "unit_cs_C1_", "unit_cs_C2_", "unit_wMAE_tech_", "unit_var_within_unit")


def direction(m: str):
    """True: lower is better; False: higher is better; None: no agreed direction (reported without a 'better' judgement)."""
    if m == "unit_R2_between" or m.startswith("unit_eta2_"):
        return False
    return True if m.startswith(LOWER) else None


def metric_columns(M: pd.DataFrame) -> list[str]:
    cols = [c for c in M.columns if c.startswith(("unit_", "units", "fe_pop_share", "diag_")) and pd.api.types.is_numeric_dtype(M[c])]
    return [c for c in cols if c not in EXCLUDE and not c.startswith("unit_share_le_")]


def sel(M, family=None, method=None, features=None, graph=PRIMARY, K=None, analysis="own_graph", eval_graph=None, budget=None, ds=0):
    m = M[M.analysis == analysis]
    for col, v in (("family", family), ("method", method), ("features", features), ("graph", graph), ("eval_graph", eval_graph), ("budget", budget)):
        if v is not None:
            m = m[m[col] == v]
    if K is not None:
        m = m[m.K == K]
    if ds is not None and m.ds_index.notna().any():
        m = m[m.ds_index == ds]
    return m


def compare(seed_rows: pd.DataFrame, comp_rows: pd.DataFrame, metrics, context: dict) -> list[dict]:
    """Seeded method (VGAE) against a comparator: deterministic (one row) or seeded (several rows)."""
    out = []
    for m in metrics:
        v = seed_rows[m].dropna().to_numpy(float); cv = comp_rows[m].dropna().to_numpy(float)
        if not len(v) or not len(cv):
            continue
        d = direction(m)
        row = context | {"metric": m, "direction": {True: "lower_better", False: "higher_better", None: "none"}[d],
                         "seed_median": float(np.median(v)), "seed_q1": float(np.quantile(v, .25)), "seed_q3": float(np.quantile(v, .75)),
                         "seed_min": float(v.min()), "seed_max": float(v.max()), "n_seeds": int(len(v))}
        if len(cv) == 1:
            row |= {"comparator": float(cv[0])}
            if d is not None:
                p = CMP.position_vs_seeds(v, float(cv[0]), d)
                row |= {"share_seeds_better": p["share_seeds_better"], "comparator_position": p["comparator_position"]}
        else:
            row |= {"comparator_median": float(np.median(cv)), "comparator_q1": float(np.quantile(cv, .25)), "comparator_q3": float(np.quantile(cv, .75)),
                    "comparator_n": int(len(cv))}
            if d is not None:
                row["share_pairs_better"] = CMP.share_pairs_better(v, cv, d)
        out.append(row)
    return out


def pareto(seed_rows, comp_rows, context) -> dict:
    comp = {k: float(np.median(comp_rows[k])) for k, _ in CMP.PARETO_METRICS}
    r = CMP.pareto_vs_comparator(seed_rows[[k for k, _ in CMP.PARETO_METRICS]].to_dict("records"), comp)
    return context | {"status_of_median": r["status_of_median"], "share_seeds_same_status": r["share_seeds_same_status"],
                      "per_seed_counts": str(r["per_seed_counts"]), "comparator_n": int(len(comp_rows))}


def t2_matched(M, budgets) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T2: VGAE R6 (30 seeds) against REDCAP and SKATER at the VGAE R6 median native count for every K (primary: K = 8)."""
    rows, par = [], []
    for K in C.BAND_K_GRID:
        b = budgets["R6_primary"][f"vgae_R6_K{K}"]
        s = sel(M, "neural", "vgae", "R6", K=K)
        for comp in ("redcap", "skater"):
            cr = sel(M, "utb", comp, "R6", budget=b, ds=None)
            ctx = {"K": K, "matched_units": b, "primary": K == C.BAND_K_REFERENCE, "comparator_method": comp}
            rows += compare(s, cr, metric_columns(M), ctx); par.append(pareto(s, cr, ctx))
    return pd.DataFrame(rows), pd.DataFrame(par)


BTU_CONFIGS = [("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural", "vgae", "R5"), ("neural", "vgae", "X4"),
               ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6"), ("btu", "kmeans", "R6"),
               ("btu", "kmeans", "R5"), ("btu", "kmeans", "X4"), ("btu", "costbins_historical", "fe_lcoe"), ("btu", "costbins_tie_aware", "fe_lcoe")]


def t3_btu(M) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T3: VGAE R6 against the other BTU configurations at equal K (and bounds at K = 8)."""
    rows, par = [], []
    for K in C.BAND_K_GRID:
        s = sel(M, "neural", "vgae", "R6", K=K)
        for fam, meth, feat in BTU_CONFIGS + ([("bound", "coordinate", "-"), ("bound", "random", "-")] if K == C.BAND_K_REFERENCE else []):
            cr = sel(M, fam, meth, feat, K=K)
            ctx = {"K": K, "comparator_method": f"{meth}|{feat}"}
            rows += compare(s, cr, metric_columns(M), ctx); par.append(pareto(s, cr, ctx))
    return pd.DataFrame(rows), pd.DataFrame(par)


def t4_graphs(M, budgets) -> pd.DataFrame:
    """T4: retraining (VGAE R6, Â^hX, REDCAP/SKATER on each graph) and fixed-label re-evaluation, reported separately."""
    rows = []
    for g, stream in zip(SENS, ("k4", "k16", "cap20")):
        for K in C.BAND_K_GRID:
            s = sel(M, "neural", "vgae", "R6", graph=g, K=K)
            for h in (1, 2, 4):
                rows += compare(s, sel(M, "btu", f"smoothing_h{h}", "R6", graph=g, K=K), metric_columns(M),
                                {"analysis": "retrain", "graph": g, "K": K, "comparator_method": f"smoothing_h{h}"})
        b = budgets["R6_graphs"][g]
        s8 = sel(M, "neural", "vgae", "R6", graph=g, K=C.BAND_K_REFERENCE)
        for comp in ("redcap", "skater"):
            rows += compare(s8, sel(M, "utb", comp, "R6", graph=g, budget=b, ds=None), metric_columns(M),
                            {"analysis": "retrain", "graph": g, "K": C.BAND_K_REFERENCE, "matched_units": b, "comparator_method": comp})
        fx = M[(M.analysis == "fixed_label") & (M.eval_graph == g)]
        s = fx[(fx.family == "neural") & (fx.method == "vgae") & (fx.features == "R6")]
        for (fam, meth, feat), cr in fx.groupby(["family", "method", "features"]):
            if (fam, meth, feat) != ("neural", "vgae", "R6") and fam != "neural_sens_epochs":
                for bud, crb in (cr.groupby("budget", dropna=False) if fam == "utb" else [(None, cr)]):
                    rows += compare(s, crb, metric_columns(M), {"analysis": "fixed_label", "graph": g, "K": C.BAND_K_REFERENCE,
                                                                "comparator_method": f"{meth}|{feat}", "matched_units": bud})
    return pd.DataFrame(rows)


def t8_resources(jobs: pd.DataFrame) -> pd.DataFrame:
    j = jobs.assign(s_per_epoch=jobs.train_seconds / jobs.train_epochs)
    g = j.groupby(["family", "method", "graph"], dropna=False)
    return pd.DataFrame({"jobs": g.size(), "wall_s_median": g.wall_seconds.median(), "wall_s_max": g.wall_seconds.max(),
                         "wall_h_total": g.wall_seconds.sum() / 3600, "rss_peak_mb_median": g.rss_peak_during_job_mb.median(),
                         "rss_peak_mb_max": g.rss_peak_during_job_mb.max(), "train_s_per_epoch_median": g.s_per_epoch.median(),
                         "regionalisation_s_median": g.regionalisation_seconds.median()}).reset_index()


def _partitions(run_dir: Path, job_id: str) -> pd.DataFrame:
    return pd.read_parquet(Path(run_dir) / "jobs" / job_id / "partitions.parquet")


def t9_epochs(M, jobs, run_dir, nodes, budgets) -> tuple[pd.DataFrame, dict]:
    """T9: ten seeds at 150 (main jobs) vs 300 epochs (sensitivity jobs); between-seed reference at 150."""
    main = jobs[(jobs.family == "neural") & (jobs.seed_stream == "vgae_R6") & (jobs.seed_index < 10)].set_index("seed_index")
    sens = jobs[jobs.family == "neural_sens_epochs"].set_index("seed_index")
    w = nodes.fe_weight_people.to_numpy(); rows, p150 = [], {}
    for i in sorted(sens.index):
        a, b = _partitions(run_dir, main.job_id[i]), _partitions(run_dir, sens.job_id[i]); p150[i] = a
        r = {"seed_index": int(i)}
        for K in C.BAND_K_GRID:
            r[f"band_ARI_K{K}"] = ari(a[f"label_K{K}_d0"], b[f"label_K{K}_d0"]); r[f"unit_ARI_K{K}"] = ari(a[f"unit_K{K}_d0"], b[f"unit_K{K}_d0"])
            r[f"units150_K{K}"], r[f"units300_K{K}"] = int(a[f"unit_K{K}_d0"].nunique()), int(b[f"unit_K{K}_d0"].nunique())
        la = {}
        for tag, part in (("150", a), ("300", b)):
            u = part["unit_K8_d0"].to_numpy(); sh = P.unit_shares(u, nodes.fe_technology, w)
            la[tag] = (P.planning_labels(sh).reindex(u).to_numpy(), P.heterogeneity_flags(nodes, u, sh).flag.to_numpy())
        r["label_agreement_fe_pop_share"] = float(w[la["150"][0] == la["300"][0]].sum() / w.sum())
        inter, union = (la["150"][1] & la["300"][1]).sum(), (la["150"][1] | la["300"][1]).sum()
        r["flag_jaccard"] = float(inter / union) if union else np.nan
        r["flags150"], r["flags300"] = int(la["150"][1].sum()), int(la["300"][1].sum())
        m150 = sel(M, "neural", "vgae", "R6", K=8); m150 = m150[m150.seed_index == i]
        m300 = sel(M, "neural_sens_epochs", "vgae", "R6", K=8); m300 = m300[m300.seed_index == i]
        for m in ("unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median", "units",
                  "unit_share_between_cohort_of_within_unit", "diag_flag_fe_pop_share"):
            r[f"delta_{m}"] = float(m300[m].iat[0] - m150[m].iat[0])
        rows.append(r)
    ref = {f"between_seed_band_ARI_K{K}_at150": [ari(p150[i][f"label_K{K}_d0"], p150[j][f"label_K{K}_d0"]) for i, j in itertools.combinations(sorted(p150), 2)]
           for K in C.BAND_K_GRID}
    ref = {k: {"min": float(np.min(v)), "median": float(np.median(v)), "max": float(np.max(v))} for k, v in ref.items()}
    dirs = {}
    for comp in ("redcap", "skater"):
        c150 = sel(M, "utb", comp, "R6", budget=budgets["R6_primary"]["vgae_R6_K8"], ds=None)
        c300 = sel(M, "utb", comp, "R6", budget=budgets["R6_primary"]["vgae_R6_e300_K8"], ds=None)
        s150 = sel(M, "neural", "vgae", "R6", K=8); s150 = s150[s150.seed_index < 10]; s300 = sel(M, "neural_sens_epochs", "vgae", "R6", K=8)
        for m in [x for x in metric_columns(M) if direction(x) is not None]:
            d150 = np.sign(np.median(s150[m]) - c150[m].iat[0]); d300 = np.sign(np.median(s300[m]) - c300[m].iat[0])
            dirs[f"{comp}|{m}"] = {"sign_150": float(d150), "sign_300": float(d300), "same": bool(d150 == d300)}
    return pd.DataFrame(rows), {"between_seed_reference": ref, "direction_vs_utb": dirs,
                                "share_same_direction": float(np.mean([v["same"] for v in dirs.values()]))}


def t11_stability(jobs, run_dir) -> tuple[pd.DataFrame, dict]:
    """T11: between-seed ARI per seeded configuration and K (downstream index 0); medoid VGAE R6 realisation (K = 8 units)."""
    rows, medoid = [], {}
    seeded = jobs[jobs.seed_stream.notna() & jobs.family.isin(["neural", "btu"])]
    for (fam, meth, feat, g), grp in seeded.groupby(["family", "method", "features", "graph"]):
        parts = {r.seed_index: _partitions(run_dir, r.job_id) for r in grp.itertuples()}
        for K in C.BAND_K_GRID:
            for kind in ("label", "unit"):
                v = [ari(parts[i][f"{kind}_K{K}_d0"], parts[j][f"{kind}_K{K}_d0"]) for i, j in itertools.combinations(sorted(parts), 2)]
                rows.append({"family": fam, "method": meth, "features": feat, "graph": g, "K": K, "partition": kind, "pairs": len(v),
                             "ARI_median": float(np.median(v)), "ARI_min": float(np.min(v)), "ARI_max": float(np.max(v))})
        if (fam, meth, feat, g) == ("neural", "vgae", "R6", PRIMARY):
            order = sorted(parts)
            k, Mx = medoid_realisation([parts[i]["unit_K8_d0"].to_numpy() for i in order])
            medoid = {"seed_index": int(order[k]), "job_id": grp.set_index("seed_index").job_id[order[k]],
                      "mean_ARI_to_others": float((Mx[k].sum() - 1) / (len(order) - 1))}
    return pd.DataFrame(rows), medoid
