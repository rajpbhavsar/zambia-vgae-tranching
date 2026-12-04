"""Data behind figures F2-F9, written as tables; rendering is separate (the pinned campaign environment has
no plotting library and must not be changed while a campaign is locked to it). Read-only on the campaign."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from revision import config as C
from revision import metrics as Mx
from revision import planning_layer as P
from revision.analysis.results import PRIMARY, _partitions, sel
from revision.examples import select_examples, window

# label-threshold grid around the reference defaults (0.60 / 0.25 / 0.50, order gms): ±0.10 on each, every rule order.
# Fixed in code before any matrix result was read (during phase 1).
LABEL_GRID = {"grid": (0.50, 0.60, 0.70), "minigrid": (0.15, 0.25, 0.35), "standalone": (0.40, 0.50, 0.60),
              "order": tuple("".join(p) for p in itertools.permutations("gms"))}


def label_grid(nodes, units) -> pd.DataFrame:
    """FE-population share by planning label for every threshold combination and rule order, and the FE-population share
    whose label differs from the default rule."""
    w = nodes.fe_weight_people.to_numpy(); u = np.asarray(units)
    sh = P.unit_shares(u, nodes.fe_technology, w)
    default = P.planning_labels(sh).reindex(u).to_numpy()
    rows = []
    for g, m, s, o in itertools.product(*LABEL_GRID.values()):
        lab = P.planning_labels(sh, g, m, s, o).reindex(u).to_numpy()
        r = {"grid": g, "minigrid": m, "standalone": s, "order": o, "fe_pop_share_label_changed": float(w[lab != default].sum() / w.sum())}
        for name in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
            r[f"fe_pop_share_{name}"] = float(w[lab == name].sum() / w.sum())
        rows.append(r)
    return pd.DataFrame(rows)


def matched_partitions(jobs, run_dir, budgets, medoid) -> dict:
    """Unit labels at the K = 8 matched count: medoid VGAE R6 (with its bands), REDCAP and SKATER."""
    b = budgets["R6_primary"]["vgae_R6_K8"]
    p = _partitions(run_dir, medoid["job_id"])
    out = {"vgae_medoid": p["unit_K8_d0"].to_numpy(), "vgae_medoid_bands": p["label_K8_d0"].to_numpy()}
    for m in ("redcap", "skater"):
        j = jobs[(jobs.family == "utb") & (jobs.method == m) & (jobs.features == "R6") & (jobs.graph == PRIMARY) & (jobs.budget == b)]
        out[m] = _partitions(run_dir, j.job_id.iat[0])["unit"].to_numpy()
    return out


def figure_tables(M, jobs, run_dir, nodes, budgets, medoid, t11) -> dict[str, pd.DataFrame]:
    l, w, c = nodes.fe_lcoe_usd_per_kwh.to_numpy(), nodes.fe_weight_people.to_numpy(), nodes.cohort.to_numpy()
    parts = matched_partitions(jobs, run_dir, budgets, medoid)
    T = {}
    # F2: medoid band map, bands relabelled by FE-weighted band LCOE rank (palette order)
    bands = parts["vgae_medoid_bands"]; bl = pd.Series(l * w).groupby(bands).sum() / pd.Series(w).groupby(bands).sum()
    rank = bl.rank(method="first").astype(int)
    T["F2_band_map"] = pd.DataFrame({"gep_id": nodes.gep_id, "lon": nodes.lon_deg, "lat": nodes.lat_deg, "band_lcoe_rank": rank.reindex(bands).to_numpy(),
                                     "unit": parts["vgae_medoid"]})
    # F3: node-level and unit-level supply curves (pooled), and cohort curves from cohort-specific unit means
    o = np.argsort(l, kind="stable")
    curves = [pd.DataFrame({"method": "node_level", "cohort": "all", "lcoe": l[o], "cum_fe_pop": np.cumsum(w[o])})]
    for name in ("vgae_medoid", "redcap", "skater"):
        u = Mx.unit_supply_curve(parts[name], l, w)
        curves.append(pd.DataFrame({"method": name, "cohort": "all", "lcoe": u.weighted_lcoe, "cum_fe_pop": u.cumulative_fe_population}))
        for k, cu in Mx.cohort_supply_curves(parts[name], l, w, c).items():
            curves.append(pd.DataFrame({"method": name, "cohort": k, "lcoe": cu.cohort_mean_lcoe, "cum_fe_pop": cu.cumulative_fe_population}))
    for k in ("C1", "C2"):
        m = c == k; ok = np.argsort(l[m], kind="stable")
        curves.append(pd.DataFrame({"method": "node_level", "cohort": k, "lcoe": l[m][ok], "cum_fe_pop": np.cumsum(w[m][ok])}))
    T["F3_supply_curves"] = pd.concat(curves, ignore_index=True)
    # F4: metric vs unit count: REDCAP/SKATER at every R6 primary budget; BTU configurations (median over seeds) at every K
    keep = ["units", "unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median", "unit_singletons",
            "unit_fe_pop_share_in_units_ge10", "unit_share_between_cohort_of_within_unit"]
    utb = sel(M, "utb", graph=PRIMARY, features="R6", ds=None)[["method", "budget"] + keep].assign(K=np.nan, kind="utb_budget")
    btu = (M[(M.analysis == "own_graph") & (M.graph == PRIMARY) & (M.ds_index == 0) & M.family.isin(["neural", "btu"])]
           .groupby(["family", "method", "features", "K"])[keep].median().reset_index().assign(kind="btu_median_over_seeds"))
    T["F4_budget_curves"] = pd.concat([utb, btu], ignore_index=True)
    # F5: K-grid trade-off (information loss, geography, unit count, stability), no score
    q = (M[(M.analysis == "own_graph") & (M.graph == PRIMARY) & (M.ds_index == 0) & M.family.isin(["neural", "btu"])]
         .groupby(["family", "method", "features", "K"])[keep + ["band_wRMSE", "band_W1"]].agg(["median", "min", "max"]))
    q.columns = [f"{a}_{b}" for a, b in q.columns]
    stab = t11[(t11.graph == PRIMARY)].pivot_table(index=["family", "method", "features", "K"], columns="partition", values="ARI_median")
    stab.columns = [f"between_seed_ARI_median_{x}" for x in stab.columns]
    T["F5_k_tradeoff"] = q.join(stab, how="left").reset_index()
    # F6: threshold grids at the matched count
    T["F6_label_grid"] = pd.concat([label_grid(nodes, parts[k]).assign(partition=k) for k in ("vgae_medoid", "redcap", "skater")], ignore_index=True)
    T["F6_flag_grid"] = pd.concat([P.flag_grid(nodes, parts[k], w).assign(partition=k) for k in ("vgae_medoid", "redcap", "skater")], ignore_index=True)
    # F7: rule-based illustrative units with planning label, flags and windows; comparator units inside each window
    ex = select_examples(nodes, parts["vgae_medoid"])
    sh = P.unit_shares(parts["vgae_medoid"], nodes.fe_technology, w); lab = P.planning_labels(sh)
    fl = P.heterogeneity_flags(nodes, parts["vgae_medoid"], sh)
    ex["planning_label"] = lab.reindex(ex.unit).to_numpy()
    ex["n_flags"] = [int(fl.flag[fl.unit == u].sum()) for u in ex.unit]
    wins = [window(nodes, parts["vgae_medoid"], u) for u in ex.unit]
    ex = pd.concat([ex, pd.DataFrame(wins)], axis=1)
    for m in ("redcap", "skater"):
        ex[f"{m}_units_in_window"] = [int(pd.Series(parts[m][(nodes.lon_deg.between(wd["lon_min"], wd["lon_max"]) &
                                                               nodes.lat_deg.between(wd["lat_min"], wd["lat_max"])).to_numpy()]).nunique()) for wd in wins]
    T["F7_examples"] = ex
    T["F7_window_nodes"] = pd.concat([pd.DataFrame({"example": i, "role": ex.role.iat[i], "gep_id": nodes.gep_id[m], "lon": nodes.lon_deg[m], "lat": nodes.lat_deg[m],
                                                    "vgae_unit": parts["vgae_medoid"][m], "redcap_unit": parts["redcap"][m], "skater_unit": parts["skater"][m],
                                                    "in_selected_unit": parts["vgae_medoid"][m] == ex.unit.iat[i]})
                                      for i, wd in enumerate(wins)
                                      for m in [(nodes.lon_deg.between(wd["lon_min"], wd["lon_max"]) & nodes.lat_deg.between(wd["lat_min"], wd["lat_max"])).to_numpy()]],
                                     ignore_index=True)
    # F8: unit size and FE population per unit (ECDF data) at the matched count
    T["F8_unit_sizes"] = pd.concat([pd.DataFrame({"partition": k, "clusters": pd.Series(parts[k]).value_counts().sort_index().to_numpy(),
                                                  "fe_population": pd.Series(w).groupby(parts[k]).sum().sort_index().to_numpy()})
                                    for k in ("vgae_medoid", "redcap", "skater")], ignore_index=True)
    # F9: VGAE R6 seed distributions at K = 8 (the comparators are in T2)
    T["F9_seed_metrics"] = sel(M, "neural", "vgae", "R6", K=C.BAND_K_REFERENCE)[["seed_index"] + keep]
    return T
