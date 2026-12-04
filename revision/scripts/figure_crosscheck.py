"""Cross-check every publication figure against its verified source tables (independent of the figure code).

  python revision/scripts/figure_crosscheck.py [FIGURES_FOLDER]
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_figcheck_<UTC time>/FIGURE_CROSSCHECK.csv and summary.json
Checks: sources and plotted data unchanged since rendering (SHA-256); plotted values against the validated tables, the
post-run audit and the supplementary evidence; sample sizes, weighting totals, unit counts, cohort definitions, method labels,
units and citations in the captions.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
O = Path(os.environ.get("ZVR_OUT", ROOT / "outputs")); AN = O / "stage4_2" / "analysis"
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(AN.glob("R1-matrix_figures_*"))[-1]
RES, AUD = AN / "R1-matrix_results_20261105T215344Z", AN / "R1-matrix_audit_20261106T043136Z"
RUN = O / "matrix_runs" / "R1-matrix"
rows = []


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(fig, what, ok, detail=""):
    rows.append({"figure": fig, "check": what, "passed": bool(ok), "detail": str(detail)[:300]})


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=tol, atol=tol)


def seq_labels(shares: pd.DataFrame) -> pd.Series:
    """Independent implementation of the sequential label rule (grid >= 0.60, else mini-grid >= 0.25, else stand-alone PV >= 0.50, else mixed)."""
    g, mg, sa = shares.get("Grid", 0), shares.get("MG_PV_Hybrid", 0) + shares.get("MG_Hydro", 0), shares.get("SA_PV", 0)
    return pd.Series(np.where(g >= 0.60, "grid_favourable", np.where(mg >= 0.25, "mini_grid_candidate", np.where(sa >= 0.50, "offgrid_solar_favourable", "mixed_transition"))),
                     index=shares.index)


# the publication tables were relabelled in plain language (commit a0222e6); read them under either naming, mapped to the keys used here
T3_ALIAS = {"GAE (10)": ["GAE (no probabilistic term; 10)"], "Untrained propagation, two hops (5)": ["Neighbourhood averaging (no training, two hops; 5)"],
            "Cost bins, tie-aware": ["Cost bins (equal population)"], "Cost bins, historical": ["Cost bins (equal count)"],
            "Coordinate control (5)": ["Location only (5)"], "Random control (5)": ["Random grouping (5)"]}
R2C = "LCOE R² between tranches (FE-population-weighted)"
PLAIN = re.compile(r"\bR[56]\b|\bX4\b|medoid|seed 24|\bFE\b|FE-|\bC[012]\b|analytical universe|untrained|Â|tie-aware|submitted|\brevision\b|\bstage[ -]?\d|\baudit\b")


PP = ROOT / "revision" / "docs" / "publication_prep_2026-11-18"
SD1 = ROOT / "data" / "supplementary_data_1"                   # public release: the printed table panels as CSV

def find_csv(pred, folders=("PUBLICATION_TABLES", "SI_TABLES")):
    """First table CSV (publication, then SI) whose content satisfies pred(DataFrame); tables are looked up by content, not number."""
    for d in ([PP / f for f in folders] if PP.is_dir() else [SD1]):
        for c in sorted(d.glob("*.csv")):
            try:
                t = pd.read_csv(c, thousands=",")
            except Exception:
                continue
            if pred(t):
                return c
    return None


def is_tranche_table(t):
    return "Method" in t.columns and any(str(c).startswith("Fragments, 8-NN") for c in t.columns)


def is_floor_table(t):
    return t.shape[1] > 1 and t.iloc[:, 0].astype(str).str.startswith(("Graph floor", "Minimum set by the graph")).any()


def absorption_refs():
    """Published REDCAP / SKATER shares of each technology's population in units dominated by another technology: the technology table
    (Table S10b) if present, otherwise the stand-alone PV row of the connected-unit comparison table. Returns ({technology: (redcap, skater)}, source path or None)."""
    t5 = find_csv(lambda t: any(str(c).startswith("Share of this technology's") and "units" in str(c) and "/" in str(c) for c in t.columns)
                  and t.iloc[:, 0].astype(str).eq("Grid").any(), ("SI_TABLES", "PUBLICATION_TABLES"))       # Table S10b
    if t5 is not None:
        t = pd.read_csv(t5, index_col=0); col = [c for c in t.columns if c.startswith("Share of this technology's") and "units" in c and "/" in c][0]
        out = {}
        for tk, nm in (("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")):
            _, r_, s_ = (float(v) for v in t.loc[nm, col].split(" / ")); out[tk] = (r_, s_)
        return out, t5
    key = "Share of stand-alone PV population in units dominated by another technology"
    c = find_csv(lambda t: t.shape[1] > 2 and t.iloc[:, 0].astype(str).str.startswith(key).any() and {"REDCAP", "SKATER"} <= set(t.columns), ("PUBLICATION_TABLES",))
    if c is None:
        return {}, None
    t = pd.read_csv(c, index_col=0); row = [i for i in t.index if str(i).startswith(key)][0]
    return {"SA_PV": (float(t.loc[row, "REDCAP"]), float(t.loc[row, "SKATER"]))}, c


def read_t3():
    t3 = pd.read_csv(find_csv(is_tranche_table), thousands=",").set_index("Method")
    t3 = t3.rename(index={new: old for old, news in T3_ALIAS.items() for new in news if new in t3.index})
    return t3.rename(columns={"LCOE R² between tranches (population-weighted)": R2C})


def stage14_checks(F, cap, rd, act, w, l, W, band_means, budgets):
    """Figures F11 (Fig 4), F12 (Fig 5), F3 label row (Fig 7), F7 technology view (Fig 8), F1 technology map (Fig 1), S8 (Fig S8)."""
    PP = ROOT / "revision" / "docs" / "publication_prep_2026-11-18"
    t3 = read_t3()
    jobs = {"vgae_medoid": ("neural__vgae__R6__primary_union8__vgae_R624", "unit_K8_d0"), "redcap": ("utb__redcap__R6__primary_union8__U483", "unit"),
            "skater": ("utb__skater__R6__primary_union8__U483", "unit")}
    parts = {k: pd.read_parquet(RUN / "jobs" / j / "partitions.parquet") for k, (j, _) in jobs.items()}
    for k, p in parts.items():
        assert (p.gep_id.to_numpy() == act.gep_id.to_numpy()).all()
    U = {k: parts[k][c].to_numpy() for k, (_, c) in jobs.items()}
    df = act[["gep_id", "fe_technology", "fe_weight_people", "fe_lcoe_usd_per_kwh"]].copy()
    unit_lab, unit_sh = {}, {}
    for k, u in U.items():
        d = df.assign(u=u); sh = d.pivot_table(index="u", columns="fe_technology", values="fe_weight_people", aggfunc="sum", fill_value=0.0)
        sh = sh.div(sh.sum(1), axis=0); unit_sh[k] = sh; unit_lab[k] = seq_labels(sh)
    check("all", "manuscript numbers recorded for every figure (Figs 1, 3-8; S1-S8)", all(F[n].get("manuscript_number") for n in F), {n: F[n].get("manuscript_number") for n in F})
    # F1 (Fig 1): technology landscape
    tc = rd(FIG / "data_F1_study_area_technology_counts.csv").set_index("fe_technology").clusters.to_dict()
    check("F1_study_area", "technology counts of the active clusters equal the node table (grid 9,721; SA PV 7,614; PV MG 2,702; hydro 18)",
          tc == act.fe_technology.value_counts().to_dict() and tc == {"Grid": 9721, "SA_PV": 7614, "MG_PV_Hybrid": 2702, "MG_Hydro": 18}, tc)
    check("F1_study_area", "caption: technologies are GEP scenario outputs; no network drawn unless validated", "GEP scenario outputs, not observed or planned systems" in cap("F1_study_area"))
    # F11 (Fig 4): fragmentation, cost separation, tranche curves
    tv = rd(FIG / "data_F11_tranche_coherence_cost_table3_values.csv").set_index("method")
    cols = ["Fragments, 8-NN (training graph)", "Fragments, 10 km radius", "Fragments, 5 km radius"]
    check("F11_tranche_coherence_cost", "plotted fragments and R² equal Table 3 for all eight rows (incl. GAE, untrained propagation, controls)",
          len(tv) == 8 and close(tv[cols], t3.loc[tv.index, cols]) and close(tv.lcoe_r2_between, t3.loc[tv.index, R2C]))
    fl_ = rd(FIG / "data_F11_tranche_coherence_cost_graph_floor.csv").set_index("index").value
    check("F11_tranche_coherence_cost", "graph floors 1.0 / 48.0 / 266.6 (Table S10a)", [float(fl_[c]) for c in ("8-NN (training): fragments", "10 km radius: fragments", "5 km radius: fragments")] == [1.0, 48.0, 266.6])
    tcur = rd(FIG / "data_F11_tranche_coherence_cost_tranche_curves.csv"); st10 = rd(FIG / "data_F10_cross_method_tranche_maps_tranche_stats.csv")
    mm = tcur.merge(st10, on=["job_id", "rank"], suffixes=("", "_f10"))
    check("F11_tranche_coherence_cost", "tranche curves equal the Fig 3 tranche statistics (means, FE population) and each sums to the total FE population",
          len(mm) == 24 and close(mm.fe_weighted_mean_lcoe, mm.fe_weighted_mean_lcoe_f10) and close(mm.fe_population, mm.fe_population_f10)
          and all(abs(g.fe_population.sum() - W) < 1e-6 * W for _, g in tcur.groupby("job_id")))
    c11 = cap("F11_tranche_coherence_cost")
    f11m = F["F11_tranche_coherence_cost"]
    if "panel_c_r2_this_partition" in f11m:          # the legend of (c) gives each mapped partition's own R², recomputed here
        lbar = (w * l).sum() / W; ok = True; got = {}
        for key_, job_ in f11m["panel_c_jobs"].items():
            g_ = pd.factorize(pd.read_parquet(RUN / "jobs" / job_ / "partitions.parquet").label_K8_d0.to_numpy())[0]
            d_ = pd.DataFrame({"g": g_, "w": w, "wl": w * l}).groupby("g").sum(); mg_ = d_.wl / d_.w
            got[key_] = float((d_.w * (mg_ - lbar) ** 2).sum() / (w * (l - lbar) ** 2).sum())
            ok &= abs(got[key_] - f11m["panel_c_r2_this_partition"][key_]) < 1e-12 and f"(R² {got[key_]:.2f})" in f11m["panel_c_legend_labels"][key_]
        ok &= all(f"{got[k_]:.2f} for this {nm_} run" in c11 for k_, nm_ in (("vgae", "VGAE"), ("kmeans", "k-means")))
        check("F11_tranche_coherence_cost", "(c) legend R² = population-weighted between-tranche R² of each mapped partition, recomputed; values stated in the caption", ok,
              {k_: round(v_, 4) for k_, v_ in got.items()})
        check("F11_tranche_coherence_cost", "(c) cost-bin R² (deterministic) equals Table 2", f"{got['costbins_tie_aware']:.2f}" == f"{float(t3.loc['Cost bins, tie-aware', R2C]):.2f}",
              f"{got['costbins_tie_aware']:.4f} vs {t3.loc['Cost bins, tie-aware', R2C]}")
    check("F11_tranche_coherence_cost", "caption: propagation controls, no optimised trade-off, controls not bounds, smoothness not fidelity",
          all(s in c11 for s in ("GAE and neighbourhood averaging (no training) give comparable fragmentation", "reproduces the measured coherence without VGAE training",
                                  "does not decompose what the trained representation encodes", "not an optimised trade-off",
                                  "diagnostic controls, not bounds", "not evidence of cost fidelity")) and "comes from neighbourhood averaging" not in c11)
    # F12 (Fig 5): labels, flags, technology absorption, recomputed independently
    a9l = rd(AUD / "A9_label_mv_distance_K8.csv"); a9 = rd(AUD / "A9_flags_summary_K8.csv").set_index("partition"); lab12 = rd(FIG / "data_F12_planning_units_labels.csv")
    ok = True
    for k, u in U.items():
        cl = unit_lab[k].reindex(u).to_numpy()
        for L in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
            m = cl == L; r = lab12[(lab12.partition == k) & (lab12.label == L)]; ra = a9l[(a9l.partition == k) & (a9l.label == L)]
            ok &= len(r) == 1 and int(r.clusters.iat[0]) == int(m.sum()) == int(ra.clusters.iat[0]) and abs(r.fe_pop_share.iat[0] - w[m].sum() / W) < 1e-12
    check("F12_planning_units", "label clusters and FE-population shares: figure = independent recomputation = stage-6 audit (A9), 12 rows", ok)
    f12 = rd(FIG / "data_F12_planning_units_flags.csv").set_index("partition"); ok = True
    for k, u in U.items():
        sh = unit_sh[k]; dom = sh.idxmax(axis=1); dsh = sh.max(axis=1); n_c = pd.Series(u).value_counts()
        own = act.fe_technology.to_numpy(); dd = dom.reindex(u).to_numpy()
        flag = (n_c.reindex(u).to_numpy() >= 30) & (dsh.reindex(u).to_numpy() >= 0.60) & (own != dd)
        ok &= int(flag.sum()) == int(f12.loc[k, "flags"]) == int(a9.loc[k, "flags"]) and int(f12.loc[k, "cf_available"]) == int(a9.loc[k, "cf_available"]) \
            and int(f12.loc[k, "flag_eligible_units"]) == int(a9.loc[k, "units_ge30"]) and int(f12.loc[k, "units"]) == len(sh)
    check("F12_planning_units", "flags, flags with an alternative cost and flag-eligible units equal the audit (5,009/2,465/3,767; 175/507/...; 120/200/163); units 440/483/483",
          ok and f12.units.to_dict() == {"vgae_medoid": 440, "redcap": 483, "skater": 483})
    ab = rd(FIG / "data_F12_planning_units_technology_absorption.csv"); refs, refsrc = absorption_refs(); ok = bool(refs)
    for t, nm in (("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")):
        rr, ss = refs.get(t, (None, None))
        for k, ref in (("vgae_medoid", None), ("redcap", rr), ("skater", ss)):
            dd = unit_sh[k].idxmax(axis=1).reindex(U[k]).to_numpy(); m = act.fe_technology.to_numpy() == t
            mine_ = w[m & (dd != t)].sum() / w[m].sum(); got = float(ab[(ab.partition == k) & (ab.technology == t)].share_in_units_with_other_plurality.iat[0])
            ok &= abs(got - mine_) < 1e-12 and (ref is None or abs(got - ref) <= 0.0005)
    check("F12_planning_units", "technology absorption recomputed independently; REDCAP/SKATER equal the published technology table (Table S10b; earlier Table 5b)",
          ok, f"{refsrc.name if refsrc else None}: {sorted(refs)}")
    # membership insets recomputed independently (clusters in the window, their units, distinct shades for same-label neighbours)
    ins = rd(FIG / "data_F12_planning_units_membership_inset.csv"); meta12 = F["F12_planning_units"]["inset"]; ok = True
    ids = act.gep_id.to_numpy(); E = pd.read_parquet(O / "graph" / "primary_union8.parquet"); pos = pd.Series(np.arange(len(ids)), index=ids)
    ei, ej = pos.loc[E.gep_a].to_numpy(), pos.loc[E.gep_b].to_numpy()
    for k_ in ("vgae_medoid", "redcap"):
        col = jobs[k_][1]
        g_ = ins[ins.partition == k_]; un = pd.factorize(parts[k_][col].to_numpy())[0]; cidx = g_.cluster_index.to_numpy()
        same = pd.crosstab(g_.unit.to_numpy(), un[cidx]); ok &= bool(((same > 0).sum(1) == 1).all() and ((same > 0).sum(0) == 1).all())   # one-to-one units
        ok &= meta12["partitions"][k_]["units"] == g_.unit.nunique() == len(np.unique(un[cidx]))
        sh = dict(zip(g_.unit, g_.shade)); lb = dict(zip(g_.unit, g_.label)); inset_set = set(cidx); local = dict(zip(cidx, g_.unit))
        m_ = np.array([i_ in inset_set for i_ in range(len(ids))]); e_ = m_[ei] & m_[ej]
        pairs = {(min(local[a_], local[b_]), max(local[a_], local[b_])) for a_, b_ in zip(ei[e_], ej[e_]) if local[a_] != local[b_] and lb[local[a_]] == lb[local[b_]]}
        ok &= sum(sh[a_] == sh[b_] for a_, b_ in pairs) == meta12["partitions"][k_]["same_label_neighbour_pairs_sharing_a_shade"]
    check("F12_planning_units", "membership insets: units in the window are exactly the partition's units (one-to-one); shade conflicts as reported", ok,
          json.dumps(meta12["partitions"]))
    c12 = cap("F12_planning_units")
    check("F12_planning_units", "caption: 440 vs 483 not count-matched; descriptive; no cheaper alternative by construction; not service areas or reassignments",
          all(s in c12 for s in ("not unit-count-matched (440 against 483)", "by construction no review candidate node points to a cheaper GEP alternative",
                                  "joined by the graph links between its clusters", "the median VGAE unit count over 30 runs", "shades carry no other meaning",
                                  "not technology reassignments or investment recommendations", "Table S6b gives medians over 30 runs")))
    # the window links drawn in Fig 5 are exactly the analysis-graph edges whose two clusters share a unit, at least one inside the window
    if (FIG / "data_F12_planning_units_window_links.csv").exists():
        lk = rd(FIG / "data_F12_planning_units_window_links.csv"); ok = True
        for k_ in ("vgae_medoid", "redcap"):
            un = parts[k_][jobs[k_][1]].to_numpy(); m_ = np.zeros(len(ids), bool); m_[ins[ins.partition == k_].cluster_index.to_numpy()] = True
            sel_ = (un[ei] == un[ej]) & (m_[ei] | m_[ej]); want = {tuple(sorted(t)) for t in zip(ids[ei[sel_]], ids[ej[sel_]])}
            got = {tuple(sorted(t)) for t in zip(lk[lk.partition == k_].gep_a, lk[lk.partition == k_].gep_b)}
            ok &= got == want and meta12["partitions"][k_]["links_drawn"] == int((lk.partition == k_).sum())
        check("F12_planning_units", "window links recomputed from the graph and the partitions: same-unit edges touching the window, as drawn", ok)
    # F3 (Fig 7): label row
    ls = rd(FIG / "data_F3_supply_curves_label_steps.csv"); lsum = rd(FIG / "data_F3_supply_curves_label_summary.csv"); ok = True
    for k in ("vgae_medoid", "redcap"):
        g = ls[ls.partition == k]; u = U[k]
        um = pd.Series(w * l).groupby(u).sum() / pd.Series(w).groupby(u).sum()
        ok &= len(g) == len(um) and np.allclose(np.sort(um.to_numpy()), g.unit_mean_lcoe.to_numpy(), rtol=0, atol=1e-12) and abs(g.fe_population.sum() - W) < 1e-6 * W \
            and (g.label.to_numpy() == unit_lab[k].reindex(um.sort_values(kind="stable").index).to_numpy()).all()
    for k, u in U.items():
        cl = unit_lab[k].reindex(u).to_numpy()
        for L, r in lsum[lsum.partition == k].set_index("label").iterrows():
            m = cl == L; ok &= int(r.clusters) == int(m.sum()) and abs(r.fe_population - w[m].sum()) < 1e-6 and (m.sum() == 0 or abs(r.fe_weighted_mean_lcoe - (w * l)[m].sum() / w[m].sum()) < 1e-12)
    check("F3_supply_curves", "label steps (VGAE medoid, REDCAP) and label summaries (three partitions) recomputed independently", ok)
    check("F3_supply_curves", "caption keeps both cohort panels and states curves are not plans", "(e, f) The 2025 and 2030 cohorts separately" in cap("F3_supply_curves") and "not plans or savings" in cap("F3_supply_curves"))
    if "mv_distance_km_popw_median" in lsum.columns:                       # Fig 7c label profile, lower weighted median of MV distance
        mvd = act.mv_dist_km_gep.to_numpy(float); ok = True
        for k, u in U.items():
            cl = unit_lab[k].reindex(u).to_numpy()
            for L, r in lsum[lsum.partition == k].set_index("label").iterrows():
                m = cl == L
                if m.sum():
                    o_ = np.argsort(mvd[m], kind="stable"); cw = np.cumsum(w[m][o_]) / w[m].sum()
                    ok &= abs(mvd[m][o_][np.searchsorted(cw, 0.5 - 1e-12)] - r.mv_distance_km_popw_median) < 1e-9
        check("F3_supply_curves", "label MV-distance medians (Fig 7c) recomputed as lower population-weighted medians", ok)
    if "fe_population_share" in lsum.columns:
        check("F3_supply_curves", "label population shares (Fig 7c) equal label population / total newly electrified population", np.allclose(lsum.fe_population_share, lsum.fe_population / W, rtol=0, atol=1e-12))
    # F7 (Fig 8): technology view
    comp = rd(FIG / "data_F7_illustrative_units_selected_unit_technology.csv"); ex = rd(FIG / "data_F7_illustrative_units_examples.csv")
    check("F7_illustrative_units", "technology counts of each selected unit sum to its cluster count (four rule-selected examples)",
          len(comp) == 4 and (comp[[c for c in comp.columns if c.startswith("clusters_")]].sum(1).to_numpy() == ex.n_clusters.to_numpy()).all())
    if (FIG / "data_F7_illustrative_units_case_profiles.csv").exists():                     # case profiles re-derived independently
        cp = rd(FIG / "data_F7_illustrative_units_case_profiles.csv"); wn = rd(RES / "F7_window_nodes.csv"); ex0 = rd(RES / "F7_examples.csv"); ok = len(cp) == 4
        pos_ = pd.Series(np.arange(len(act)), index=act.gep_id.to_numpy()); tech_ = act.fe_technology.to_numpy()
        for i_, r_ in cp.iterrows():
            g_ = wn[(wn.example == r_.example) & wn.in_selected_unit]; ix = pos_.loc[g_.gep_id].to_numpy(); e0 = ex0.iloc[int(r_.example)]
            ok &= len(ix) == int(r_.n_clusters) == int(e0.n_clusters) and abs(w[ix].sum() - r_.fe_population) < 1e-6 * r_.fe_population
            ok &= all(abs(r_[c_] - e0[c_]) < 1e-12 for c_ in ("mean_lcoe", "lcoe_sd", "extent_km")) and int(r_.n_flags) == int(e0.n_flags)
            ok &= abs((w[ix] * l[ix]).sum() / w[ix].sum() - r_.mean_lcoe) < 1e-12
            ok &= all(abs(w[ix][tech_[ix] == t_].sum() / w[ix].sum() - r_[f"share_{t_}"]) < 1e-12 for t_ in ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro"))
            ok &= int(r_.redcap_units_holding) == len(np.unique(U["redcap"][ix])) and int(r_.skater_units_holding) == len(np.unique(U["skater"][ix]))
        check("F7_illustrative_units", "case profiles (population, LCOE mean, technology shares, REDCAP / SKATER units holding the clusters) recomputed independently", ok)
    c7 = cap("F7_illustrative_units")
    check("F7_illustrative_units", "caption: no causal reading of local, non-nested partitions; rule fixed in advance; illustrative",
          "keeps more local cost" not in c7 and "not nested" in c7 and "fixed before the comparison was run" in c7 and "not a representative sample" in c7)
    # S8: corrected tranche profiles
    pr = rd(FIG / "data_S8_tranche_profiles_profiles.csv"); lab = parts["vgae_medoid"].label_K8_d0.to_numpy()
    d = act.assign(lab=lab, w=w, wl=w * l, wpv=w * act.pvout_kwh_kwp_day, winv=w * act.investment_per_fe_person_usd, urb=w * (act.demand_tier_kwh_per_person_yr > 400), c2=w * (act.cohort == "C2"))
    g = d.groupby("lab").agg(clusters=("w", "size"), fe=("w", "sum"), wl=("wl", "sum"), wpv=("wpv", "sum"), winv=("winv", "sum"), urb=("urb", "sum"), c2=("c2", "sum"),
                             pop=("pop2020_people", "median"))
    g = g.assign(mean=g.wl / g.fe).sort_values("mean").reset_index(drop=True)
    ok = len(pr) == 8 and close(pr.fe_lcoe_fe_weighted_mean, g["mean"]) and close(pr.clusters, g.clusters) and close(pr.fe_population, g.fe) \
        and close(pr.pvout_fe_weighted_mean, g.wpv / g.fe) and close(pr.investment_per_fe_person_fe_weighted_mean, g.winv / g.fe) and close(pr.urban_tier_fe_pop_share, g.urb / g.fe) \
        and close(pr.c2_fe_pop_share, g.c2 / g.fe) and close(pr.pop2020_median_cluster, g["pop"])
    check("S8_tranche_profiles", "tranche profiles recomputed independently (groupby) from the medoid partition and the node table", ok)
    check("S8_tranche_profiles", "tranche means equal the Fig 3 / F2 band means; technology shares sum to 1",
          close(pr.fe_lcoe_fe_weighted_mean, band_means.sort_index()) and np.allclose(pr[[c for c in pr.columns if c.startswith("share_")]].sum(1), 1, atol=1e-12))
    # the graphical abstract re-uses validated summaries only
    if "GA_graphical_abstract" in F:
        gs_ = rd(FIG / "data_GA_graphical_abstract_label_steps.csv"); ls_v = ls[ls.partition == "vgae_medoid"].reset_index(drop=True)
        check("GA_graphical_abstract", "abstract curve equals the Fig 7 VGAE label steps (unit means, population, labels)",
              len(gs_) == len(ls_v) and close(gs_.unit_mean_lcoe, ls_v.unit_mean_lcoe) and close(gs_.fe_population, ls_v.fe_population) and (gs_.label.to_numpy() == ls_v.label.to_numpy()).all())
        if (FIG / "data_GA_graphical_abstract_tranche_stats.csv").exists():
            gt8 = rd(FIG / "data_GA_graphical_abstract_tranche_stats.csv").sort_values("rank"); f10v = st10[st10.method == "vgae"].sort_values("rank")
            check("GA_graphical_abstract", "abstract tranche ranks and means equal the Fig 3 VGAE tranche statistics",
                  len(gt8) == 8 and close(gt8.fe_weighted_mean_lcoe, f10v.fe_weighted_mean_lcoe) and close(gt8.clusters, f10v.clusters))
        uv = U["vgae_medoid"]; pop = pd.Series(w).groupby(uv).sum(); mlc = pd.Series(w * l).groupby(uv).sum() / pop; top = pop.idxmax()
        e0 = rd(RES / "F7_examples.csv").set_index("role").loc["high_population"]
        for fig_, f_ in (("GA_graphical_abstract", "data_GA_graphical_abstract_highlight_unit.csv"), ("F3_supply_curves", "data_F3_supply_curves_highlight_unit.csv")):
            if (FIG / f_).exists():                      # the highlighted unit is the run's most populous unit (the Fig 8b case) and its curve step
                hl = rd(FIG / f_).iloc[0]; k_ = int(hl.curve_rank) - 1
                check(fig_, "highlighted unit = most populous unit of the representative run (recomputed) = Fig 8b case; its step on the curve",
                      abs(hl.fe_population - pop.max()) < 1e-6 and int(hl.clusters) == int((uv == top).sum()) == int(e0.n_clusters)
                      and abs(hl.fe_population - e0.fe_population) < 1e-6 and abs(hl.mean_lcoe - mlc[top]) < 1e-12
                      and abs(ls_v.fe_population[k_] - pop.max()) < 1e-6 and abs(ls_v.unit_mean_lcoe[k_] - mlc[top]) < 1e-12
                      and abs(hl.cum_start - ls_v.fe_population[:k_].sum()) < 1e-3, f"{int(hl.clusters)} clusters, {hl.fe_population:.0f} people, rank {k_ + 1}")
        gt = rd(FIG / "data_GA_graphical_abstract_technology_counts.csv").set_index("fe_technology").clusters.to_dict(); px = F["GA_graphical_abstract"].get("size_px", [0, 0])
        check("GA_graphical_abstract", "abstract technology counts equal the node table; size at least 1328 x 531 px (Elsevier)",
              gt == act.fe_technology.value_counts().to_dict() and px[0] >= 1328 and px[1] >= 531, f"{px}")
    # publication-facing captions in plain language
    for name in F:
        hits = sorted({m.group(0) for m in PLAIN.finditer(cap(name))})
        check(name, "caption in plain language (no configuration codes, FE / cohort codes, medoid or seed labels, internal process words)", not hits, hits)
    # prohibited wording in every caption (claims X02, X04, X11, X12, X20, X26)
    for name in F:
        c = cap(name).lower()
        check(name, "caption free of prohibited claims (smoothest/better reconstruction/optimal/grid corridors/reassign as a finding)",
              not re.search(r"smoothest|better reconstruction|optimal (plan|partition)|grid corridor|should be (reassigned|reviewed)", c))


def main():
    meta = json.loads((FIG / "FIGURES.json").read_text(encoding="utf-8")); F = meta["figures"]
    check("all", "rendered from committed code (no uncommitted changes)", meta["uncommitted"] == "", meta["code_commit"][:7])
    expected = ["F1_study_area", "F2_band_unit_maps", "F3_supply_curves", "F4_budget_curves", "F5_k_tradeoff", "F6_threshold_sensitivity", "F7_illustrative_units",
                "F8_unit_size_ecdf", "F9_seed_variability", "S1_matching_and_overlap", "S2_contiguity_and_jumps_by_K", "S3_embedding_probes"]
    if "F10_cross_method_tranche_maps" in F:                     # figure sets that include F10
        expected.append("F10_cross_method_tranche_maps")
    if "GA_graphical_abstract" in F:                             # graphical abstract registered with the figures
        expected.append("GA_graphical_abstract")
    stage14 = "F12_planning_units" in F                         # current figure set: F11, F12 and S8; no F2
    if stage14:
        expected = [e for e in expected if e != "F2_band_unit_maps"] + ["F11_tranche_coherence_cost", "F12_planning_units", "S8_tranche_profiles"]
    check("all", f"{len(expected)} figures present", sorted(F) == sorted(expected), sorted(F))
    for name, m in F.items():
        bad = [s for s, h in m["sources"].items() if sha(O / s if not Path(s).is_absolute() else Path(s)) != h]
        check(name, "every source file unchanged since rendering", not bad, bad[:3])
        bad = [f for f, h in m["plotted_data"].items() if sha(FIG / f) != h]
        check(name, "plotted-data files unchanged", not bad, bad)
        check(name, "PDF and PNG present and hashed", sha(FIG / f"{name}.pdf") == m["pdf_sha256"] and sha(FIG / f"{name}.png") == m["png_sha256"])
    rd = lambda p: pd.read_csv(p, low_memory=False)
    nodes = pd.read_parquet(O / "data" / "fq2_nodes.parquet"); act = nodes[nodes.active].sort_values("gep_id").reset_index(drop=True)
    w = act.fe_weight_people.to_numpy(float); l = act.fe_lcoe_usd_per_kwh.to_numpy(float); W = w.sum()
    S6 = json.loads((AUD / "audit_summary.json").read_text(encoding="utf-8")); S7d = sorted(AN.glob("R1-matrix_s7_*"))[-1]
    S7 = json.loads((S7d / "summary.json").read_text(encoding="utf-8")); t2 = rd(RES / "T2_matched_comparison.csv"); t11 = rd(RES / "T11_seed_stability.csv")
    budgets = json.loads((RUN / "budgets.json").read_text(encoding="utf-8"))["budgets"]
    cap = lambda n: F[n]["caption"]
    # F1
    rec = json.loads((O / "data" / "fq2_reconciliation.json").read_text(encoding="utf-8"))
    cc = rd(FIG / "data_F1_study_area_cohort_counts.csv").set_index("cohort").clusters.to_dict()
    check("F1_study_area", "cohort counts equal the F/Q2 reconciliation (C1 11,501; C2 8,554; C0 1,816)", cc == rec["universe_by_cohort"], cc)
    # the coverage panel moved from Fig 1c to Fig S1c; same data, same gate
    cov = rd(FIG / "data_S1_matching_and_overlap_coverage.csv").set_index("fe_tech")
    check("S1_matching_and_overlap", "coverage panel (c) equals fq2_coverage.csv; All = 41.0%", close(cov.F_share_of_national_fe_population, rd(O / "data" / "fq2_coverage.csv").set_index("fe_tech").loc[cov.index].F_share_of_national_fe_population)
          and round(100 * cov.loc["All"].F_share_of_national_fe_population, 1) == 41.0 and "41.0%" in cap("S1_matching_and_overlap"))
    check("F1_study_area", "caption cites the layers and licences, and states either the absent grid or the validated ZESCO layer (CC0, observed, not GEP input)",
          all(s in cap("F1_study_area") for s in ("CC BY 4.0", "Runfola", "Natural Earth", "public domain"))
          and ("No electricity network" in cap("F1_study_area") or all(s in cap("F1_study_area") for s in ("ZESCO", "CC0", "neither the network GEP used"))))
    for lay in ("geoboundaries_ZMB_ADM1", "geoboundaries_ZMB_ADM2", "naturalearth_10m_populated_places"):
        prov = json.loads((O / "external_layers" / lay / "PROVENANCE.json").read_text(encoding="utf-8"))
        ok = all(sha(O / "external_layers" / lay / f) == v["sha256"] for f, v in prov["files"].items())
        check("F1_study_area", f"layer {lay}: hash matches PROVENANCE.json; licence recorded", ok and prov["licence"], prov["licence"])
    # F2 (not in the current figure set; checked only in earlier figure sets)
    d2 = rd(RES / "F2_band_map.csv")
    mine = pd.Series(l * w).groupby(d2.band_lcoe_rank.to_numpy()).sum() / pd.Series(w).groupby(d2.band_lcoe_rank.to_numpy()).sum()
    m = pd.read_parquet(RUN / "jobs" / "neural__vgae__R6__primary_union8__vgae_R624" / "metrics.parquet")
    med_units = int(m[(m.analysis == "own_graph") & (m.K == 8) & (m.ds_index == 0)].units.iat[0])
    if "F2_band_unit_maps" in F:
        bm = rd(FIG / "data_F2_band_unit_maps_band_means.csv").set_index("band").fe_weighted_mean_lcoe
        check("F2_band_unit_maps", "band means recomputed from nodes (FE-weighted) and ascending with band number", close(bm.sort_index(), mine.sort_index()) and bm.sort_index().is_monotonic_increasing)
        uc = rd(FIG / "data_F2_band_unit_maps_unit_counts.csv").set_index("partition").units.to_dict()
        check("F2_band_unit_maps", "unit counts: medoid = its stored K = 8 count; REDCAP/SKATER = budget 483", uc == {"vgae_medoid": med_units, "redcap": budgets["R6_primary"]["vgae_R6_K8"],
              "skater": budgets["R6_primary"]["vgae_R6_K8"]} and med_units == 440, uc)
        md = S6["medoid_recomputed"]; c4 = {r["K"]: r for r in S6["A4"]["counts"]}
        check("F2_band_unit_maps", "caption numbers equal the audit (medoid 0.598 / 0.596; seeds 382-543; ARI 0.55, 0.34-0.81)",
              f"{md['mean_ARI']:.3f}" in cap("F2_band_unit_maps") and f"{md['second_best']:.3f}" in cap("F2_band_unit_maps") and f"{c4[8]['min']}-{c4[8]['max']}" in cap("F2_band_unit_maps"))
        a = t11[(t11.family == "neural") & (t11.method == "vgae") & (t11.features == "R6") & (t11.graph == "primary_union8") & (t11.K == 8) & (t11.partition == "unit")].iloc[0]
        check("F2_band_unit_maps", "between-seed ARI in caption equals T11", f"{a.ARI_median:.2f}" in cap("F2_band_unit_maps") and f"{a.ARI_min:.2f}-{a.ARI_max:.2f}" in cap("F2_band_unit_maps"))
    else:
        check("all", "medoid stored K = 8 unit count is 440 (F2 retired; used by F12)", med_units == 440, med_units)
    # F3
    d3 = rd(FIG / "data_F3_supply_curves_curves.csv")
    tot = {"all": W, "C1": w[act.cohort == "C1"].sum(), "C2": w[act.cohort == "C2"].sum()}
    ends = d3.groupby(["method", "cohort"]).cum_fe_pop.max()
    check("F3_supply_curves", "every curve ends at its cohort's total FE population", all(abs(v - tot[c]) < 1e-6 * tot[c] for (mm, c), v in ends.items()), ends.round(1).to_dict())
    check("F3_supply_curves", "unit curves are non-decreasing in LCOE", all(g.lcoe.is_monotonic_increasing for _, g in d3.groupby(["method", "cohort"])))
    check("F3_supply_curves", "cohort definitions in caption/meta (2025 step 11-year; 2030 step 6-year)", "C1: first electrified in the 2025 step (11-year LCOE" in F["F3_supply_curves"]["cohort_definition"])
    # F4 / F5 / F9 against T2 and T11
    f5 = rd(RES / "F5_k_tradeoff.csv"); v5 = f5[(f5.family == "neural") & (f5.method == "vgae") & (f5.features == "R6")].set_index("K")
    if (FIG / "data_F4_budget_curves_vgae_runs_K8.csv").exists():             # individual VGAE runs drawn in Fig 6
        rr = rd(FIG / "data_F4_budget_curves_vgae_runs_K8.csv"); f9 = rd(RES / "F9_seed_metrics.csv")
        check("F4_budget_curves", "individual VGAE runs at K = 8 equal the 30 stored run metrics (units, weighted RMSE, W1, extents)",
              len(rr) == 30 and all(close(rr[c], f9[c]) for c in ("units", "unit_wRMSE", "unit_W1", "unit_extent_km_median", "unit_extent_km_popw_median")))
    for mtr in ("unit_wRMSE", "unit_W1", "unit_extent_km_median", "unit_extent_km_popw_median"):
        t = t2[(t2.metric == mtr) & (t2.comparator_method == "redcap")].set_index("K")
        check("F4_budget_curves", f"VGAE medians and ranges by K equal T2 ({mtr})", close(v5.loc[t.index, f"{mtr}_median"], t.seed_median) and close(v5.loc[t.index, f"{mtr}_min"], t.seed_min) and close(v5.loc[t.index, f"{mtr}_max"], t.seed_max))
    f4 = rd(FIG / "data_F4_budget_curves_budget_curves.csv"); u4 = f4[f4.kind == "utb_budget"]
    check("F4_budget_curves", "REDCAP and SKATER at all 22 R6 primary budgets", all(sorted(u4[u4.method == mm].budget.astype(int)) == sorted(set(budgets["R6_primary"].values())) for mm in ("redcap", "skater")))
    check("F4_budget_curves", "UTB unit counts equal their budgets", (u4.units == u4.budget).all())
    ar = t11[(t11.family == "neural") & (t11.method == "vgae") & (t11.features == "R6") & (t11.graph == "primary_union8") & (t11.partition == "unit")].set_index("K")
    check("F5_k_tradeoff", "VGAE between-seed unit ARI by K equals T11", close(v5.loc[ar.index, "between_seed_ARI_median_unit"], ar.ARI_median))
    check("F5_k_tradeoff", "sample sizes stated (30 / 10 / 5 / 5)", F["F5_k_tradeoff"]["n_seeds"] == {"VGAE R6": 30, "GAE R6": 10, "smoothing_h2": 5, "kmeans R6": 5}
          and ("30 seeds" in cap("F5_k_tradeoff") or "30 training runs" in cap("F5_k_tradeoff")))
    if (FIG / "data_F5_k_tradeoff_tranche_fragmentation.csv").exists():   # tranche-level fragmentation panel (data of the former Fig S2b)
        tf = rd(FIG / "data_F5_k_tradeoff_tranche_fragmentation.csv"); e2s = rd(S7d / "E2_band_vs_unit_summary.csv")
        mm_ = tf.merge(e2s[["config", "K", "band_mean_components"]], on=["config", "K"], suffixes=("", "_e2"))
        check("F5_k_tradeoff", "tranche connected parts per tranche (panel d) equal the stage-7 E2 summary (the data of the former Fig S2b)",
              len(tf) > 0 and len(mm_) == len(tf) and close(mm_.band_mean_components, mm_.band_mean_components_e2), len(tf))
    d9 = rd(FIG / "data_F9_seed_variability_seed_metrics.csv")
    for mtr in ("unit_wRMSE", "unit_W1", "unit_extent_km_median", "unit_extent_km_popw_median"):
        t = t2[(t2.K == 8) & (t2.metric == mtr)].set_index("comparator_method")
        check("F9_seed_variability", f"30 seeds; median equals T2 ({mtr})", len(d9) == 30 and abs(np.median(d9[mtr]) - t.loc["redcap"].seed_median) < 1e-12)
    A = rd(FIG / "data_F9_seed_variability_ari_matrix.csv").to_numpy(); off = A[np.triu_indices(30, 1)]
    a8 = ar.loc[8]
    check("F9_seed_variability", "ARI matrix: symmetric, unit diagonal, median/min/max equal T11", np.allclose(A, A.T) and np.allclose(np.diag(A), 1) and abs(np.median(off) - a8.ARI_median) < 1e-12
          and abs(off.min() - a8.ARI_min) < 1e-12 and abs(off.max() - a8.ARI_max) < 1e-12)
    check("F9_seed_variability", "medoid marked at seed 24 (mean ARI max)", int(np.argmax((A.sum(1) - 1) / 29)) == 24)
    # F6, F7, F8
    fg = rd(FIG / "data_F6_threshold_sensitivity_flag_grid.csv"); ga = rd(AUD / "A9_flag_grid_recomputed.csv")
    mm = fg.merge(ga, on=["partition", "min_clusters", "dominance"], suffixes=("", "_a"))
    check("F6_threshold_sensitivity", "flag grid equals the audit's independent recomputation (60 cells)", len(mm) == 60 and (mm.n_flags == mm.n_flags_a).all())
    dflt = fg[(fg.min_clusters == 30) & (fg.dominance == 0.6)].set_index("partition").n_flags.to_dict()
    check("F6_threshold_sensitivity", "default cell equals the audit flags (5,009 / 2,465 / 3,767)", dflt == {"vgae_medoid": 5009, "redcap": 2465, "skater": 3767}, dflt)
    lg = rd(FIG / "data_F6_threshold_sensitivity_label_grid.csv")
    check("F6_threshold_sensitivity", "162 label settings per partition", (lg.groupby("partition").size() == 162).all())
    ex = rd(FIG / "data_F7_illustrative_units_examples.csv")
    check("F7_illustrative_units", "four rule-based examples with roles", len(ex) == 4 and set(ex.role) == {"typical", "high_population", "technology_heterogeneous", "spatially_economically_extreme"}, list(ex.role))
    d8 = rd(FIG / "data_F8_unit_size_ecdf_unit_sizes.csv")
    g8 = d8.groupby("partition").agg(units=("clusters", "size"), clusters=("clusters", "sum"), pop=("fe_population", "sum"))
    check("F8_unit_size_ecdf", "units 440/483/483; every partition sums to 20,055 clusters and the total FE population",
          g8.units.to_dict() == {"redcap": 483, "skater": 483, "vgae_medoid": 440} and (g8.clusters == len(act)).all() and np.allclose(g8["pop"], W, rtol=1e-12))
    # S1-S3
    h, r = S7["E3"]["historical_matching"], S7["E3"]["revised_support"]
    ecd = rd(FIG / "data_S1_matching_and_overlap_historical.csv")
    rel = pd.read_csv(ROOT / "data" / "processed" / "zambia_feature_table_2030_cluster_ready.csv", usecols=["match_distance_km"])
    check("S1_matching_and_overlap", "historical ECDF = the frozen v1.0.0 match_distance_km (24,550 values)", len(ecd) == 24550 and close(np.sort(rel.match_distance_km), ecd.match_distance_km))
    check("S1_matching_and_overlap", "historical statistics (22,320 records; 1,930 shared; 15.9% non-overlap) equal stage-1 E9", h["unique_gep_records"] == 22320 and h["gep_records_shared"] == 1930
          and round(100 * h["share_matched_record_not_overlapping_settlement"], 1) == 15.9)
    check("S1_matching_and_overlap", "revised support: 21,871 clusters; active < 1% / < 5% = FEATURE_GRAPH_SPEC 163 / 537", r["clusters_in_F"] == 21871 and r["active_lt1pct_of_both"] == 163 and r["active_lt5pct_of_gep"] == 537)
    s2 = rd(FIG / "data_S2_contiguity_and_jumps_by_K_summary.csv"); br = rd(S7d / "E2_band_unit_rows.csv")
    v = br[(br.family == "neural") & (br.method == "vgae") & (br.features == "R6") & (br.graph == "primary_union8")].groupby("K")
    sv = s2[s2.config == "vgae|R6"].set_index("K")
    check("S2_contiguity_and_jumps_by_K", "VGAE band statistics equal the medians of the 30 seeds' rows", all(close(sv[c], v[c].median()) for c in ("band_curve_max_jump", "band_wRMSE", "band_mean_components")))
    check("S2_contiguity_and_jumps_by_K", "units refine bands in every row (unit wRMSE <= band wRMSE)", (br.unit_wRMSE.dropna() <= br.band_wRMSE.dropna().reindex(br.unit_wRMSE.dropna().index).fillna(np.inf) + 1e-15).all())
    rb, vb = s2[(s2.config == "random|-") & (s2.K == 8)].band_curve_max_jump.iat[0], sv.loc[8].band_curve_max_jump
    check("S2_contiguity_and_jumps_by_K", "CR-7 illustrated: random control has smaller band jumps than VGAE at K = 8", rb < vb, f"random {rb:.4f} vs VGAE {vb:.4f}")
    p3 = rd(FIG / "data_S3_embedding_probes_probes.csv"); e1 = rd(S7d / "E1_probes_summary.csv")
    check("S3_embedding_probes", "probe values equal E1_probes_summary", len(p3) == len(e1) and close(p3.sort_values(["representation", "target"]).linear_R2, e1.sort_values(["representation", "target"]).linear_R2))
    check("S3_embedding_probes", "sample sizes per representation (VGAE R6 30; others 10)", e1[e1.representation == "vgae|R6"].n.unique().tolist() == [30] and set(e1[e1.representation.isin(["gae|R6", "vgae|R5", "vgae|X4", "vgae_topology|none", "vgae|R6|300 epochs"])].n) == {10})
    # F4 caption: budget range from the plotted data (the earlier caption said 225; the primary R6 budgets start at 254)
    ub = u4.units.astype(int)
    check("F4_budget_curves", "caption budget range equals the plotted R6 primary budgets", f"{ub.min():,}-{ub.max():,} units" in cap("F4_budget_curves")
          and "225-5,713" not in cap("F4_budget_curves"), f"{ub.min()}-{ub.max()}")
    # extent naming: the exact statistic in every caption that mentions a weighted extent
    for name in F:
        c = cap(name).lower()
        check(name, "weighted extent named exactly (lower population-weighted median)",
              "population-weighted median extent" not in c.replace("lower fe-population-weighted median", "").replace("lower population-weighted median", ""))
    # F10 cross-method tranche maps: independent recomputation from the saved partitions; fragments against the stored adjacency-sensitivity rows
    if "F10_cross_method_tranche_maps" in F:
        st = rd(FIG / "data_F10_cross_method_tranche_maps_tranche_stats.csv"); pal = rd(FIG / "data_F10_cross_method_tranche_maps_palette.csv")
        s12 = rd(AN / "R1-matrix_stage12_adjacency_20261117T222812Z" / "band_fragmentation_rows.csv")
        stored_units = {"neural__vgae__R6__primary_union8__vgae_R624": 440, "btu__costbins_tie_aware__fe-lcoe__primary_union8": budgets["R6_primary"]["costbins_tie_aware_fe-lcoe_K8"]}
        for job, g in st.groupby("job_id"):
            lab = pd.read_parquet(RUN / "jobs" / job / "partitions.parquet").label_K8_d0.to_numpy()
            ok_rows = True
            for t in np.unique(lab):
                m = lab == t; mean = (w[m] * l[m]).sum() / w[m].sum()
                row = g[np.isclose(g.fe_weighted_mean_lcoe, mean, rtol=0, atol=1e-12)]
                o = np.argsort(l[m], kind="stable"); cw = np.cumsum(w[m][o]) / w[m].sum()
                q25, q75 = l[m][o][np.searchsorted(cw, 0.25 - 1e-12)], l[m][o][np.searchsorted(cw, 0.75 - 1e-12)]
                ok_rows &= len(row) == 1 and int(row.clusters.iat[0]) == int(m.sum()) and abs(row.fe_population.iat[0] - w[m].sum()) < 1e-6 \
                    and abs(row.lcoe_wq25.iat[0] - q25) < 1e-12 and abs(row.lcoe_wq75.iat[0] - q75) < 1e-12
            check("F10_cross_method_tranche_maps", f"{job}: tranche counts, FE population, means and lower weighted quartiles recomputed from the partition", ok_rows)
            check("F10_cross_method_tranche_maps", f"{job}: ranks 1-8 ascend with FE-weighted mean LCOE", list(g["rank"]) == list(range(1, 9)) and g.fe_weighted_mean_lcoe.is_monotonic_increasing)
            r12 = s12[(s12.job_id == job) & (s12.K == 8) & (s12.graph == "primary_union8")].band_mean_components
            check("F10_cross_method_tranche_maps", f"{job}: fragments per tranche equal the stored Stage 12 row", len(r12) == 1 and abs(g.fragments_8nn.sum() / 8 - r12.iat[0]) < 1e-12,
                  f"{g.fragments_8nn.sum() / 8} vs {list(r12)}")
            if job in stored_units:
                check("F10_cross_method_tranche_maps", f"{job}: fragments sum to the stored unit count", int(g.fragments_8nn.sum()) == int(stored_units[job]))
        vr = st[st.method == "vgae"].set_index("rank").fe_weighted_mean_lcoe
        check("F10_cross_method_tranche_maps", "VGAE tranche means equal the validated F2 band means", close(vr.sort_index(), mine.sort_index()))
        pvf = ROOT / "revision" / "docs" / "manuscript_execution_2026-11-18" / "PUBLICATION_FIGURES" / "palette_validation.json"
        if pvf.exists():                                          # palette validation record (development tree only)
            pv = json.loads(pvf.read_text(encoding="utf-8"))
            check("F10_cross_method_tranche_maps", "palette equals the validated ordinal palette (ordinal checks pass)", list(pal.hex) == pv["palette_rank1_to_rank8"] and pv["ordinal_checks"]["ordinal_pass"])
        c10 = cap("F10_cross_method_tranche_maps")
        check("F10_cross_method_tranche_maps", "caption: rank within method, not common cost; tranches are not connected planning units; no network; licences",
              all(s in c10 for s in ("equal colours mean equal rank, not equal cost", "not connected planning units", "No electricity network", "CC BY 4.0", "public domain")))
        # the caption states a lower bound ("X or more"): it must be true (never rounded up) and tight (within 0.01 of the minimum in FIGURES.json)
        amin = F["F10_cross_method_tranche_maps"]["kmeans_seed_ari_min"]
        mb = re.search(r"pairwise ARI between the five seeds (\d\.\d+) or more", c10) or re.search(r"adjusted Rand index between the five runs (\d\.\d+) or more", c10)
        check("F10_cross_method_tranche_maps", "caption k-means seed ARI is a true, tight lower bound of FIGURES.json (not rounded up)",
              mb is not None and float(mb.group(1)) <= amin and amin - float(mb.group(1)) < 0.01, f"{mb.group(1) if mb else None} vs {amin}")
        t3 = read_t3()[R2C]
        want = [f"{t3[m]:.2f}" for m in ("VGAE (30 seeds)", "k-means (5)", "Cost bins, tie-aware")]
        check("F10_cross_method_tranche_maps", "caption between-tranche LCOE R² (VGAE / k-means / tie-aware bins) equals Table 3",
              (f"R² {want[0]}, against {want[1]} for k-means and {want[2]} for tie-aware cost bins" in c10
               or f"R² {want[0]}, against {want[1]} for k-means and {want[2]} for equal-population cost bins" in c10), want)
    # F6: the flag statement is by construction (A9: no flag has a cheaper stored alternative), and the flag-eligible unit counts equal the audit
    c6 = cap("F6_threshold_sensitivity"); a9 = rd(AUD / "A9_flags_summary_K8.csv").set_index("partition")
    # 'review candidate node' replaces 'technology-heterogeneity flag' in captions; same statements, new term
    check("F6_threshold_sensitivity", "caption states review candidate nodes (flags) cannot point to a cheaper alternative by construction; audit penalty_negative = 0 for all partitions",
          "by construction a review candidate node cannot point to a cheaper GEP alternative" in c6 and "never identify" not in c6 and (a9.penalty_negative == 0).all())
    check("F6_threshold_sensitivity", "caption screening-eligible (flag-eligible) units equal the audit (units with at least 30 clusters)",
          f"{a9.units_ge30['vgae_medoid']} / {a9.units_ge30['redcap']} / {a9.units_ge30['skater']} units are eligible for screening" in c6, a9.units_ge30.to_dict())
    check("F6_threshold_sensitivity", "caption counts 162 settings as the default plus 161 alternatives (default row present with 0% change)",
          "162 settings (the default and 161 alternatives" in c6
          and (lg[(lg.grid == 0.6) & (lg.minigrid == 0.25) & (lg.standalone == 0.5) & (lg.order == "gms")].fe_pop_share_label_changed == 0).all())
    # S1: the settlement counts reconcile (official records - Lusaka lost before matching - one match excluded at 5.93 km = settlements shown)
    c1 = cap("S1_matching_and_overlap")
    check("S1_matching_and_overlap", "caption reconciles 24,552 / 24,551 / 24,550 settlement counts",
          r["dre_csv_records"] - 2 == h["settlements_matched"] and all(f"{v:,}" in c1 for v in (r["dre_csv_records"], r["dre_csv_records"] - 1, h["settlements_matched"])))
    # captions: no internal codes or superseded wording
    for name in F:
        check(name, "caption free of internal codes (amendment, T11, CR-n) and of 'aqua' / 'Corrected'", not re.search(r"amendment|\bT11\b|\bCR-\d|aqua|corrected analytical", cap(name), re.I))
    # captions: units, weighting, sample sizes, method labels
    for name in F:
        c = cap(name)
        if any(k in name for k in ("F3", "F4", "F5", "F9", "F10", "S2")):
            check(name, "caption or axes state USD/kWh for cost quantities", "USD/kWh" in (F[name].get("units", "") + c))
        check(name, "weighting stated", "weighting" in F[name] or "R²" in F[name].get("units", ""))
    if stage14:
        stage14_checks(F, cap, rd, act, w, l, W, mine, budgets)
    out = AN / f"R1-matrix_figcheck_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"; out.mkdir(exist_ok=False)
    df = pd.DataFrame(rows); df.to_csv(out / "FIGURE_CROSSCHECK.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"figures_folder": FIG.name, "checks": len(df), "passed": int(df.passed.sum()), "failed": df[~df.passed].to_dict("records")}, indent=1), encoding="utf-8")
    print(f"{int(df.passed.sum())}/{len(df)} checks passed; out {out}")
    for r_ in df[~df.passed].itertuples():
        print("FAILED", r_.figure, r_.check, r_.detail)


if __name__ == "__main__":
    main()
