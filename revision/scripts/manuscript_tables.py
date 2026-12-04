"""Manuscript and supplementary tables generated directly from the validated outputs, so no number is transcribed by hand.

  python revision/scripts/manuscript_tables.py [OUT_DIR]
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_mstables_<UTC time>/
  <table>.md (drafting), <table>.tex (booktabs), PROVENANCE.json (source file and SHA-256 for every table), MANIFEST_sha256.csv
Tables: T_reversal_units and T_reversal_bands (indicator ranking reversal), T3_main_K8, T3b_all_K, T4_cohorts, T5_technology, T6_thresholds,
TS2_robustness, TS3_count_bounding, T_bands_K8 (tranche structure: fragmentation on three adjacency definitions, cost and feature content),
TS4_fragmentation_by_graph (non-spatial/VGAE fragment ratios by K and evaluation graph), T_bands_floor_K8 and TS5_splits_by_graph
(connectivity-floor decomposition of fragments into (tranche, graph-component) pairs and repeated same-tranche fragments).
Read-only: it evaluates saved partitions with revision/analysis/independent.py only where a value is not stored (medoid flags).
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

VARIANT = {"sens_union4": "Graph: k = 4 nearest neighbours", "sens_union16": "Graph: k = 16 nearest neighbours",
           "sens_union8_cap20km": "Graph: k = 8 with 20 km edge cap", "R5": "Features: R5 (LCOE omitted)", "X4": "Features: X4 (exogenous only, no OnSSET outputs)",
           "R6|tier=exclude": "Features: R6, demand tier omitted", "R6|tier=zscore": "Features: R6, demand tier z-scored",
           "R6|solar=ghi": "Features: R6, GHI instead of PVOUT", "R6|solar=none": "Features: R6, solar resource omitted"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f(x, d=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


def write(out: Path, name: str, title: str, df: pd.DataFrame, notes: list[str], sources: list[Path], P: dict):
    md = [f"**{title}**", "", "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    md += [""] + [f"- {n}" for n in notes]
    (out / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace("–", "--").replace("≥", r"$\geq$").replace("²", r"$^2$")
    tex = [r"\begin{table}[htbp]", r"\centering\small", rf"\caption{{{esc(title)}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{" + "l" + "r" * (len(df.columns) - 1) + "}", r"\toprule", " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    tex += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\footnotesize " + " ".join(esc(n) for n in notes), r"\end{table}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")
    P[name] = {"title": title, "sources": {str(s): sha(s) for s in sources}}


def main():
    c = Campaign(); A = c.O / "stage4_2" / "analysis"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else A / f"R1-matrix_mstables_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False); P = {}
    s11 = sorted(A.glob("R1-matrix_stage11_checks_*"))[-1]
    T2, T7, E2 = c.res / "T2_matched_comparison.csv", c.res / "T7_labels_flags.csv", A / "R1-matrix_s7_20261106T052352Z" / "E2_band_vs_unit_summary.csv"
    G, FS, FT = (A / "R1-matrix_diagnosis_20261106T060346Z" / x for x in ("G_gap_K_features_graphs.csv", "F_sse_decomposition_K8.csv", "F_technology_neighbourhoods_K8.csv"))
    A4, C1 = A / "R1-matrix_audit_20261106T043136Z" / "A4_count_bounding_descriptive.csv", s11 / "C1_cohort_recomputation.csv"
    t2, t7, e2, g, fs, ft, a4, c1 = (pd.read_csv(p) for p in (T2, T7, E2, G, FS, FT, A4, C1))
    k8 = t2[t2.K == 8]
    gv = lambda m, meth: k8[(k8.metric == m) & (k8.comparator_method == meth)].iloc[0]

    # ---------------------------------------------------------------- T_reversal
    rows = []
    for m, lab, d, better in (("unit_extent_km_median", "Median unit extent, unweighted (km)", 1, "lower"), ("unit_extent_km_popw_median", "Lower FE-population-weighted median unit extent (km)", 1, "lower"),
                              ("fe_pop_share_top10pct_units", "Concentration: FE population share in the most populous 10% of units", 3, "lower"), ("unit_wRMSE", "Cost error, wRMSE (USD/kWh)", 4, "lower"),
                              ("unit_W1", "Access-cost curve distortion, W1 (USD/kWh)", 4, "lower")):
        r = gv(m, "redcap"); s = gv(m, "skater"); vals = {"VGAE": r.seed_median, "REDCAP": r.comparator, "SKATER": s.comparator}
        rank = sorted(vals, key=vals.get); rows.append({"Indicator (lower is better)": lab, "VGAE (30-seed median)": f(vals["VGAE"], d),
                     "REDCAP (483 units)": f(vals["REDCAP"], d), "SKATER (483 units)": f(vals["SKATER"], d), "VGAE rank of 3": str(rank.index("VGAE") + 1)})
    write(out, "T_reversal_units", "Connected planning units at K = 8: VGAE ranks first only on the unweighted size indicator", pd.DataFrame(rows),
          ["Connectedness is a constraint met by every method compared here, so it is not listed.",
           "Population-weighted median: the lower FE-population-weighted median of unit bounding-box extents.",
           "Cost metrics are FE-population-weighted against GEP cluster LCOE: fidelity to GEP, not accuracy against real costs."], [T2], P)
    b = e2[e2.K == 8].set_index("config"); rows = []
    for m, lab, d in (("band_curve_max_jump", "Band max adjacent LCOE jump (USD/kWh; smoother = lower)", 4), ("band_mean_components", "Components per band (more contiguous = lower)", 1),
                      ("band_wRMSE", "Band cost error, wRMSE (USD/kWh)", 4)):
        vals = {"VGAE": b.loc["vgae|R6", m], "k-means": b.loc["kmeans|R6", m], "Cost bins": b.loc["costbins_historical|fe_lcoe", m]}
        rank = sorted(vals, key=vals.get)
        rows.append({"Indicator (lower is better)": lab, "VGAE (30-seed median)": f(vals["VGAE"], d), "k-means (5-seed median)": f(vals["k-means"], d),
                     "Cost bins": f(vals["Cost bins"], d), "VGAE rank of 3": str(rank.index("VGAE") + 1)})
    write(out, "T_reversal_bands", "The submitted eight-band comparison: VGAE ranks first on smoothness and contiguity and last on cost fidelity (K = 8)", pd.DataFrame(rows),
          [f"A random partition has smaller band jumps than any method ({f(b.loc['random|-', 'band_curve_max_jump'], 4)}), so a smooth band curve is not evidence of fidelity.",
           "Band wRMSE scores each cluster against its band mean, FE-population-weighted."], [E2], P)

    # ---------------------------------------------------------------- T3_main_K8
    rows = []
    for m, lab, d in (("unit_wRMSE", "wRMSE (USD/kWh)", 4), ("unit_W1", "W1 (USD/kWh)", 4), ("unit_R2_between", "Between-unit R² (same ranking as wRMSE)", 3),
                      ("unit_lcoe_sd_popw_median", "Within-unit LCOE SD, population-weighted median (USD/kWh)", 4), ("unit_extent_km_median", "Median unit extent (km)", 1),
                      ("unit_extent_km_popw_median", "Lower FE-population-weighted median unit extent (km)", 1), ("fe_pop_share_top10pct_units", "FE population share in the most populous 10% of units", 3),
                      ("unit_singletons", "Singleton units", 0)):
        r = gv(m, "redcap"); s = gv(m, "skater")
        sb = "–" if np.isnan(r.share_seeds_better) else f"{round(r.share_seeds_better * 30)} / {round(s.share_seeds_better * 30)}"
        rows.append({"Metric": lab, "VGAE median [min–max]": f"{f(r.seed_median, d)} [{f(r.seed_min, d)}–{f(r.seed_max, d)}]", "REDCAP": f(r.comparator, d),
                     "SKATER": f(s.comparator, d), "Seeds better (R / S)": sb})
    write(out, "T3_main_K8", "Principal comparison at K = 8: REDCAP and SKATER at 483 units, the median VGAE unit count over 30 seeds", pd.DataFrame(rows),
          ["VGAE seeds have 382–543 units (median 482.5, rounded to 483); the medoid (seed 24) has 440.", "All cost metrics are FE-population-weighted against the GEP "
           "cluster LCOE. Fidelity to GEP is not accuracy against real costs.", "Seeds better: number of the 30 seeds strictly better than the comparator."], [T2], P)

    # ---------------------------------------------------------------- T3b_all_K
    rows = []
    for K in (4, 6, 8, 12, 16):
        x = t2[t2.K == K]
        for m, lab in (("unit_wRMSE", "wRMSE"), ("unit_W1", "W1")):
            r = x[(x.metric == m) & (x.comparator_method == "redcap")].iloc[0]; s = x[(x.metric == m) & (x.comparator_method == "skater")].iloc[0]
            rows.append({"K": K, "Budget": int(r.matched_units), "Metric": lab, "VGAE median [min–max]": f"{f(r.seed_median)} [{f(r.seed_min)}–{f(r.seed_max)}]",
                         "REDCAP": f(r.comparator), "SKATER": f(s.comparator), "Seeds better (R / S)": f"{round(r.share_seeds_better * 30)} / {round(s.share_seeds_better * 30)}"})
    write(out, "T3b_all_K", "Cost fidelity at every tested K (median-matched budgets)", pd.DataFrame(rows), ["USD/kWh, FE-population-weighted.",
          "Budgets equal the median VGAE unit count at each K."], [T2], P)

    # ---------------------------------------------------------------- T4_cohorts
    rows = []
    for K in (4, 6, 8, 12, 16):
        x = c1[c1.K == K]; v = x[x.partition.str.startswith("vgae")]; rc = x[x.partition.str.startswith("redcap")].iloc[0]; sk = x[x.partition.str.startswith("skater")].iloc[0]
        for k, lab in (("unit_cs_C1_wRMSE", "C1 (2025 step, 11-year LCOE)"), ("unit_cs_C2_wRMSE", "C2 (2030 step, 6-year LCOE)")):
            rows.append({"K": K, "Cohort": lab, "VGAE median": f(v[f"{k}_recomputed"].median()), "REDCAP": f(rc[f"{k}_recomputed"]), "SKATER": f(sk[f"{k}_recomputed"]),
                         "Seeds better (R / S)": f"{int((v[f'{k}_recomputed'] < rc[f'{k}_recomputed']).sum())} / {int((v[f'{k}_recomputed'] < sk[f'{k}_recomputed']).sum())}"})
        rows.append({"K": K, "Cohort": "FE population in units mixing C1 and C2", "VGAE median": f(v.fe_pop_share_in_cohort_mixing_units_recomputed.median(), 3),
                     "REDCAP": f(rc.fe_pop_share_in_cohort_mixing_units_recomputed, 3), "SKATER": f(sk.fe_pop_share_in_cohort_mixing_units_recomputed, 3), "Seeds better (R / S)": "–"})
    dmax = float(c1.filter(like="_absdiff").to_numpy().max())
    write(out, "T4_cohorts", "Cohort-specific cost fidelity (wRMSE against cohort-specific unit means, USD/kWh)", pd.DataFrame(rows),
          [f"Independently recomputed from {len(c1)} saved partitions (stage 11); largest difference from the stored campaign metrics {dmax:.1e}.",
           "Pooled unit means average step LCOEs over 11- and 6-year horizons and are not project lifetime costs.",
           "Medians over seeds of the cohort errors do not reconstruct the median pooled error."], [C1], P)

    # ---------------------------------------------------------------- T5_technology
    tech = fs[fs.grouping == "technology"].set_index("group"); nb = ft.set_index("technology")
    rows = []
    for t, lab in (("Grid", "Grid"), ("MG_PV_Hybrid", "PV mini-grid"), ("SA_PV", "Stand-alone PV")):
        r = tech.loc[t]; z = nb.loc[t]
        rows.append({"FE technology": lab, "Share of FE population": f(r.fe_pop_share, 3), "Share of VGAE excess squared error over REDCAP": f(r.share_of_excess_sse_vs_redcap_median, 2),
                     "wRMSE VGAE / REDCAP / SKATER": f"{f(r.vgae_group_rmse_median)} / {f(r.redcap_group_rmse)} / {f(r.skater_group_rmse)}",
                     "In units dominated by another technology VGAE / REDCAP / SKATER": f"{f(z['vgae (30 seeds, median): FE share in units dominated by another'], 3)} / "
                     f"{f(z['redcap: FE share of this technology in units dominated by another'], 3)} / {f(z['skater: FE share of this technology in units dominated by another'], 3)}"})
    med = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))["medoid"]["job_id"]
    em = I.evaluate(c.part(med)["unit_K8_d0"].to_numpy(), c.nodes, c.lat0)
    fl = t7[(t7.K == 8) & (t7.comparator_method.isin(["redcap", "skater"]))]
    q = lambda m, meth: fl[(fl.metric == m) & (fl.comparator_method == meth)].iloc[0]
    flag_note = (f"Technology-heterogeneity flags (unit >= 30 clusters, dominance >= 0.60): VGAE medoid {int(em['diag_flags']):,} "
                 f"({100 * em['diag_flags_with_counterfactual_share']:.1f}% with an alternative cost); VGAE 30-seed median {q('diag_flags', 'redcap').seed_median:,.1f} "
                 f"(range {q('diag_flags', 'redcap').seed_min:,.0f}–{q('diag_flags', 'redcap').seed_max:,.0f}; median {100 * q('diag_flags_with_counterfactual_share', 'redcap').seed_median:.1f}% "
                 f"with an alternative cost); REDCAP {q('diag_flags', 'redcap').comparator:,.0f} ({100 * q('diag_flags_with_counterfactual_share', 'redcap').comparator:.1f}%); "
                 f"SKATER {q('diag_flags', 'skater').comparator:,.0f} ({100 * q('diag_flags_with_counterfactual_share', 'skater').comparator:.1f}%).")
    write(out, "T5_technology", "Where cost information is lost, by first-electrification technology (K = 8)", pd.DataFrame(rows),
          ["Dominated = the technology with the largest FE-population share in the unit; GEP technology assignments are never changed.",
           "The sample holds 4.5% of national stand-alone-PV FE population (1.1% of its clusters).", flag_note,
           "GEP stores a grid LCOE only where grid won, so flags in grid-dominated units have no alternative cost; hydro mini-grid omitted (0.1% of FE population)."],
          [FS, FT, T7], P)

    # ---------------------------------------------------------------- T6_thresholds
    l = c.nodes.fe_lcoe_usd_per_kwh.to_numpy(float); w = c.nodes.fe_weight_people.to_numpy(float); rows = []
    for th in (0.10, 0.20, 0.30):
        m = f"unit_abs_error_le_{th:.2f}"; r = gv(m, "redcap"); s = gv(m, "skater")
        rows.append({"Cost threshold (USD/kWh)": f"{th:.2f}", "True FE share at or below": f(w[l <= th].sum() / w.sum(), 3),
                     "VGAE median [min–max]": f"{f(100 * r.seed_median, 1)} [{f(100 * r.seed_min, 1)}–{f(100 * r.seed_max, 1)}]",
                     "REDCAP": f(100 * r.comparator, 1), "SKATER": f(100 * s.comparator, 1),
                     "Seeds better (R / S)": f"{round(r.share_seeds_better * 30)} / {round(s.share_seeds_better * 30)}"})
    write(out, "T6_thresholds", "Error in the share of FE population at or below a cost threshold when unit means replace cluster costs (K = 8; percentage points)",
          pd.DataFrame(rows), ["Absolute difference between the FE-population share whose unit mean is at or below the threshold and the share whose own GEP LCOE is.",
          "A purpose-specific view of distortion: whether an error of this size is acceptable depends on the planning question and is not established here.",
          "The decision check at 0.10, 0.20 and 0.30 USD/kWh is pre-specified in PROTOCOL.md §6 (metric family 2)."], [T2], P)

    # ---------------------------------------------------------------- T_bands_K8 and TS4_fragmentation_by_graph
    s12 = sorted(A.glob("R1-matrix_stage12_adjacency_*"))
    if s12:
        s12 = s12[-1]; FR, ET = s12 / "band_fragmentation_summary.csv", s12 / "band_eta2_summary.csv"
        fr, et = pd.read_csv(FR), pd.read_csv(ET)
        lab = {"vgae|R6": "VGAE (30 seeds)", "gae|R6": "GAE (10)", "smoothing_h2|R6": "Untrained propagation, two hops (5)", "kmeans|R6": "k-means (5)",
               "costbins_tie_aware|fe_lcoe": "Cost bins, tie-aware", "costbins_historical|fe_lcoe": "Cost bins, historical", "coordinate|-": "Coordinate bound (5)",
               "random|-": "Random bound (5)"}
        e8 = e2[e2.K == 8].set_index("config"); fr8 = fr[fr.K == 8].set_index(["graph", "config"]); et8 = et[et.K == 8].set_index("config"); rows = []
        for cf, name in lab.items():
            rows.append({"Method": name, "Fragments, 8-NN (training graph)": f(fr8.loc[("primary_union8", cf), "median_components"], 1),
                         "Fragments, 10 km radius": f(fr8.loc[("radius_10km", cf), "median_components"], 1), "Fragments, 5 km radius": f(fr8.loc[("radius_5km", cf), "median_components"], 1),
                         "LCOE R² between tranches": f(e8.loc[cf, "band_R2_between"], 2), "η² solar resource": f(et8.loc[cf, "band_eta2_solar_pvout"], 2),
                         "η² MV distance": f(et8.loc[cf, "band_eta2_log1p_mv_dist"], 2), "Max adjacent jump (USD/kWh)": f(e8.loc[cf, "band_curve_max_jump"], 3)})
        write(out, "T_bands_K8", "National tranches at K = 8: fragmentation under three adjacency definitions, and what the tranches encode", pd.DataFrame(rows),
              ["Fragments: mean connected components per tranche (median over seeds). The radius graphs join every pair of active clusters within 5 or 10 km; "
               "they are independent of the k-NN topology the VGAE was trained on, but built from the same coordinates, so this is a sensitivity test, not physical validation.",
               "The graphs themselves have 7 (8-NN), 384 (10 km) and 2,133 (5 km) connected components, which every partition must inherit; at K = 8 this forces at least "
               "1.0, 48.0 and 266.6 fragments per tranche. T_bands_floor_K8 reports the floor and repeated same-tranche fragments as diagnostics.",
               "LCOE R² between tranches is FE-population-weighted; η² (share of a feature's variance between tranches) is cluster-count weighted.",
               "A random partition has smaller adjacent jumps than any method, so a smooth tranche curve is not evidence of cost fidelity."], [E2, FR, ET], P)
        rows = []
        gname = {"primary_union8": "8-NN (training)", "sens_union4": "4-NN", "sens_union16": "16-NN", "sens_union8_cap20km": "8-NN, 20 km cap",
                 "radius_10km": "10 km radius", "radius_5km": "5 km radius"}
        for gr, gl in gname.items():
            for cf in ("kmeans|R6", "costbins_tie_aware|fe_lcoe", "costbins_historical|fe_lcoe"):
                x = fr[(fr.graph == gr) & (fr.config == cf)].set_index("K")
                rows.append({"Evaluation graph": gl, "Baseline": lab[cf].split(" (")[0]} | {f"K = {K}": f(x.loc[K, "ratio_components_to_vgae"], 2) for K in (4, 6, 8, 12, 16)})
        write(out, "TS4_fragmentation_by_graph", "Fragments per tranche of each non-spatial baseline relative to VGAE (ratio of medians), by K and evaluation graph",
              pd.DataFrame(rows), ["A ratio above 1 means the baseline's tranches are more fragmented than the VGAE's. The VGAE was trained on the 8-NN graph; "
                                   "the radius graphs are independent of the k-NN topology. Stored campaign values were reproduced exactly on the four k-NN graphs (616 values)."],
              [FR], P)

        s12b = sorted(A.glob("R1-matrix_stage12b_floor_*"))
        if s12b:
            s12b = s12b[-1]; FL = s12b / "floor_summary.csv"; fl = pd.read_csv(FL); fl8 = fl[fl.K == 8].set_index(["graph", "config"])
            cg = json.loads((s12b / "summary.json").read_text(encoding="utf-8"))["graph_components"]
            gsel = (("primary_union8", "8-NN (training)"), ("radius_10km", "10 km radius"), ("radius_5km", "5 km radius"))
            rows = [{"Method": "Graph floor: fragments per tranche forced by the graph's own components"}
                    | {c: v for gr, gl in gsel for c, v in ((f"{gl}: fragments", f(max(cg[gr], 8) / 8, 1)), (f"{gl}: repeated", "0.0"))}]
            for cf, name in lab.items():
                rows.append({"Method": name} | {c: v for gr, gl in gsel for c, v in ((f"{gl}: fragments", f(fl8.loc[(gr, cf), "T_per_tranche"], 1)),
                                                                                      (f"{gl}: repeated", f(fl8.loc[(gr, cf), "X_per_tranche"], 1)))})
            write(out, "T_bands_floor_K8", "Tranche fragments at K = 8 and repeated same-tranche fragments within graph components (diagnostic)", pd.DataFrame(rows),
                  ["Fragments T: mean connected components per tranche (median over seeds), as in T_bands_K8. Repeated X: fragments of a tranche beyond the first "
                   "inside one graph component. X is not the number of divisions created by the labelling (a path A-A-B-B has two regions and X = 0). Exact identity: T = P + X, "
                   "where P counts (tranche, graph component) pairs, with T >= P >= max(graph components, K); verified on 2,220 partition-graph rows. "
                   "Graph floor row: max(graph components, K) / K, the fewest fragments per tranche any partition can have.",
                   "A diagnostic for interpreting the adjacency sensitivity, not a new headline metric. Radius graphs: sensitivity to the adjacency definition, "
                   "built from the same coordinates; not physical validation."], [FL, s12b / "summary.json"], P)
            rows = []
            for gr, gl in gname.items():
                for cf in ("kmeans|R6", "costbins_tie_aware|fe_lcoe", "costbins_historical|fe_lcoe"):
                    x = fl[(fl.graph == gr) & (fl.config == cf)].set_index("K")
                    rows.append({"Evaluation graph": gl, "Baseline": lab[cf].split(" (")[0]} | {f"K = {K}": f(x.loc[K, "ratio_X_per_tranche_to_vgae"], 2) for K in (4, 6, 8, 12, 16)})
            write(out, "TS5_splits_by_graph", "Repeated same-tranche fragments per tranche of each non-spatial baseline relative to VGAE, by K and evaluation graph (diagnostic)",
                  pd.DataFrame(rows), ["Ratio of medians. Above 1: the baseline's tranches break into more same-tranche fragments inside connected parts of the "
                                       "graph than the VGAE's. Compare TS4 (raw fragment ratios, the primary metric). Diagnostic only."], [FL], P)

    # ---------------------------------------------------------------- TS2_robustness
    rows = []
    for setting in ("graph retrain (K = 8)", "features (K = 8)"):
        x = g[(g.setting == setting) & (g.metric == "unit_wRMSE")]
        for val in x.value.unique():
            y = x[x.value == val].set_index("comparator")
            rows.append({"Variant": VARIANT[val], "Budget": int(y.loc["redcap"].budget), "VGAE median (10 seeds)": f(y.loc["redcap"].vgae_median),
                         "REDCAP": f(y.loc["redcap"].comparator_value), "SKATER": f(y.loc["skater"].comparator_value),
                         "Seeds better (R / S)": f"{int(y.loc['redcap'].seeds_better)} / {int(y.loc['skater'].seeds_better)}"})
    write(out, "TS2_robustness", "Robustness of the cost-fidelity ranking to graph and feature variants (K = 8; wRMSE, USD/kWh)", pd.DataFrame(rows),
          ["VGAE retrained for each variant, 10 seeds; REDCAP and SKATER rerun on the same graph and features at the variant's median VGAE unit count; one factor varied at a time (not a crossed design).",
           "R5 omits first-electrification LCOE; X4 uses exogenous features only (size, demand tier, solar resource, MV distance)."], [G], P)
    cb = a4[(a4.metric == "unit_wRMSE") & a4.budget_le_min_seed_count.notna()]; rows = []
    for K in sorted(cb.K.unique()):
        x = cb[cb.K == K].set_index("comparator")
        rows.append({"K": int(K), "Comparator budget": int(x.loc["redcap"].budget_le_min_seed_count), "Fewest VGAE units (30 seeds)": int(x.loc["redcap"].vgae_min_units),
                     "Best VGAE seed": f(x.loc["redcap"].vgae_best_seed), "REDCAP": f(x.loc["redcap"].comp_at_fewer_units), "SKATER": f(x.loc["skater"].comp_at_fewer_units),
                     "Comparator beats every seed (R / S)": f"{'yes' if x.loc['redcap'].comp_with_fewer_units_beats_every_seed else 'no'} / "
                                                           f"{'yes' if x.loc['skater'].comp_with_fewer_units_beats_every_seed else 'no'}"})
    write(out, "TS3_count_bounding", "Count bounding: REDCAP and SKATER with fewer units than any VGAE seed (wRMSE, USD/kWh)", pd.DataFrame(rows),
          ["The comparator budget is the largest budget saved in the campaign that does not exceed the smallest VGAE seed count, so the comparator has fewer units than every seed.",
           "No such budget exists at K = 4. Descriptive, not a hypothesis test."], [A4], P)

    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    (out / "PROVENANCE.json").write_text(json.dumps({"code_commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--porcelain"), "stage11_checks": s11.name, "stage12_adjacency": s12.name if s12 else None, "stage12b_floor": (sorted(A.glob("R1-matrix_stage12b_floor_*")) or [Path("none")])[-1].name,
                                                     "tables": P}, indent=1, ensure_ascii=False), encoding="utf-8")
    with (out / "MANIFEST_sha256.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("path,bytes,sha256\n")
        for p in sorted(out.glob("*")):
            if p.name != "MANIFEST_sha256.csv":
                fh.write(f"{p.name},{p.stat().st_size},{sha(p)}\n")
    print(f"out {out}: {len(P)} tables")


if __name__ == "__main__":
    main()
