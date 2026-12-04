"""Post-run analysis of a completed campaign: output-plan tables, figure data and coverage (read-only on the campaign).

  python revision/scripts/analyse_campaign.py RUN_ID
Output (write-once): ZVR_OUT/stage4_2/analysis/<RUN_ID>_results_<UTC time>/ : T*.csv, F*.csv, summaries.json, coverage.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from revision import config as C
from revision.analysis import results as RS
from revision.analysis.collect import collect
from revision.analysis.figure_data import figure_tables
from revision.analysis.validate import validate
from revision.runner import Context

COHORT_METRICS = ("unit_var_", "unit_share_between_cohort", "unit_cs_", "unit_C1_", "unit_C2_", "units_mixing_cohorts", "fe_pop_share_in_cohort")
SCALE_METRICS = ("units", "unit_singletons", "unit_size_", "unit_fe_pop_per_unit_", "unit_fe_pop_share_in_units_", "units_lt3", "fe_pop_share_",
                 "unit_extent_km_")


def main(run_id: str, campaign_commit: str = "0c08a667c12aa0ce4036e591626a1c287ee404ba"):
    run_dir = C.output_dir() / "matrix_runs" / run_id
    out = C.output_dir() / "stage4_2" / "analysis" / f"{run_id}_results_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    c = collect(run_dir); M, jobs, budgets = c["metrics"], c["jobs"], c["budgets"]["budgets"]
    checks = validate(c, campaign_commit, "all", C.output_dir() / "stage4_1" / "convergence_s9")
    nodes = Context(C.output_dir()).nodes
    T = {}
    T["T2_matched_comparison"], T["T2_pareto"] = RS.t2_matched(M, budgets)
    T["T3_btu_equal_K"], T["T3_pareto"] = RS.t3_btu(M)
    T["T4_graph_robustness"] = RS.t4_graphs(M, budgets)
    T["T5_planning_scale"] = T["T2_matched_comparison"][T["T2_matched_comparison"].metric.str.startswith(SCALE_METRICS)]
    T["T6_cohort_decomposition"] = pd.concat([T["T2_matched_comparison"].assign(table="vs_utb"), T["T3_btu_equal_K"].assign(table="vs_btu")])
    T["T6_cohort_decomposition"] = T["T6_cohort_decomposition"][T["T6_cohort_decomposition"].metric.str.startswith(COHORT_METRICS)]
    T["T7_labels_flags"] = pd.concat([T["T2_matched_comparison"].assign(table="vs_utb"), T["T3_btu_equal_K"].assign(table="vs_btu")])
    T["T7_labels_flags"] = T["T7_labels_flags"][T["T7_labels_flags"].metric.str.startswith("diag_")]
    T["T8_resources"] = RS.t8_resources(jobs)
    T["T9_epochs_per_seed"], t9s = RS.t9_epochs(M, jobs, run_dir, nodes, budgets)
    t10 = []
    for feat, b in budgets["features_primary"].items():
        s = RS.sel(M, "neural", "vgae", feat, K=C.BAND_K_REFERENCE)
        for comp in ("redcap", "skater"):
            t10 += RS.compare(s, RS.sel(M, "utb", comp, feat, budget=b, ds=None), RS.metric_columns(M), {"features": feat, "matched_units": b, "comparator_method": comp})
        for meth in ("kmeans", "smoothing_h2"):
            t10 += RS.compare(s, RS.sel(M, "btu", meth, feat, K=C.BAND_K_REFERENCE), RS.metric_columns(M), {"features": feat, "comparator_method": meth})
    T["T10_feature_sensitivities"] = pd.DataFrame(t10)
    T["T11_seed_stability"], medoid = RS.t11_stability(jobs, run_dir)
    # T1 zero counts for log-transformed fields; T12 per-unit downstream quantities with NewCapacity from source
    T["T1_zero_counts"] = pd.DataFrame([{"field": f, "transform": t, "zeros": int((nodes[f] == 0).sum()), "non_positive": int((nodes[f] <= 0).sum()),
                                         "n": int(len(nodes))} for f, t in (("pop2020_people", "log1p"), ("mv_dist_km_gep", "log1p"),
                                                                             ("investment_per_fe_person_usd", "log"))])
    T.update(figure_tables(M, jobs, run_dir, nodes, budgets, medoid, T["T11_seed_stability"]))
    cap = pd.read_csv(C.gep_csv(), usecols=["id", "NewCapacity2025", "NewCapacity2030"]).set_index("id").reindex(nodes.gep_id)
    nodes_kw = pd.Series(cap.NewCapacity2025.to_numpy(), index=nodes.index).where(nodes.fe_step.eq(2025), cap.NewCapacity2030.to_numpy())
    units = T["F2_band_map"].unit.to_numpy()
    T["T12_unit_downstream"] = pd.DataFrame({"unit": units, "fe_population": nodes.fe_weight_people, "investment_step_start_usd": nodes.fe_investment_usd_step_start,
                                             "investment_pv2020_usd": nodes.fe_investment_pv2020_usd, "new_capacity_kw": nodes_kw.to_numpy(),
                                             "cohort": nodes.cohort}).groupby(["unit", "cohort"]).sum().reset_index()
    for k, df in T.items():
        df.to_csv(out / f"{k}.csv", index=False)
    summaries = {"validation": checks, "all_checks_pass": all(x["passed"] for x in checks), "medoid": medoid, "T9_summary": t9s,
                 "budgets": budgets, "sentinel": c["sentinel"], "failed_active": [f["file"] for f in c["failed_active"]]}
    (out / "summaries.json").write_text(json.dumps(summaries, indent=1, default=str), encoding="utf-8")
    produced = {k.split("_")[0] for k in T}
    plan = {**{f"T{i}": "produced" if f"T{i}" in produced else "missing" for i in range(1, 13)},
            **{f"F{i}": ("data produced; rendering pending (plotting environment)" if f"F{i}" in produced else "missing") for i in range(2, 10)},
            "F1": "blocked: openly licensed ADM1/ADM2, settlement and grid layers not acquired (I4)",
            "T1": "produced (zero counts); scope tables in DATA_VALIDATION_REPORT.md",
            "S1": "exists: CORRECTION_REGISTER.md", "S2": "data exists (stage-1 E9; FEATURE_GRAPH_SPEC §3.2); figure pending",
            "S3": "exists: residual_dispersed_layer.csv + stage-4.1 crosswalk", "S4": "text (CR-12)", "S5": "exists: revision/docs, outputs/stage4_1",
            "S6": "exists: repository and bundles"}
    (out / "coverage.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"tables {len(T)} | all checks pass {summaries['all_checks_pass']} | medoid {medoid} | out {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
