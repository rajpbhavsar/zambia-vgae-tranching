"""Toy tests with known answers for the amendment-01 additions: extended metrics, evaluate_v2, comparison rules and
illustrative-unit selection."""
import numpy as np
import pandas as pd
import pytest

from revision import comparison as CMP
from revision import graph as G
from revision import metrics as M
from revision.evaluate import evaluate_v2
from revision.examples import ROLES, select_examples, window


def test_weighted_quantile_and_w1_between():
    assert M.weighted_quantile([3, 1, 2], [1, 1, 2], 0.5) == 2.0
    assert M.weighted_quantile([3, 1, 2], [1, 1, 2], 0.25) == 1.0
    rng = np.random.default_rng(0); lcoe = rng.random(50); w = rng.random(50) + .1; g = rng.integers(0, 6, 50)
    assert np.isclose(M.w1_between(lcoe, M.group_means(g, lcoe, w), w), M.wasserstein1_supply(g, lcoe, w))
    assert M.w1_between([0.0, 1.0], [0.0, 1.0], [1, 1]) == 0.0
    assert np.isclose(M.w1_between([0.0, 0.0], [1.0, 1.0], [1, 1]), 1.0)


def _toy_frame():
    # unit 0: two C1 grid clusters (LCOE 0.1, 0.3, weights 1, 1); unit 1: one C2 SA_PV singleton (0.5, weight 2);
    # unit 2: C1 + C2 mixed (0.2, 0.2, weights 1, 3)
    return dict(units=np.array([0, 0, 1, 2, 2]), lcoe=np.array([0.1, 0.3, 0.5, 0.2, 0.2]), w=np.array([1.0, 1, 2, 1, 3]),
                lat=np.array([-15.0, -15.0, -14.0, -13.0, -13.1]), lon=np.array([28.0, 28.1, 28.0, 29.0, 29.0]),
                gid=np.array([5, 4, 3, 2, 1]), cohort=np.array(["C1", "C1", "C2", "C1", "C2"]),
                tech=np.array(["Grid", "Grid", "SA_PV", "Grid", "Grid"]), inv=np.array([10.0, 10, 20, 5, 5]))


def test_extended_unit_metrics_known_values():
    d = _toy_frame()
    r = M.extended_unit_metrics(d["units"], d["lcoe"], d["w"], d["lat"], d["lon"], d["gid"], d["cohort"], d["tech"], d["inv"])
    assert r["unit_conservation_fe_pop_abs_diff"] == 0
    assert np.isclose(r["unit_C1_wMAE"], (0.1 + 0.1 + 0.0) / 3)              # C1 nodes: |0.1-0.2|, |0.3-0.2|, |0.2-0.2|
    assert np.isclose(r["unit_C2_wMAE"], 0.0)                               # C2 nodes sit exactly at their unit means
    assert np.isclose(r["units_mixing_cohorts_share"], 1 / 3) and np.isclose(r["fe_pop_share_in_cohort_mixing_units"], 4 / 8)
    assert r["units_lt3_clusters"] == 3 and np.isclose(r["fe_pop_share_singletons"], 2 / 8)
    assert np.isclose(r["fe_pop_share_top1pct_units"], 4 / 8)               # largest unit by FE population: unit 2
    assert np.isclose(r["unit_lcoe_sd_popw_p90"], 0.1)                     # SDs 0.1, 0, 0 with unit weights 2, 2, 4
    assert np.isclose(r["unit_wMAE_tech_SA_PV"], 0.0)


def test_evaluate_v2_on_toy_graph():
    rng = np.random.default_rng(1); n = 40
    nodes = pd.DataFrame({"gep_id": np.arange(100, 100 + n), "lat_deg": -15 + rng.random(n), "lon_deg": 28 + rng.random(n),
                          "fe_lcoe_usd_per_kwh": rng.random(n), "fe_weight_people": rng.random(n) + 1,
                          "cohort": np.where(rng.random(n) < .5, "C1", "C2"), "fe_technology": np.where(rng.random(n) < .7, "Grid", "SA_PV"),
                          "fe_investment_usd_step_start": rng.random(n) * 100, "cf_lcoe_grid_usd_per_kwh": np.nan,
                          "cf_lcoe_sa_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_hydro_usd_per_kwh": np.nan})
    A = G.adjacency(G.union_knn(nodes, 4), nodes.gep_id.values)
    from revision.units import units_from_bands
    bands = (nodes.fe_lcoe_usd_per_kwh > .5).astype(int).to_numpy(); units = units_from_bands(bands, A)
    X = rng.normal(size=(n, 3))
    r = evaluate_v2(nodes, units, A, X, ["a", "b", "c"], bands)
    assert r["units"] == len(np.unique(units)) and "unit_C1_W1" in r and "diag_flags" in r
    assert np.isclose(sum(r[k] for k in r if k.startswith("diag_label_fe_pop_share_")), 1.0)


def test_position_vs_seeds_and_pairs():
    seeds = [1, 2, 3, 4, 5]
    p = CMP.position_vs_seeds(seeds, 0.5, lower_is_better=True)
    assert p["comparator_position"] == "below_min" and p["share_seeds_better"] == 0.0
    p = CMP.position_vs_seeds(seeds, 3.5, lower_is_better=True)
    assert p["comparator_position"] == "within_IQR"                         # Q1 = 2, Q3 = 4
    assert p["share_seeds_better"] == 0.6 and p["median_minus_comparator"] == -0.5
    assert CMP.position_vs_seeds(seeds, 9, lower_is_better=False)["comparator_position"] == "above_max"
    assert CMP.share_pairs_better([1, 3], [2, 2], lower_is_better=True) == 0.5


def test_pareto_status_cases():
    m = (("x", True), ("y", True), ("z", False))
    a = {"x": 1, "y": 1, "z": 5}
    assert CMP.pareto_status(a, {"x": 2, "y": 1, "z": 5}, m) == "dominates"
    assert CMP.pareto_status(a, {"x": 0, "y": 1, "z": 5}, m) == "dominated"
    assert CMP.pareto_status(a, dict(a), m) == "equal"
    assert CMP.pareto_status(a, {"x": 2, "y": 1, "z": 6}, m) == "trade-off"
    r = CMP.pareto_vs_comparator([a, {"x": 3, "y": 1, "z": 5}, {"x": 1, "y": 1, "z": 5}], {"x": 2, "y": 1, "z": 5}, m)
    assert r["status_of_median"] == "dominates" and np.isclose(r["share_seeds_same_status"], 2 / 3)


def _example_nodes():
    """Five units of 12 clusters each with designed properties; unit labels deliberately unrelated to properties."""
    rows = []
    spec = {  # label: (lat0, lcoe spread, techs, weight)
        7: (-15.0, 0.00, ["Grid"] * 12, 1.0),                      # compact, homogeneous
        3: (-14.0, 0.01, ["Grid"] * 12, 50.0),                     # highest population
        9: (-13.0, 0.01, ["Grid"] * 6 + ["SA_PV"] * 6, 1.0),       # most heterogeneous
        1: (-12.0, 0.20, ["Grid"] * 12, 1.0),                      # dispersed cost and large extent
        5: (-11.0, 0.02, ["Grid"] * 11 + ["SA_PV"], 2.0),
    }
    gid = 1000
    for lab, (lat0, spread, techs, wt) in spec.items():
        size = 0.6 if lab == 1 else 0.05
        for i in range(12):
            rows.append({"unit": lab, "gep_id": gid, "lat_deg": lat0 + size * i / 11, "lon_deg": 28.0, "fe_weight_people": wt,
                         "fe_lcoe_usd_per_kwh": 0.3 + spread * (i % 2), "fe_technology": techs[i]})
            gid += 1
    rows.append({"unit": 99, "gep_id": 1, "lat_deg": -10.0, "lon_deg": 28.0, "fe_weight_people": 1000.0, "fe_lcoe_usd_per_kwh": 0.9,
                 "fe_technology": "Grid"})                          # ineligible singleton with the largest population
    return pd.DataFrame(rows)


def test_select_examples_roles_and_label_invariance():
    n = _example_nodes()
    s = select_examples(n, n.unit.to_numpy())
    assert list(s.role) == list(ROLES) and s.unit.is_unique and 99 not in set(s.unit)
    got = dict(zip(s.role, s.unit))
    # unit 3 sits at the median rank on clusters, LCOE SD and extent, so it is 'typical'; selection order then skips it
    # and 'high_population' takes the largest remaining eligible unit (5). The ineligible singleton 99 is never chosen.
    assert got == {"typical": 3, "high_population": 5, "technology_heterogeneous": 9, "spatially_economically_extreme": 1}
    relabel = {7: 50, 3: 40, 9: 30, 1: 20, 5: 10, 99: 0}
    s2 = select_examples(n, n.unit.map(relabel).to_numpy())
    assert [relabel[u] for u in s.unit] == list(s2.unit)              # selection depends on content, not on label values
    w = window(n, n.unit.to_numpy(), 7)
    assert w["lat_max"] - w["lat_min"] > 0.05 + 2 * 5 / 110.57 - 1e-9   # minimum 5 km margin applied
