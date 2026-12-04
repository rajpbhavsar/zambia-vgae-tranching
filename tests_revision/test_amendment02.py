"""Toy tests with known answers for the amendment-02 §1 (S15) cohort metrics."""
import numpy as np
import pandas as pd

from revision import graph as G
from revision import metrics as M
from revision.evaluate import evaluate_v3
from revision.units import units_from_bands


def test_cohort_decomposition_known_values():
    # unit 0: C1 nodes 0.1, 0.3 (w 1, 1) and a C2 node 0.5 (w 2); unit 1: C1 nodes 0.2, 0.2 (w 1, 3)
    units = np.array([0, 0, 0, 1, 1]); l = np.array([0.1, 0.3, 0.5, 0.2, 0.2]); w = np.array([1.0, 1, 2, 1, 3])
    c = np.array(["C1", "C1", "C2", "C1", "C1"])
    r = M.cohort_decomposition(units, l, w, c)
    # unit 0: pooled mean 0.35; C1 mean 0.2, C2 mean 0.5. Within unit-and-cohort SSE = 1*0.01 + 1*0.01 = 0.02;
    # between-cohort SSE = 2*(0.2-0.35)^2 + 2*(0.5-0.35)^2 = 0.09; unit 1 contributes nothing. W = 8.
    assert np.isclose(r["var_within_unit_within_cohort"], 0.02 / 8) and np.isclose(r["var_within_unit_between_cohort"], 0.09 / 8)
    assert np.isclose(r["share_between_cohort_of_within_unit"], 0.09 / 0.11)
    assert np.isclose(r["cs_C1_wMAE"], (0.1 + 0.1) / 6) and np.isclose(r["cs_C2_wRMSE"], 0.0) and np.isclose(r["cs_C2_W1"], 0.0)
    assert r["decomposition_rel_error"] < 1e-12


def test_decomposition_is_exact_and_cohort_means_never_worse():
    rng = np.random.default_rng(3); n = 400
    units = rng.integers(0, 40, n); l = rng.random(n); w = rng.random(n) + 0.1; c = np.where(rng.random(n) < .6, "C1", "C2")
    r = M.cohort_decomposition(units, l, w, c)
    assert r["decomposition_rel_error"] < 1e-12
    assert np.isclose(r["var_within_unit"], M.lcoe_reconstruction(units, l, w)["wRMSE"] ** 2)
    assert np.isclose(r["var_total"], r["var_between_units"] + r["var_within_unit_within_cohort"] + r["var_within_unit_between_cohort"])
    pooled = M.extended_unit_metrics(units, l, w, -15 + rng.random(n), 28 + rng.random(n), np.arange(n), c, c, np.ones(n))
    for k in ("C1", "C2"):                     # the cohort-specific mean minimises each cohort's weighted SSE within a unit
        assert r[f"cs_{k}_wRMSE"] <= pooled[f"unit_{k}_wRMSE"] + 1e-15


def test_single_cohort_units_have_no_between_cohort_component():
    units = np.array([0, 0, 1, 1]); l = np.array([0.1, 0.4, 0.2, 0.9]); w = np.ones(4); c = np.array(["C1", "C1", "C2", "C2"])
    r = M.cohort_decomposition(units, l, w, c)
    assert r["var_within_unit_between_cohort"] == 0.0 and np.isclose(r["var_within_unit_within_cohort"], r["var_within_unit"])


def test_cohort_unit_means_and_supply_curves():
    units = np.array([0, 0, 0, 1, 1]); l = np.array([0.1, 0.3, 0.5, 0.2, 0.2]); w = np.array([1.0, 1, 2, 1, 3])
    c = np.array(["C1", "C1", "C2", "C1", "C1"])
    t = M.cohort_unit_means(units, l, w, c).set_index(["unit", "cohort"])
    assert np.isclose(t.loc[(0, "C1"), "cohort_mean_lcoe"], 0.2) and np.isclose(t.loc[(0, "C2"), "pooled_mean_lcoe"], 0.35)
    cur = M.cohort_supply_curves(units, l, w, c)
    assert list(cur["C1"].unit) == [0, 1] and np.isclose(cur["C1"].cumulative_fe_population.iloc[-1], 6.0)
    assert list(cur["C2"].unit) == [0] and np.isclose(cur["C2"].cohort_mean_lcoe.iloc[0], 0.5)


def test_evaluate_v3_adds_unit_and_band_cohort_metrics():
    rng = np.random.default_rng(1); n = 40
    nodes = pd.DataFrame({"gep_id": np.arange(100, 100 + n), "lat_deg": -15 + rng.random(n), "lon_deg": 28 + rng.random(n),
                          "fe_lcoe_usd_per_kwh": rng.random(n), "fe_weight_people": rng.random(n) + 1,
                          "cohort": np.where(rng.random(n) < .5, "C1", "C2"), "fe_technology": np.where(rng.random(n) < .7, "Grid", "SA_PV"),
                          "fe_investment_usd_step_start": rng.random(n) * 100, "cf_lcoe_grid_usd_per_kwh": np.nan,
                          "cf_lcoe_sa_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_hydro_usd_per_kwh": np.nan})
    A = G.adjacency(G.union_knn(nodes, 4), nodes.gep_id.values)
    bands = (nodes.fe_lcoe_usd_per_kwh > .5).astype(int).to_numpy(); units = units_from_bands(bands, A)
    r = evaluate_v3(nodes, units, A, rng.normal(size=(n, 3)), ["a", "b", "c"], bands)
    for key in ("unit_var_within_unit_between_cohort", "unit_cs_C1_W1", "band_share_between_cohort_of_within_unit", "unit_W1"):
        assert key in r
    assert np.isclose(r["unit_var_within_unit"], r["unit_wRMSE"] ** 2)
