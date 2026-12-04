"""Fast unit tests for revision/ (toy inputs with known answers). Run: python -m pytest -q tests_revision"""
import numpy as np
import pandas as pd
import pytest

from revision import graph as G
from revision import metrics as M
from revision import units as U
from revision.methods import nonspatial as NS
from revision.methods.regionalisation import allocate_budget
from revision.methods.smoothing import normalised_adjacency


def toy_nodes(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"gep_id": rng.permutation(np.arange(1000, 1000 + n)), "lat_deg": -15 + rng.random(n), "lon_deg": 28 + rng.random(n)})


# ---------------- graph
def test_union_knn_is_row_order_invariant_and_clean():
    nodes = toy_nodes()
    e1 = G.union_knn(nodes, 4)
    e2 = G.union_knn(nodes.sample(frac=1, random_state=3), 4)
    pd.testing.assert_frame_equal(e1, e2)
    assert (e1.gep_a < e1.gep_b).all() and not e1.duplicated(["gep_a", "gep_b"]).any()
    assert G.validate(e1, np.sort(nodes.gep_id.values))["self_loops"] == 0


def test_haversine_matches_balltree_distances():
    nodes = toy_nodes()
    e = G.union_knn(nodes, 3)
    n = nodes.set_index("gep_id")
    d = G.haversine_km(n.lat_deg[e.gep_a].values, n.lon_deg[e.gep_a].values, n.lat_deg[e.gep_b].values, n.lon_deg[e.gep_b].values)
    assert np.allclose(d, e.length_km)
    assert np.isclose(G.haversine_km(0, 0, 0, 1), 2 * np.pi * 6371.0 / 360)          # 1 degree of longitude at the equator


def test_edge_cap_removes_only_long_edges():
    nodes = toy_nodes()
    full, capped = G.union_knn(nodes, 6), G.union_knn(nodes, 6, cap_km=20.0)
    assert (capped.length_km <= 20.0).all()
    assert len(full[full.length_km <= 20.0]) == len(capped)


# ---------------- units
def test_units_are_components_within_bands():
    # path 0-1-2-3, bands [0,0,1,0] -> units {0,1}, {2}, {3}
    e = pd.DataFrame({"gep_a": [0, 1, 2], "gep_b": [1, 2, 3], "length_km": 1.0})
    A = G.adjacency(e, np.arange(4))
    u = U.units_from_bands(np.array([0, 0, 1, 0]), A)
    assert u[0] == u[1] and len({u[0], u[2], u[3]}) == 3
    assert U.validate_units(u, A, np.array([0, 0, 1, 0])) == {"units": 3, "disconnected_units": [], "band_mixed_units": []}


def test_validate_units_detects_disconnected_unit():
    e = pd.DataFrame({"gep_a": [0, 1], "gep_b": [1, 2], "length_km": 1.0})
    A = G.adjacency(e, np.arange(4))
    assert U.validate_units(np.array([0, 0, 1, 0]), A)["disconnected_units"] == [0]


# ---------------- regionalisation budget
@pytest.mark.parametrize("sizes,total", [([19924, 82, 9, 9, 15, 6, 10], 1030), ([100, 1], 2), ([5, 5, 5], 15), ([50, 30, 20], 7)])
def test_allocate_budget_exact_and_bounded(sizes, total):
    u = allocate_budget(np.array(sizes), total)
    assert u.sum() == total and (u >= 1).all() and (u <= np.array(sizes)).all()
    assert (allocate_budget(np.array(sizes), total) == u).all()                           # deterministic


def test_allocate_budget_rejects_infeasible():
    with pytest.raises(ValueError):
        allocate_budget(np.array([10, 10, 10]), 2)


# ---------------- cost bins
def test_tie_aware_bins_never_split_ties():
    lcoe = np.array([0.1] * 5 + [0.2] * 3 + [0.3] * 2)
    b = NS.costbins_tie_aware(lcoe, np.ones(10), 4)
    for v in np.unique(lcoe):
        assert len(np.unique(b[lcoe == v])) == 1


def test_historical_bins_are_equal_count():
    b = NS.costbins_historical(np.r_[np.zeros(8), np.arange(8)], 4)
    assert np.bincount(b).tolist() == [4, 4, 4, 4]


# ---------------- metrics
def test_lcoe_reconstruction_known_values():
    g = np.array([0, 0, 1, 1]); l = np.array([1.0, 3.0, 5.0, 5.0]); w = np.ones(4)
    r = M.lcoe_reconstruction(g, l, w)
    assert np.isclose(r["wRMSE"], np.sqrt(0.5)) and np.isclose(r["wMAE"], 0.5)
    assert np.isclose(r["R2_between"], 1 - 0.5 / np.var(l))
    assert np.isclose(M.lcoe_reconstruction(np.arange(4), l, w)["R2_between"], 1.0)


def test_w1_zero_for_identity_partition_and_matches_mae_for_ordered_groups():
    l = np.array([1.0, 2.0, 3.0, 4.0]); w = np.array([1.0, 2.0, 1.0, 1.0])
    assert np.isclose(M.wasserstein1_supply(np.arange(4), l, w), 0.0)
    g = np.array([0, 0, 1, 1])                                                          # groups contiguous in LCOE order
    assert np.isclose(M.wasserstein1_supply(g, l, w), M.lcoe_reconstruction(g, l, w)["wMAE"])


def test_decision_check_exact_for_singletons():
    l = np.array([0.05, 0.15, 0.25, 0.35]); w = np.ones(4)
    r = M.decision_check(np.arange(4), l, w)
    assert all(np.isclose(v, 0) for k, v in r.items() if k.startswith("abs_error"))


def test_eta_squared_bounds():
    X = np.c_[np.r_[np.zeros(5), np.ones(5)], np.arange(10.0)]
    r = M.eta_squared(np.r_[np.zeros(5), np.ones(5)], X, ["a", "b"])
    assert np.isclose(r["eta2_a"], 1.0) and 0 < r["eta2_b"] < 1


def test_unit_extent_and_planning_scale():
    ext = M.unit_extent(np.array([0, 0, 1]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0]))
    assert ext.loc[1] == 0 and ext.loc[0] > 100
    p = M.planning_scale(np.array([0, 0, 1]), np.array([1.0, 1.0, 2.0]), min_clusters=(2,))
    assert p["units"] == 2 and p["singletons"] == 1 and np.isclose(p["fe_pop_share_in_units_ge2"], 0.5)


def test_medoid_and_band_contiguity():
    parts = [np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])]
    i, Mx = M.medoid_realisation(parts)
    assert i in (0, 1) and np.isclose(Mx[0, 1], 1.0)
    e = pd.DataFrame({"gep_a": [0, 2], "gep_b": [1, 3], "length_km": 1.0})
    A = G.adjacency(e, np.arange(4))
    assert M.band_contiguity(np.array([0, 0, 0, 0]), A)["band_mean_components"] == 2


def test_normalised_adjacency_row_scaling():
    e = pd.DataFrame({"gep_a": [0], "gep_b": [1], "length_km": 1.0})
    Ah = normalised_adjacency(G.adjacency(e, np.arange(3))).toarray()
    assert np.allclose(Ah, Ah.T) and np.isclose(Ah[2, 2], 1.0) and np.isclose(Ah[0, 1], 0.5)
