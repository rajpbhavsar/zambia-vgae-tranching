"""The audit's independent implementations agree with the campaign's metric code on random partitions."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

from revision import metrics as M
from revision import planning_layer as P
from revision.analysis import independent as I
from revision.units import units_from_bands


@pytest.fixture()
def toy():
    rng = np.random.default_rng(11); n = 400
    nodes = pd.DataFrame({"fe_lcoe_usd_per_kwh": rng.gamma(2, .07, n), "fe_weight_people": rng.pareto(1.5, n) * 50 + 1,
                          "lat_deg": -15 + rng.random(n), "lon_deg": 28 + rng.random(n), "cohort": rng.choice(["C1", "C2"], n),
                          "fe_technology": rng.choice(list(I.TECHS), n, p=[.5, .3, .19, .01]), "gep_id": np.arange(n)})
    for t, col in I.CF.items():
        nodes[col] = np.where(rng.random(n) < .3, rng.gamma(2, .1, n), np.nan)
    ei, ej = rng.integers(0, n, 1500), rng.integers(0, n, 1500)
    keep = ei != ej
    return nodes, ei[keep], ej[keep], rng.integers(0, 6, n)


def test_units_match_campaign(toy):
    nodes, ei, ej, bands = toy
    A = sparse.coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(len(nodes),) * 2).tocsr(); A = ((A + A.T) > 0).astype(float)
    assert (I.canonical(I.units_from_labels(bands, ei, ej)) == I.canonical(units_from_bands(bands, A))).all()


def test_metrics_match_campaign(toy):
    nodes, ei, ej, bands = toy
    u = I.units_from_labels(bands, ei, ej); l, w = nodes.fe_lcoe_usd_per_kwh.to_numpy(), nodes.fe_weight_people.to_numpy()
    mine = I.evaluate(u, nodes, nodes.lat_deg.mean(), bands)
    ref = M.lcoe_reconstruction(u, l, w)
    assert mine["unit_wRMSE"] == pytest.approx(ref["wRMSE"], rel=1e-12) and mine["unit_R2_between"] == pytest.approx(ref["R2_between"], rel=1e-12)
    assert mine["unit_W1"] == pytest.approx(M.wasserstein1_supply(u, l, w), rel=1e-10)
    ext = M.unit_extent(u, nodes.lat_deg, nodes.lon_deg)
    assert mine["unit_extent_km_median"] == pytest.approx(float(ext.median()), rel=1e-12)
    dec = M.cohort_decomposition(u, l, w, nodes.cohort.to_numpy())
    for k in ("var_between_units", "var_within_unit_between_cohort", "share_between_cohort_of_within_unit", "cs_C1_wRMSE", "cs_C2_W1"):
        assert mine[f"unit_{k}"] == pytest.approx(dec[k], rel=1e-10)
    sh = P.unit_shares(u, nodes.fe_technology, w)
    f = P.heterogeneity_flags(nodes, u, sh, min_clusters=3, dominance=.4)
    g = I.flags_of(u, nodes, I.shares(u, nodes), min_clusters=3, dominance=.4)
    assert (f.flag.to_numpy() == g.flag.to_numpy()).all() and (f.counterfactual_available.to_numpy() == g.cf_available.to_numpy()).all()


def test_ari_and_identity(toy):
    nodes, ei, ej, bands = toy
    rng = np.random.default_rng(3); a, b = rng.integers(0, 9, 500), rng.integers(0, 5, 500)
    assert I.ari(a, b) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12) and I.ari(a, a) == 1.0
    u = I.units_from_labels(bands, ei, ej); r = I.evaluate(u, nodes, nodes.lat_deg.mean())
    assert r["unit_R2_between"] == pytest.approx(1 - r["unit_wRMSE"] ** 2 / r["unit_var_total"], rel=1e-12)   # R2 is a function of wRMSE
    assert r["unit_W1"] <= r["unit_wMAE"] + 1e-15 <= r["unit_wRMSE"] + 2e-15
