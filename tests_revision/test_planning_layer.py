import numpy as np
import pandas as pd

from revision import planning_layer as P


def toy():
    nodes = pd.DataFrame({"fe_technology": ["Grid"] * 4 + ["SA_PV"] + ["MG_PV_Hybrid"] * 2,
                          "fe_lcoe_usd_per_kwh": [0.2, 0.2, 0.2, 0.2, 0.31, 0.3, 0.3],
                          "cf_lcoe_grid_usd_per_kwh": [0.2, 0.2, 0.2, 0.2, np.nan, 0.35, np.nan],
                          "cf_lcoe_sa_pv_usd_per_kwh": [np.nan] * 7, "cf_lcoe_mg_pv_usd_per_kwh": [np.nan] * 5 + [0.3, 0.3],
                          "cf_lcoe_mg_hydro_usd_per_kwh": [np.nan] * 7})
    units = np.array([0, 0, 0, 0, 0, 1, 1]); w = np.array([10, 10, 10, 10, 5, 3, 3.0])
    return nodes, units, w


def test_shares_and_labels():
    nodes, units, w = toy()
    sh = P.unit_shares(units, nodes.fe_technology, w)
    assert np.isclose(sh.loc[0, "Grid"], 40 / 45) and sh.loc[0, "dominant"] == "Grid" and sh.loc[1, "dominant"] == "MG_PV_Hybrid"
    lab = P.planning_labels(sh)
    assert lab[0] == "grid_favourable" and lab[1] == "mini_grid_candidate"


def test_rule_order_matters():
    sh = pd.DataFrame({"Grid": [0.3], "SA_PV": [0.5], "MG_PV_Hybrid": [0.2], "MG_Hydro": [0.0]})
    assert P.planning_labels(sh, minigrid=0.2, order="gms")[0] == "mini_grid_candidate"
    assert P.planning_labels(sh, minigrid=0.2, order="gsm")[0] == "offgrid_solar_favourable"


def test_flags_and_missing_counterfactual():
    nodes, units, w = toy()
    sh = P.unit_shares(units, nodes.fe_technology, w)
    f = P.heterogeneity_flags(nodes, units, sh, min_clusters=2, dominance=0.6)
    assert f.flag.tolist() == [False] * 4 + [True, False, False]
    assert not f.counterfactual_available.iloc[4] and np.isnan(f.penalty_usd_per_kwh.iloc[4])     # missing, not 99
    g = P.flag_grid(nodes, units, w, sizes=(1, 10), dominances=(0.6,))
    assert g["n_flags"].tolist() == [1, 0]
