"""Production-data invariants for the F/Q2 dataset (requires ZVR_GEP_CSV and ZVR_OUT with a completed build)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import config as C
from revision import data_fq2 as D
from revision import graph as G
from revision import units as U

pytestmark = pytest.mark.skipif(not os.environ.get("ZVR_GEP_CSV") or not os.environ.get("ZVR_OUT"), reason="production data not configured")


@pytest.fixture(scope="module")
def data():
    d = Path(os.environ["ZVR_OUT"]) / "data"
    nodes = pd.read_parquet(d / "fq2_nodes.parquet")
    excl = pd.read_parquet(d / "fq2_exclusions.parquet")
    rec = json.loads((d / "fq2_reconciliation.json").read_text())
    src = D.load_gep(C.gep_csv()).set_index("id")
    return nodes, excl, rec, src.loc[nodes.gep_id].reset_index()


def test_cohort_step_selection(data):
    n, _, _, s = data
    for coh, yr in (("C1", "2025"), ("C2", "2030")):
        m = (n.cohort == coh).to_numpy()
        for col, stem in D.STEP_QUANTITIES.items():
            assert np.allclose(n[col][m], s[stem + yr][m]), (coh, col)
        assert (n.fe_technology[m].values == s["MinimumOverall" + yr][m].str.replace(yr, "").values).all()
    m1 = (n.cohort == "C1").to_numpy()
    for col, stem in D.STEP_QUANTITIES.items():                     # C1 must never carry 2030-step values where steps differ
        differs = m1 & ~np.isclose(s[stem + "2030"], s[stem + "2025"])
        assert not np.isclose(n[col][differs], s[stem + "2030"][differs]).any(), col


def test_identities_and_lcoe(data):
    n, _, _, _ = data
    a = n[n.active]
    assert np.allclose(a.fe_new_connections_people, a.fe_population_people)
    assert not (a.fe_lcoe_usd_per_kwh == 0.024).any() and (a.fe_lcoe_usd_per_kwh < C.LCOE_SENTINEL).all()
    assert np.isclose(a.fe_investment_pv2020_usd, np.where(a.fe_step == 2025, a.fe_investment_usd_step_start,
                                                          a.fe_investment_usd_step_start / 1.08 ** 5)).all()


def test_c0_context(data):
    n, _, _, _ = data
    c0 = n[n.cohort == "C0"]
    q2 = list(D.STEP_QUANTITIES) + ["fe_investment_pv2020_usd", "investment_per_fe_person_usd", "demand_tier_kwh_per_person_yr"]
    assert c0[q2].isna().all().all() and (c0.fe_weight_people == 0).all() and (~c0.active).all()
    assert c0[["pop2020_people", "ghi_annual_kwh_m2", "mv_dist_km_gep", "pvout_kwh_kwp_day", "lat_deg", "lon_deg"]].notna().all().all()


def test_conservation_traceability_exclusions(data):
    n, excl, rec, _ = data
    assert n.gep_id.is_unique and set(n.gep_id).isdisjoint(set(excl.gep_id))
    assert len(n) + len(excl) == rec["source_records"]
    assert np.isclose(rec["fe_population_universe"], rec["fe_population_universe_from_source_rows"])
    assert np.isclose(rec["fe_population_universe"] + rec["fe_population_excluded"], rec["fe_population_national"])
    assert (excl.reason.str.len() > 0).all()


def test_sentinel_missing_and_dictionary(data):
    n, _, _, _ = data
    cf = [c for c in n.columns if c.startswith("cf_lcoe_")]
    assert not (n[cf] >= C.LCOE_SENTINEL).any().any()
    a = n[n.active]
    assert a.loc[a.fe_technology == "Grid", "cf_lcoe_grid_usd_per_kwh"].notna().all()
    documented = set()
    for row in D.DICTIONARY:
        for part in row[0].replace(" ", "").split(","):
            documented |= {part.replace("<tech>", t) for t in D.COUNTERFACTUAL}
    assert set(n.columns) <= documented, set(n.columns) - documented


def test_primary_graph_and_units(data):
    n, _, _, _ = data
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = G.union_knn(a, C.K_NEIGHBOURS)
    rep = G.validate(e, a.gep_id.values)
    assert rep["self_loops"] == rep["duplicate_edges"] == rep["unordered_pairs"] == rep["isolates"] == 0
    assert rep["components"] == 7
    A = G.adjacency(e, a.gep_id.values)
    u = U.units_from_bands(pd.factorize(a.fe_technology)[0], A)
    v = U.validate_units(u, A, pd.factorize(a.fe_technology)[0])
    assert not v["disconnected_units"] and not v["band_mixed_units"]


# ---- source-consistency (P0) assertions ----
@pytest.fixture(scope="module")
def source():
    from revision.source_checks import TECHS
    cols = list(dict.fromkeys(D.GEP_COLUMNS + ["Pop", "FinalElecCode2020"] + [f"{c}{s}" for s in ("2025", "2030") for c in (
        "MinimumOverallCode", "InvestmentCapita", "NewCapacity")] + [f"{t}{s}" for s in ("2025", "2030") for t in TECHS]))
    g = pd.read_csv(C.gep_csv(), usecols=cols, low_memory=False)
    g["cohort"] = np.select([g.ElecStart == 1, g.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")
    return g


def test_population_counts_and_coverage_limits(data, source):
    n, _, rec, _ = data
    assert n.active.sum() == 20_055 and len(n) == 21_871
    assert n.cohort.value_counts().to_dict() == {"C1": 11_501, "C2": 8_554, "C0": 1_816}
    assert rec["universe_by_cohort"] == {"C1": 11_501, "C2": 8_554, "C0": 1_816}
    saved = pd.read_csv(Path(os.environ["ZVR_OUT"]) / "data" / "fq2_coverage.csv", index_col=0)
    recomputed = D.coverage_table(source, n)
    assert np.allclose(saved[recomputed.columns].to_numpy(float), recomputed.to_numpy(float))
    share = recomputed.F_share_of_national_fe_population.round(3).to_dict()
    assert share["All"] == 0.410 and share["SA_PV"] == 0.045 and share["Grid"] == 0.815 and share["MG_PV_Hybrid"] == 0.669


def test_technology_cost_investment_consistency_in_F(data, source):
    from revision.source_checks import step_checks
    n, _, _, _ = data
    act = set(n.gep_id[n.active])
    for coh, y in (("C1", 2025), ("C2", 2030)):
        g = source[(source.cohort == coh) & source.id.isin(act)]
        r = step_checks(g, y, "F_active", [])
        assert r["rows"] == (11_501 if coh == "C1" else 8_554)
        assert not any(r["violations"].values()), {k: v for k, v in r["violations"].items() if v}
    nn = n.set_index("gep_id")
    for coh, y in (("C1", "2025"), ("C2", "2030")):            # node technology/code equal the source step fields
        g = source[(source.cohort == coh) & source.id.isin(act)].set_index("id")
        assert (nn.loc[g.index, "fe_technology"] == g[f"MinimumOverall{y}"].str.replace(y, "")).all()
        assert (nn.loc[g.index, "fe_tech_code"] == g[f"FinalElecCode{y}"]).all()
