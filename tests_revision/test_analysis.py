"""Post-run analysis code on a toy campaign: read-only collection, re-verification, tamper detection and validation."""
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import graph as G
from revision import runner as R
from revision.analysis.collect import collect, verify_job
from revision.analysis.validate import validate

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def toy_campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(R.D, "S9_SENS_EPOCHS", 20); monkeypatch.setattr(R.D, "S9_CHECKPOINT_EPOCH", 10)
    rng = np.random.default_rng(5); n = 70
    nodes = pd.DataFrame({
        "gep_id": np.arange(500, 500 + n), "lat_deg": -15 + 0.3 * rng.random(n), "lon_deg": 28 + 0.3 * rng.random(n), "active": True,
        "cohort": np.where(rng.random(n) < .5, "C1", "C2"), "fe_technology": np.where(rng.random(n) < .6, "Grid", "SA_PV"),
        "pop2020_people": rng.integers(50, 5000, n).astype(float), "demand_tier_kwh_per_person_yr": np.where(rng.random(n) < .2, 610.8, 163.9),
        "pvout_kwh_kwp_day": 5 + 0.1 * rng.random(n), "pvout_area_weighted_kwh_kwp_day": 5 + 0.1 * rng.random(n),
        "ghi_annual_kwh_m2": 2000 + 50 * rng.random(n), "mv_dist_km_gep": 10 * rng.random(n), "fe_lcoe_usd_per_kwh": 0.1 + rng.random(n),
        "investment_per_fe_person_usd": 200 + 200 * rng.random(n), "fe_weight_people": 10 + 100 * rng.random(n),
        "fe_investment_usd_step_start": 1e4 * rng.random(n), "cf_lcoe_grid_usd_per_kwh": np.nan, "cf_lcoe_sa_pv_usd_per_kwh": np.nan,
        "cf_lcoe_mg_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_hydro_usd_per_kwh": np.nan})
    (tmp_path / "data").mkdir(); (tmp_path / "graph").mkdir()
    nodes.to_parquet(tmp_path / "data" / "fq2_nodes.parquet", index=False)
    for name, k, cap in (("primary_union8", 8, None), ("sens_union4", 4, None), ("sens_union16", 16, None), ("sens_union8_cap20km", 8, 20.0)):
        G.union_knn(nodes, k, cap).to_parquet(tmp_path / "graph" / f"{name}.parquet", index=False)
    camp = R.Campaign(tmp_path / "runs" / "T", R.Context(tmp_path, epochs=10, threads=1), REPO, allow_dirty=True)
    p1 = R.phase1_jobs()
    for j in [p1[0], next(j for j in p1 if j["method"] == "costbins_historical"), next(j for j in p1 if j["family"] == "neural_sens_epochs")]:
        assert camp.run_job(j) == "done"
    camp.run_job(R._job("btu", "no_such_method", "R6", "primary_union8"))
    return camp


def test_collect_and_validate_partial_campaign(toy_campaign):
    c = collect(toy_campaign.dir)
    assert len(c["jobs"]) == 3 and c["jobs"].verified.all() and len(c["failed_active"]) == 1
    assert set(c["metrics"].analysis) == {"own_graph", "fixed_label"} and "unit_var_within_unit_between_cohort" in c["metrics"]
    commit = c["campaign"]["state"]["code"]["commit"]
    res = {x["check"]: x["passed"] for x in validate(c, commit, "1")}
    assert not res["every expected job completed"] and not res["no unresolved failed job"]           # partial and failed: reported
    assert res["every completed job re-verifies (DONE, output hashes, no unrecorded files)"]
    assert res["every job's recorded specification equals the enumeration exactly (seeds, budgets, epochs)"]
    assert res["FE population conserved in every partition"] and res["cohort SSE decomposition exact (rel. error < 1e-12)"]
    assert res["metric rows per job (own graph: 25/5/1; fixed-label: 3 on the primary graph)"]


def test_tampering_is_detected(toy_campaign):
    d = next(p for p in (toy_campaign.dir / "jobs").iterdir() if p.name.startswith("btu__costbins"))
    assert verify_job(d) == []
    f = d / "metrics.parquet"; os.chmod(f, stat.S_IWRITE | stat.S_IREAD)
    with open(f, "ab") as h:
        h.write(b"x")
    (d / "stray.txt").write_text("x")
    probs = verify_job(d)
    assert any("hash mismatch metrics.parquet" in p for p in probs) and any("unrecorded" in p for p in probs)


def test_compare_keeps_label_for_deterministic_comparator():
    from revision.analysis.results import compare
    seeds = pd.DataFrame({"unit_wRMSE": [1.0, 2.0, 3.0]})
    for comp in (pd.DataFrame({"unit_wRMSE": [0.5]}), pd.DataFrame({"unit_wRMSE": [0.5, 4.0]})):
        (r,) = compare(seeds, comp, ["unit_wRMSE"], {"comparator_method": "redcap"})
        assert r["comparator_method"] == "redcap"
    assert r["comparator_median"] == 2.25 and compare(seeds, comp.iloc[:1], ["unit_wRMSE"], {"comparator_method": "x"})[0]["comparator"] == 0.5
