"""Slow end-to-end test (opt-in: ZVR_SLOW=1): a reduced but complete toy campaign (phase 1, budgets, phase 2, sentinel),
then the phase gate and the full post-run analysis."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import graph as G
from revision import runner as R

pytestmark = pytest.mark.skipif(os.environ.get("ZVR_SLOW") != "1", reason="slow end-to-end test; set ZVR_SLOW=1")
REPO = Path(__file__).resolve().parents[1]


def test_full_toy_campaign_and_analysis(tmp_path, monkeypatch):
    sizes = {k: 2 for k in R.STREAM_SIZES}
    monkeypatch.setattr(R, "STREAM_SIZES", sizes)
    monkeypatch.setattr(R.D, "S9_SENS_EPOCHS", 20); monkeypatch.setattr(R.D, "S9_CHECKPOINT_EPOCH", 10)
    monkeypatch.setattr(R.D, "S9_SENS_SEED_INDICES", (0, 1)); monkeypatch.setattr(R.D, "UTB_FIXED_BUDGETS", (10, 20))
    monkeypatch.setattr(R.D, "EXAMPLE_MIN_CLUSTERS", 2)
    rng = np.random.default_rng(5); n = 90
    nodes = pd.DataFrame({
        "gep_id": np.arange(500, 500 + n), "lat_deg": -15 + 0.3 * rng.random(n), "lon_deg": 28 + 0.3 * rng.random(n), "active": True,
        "cohort": np.where(rng.random(n) < .5, "C1", "C2"), "fe_step": 2025, "fe_technology": np.where(rng.random(n) < .6, "Grid", "SA_PV"),
        "pop2020_people": rng.integers(50, 5000, n).astype(float), "demand_tier_kwh_per_person_yr": np.where(rng.random(n) < .2, 610.8, 163.9),
        "pvout_kwh_kwp_day": 5 + 0.1 * rng.random(n), "pvout_area_weighted_kwh_kwp_day": 5 + 0.1 * rng.random(n),
        "ghi_annual_kwh_m2": 2000 + 50 * rng.random(n), "mv_dist_km_gep": 10 * rng.random(n), "fe_lcoe_usd_per_kwh": 0.1 + rng.random(n),
        "investment_per_fe_person_usd": 200 + 200 * rng.random(n), "fe_weight_people": 10 + 100 * rng.random(n),
        "fe_investment_usd_step_start": 1e4 * rng.random(n), "fe_investment_pv2020_usd": 1e4 * rng.random(n), "cf_lcoe_grid_usd_per_kwh": np.nan,
        "cf_lcoe_sa_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_pv_usd_per_kwh": np.nan, "cf_lcoe_mg_hydro_usd_per_kwh": np.nan})
    (tmp_path / "data").mkdir(); (tmp_path / "graph").mkdir()
    nodes.to_parquet(tmp_path / "data" / "fq2_nodes.parquet", index=False)
    for name, k, cap in (("primary_union8", 8, None), ("sens_union4", 4, None), ("sens_union16", 16, None), ("sens_union8_cap20km", 8, 20.0)):
        G.union_knn(nodes, k, cap).to_parquet(tmp_path / "graph" / f"{name}.parquet", index=False)
    monkeypatch.setenv("ZVR_OUT", str(tmp_path))
    ctx = R.Context(tmp_path, epochs=10, threads=1)
    new = lambda: R.Campaign(tmp_path / "matrix_runs" / "TOY", ctx, REPO, allow_dirty=True)
    camp, resumes = new(), []

    def run(j):                    # Windows may deny the final folder rename (antivirus handle): resume exactly as the CLI would
        nonlocal camp
        for _ in range(5):
            try:
                return camp.run_job(j)
            except PermissionError:
                resumes.append(j["job_id"]); camp = new()   # moves the complete .tmp_ folder to _aborted, then reruns
        raise RuntimeError("repeated rename failures")

    for j in R.phase1_jobs():
        assert run(j) == "done", j["job_id"]
    from revision.scripts import campaign_gate, analyse_campaign
    with pytest.raises(SystemExit):        # strict gate: the toy cannot match the production preflight hash or ten checkpoints
        campaign_gate.main(["TOY", "--phase", "1", "--campaign-commit", camp.code["commit"]])
    for j in R.phase2_jobs(camp.budgets()):
        assert run(j) == "done", j["job_id"]
    print("resumes after rename denial:", resumes)
    assert camp.sentinel()["identical"]
    with pytest.raises(SystemExit):
        campaign_gate.main(["TOY", "--phase", "all", "--campaign-commit", camp.code["commit"]])
    analyse_campaign.main("TOY", camp.code["commit"])
    res = sorted((tmp_path / "stage4_2" / "analysis").glob("TOY_results_*"))[0]
    cov = json.loads((res / "coverage.json").read_text())
    assert all(cov[f"T{i}"].startswith("produced") for i in range(1, 13)) and all(cov[f"F{i}"].startswith("data produced") for i in range(2, 10))
    t2 = pd.read_csv(res / "T2_matched_comparison.csv")
    assert set(t2.comparator_method) == {"redcap", "skater"} and t2.K.nunique() == 5 and (t2.n_seeds == 2).all()
    assert len(pd.read_csv(res / "T9_epochs_per_seed.csv")) == 2 and len(pd.read_csv(res / "F7_examples.csv")) == 4
