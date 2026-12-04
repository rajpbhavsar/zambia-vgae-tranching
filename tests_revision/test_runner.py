"""Batch-runner tests on a toy data root (ZVR_OUT layout): enumeration, budget derivation, write-once job folders,
skip-if-complete, failure handling without implicit retries, campaign locking and the determinism sentinel."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import graph as G
from revision import runner as R

REPO = Path(__file__).resolve().parents[1]


def test_phase1_enumeration():
    jobs = R.phase1_jobs()
    df = pd.DataFrame(jobs)
    assert df.job_id.is_unique and len(df) == 277                          # 222 (amendment 01) + 45 (S16) + 10 (S9)
    assert (df.family == "neural").sum() == 140 and (df.method == "kmeans").sum() == 35
    assert (df.method.str.startswith("smoothing")).sum() == 80 and (df.method.str.startswith("costbins")).sum() == 2 and (df.family == "bound").sum() == 10
    sm = df[df.method.str.startswith("smoothing") & (df.graph != "primary_union8")]
    assert len(sm) == 45 and set(sm.graph) == {"sens_union4", "sens_union16", "sens_union8_cap20km"} and set(sm.features) == {"R6"}
    s9 = df[df.family == "neural_sens_epochs"]
    assert len(s9) == 10 and (s9.epochs == 300).all() and (s9.checkpoint_epoch == 150).all() and list(s9.seed_index) == list(range(10))
    assert list(s9.seed) == list(df[(df.family == "neural") & (df.seed_stream == "vgae_R6")].seed[:10])
    assert jobs[0]["seed_stream"] == "vgae_R6" and jobs[0]["seed_index"] == 0 and jobs[0]["seed"] == 308628688


def _native(vgae_r6_counts=(300, 400, 500, 700, 900)):
    rows = []
    for K, u in zip((4, 6, 8, 12, 16), vgae_r6_counts):
        rows += [{"family": "neural", "method": "vgae", "features": "R6", "graph": "primary_union8", "K": K, "units": u + d} for d in (-1, 0, 1)]
    for fam, m, f in [("neural", "vgae", "R5"), ("neural", "vgae", "X4"), ("neural", "vgae_topology", "none"), ("neural", "gae", "R6"),
                      ("btu", "kmeans", "R6"), ("btu", "kmeans", "R5"), ("btu", "kmeans", "X4"), ("btu", "costbins_historical", "fe_lcoe"),
                      ("btu", "costbins_tie_aware", "fe_lcoe"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6")]:
        rows.append({"family": fam, "method": m, "features": f, "graph": "primary_union8", "K": 8, "units": 500})   # coincides with VGAE R6 K8
    for f in ("R6|tier=exclude", "R6|tier=zscore", "R6|solar=ghi", "R6|solar=none"):
        rows += [{"family": "neural", "method": "vgae", "features": f, "graph": "primary_union8", "K": 8, "units": 600}]
    for g in ("sens_union4", "sens_union16", "sens_union8_cap20km"):
        rows += [{"family": "neural", "method": "vgae", "features": "R6", "graph": g, "K": 8, "units": 550}]
    rows += [{"family": "neural_sens_epochs", "method": "vgae", "features": "R6", "graph": "primary_union8", "K": 8, "units": u} for u in (519, 520, 521)]
    return pd.DataFrame(rows)


def test_budget_derivation_and_phase2():
    b = R.derive_budgets(_native())
    assert [b["R6_primary"][f"vgae_R6_K{K}"] for K in (4, 6, 8, 12, 16)] == [300, 400, 500, 700, 900]
    assert b["R6_primary"]["fixed_500"] == 500 and b["features_primary"]["R5"] == 500 and b["R6_graphs"]["sens_union4"] == 550
    p2 = R.phase2_jobs(b)
    primary = [j for j in p2 if j["method"] == "redcap" and j["features"] == "R6" and j["graph"] == "primary_union8"]
    assert sorted(j["budget"] for j in primary) == [300, 400, 500, 520, 700, 900, 1000, 2000, 4000]   # coinciding counts run once
    j500 = next(j for j in primary if j["budget"] == 500)
    assert "vgae_R6_K8" in j500["budget_sources"] and "fixed_500" in j500["budget_sources"]
    assert len(p2) == 2 * (9 + 6 + 3) and pd.Series([j["job_id"] for j in p2]).is_unique
    with pytest.raises(KeyError):
        R.derive_budgets(_native().query("features != 'X4'"))


@pytest.fixture()
def toy_root(tmp_path):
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
    return tmp_path


def _camp(root):
    return R.Campaign(root / "runs" / "T1", R.Context(root, epochs=10, threads=1), REPO, allow_dirty=True)


def test_campaign_jobs_write_once_resume_and_sentinel(toy_root, monkeypatch):
    monkeypatch.setattr(R.D, "S9_SENS_EPOCHS", 20); monkeypatch.setattr(R.D, "S9_CHECKPOINT_EPOCH", 10)   # toy lengths
    camp = _camp(toy_root)
    p1 = R.phase1_jobs()
    jobs = [p1[0], next(j for j in p1 if j["method"] == "costbins_tie_aware"), next(j for j in p1 if j["method"] == "kmeans"),
            R._job("utb", "redcap", "R6", "primary_union8", budget=12), next(j for j in p1 if j["family"] == "neural_sens_epochs")]
    sens_graph_smoothing = next(j for j in p1 if j["method"] == "smoothing_h1" and j["graph"] == "sens_union4")
    assert camp.run_job(sens_graph_smoothing) == "done"
    assert set(pd.read_parquet(camp.jobs_dir / sens_graph_smoothing["job_id"] / "metrics.parquet").analysis) == {"own_graph"}
    for j in jobs:
        assert camp.run_job(j) == "done"
        d = camp.jobs_dir / j["job_id"]
        rec = json.loads((d / "record.json").read_text())
        assert (d / "DONE").exists() and not os.access(d / "metrics.parquet", os.W_OK)
        assert set(rec["outputs"]) >= {"metrics.parquet", "partitions.parquet", "spec.json"} and rec["spec"] == j
        assert rec["rss_peak_during_job_mb"] >= rec["rss_start_mb"] > 0             # per-job memory
        m = pd.read_parquet(d / "metrics.parquet")
        assert set(m.analysis) == {"own_graph", "fixed_label"} and (m[m.analysis == "fixed_label"].eval_graph.nunique() == 3)
    utb = pd.read_parquet(camp.jobs_dir / jobs[3]["job_id"] / "metrics.parquet")
    assert (utb[utb.analysis == "own_graph"].units == 12).all()
    mtime = (camp.jobs_dir / jobs[0]["job_id"] / "record.json").stat().st_mtime
    camp2 = _camp(toy_root)                                           # resume: same state, completed jobs skipped
    assert camp2.run_job(jobs[0]) == "done" and (camp2.jobs_dir / jobs[0]["job_id"] / "record.json").stat().st_mtime == mtime
    s = camp2.sentinel()
    assert s["identical"] and len(s["matched_checkpoints"]) == 1 and s["matched_checkpoints"][0]["identical"]   # S9 checkpoint = main embedding
    rec9 = json.loads((camp2.jobs_dir / jobs[4]["job_id"] / "record.json").read_text())
    assert rec9["training"]["epochs"] == 20 and "unit_var_within_unit_between_cohort" in pd.read_parquet(camp2.jobs_dir / jobs[4]["job_id"] / "metrics.parquet")


def test_failures_are_not_retried_implicitly(toy_root):
    camp = _camp(toy_root)
    bad = R._job("btu", "no_such_method", "R6", "primary_union8")
    assert camp.run_job(bad) == "failed"
    assert not (camp.jobs_dir / bad["job_id"]).exists() and any((camp.jobs_dir / "_aborted").iterdir())
    assert camp.run_job(bad) == "failed" and len(list((camp.jobs_dir / "_failed").glob("*.json"))) == 1
    assert camp.run_job(bad, rerun_failed=True) == "failed"
    assert len(list((camp.jobs_dir / "_failed").glob("*.superseded_*.json"))) == 1


def test_campaign_locks_inputs_and_preserves_interrupted_jobs(toy_root):
    camp = _camp(toy_root)
    (camp.jobs_dir / ".tmp_interrupted_job").mkdir()
    camp = _camp(toy_root)
    assert not (camp.jobs_dir / ".tmp_interrupted_job").exists() and any(p.name.startswith("interrupted_job") for p in (camp.jobs_dir / "_aborted").iterdir())
    e = pd.read_parquet(toy_root / "graph" / "sens_union4.parquet")
    e.iloc[:-1].to_parquet(toy_root / "graph" / "sens_union4.parquet", index=False)
    with pytest.raises(RuntimeError, match="inputs differs"):
        _camp(toy_root)
    if R.code_state(REPO)["uncommitted"]:                           # refusal path is testable only on a dirty tree
        with pytest.raises(RuntimeError, match="uncommitted"):
            R.Campaign(toy_root / "runs" / "T2", R.Context(toy_root, epochs=2, threads=1), REPO)
