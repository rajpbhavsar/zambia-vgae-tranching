"""Validation checks on a collected campaign (read-only). Each check returns a dict: name, passed, detail."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision import runner as R
from revision.analysis.collect import native_counts

OWN_ROWS = {"neural": 25, "neural_sens_epochs": 25, "btu": 5, "bound": 1, "utb": 1}
PREFLIGHT_SHA = "d08b160a0c624396642eb3460c8670902b20fd18f5d71b849aa3812ce7ffd5cb"


def _chk(name, passed, detail=""):
    return {"check": name, "passed": bool(passed), "detail": detail}


def _array_sha(p: Path) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.load(p)).tobytes()).hexdigest()


def validate(c: dict, campaign_commit: str, phase: str, s41_convergence_dir: Path | None = None) -> list[dict]:
    """Phase: '1' (gate before phase 2) or 'all' (after phase 2 and the sentinel)."""
    out, jobs, met = [], c["jobs"], c["metrics"]
    st = c["campaign"]["state"]["code"]
    out.append(_chk("campaign locked to the approved clean commit", st["commit"] == campaign_commit and st["uncommitted"] == "", st["commit"][:7]))
    expected = R.phase1_jobs()
    if phase == "all":
        expected += R.phase2_jobs(c["budgets"]["budgets"])
    exp_ids = {j["job_id"]: j for j in expected}
    have = set(jobs.job_id) if len(jobs) else set()
    out.append(_chk("every expected job completed", set(exp_ids) <= have, f"{len(have & set(exp_ids))}/{len(exp_ids)}; missing {sorted(set(exp_ids) - have)[:5]}"))
    out.append(_chk("no unexpected job folders", have <= set(exp_ids), str(sorted(have - set(exp_ids))[:5])))
    out.append(_chk("every completed job re-verifies (DONE, output hashes, no unrecorded files)", jobs.verified.all(),
                    str(jobs.loc[~jobs.verified, ["job_id", "problems"]].values.tolist()[:5])))
    out.append(_chk("no unresolved failed job", not c["failed_active"], str([f["file"] for f in c["failed_active"]])))
    out.append(_chk("no interrupted temporary folder left", not c["tmp_leftovers"], str(c["tmp_leftovers"])))
    out.append(_chk("every job ran at the campaign commit", (jobs.commit == campaign_commit).all(), str(list(jobs.commit.unique())[:3])))
    spec_bad = [r.job_id for r in jobs.itertuples() if r.job_id in exp_ids and r.spec_json != json.dumps(exp_ids[r.job_id], sort_keys=True)]
    out.append(_chk("every job's recorded specification equals the enumeration exactly (seeds, budgets, epochs)", not spec_bad, str(spec_bad[:5])))
    own = met[met.analysis == "own_graph"].groupby("job_id").size()
    fixed = met[met.analysis == "fixed_label"].groupby("job_id").size()
    bad_rows = [j for j in jobs.itertuples() if own.get(j.job_id, 0) != OWN_ROWS[j.family] or
                fixed.get(j.job_id, 0) != (3 if j.graph == R.PRIMARY else 0)]
    out.append(_chk("metric rows per job (own graph: 25/5/1; fixed-label: 3 on the primary graph)", not bad_rows, str([j.job_id for j in bad_rows][:5])))
    out.append(_chk("FE population conserved in every partition", (met.unit_conservation_fe_pop_abs_diff.abs() < 1e-6).all(),
                    f"max {met.unit_conservation_fe_pop_abs_diff.abs().max():.2e}"))
    dec = pd.concat([met.unit_decomposition_rel_error, met.band_decomposition_rel_error.dropna()])
    out.append(_chk("cohort SSE decomposition exact (rel. error < 1e-12)", (dec < 1e-12).all(), f"max {dec.max():.2e}"))
    core = ["units", "unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"]
    out.append(_chk("no missing core metric", met[core].notna().all().all(), str(met[core].isna().sum().to_dict())))
    utb = met[(met.family == "utb") & (met.analysis == "own_graph")]
    out.append(_chk("REDCAP/SKATER unit counts equal their budgets exactly", (utb.units == utb.budget).all() if len(utb) else phase == "1"))
    if c["budgets"] is not None or phase == "1":
        try:
            derived = R.derive_budgets(native_counts(met))
        except KeyError as e:                              # a configuration has no completed run yet
            derived = None
            out.append(_chk("phase-2 budgets derivable from phase 1", False, f"no completed run for {e}"))
        if derived is None:
            pass
        elif c["budgets"] is None:
            out.append(_chk("phase-2 budgets derivable from phase 1 (budgets.json not yet written)", True, json.dumps(derived)))
        else:
            out.append(_chk("budgets.json equals budgets re-derived from the metrics", json.loads(json.dumps(derived)) == c["budgets"]["budgets"]))
    j0 = jobs[(jobs.family == "neural") & (jobs.seed_stream == "vgae_R6") & (jobs.seed_index == 0)]
    out.append(_chk("main VGAE R6 seed 0 embedding equals the preflight embedding (d08b160a)", len(j0) == 1 and j0.embedding_sha256.iat[0] == PREFLIGHT_SHA))
    s9 = jobs[jobs.family == "neural_sens_epochs"].set_index("seed_index"); main = jobs[(jobs.family == "neural") & (jobs.seed_stream == "vgae_R6")].set_index("seed_index")
    m_ok = [i for i in s9.index if i in main.index and s9.checkpoint_sha256[i] == main.embedding_sha256[i]]
    out.append(_chk("300-epoch runs: epoch-150 checkpoints equal the main embeddings", len(m_ok) == len(s9) == 10, f"{len(m_ok)}/{len(s9)}"))
    if s41_convergence_dir is not None and Path(s41_convergence_dir).exists():
        ok = [i for i in (0, 1, 2) if i in s9.index and s9.embedding_sha256[i] == _array_sha(s41_convergence_dir / f"seed{i}_300" / "mu_epoch0300.npy")]
        out.append(_chk("300-epoch seeds 0-2 equal the stage-4.1 convergence runs (separate session, b2ba512)", len(ok) == 3, f"{ok}"))
    if phase == "all":
        s = c["sentinel"] or {}
        out.append(_chk("sentinel: retrained seed-0 embedding and all ten matched checkpoints identical", s.get("identical") is True
                        and len(s.get("matched_checkpoints", [])) == 10, json.dumps({k: s.get(k) for k in ("identical", "checked_utc")})))
    return out
