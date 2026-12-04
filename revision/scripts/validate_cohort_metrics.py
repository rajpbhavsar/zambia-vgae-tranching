"""Amendment 02 §1 validation: the S15 cohort metrics on the saved preflight partitions (single technical executions,
already seen; not results). Checks the exact SSE identity, agreement of the within-unit variance with the reference
evaluate()'s unit wRMSE, that cohort-specific means are never worse than the pooled mean, and evaluate_v3's cost.
Output: ZVR_OUT/stage4_2/cohort_metric_validation.json"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from revision import config as C
from revision import metrics as M
from revision.evaluate import evaluate_v3
from revision.runner import Context


def main():
    out = C.output_dir() / "stage4_2"; out.mkdir(parents=True, exist_ok=False)
    ctx = Context(C.output_dir())
    a = ctx.nodes; l, w, c = a.fe_lcoe_usd_per_kwh.to_numpy(), a.fe_weight_people.to_numpy(), a.cohort.to_numpy()
    pf = C.output_dir() / "preflight"
    parts = {"vgae_R6_seed0": pd.read_parquet(pf / "neural" / "vgae_R6_seed0_partition.parquet"),
             "redcap": pd.read_parquet(pf / "regionalisation" / "redcap_partition.parquet"),
             "skater": pd.read_parquet(pf / "regionalisation" / "skater_partition.parquet")}
    frozen = {"vgae_R6_seed0": json.loads((pf / "neural" / "preflight_neural.json").read_text())["metrics_seed0_kmeans0"]}
    rf = json.loads((pf / "regionalisation" / "preflight_regionalisation.json").read_text())
    frozen |= {m: rf[m]["metrics"] for m in ("redcap", "skater")}
    res = {"note": "single technical executions already seen (PREFLIGHT_REPORT); validation of code, not results"}
    for name, p in parts.items():
        assert (p.gep_id.values == a.gep_id.values).all()
        d = M.cohort_decomposition(p.unit.values, l, w, c)
        pooled = M.extended_unit_metrics(p.unit.values, l, w, a.lat_deg, a.lon_deg, a.gep_id, c, a.fe_technology, a.fe_investment_usd_step_start)
        t = time.perf_counter()
        v3 = evaluate_v3(a, p.unit.values, ctx.A["primary_union8"], ctx.X_eval, ctx.eval_names, p.band.values if "band" in p else None)
        res[name] = {"decomposition": d, "evaluate_v3_seconds": time.perf_counter() - t,
                     "checks": {"identity_rel_error_lt_1e-12": d["decomposition_rel_error"] < 1e-12,
                                "var_within_unit_equals_frozen_wRMSE_sq": bool(np.isclose(d["var_within_unit"], frozen[name]["unit_wRMSE"] ** 2, rtol=1e-10)),
                                "cohort_specific_never_worse": all(d[f"cs_{k}_wRMSE"] <= pooled[f"unit_{k}_wRMSE"] + 1e-15 for k in M.COHORTS),
                                "evaluate_v3_matches": bool(np.isclose(v3["unit_var_within_unit"], d["var_within_unit"]))},
                     "cohort_curves_units": {k: int(len(v)) for k, v in M.cohort_supply_curves(p.unit.values, l, w, c).items()}}
    res["all_checks_pass"] = all(all(res[n]["checks"].values()) for n in parts)
    (out / "cohort_metric_validation.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({n: res[n]["checks"] | {"share_between_cohort_of_within_unit": round(res[n]["decomposition"]["share_between_cohort_of_within_unit"], 3)}
                      for n in parts} | {"all_checks_pass": res["all_checks_pass"]}, indent=1))


if __name__ == "__main__":
    main()
