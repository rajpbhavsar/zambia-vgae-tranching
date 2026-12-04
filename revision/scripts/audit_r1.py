"""Post-run scientific audit of the R1-matrix campaign (read-only on the campaign; no training, no new partitions).

  python revision/scripts/audit_r1.py
Output (write-once): ZVR_OUT/stage4_2/analysis/R1-matrix_audit_<UTC time>/
  A1_* integrity and independent recomputation    A2_* tables after c01d243        A3_* wRMSE / R2 / W1
  A4_* VGAE unit counts and matching               A5_* extent and concentration    A6_* cohorts (S15)
  A7_* 150 vs 300 epochs (S9)                      A8_* controls                    A9_* labels and flags
  audit_summary.json, report_tables.md
Quantities marked "exploratory" are not protocol outputs and replace nothing.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from revision import config as C
from revision.analysis import independent as I

RUN_ID = "R1-matrix"
FINAL, SUPERSEDED, GATE = "R1-matrix_results_20261105T215344Z", "R1-matrix_results_20261105T214746Z", "R1-matrix_gateall_20261105T214720Z"
BUNDLE = Path(os.environ["ZVR_AUDIT_BUNDLE"]) if os.environ.get("ZVR_AUDIT_BUNDLE") else None   # optional archived copy of the campaign outputs
PRIMARY, SENS = "primary_union8", ("sens_union4", "sens_union16", "sens_union8_cap20km")
KS = (4, 6, 8, 12, 16)
LOWER_PREFIX = ("unit_wRMSE", "unit_wMAE", "unit_W1", "unit_abs_error_le_", "unit_extent_km_", "unit_lcoe_sd_popw_", "unit_C1_", "unit_C2_",
                "unit_cs_C1_", "unit_cs_C2_", "unit_wMAE_tech_", "unit_var_within_unit")
PARETO = (("unit_wRMSE", True), ("unit_W1", True), ("unit_extent_km_median", True))
CONTROLS = [("neural", "gae", "R6"), ("neural", "vgae_topology", "none"), ("neural", "vgae", "R5"), ("neural", "vgae", "X4"),
            ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6"), ("btu", "kmeans", "R6"),
            ("btu", "costbins_historical", "fe_lcoe"), ("btu", "costbins_tie_aware", "fe_lcoe")]
KEY = ["units", "unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median", "unit_singletons"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def direction(m: str):
    """Own statement of the reporting directions (results.direction is checked against it, not used)."""
    if m == "unit_R2_between" or m.startswith("unit_eta2_"):
        return False
    return True if m.startswith(LOWER_PREFIX) else None


def q(v, p):
    return float(np.quantile(np.asarray(v, float), p))


def dist(v) -> str:
    v = np.asarray(v, float)
    return f"{np.median(v):.4g} [{q(v, .25):.4g}–{q(v, .75):.4g}; {v.min():.4g}–{v.max():.4g}]"


def md(df: pd.DataFrame, floatfmt=".4g") -> str:
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "–" if np.isnan(x) else format(x, floatfmt)
        return str(x)
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(f(x) for x in r) + " |" for r in df.itertuples(index=False)])


# ------------------------------------------------------------------------------------------------------------ loading
class Campaign:
    def __init__(self):
        self.O = C.output_dir(); self.run = self.O / "matrix_runs" / RUN_ID
        self.res, self.old, self.gate = (self.O / "stage4_2" / "analysis" / x for x in (FINAL, SUPERSEDED, GATE))
        n = pd.read_parquet(self.O / "data" / "fq2_nodes.parquet")
        self.nodes = n[n.active].sort_values("gep_id").reset_index(drop=True)
        self.lat0 = float(self.nodes.lat_deg.mean()); ids = self.nodes.gep_id.to_numpy()
        self.E = {g: I.edge_index(pd.read_parquet(self.O / "graph" / f"{g}.parquet"), ids) for g in (PRIMARY,) + SENS}
        rows, mets, self.specs = [], [], {}
        for d in sorted(p for p in (self.run / "jobs").iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
            spec = json.loads((d / "spec.json").read_text(encoding="utf-8")); rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
            rows.append(spec | {"dir": d.name, "record": rec}); self.specs[spec["job_id"]] = spec
            m = pd.read_parquet(d / "metrics.parquet")
            for k in ("job_id", "family", "method", "features", "graph", "seed_stream", "seed_index", "budget"):
                m[k] = spec.get(k)
            mets.append(m)
        self.jobs = pd.DataFrame(rows).set_index("job_id", drop=False)
        self.M = pd.concat(mets, ignore_index=True)
        self.budgets = json.loads((self.run / "budgets.json").read_text(encoding="utf-8"))["budgets"]
        self.w = self.nodes.fe_weight_people.to_numpy(float); self.l = self.nodes.fe_lcoe_usd_per_kwh.to_numpy(float)

    def part(self, job_id: str) -> pd.DataFrame:
        p = pd.read_parquet(self.run / "jobs" / job_id / "partitions.parquet")
        if not (p.gep_id.to_numpy() == self.nodes.gep_id.to_numpy()).all():
            raise RuntimeError(f"{job_id}: partition rows not aligned with the active nodes")
        return p

    def sel(self, family, method, features, graph=PRIMARY, K=None, ds=0, analysis="own_graph", budget=None, eval_graph=None):
        m = self.M[(self.M.analysis == analysis) & (self.M.family == family) & (self.M.method == method) & (self.M.features == features)]
        m = m[m.graph == graph] if analysis == "own_graph" else m[m.eval_graph == eval_graph]
        if K is not None:
            m = m[m.K == K]
        if ds is not None and family not in ("utb",):
            m = m[m.ds_index == ds]
        if budget is not None:
            m = m[m.budget == budget]
        return m

    def vgae(self, K, graph=PRIMARY, features="R6"):
        return self.sel("neural", "vgae", features, graph, K).sort_values("seed_index")

    def utb(self, method, budget, graph=PRIMARY, features="R6"):
        r = self.sel("utb", method, features, graph, budget=budget)
        if len(r) != 1:
            raise RuntimeError(f"{method} {features} {graph} U{budget}: {len(r)} rows")
        return r.iloc[0]

    def utb_job(self, method, budget, graph=PRIMARY, features="R6"):
        return self.utb(method, budget, graph, features).job_id

    def job_of(self, family, method, features, graph=PRIMARY, seed_index=None):
        j = self.jobs[(self.jobs.family == family) & (self.jobs.method == method) & (self.jobs.features == features) & (self.jobs.graph == graph)]
        return j[j.seed_index == seed_index].job_id.iat[0] if seed_index is not None else j.job_id.tolist()


# ------------------------------------------------------------------------------------------------------------ A1
def a1_integrity(c: Campaign, out: Path, S: dict):
    res = {}
    # (a) the gate's whole-folder manifest
    man = pd.read_csv(c.gate / "file_manifest_sha256.csv")
    bad = [r.path for r in man.itertuples() if sha(c.run / r.path) != r.sha256]
    present = {p.relative_to(c.run).as_posix() for p in c.run.rglob("*") if p.is_file()}
    res["gate_manifest"] = {"files_listed": len(man), "hash_mismatches": len(bad), "files_present_now": len(present),
                            "present_not_listed": sorted(present - set(man.path))[:10], "listed_not_present": sorted(set(man.path) - present)[:10]}
    # (b) results and gate folders against an archived copy of the outputs (optional; ZVR_AUDIT_BUNDLE)
    if BUNDLE is None:
        res["bundle_vs_outputs"] = "not run: ZVR_AUDIT_BUNDLE not set"
    else:
        bm = pd.read_csv(BUNDLE / "MANIFEST_bundle_sha256.csv"); cmp = []
        for r in bm.itertuples():
            if r.path.startswith("outputs/stage4_2/analysis/"):
                local = c.O / r.path[len("outputs/"):]
                cmp.append({"path": r.path, "exists": local.exists(), "equal": local.exists() and sha(local) == r.sha256})
        cmp = pd.DataFrame(cmp); res["bundle_vs_outputs"] = {"files": len(cmp), "equal": int(cmp.equal.sum())}
    final_files = sorted(p.name for p in c.res.rglob("*") if p.is_file())
    res["final_results_files"] = len(final_files)
    pd.DataFrame([{"file": p.relative_to(c.res).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
                  for p in sorted(c.res.rglob("*")) if p.is_file()]).to_csv(out / "A1_final_results_sha256.csv", index=False)
    # (c) jobs.csv against the job folders
    gj = pd.read_csv(c.gate / "jobs.csv")
    spec_ok = all(json.dumps(json.loads(r.spec_json), sort_keys=True) == json.dumps(c.specs[r.job_id], sort_keys=True) for r in gj.itertuples())
    rec_spec_ok = all(c.jobs.loc[j].record["spec"] == s for j, s in c.specs.items())
    res["jobs_csv"] = {"rows": len(gj), "same_job_ids": set(gj.job_id) == set(c.jobs.job_id), "all_verified": bool(gj.verified.all()),
                       "commits": sorted(gj.commit.unique()), "families": gj.family.value_counts().to_dict(), "spec_json_equals_spec_files": spec_ok,
                       "record_spec_equals_spec_files": rec_spec_ok,
                       "records_commit": sorted({r["commit"] for r in c.jobs.record})}
    res["failures_json"] = json.loads((c.gate / "failures.json").read_text(encoding="utf-8"))
    res["aborted"] = {p.name: sorted(x.name for x in p.iterdir()) for p in (c.run / "jobs" / "_aborted").iterdir()}
    res["failed_folder"] = sorted(p.name for p in (c.run / "jobs" / "_failed").iterdir())
    # (d) budgets re-derived (own code)
    nat = c.M[(c.M.analysis == "own_graph") & (c.M.ds_index == 0)]
    med = lambda fam, m, f, g, K: I.median_count(nat[(nat.family == fam) & (nat.method == m) & (nat.features == f) & (nat.graph == g) & (nat.K == K)].units)
    tag = lambda s: "".join(ch if ch.isalnum() else "-" for ch in s).strip("-").replace("--", "-")
    der = {"R6_primary": {f"vgae_R6_K{K}": med("neural", "vgae", "R6", PRIMARY, K) for K in KS}}
    for fam, m, f in [("neural", "vgae", "R5"), ("neural", "vgae", "X4"), ("neural", "vgae_topology", "none"), ("neural", "gae", "R6"),
                      ("btu", "kmeans", "R6"), ("btu", "kmeans", "R5"), ("btu", "kmeans", "X4"), ("btu", "costbins_historical", "fe_lcoe"),
                      ("btu", "costbins_tie_aware", "fe_lcoe"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6")]:
        der["R6_primary"][f"{m}_{tag(f)}_K8"] = med(fam, m, f, PRIMARY, 8)
    der["R6_primary"] |= {f"fixed_{b}": b for b in (500, 1000, 2000, 4000)}
    der["R6_primary"]["vgae_R6_e300_K8"] = med("neural_sens_epochs", "vgae", "R6", PRIMARY, 8)
    der["features_primary"] = {f: med("neural", "vgae", f, PRIMARY, 8) for f in ("R5", "X4", "R6|tier=exclude", "R6|tier=zscore", "R6|solar=ghi", "R6|solar=none")}
    der["R6_graphs"] = {g: med("neural", "vgae", "R6", g, 8) for g in SENS}
    res["budgets_rederived_equal"] = der == c.budgets
    # (e) summaries.json and coverage.json
    s = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))
    res["summaries"] = {"validation_checks": len(s["validation"]), "all_passed": all(x["passed"] for x in s["validation"]),
                        "medoid": s["medoid"], "sentinel_identical": s["sentinel"]["identical"], "failed_active": s["failed_active"],
                        "T9_share_same_direction": s["T9_summary"]["share_same_direction"], "budgets_equal_budgets_json": s["budgets"] == c.budgets}
    cov = json.loads((c.res / "coverage.json").read_text(encoding="utf-8"))
    files = {p.stem.split("_")[0] for p in c.res.glob("*.csv")}
    res["coverage"] = {k: {"claim": v, "csv_present": k in files, "png_present": any((c.res / "figures").glob(f"{k}_*.png"))} for k, v in cov.items()}
    # (f) independent recomputation of every metric row, and of every stored unit partition
    rows, part_bad = [], []
    t0 = time.time()
    for jid, job in c.jobs.iterrows():
        P = c.part(jid); mj = c.M[c.M.job_id == jid]; utb = job.family == "utb"
        for stored in mj.to_dict("records"):           # not itertuples: metric names containing "." would be renamed
            if utb:
                lab = P["label"].to_numpy(); stored_units = P["unit"].to_numpy(); bands = None
            else:
                K, d = int(stored["K"]), int(stored["ds_index"])
                lab = P[f"label_K{K}_d{d}"].to_numpy(); stored_units = P[f"unit_K{K}_d{d}"].to_numpy(); bands = lab
            g = job.graph if stored["analysis"] == "own_graph" else stored["eval_graph"]
            units = I.units_from_labels(lab, *c.E[g])
            if stored["analysis"] == "own_graph" and not (I.canonical(units) == I.canonical(stored_units)).all():
                part_bad.append((jid, stored["K"], stored["ds_index"]))
            mine = I.evaluate(units, c.nodes, c.lat0, bands)
            for k, v in mine.items():
                sv = stored.get(k)
                if sv is None or (isinstance(sv, float) and np.isnan(sv) and np.isnan(v)):
                    continue
                rows.append((k, float(sv), v))
    d = pd.DataFrame(rows, columns=["metric", "stored", "independent"])
    d["abs"] = (d.stored - d.independent).abs(); d["rel"] = d["abs"] / d.stored.abs().clip(lower=1e-300)
    d["ok"] = (d["abs"] <= 1e-12) | (d["rel"] <= 1e-9)
    agg = d.groupby("metric").agg(n=("ok", "size"), mismatches=("ok", lambda x: int((~x).sum())), max_abs=("abs", "max"), max_rel=("rel", "max")).reset_index()
    agg.to_csv(out / "A1_independent_recomputation.csv", index=False)
    d[~d.ok].head(200).to_csv(out / "A1_independent_mismatches.csv", index=False)
    res["independent"] = {"metric_values_compared": len(d), "metrics": len(agg), "mismatches": int((~d.ok).sum()),
                          "rows_evaluated": int(len(c.M)), "unit_partitions_not_reproduced": part_bad[:10], "n_partition_mismatch": len(part_bad),
                          "seconds": round(time.time() - t0)}
    # (g) T1, T8, T12
    t1 = pd.read_csv(c.res / "T1_zero_counts.csv")
    res["T1_reproduced"] = all(int((c.nodes[r.field] == 0).sum()) == r.zeros and int((c.nodes[r.field] <= 0).sum()) == r.non_positive for r in t1.itertuples())
    t8 = pd.read_csv(c.res / "T8_resources.csv")
    jr = pd.DataFrame([{"family": j.family, "method": j.method, "graph": j.graph, "wall": j.record["wall_seconds"],
                        "rss": j.record["rss_peak_during_job_mb"]} for _, j in c.jobs.iterrows()])
    g8 = jr.groupby(["family", "method", "graph"]).agg(jobs=("wall", "size"), wall_h_total=("wall", lambda x: x.sum() / 3600), rss_max=("rss", "max")).reset_index()
    m8 = t8.merge(g8, on=["family", "method", "graph"], suffixes=("", "_audit"))
    res["T8_reproduced"] = bool(len(m8) == len(t8) and (m8.jobs == m8.jobs_audit).all() and np.allclose(m8.wall_h_total, m8.wall_h_total_audit)
                                and np.allclose(m8.rss_peak_mb_max, m8.rss_max))
    res["T8_total_wall_h"] = float(jr.wall.sum() / 3600)
    t12 = pd.read_csv(c.res / "T12_unit_downstream.csv")
    res["T12_conservation"] = {"fe_population": float(t12.fe_population.sum() - c.w.sum()),
                               "investment_step_start": float(t12.investment_step_start_usd.sum() - c.nodes.fe_investment_usd_step_start.sum()),
                               "investment_pv2020": float(t12.investment_pv2020_usd.sum() - c.nodes.fe_investment_pv2020_usd.sum()),
                               "units": int(t12.unit.nunique()), "missing_new_capacity_rows": int(t12.new_capacity_kw.isna().sum())}
    f9 = pd.read_csv(c.res / "F9_seed_metrics.csv").sort_values("seed_index").reset_index(drop=True)
    mine9 = c.vgae(8)[f9.columns].reset_index(drop=True)
    res["F9_equals_job_metrics"] = bool(np.allclose(f9.to_numpy(float), mine9.to_numpy(float), rtol=1e-12, atol=0, equal_nan=True))
    S["A1"] = res


# ------------------------------------------------------------------------------------------------------------ A2
def _stats(v, cv, d, row):
    out = {"seed_median": float(np.median(v)), "seed_q1": q(v, .25), "seed_q3": q(v, .75), "seed_min": float(v.min()), "seed_max": float(v.max()), "n_seeds": len(v)}
    if len(cv) == 1:
        out["comparator"] = float(cv[0])
        if d is not None:
            out["share_seeds_better"], out["comparator_position"] = I.position(v, float(cv[0]), d)
    else:
        out |= {"comparator_median": float(np.median(cv)), "comparator_q1": q(cv, .25), "comparator_q3": q(cv, .75), "comparator_n": len(cv)}
        if d is not None:
            a, b = v[:, None], cv[None, :]
            out["share_pairs_better"] = float(((a < b) if d else (a > b)).mean())
    return out


def _check_table(c: Campaign, t: pd.DataFrame, ctx_cols, select) -> dict:
    """Recompute every row of a comparison table from the job metrics; `select(ctx)` returns (seed rows, comparator rows)."""
    bad, n, dir_bad, missing = [], 0, 0, 0
    for ctx, grp in t.groupby(ctx_cols, dropna=False, sort=False):
        ctx = dict(zip(ctx_cols, ctx if isinstance(ctx, tuple) else (ctx,)))
        s, cr = select(ctx)
        for r in grp.itertuples():
            m = r.metric
            if m not in s.columns or m not in cr.columns:
                missing += 1; continue
            v, cv = s[m].dropna().to_numpy(float), cr[m].dropna().to_numpy(float)
            d = direction(m)
            if {True: "lower_better", False: "higher_better", None: "none"}[d] != r.direction:
                dir_bad += 1
            got = _stats(v, cv, d, r)
            for k, x in got.items():
                y = getattr(r, k, None)
                n += 1
                same = (x == y) if isinstance(x, str) else (y is not None and not pd.isna(y) and abs(float(x) - float(y)) <= 1e-12 * max(1, abs(float(y))))
                if not same:
                    bad.append({**ctx, "metric": m, "field": k, "table": y, "audit": x})
    return {"rows": len(t), "values_checked": n, "mismatches": len(bad), "direction_mismatches": dir_bad, "metrics_missing": missing, "examples": bad[:5]}


def a2_tables(c: Campaign, out: Path, S: dict):
    res = {}
    # (a) row-wise equality with the superseded folder
    eq = []
    for f in sorted(set(p.name for p in c.res.glob("*.csv")) | set(p.name for p in c.old.glob("*.csv"))):
        a, b = c.res / f, c.old / f
        if not (a.exists() and b.exists()):
            eq.append({"table": f, "status": "only in " + ("final" if a.exists() else "superseded")}); continue
        A, B = pd.read_csv(a, low_memory=False), pd.read_csv(b, low_memory=False)
        r = {"table": f, "rows_final": len(A), "rows_superseded": len(B), "cols_only_final": ";".join(sorted(set(A) - set(B))),
             "cols_only_superseded": ";".join(sorted(set(B) - set(A))), "byte_identical": sha(a) == sha(b)}
        common = [x for x in A.columns if x in B.columns and x != "comparator"]
        diff_cells, by_col = 0, {}
        if len(A) == len(B):
            for col in common:                               # missing equals missing; no string casting (pandas 3 keeps NaN in str columns)
                x, y = A[col].astype(object), B[col].astype(object)
                k = int((~((x == y) | (A[col].isna() & B[col].isna()))).sum())
                diff_cells += k
                if k:
                    by_col[col] = k
            if "comparator_method" in by_col:                # superseded T6/T7 inherited no label from the superseded T3 rows
                cm = B["comparator_method"].isna() & A["comparator_method"].notna()
                r["comparator_method_missing_in_superseded_only"] = int(cm.sum())
            if "comparator" in A and "comparator" in B:          # superseded: label or value in one column; final: value + comparator_method
                old = B["comparator"]; num = pd.to_numeric(old, errors="coerce")
                lab_rows = num.isna() & old.notna()
                r["superseded_comparator_numeric_rows"] = int(num.notna().sum()); r["superseded_comparator_label_rows"] = int(lab_rows.sum())
                r["numeric_comparator_equal"] = bool(((A["comparator"][num.notna()] == num[num.notna()])).all())
                if "comparator_method" in A:
                    r["label_rows_equal_to_comparator_method"] = bool((A["comparator_method"][lab_rows].astype(str) == old[lab_rows].astype(str)).all())
                    r["final_rows_missing_comparator_method"] = int(A["comparator_method"].isna().sum())
        if "comparator" in B and "comparator" not in A and "comparator_method" in A and len(A) == len(B):   # T3_pareto: column renamed only
            r["renamed_label_column_equal"] = bool((A["comparator_method"].astype(str) == B["comparator"].astype(str)).all())
        r["differing_cells_in_common_columns"] = diff_cells
        r["differing_cells_by_column"] = ";".join(f"{k}:{v}" for k, v in by_col.items())
        eq.append(r)
    eq = pd.DataFrame(eq); eq.to_csv(out / "A2_final_vs_superseded.csv", index=False); res["final_vs_superseded"] = eq.to_dict("records")
    # (b) independent recomputation of T2, T3, T4, T10 (and their Pareto tables)
    rd = lambda f: pd.read_csv(c.res / f, low_memory=False)
    t2 = rd("T2_matched_comparison.csv")
    res["T2"] = _check_table(c, t2, ["K", "matched_units", "comparator_method"],
                             lambda x: (c.vgae(x["K"]), c.sel("utb", x["comparator_method"], "R6", budget=x["matched_units"])))

    def btu(x):
        meth, feat = x["comparator_method"].split("|", 1)
        fam = c.M[(c.M.method == meth) & (c.M.features == feat)].family.iloc[0]
        return c.vgae(x["K"]), c.sel(fam, meth, feat, K=x["K"])
    t3 = rd("T3_btu_equal_K.csv"); res["T3"] = _check_table(c, t3, ["K", "comparator_method"], btu)

    def t10(x):
        s = c.vgae(8, features=x["features"])
        if x["comparator_method"] in ("redcap", "skater"):
            return s, c.sel("utb", x["comparator_method"], x["features"], budget=x["matched_units"])
        return s, c.sel("btu", x["comparator_method"], x["features"], K=8)
    tt = rd("T10_feature_sensitivities.csv"); res["T10"] = _check_table(c, tt, ["features", "matched_units", "comparator_method"], t10)

    def t4(x):
        g = x["graph"]
        if x["analysis"] == "retrain":
            s = c.vgae(x["K"], graph=g)
            if x["comparator_method"] in ("redcap", "skater"):
                return s, c.sel("utb", x["comparator_method"], "R6", g, budget=x["matched_units"])
            return s, c.sel("btu", x["comparator_method"], "R6", g, K=x["K"])
        s = c.sel("neural", "vgae", "R6", analysis="fixed_label", eval_graph=g, ds=None)
        meth, feat = x["comparator_method"].split("|", 1)
        fam = c.M[(c.M.method == meth) & (c.M.features == feat) & (c.M.family != "neural_sens_epochs")].family.iloc[0]
        cr = c.sel(fam, meth, feat, analysis="fixed_label", eval_graph=g, ds=None)
        if fam == "utb":
            cr = cr[cr.budget == x["matched_units"]]
        return s, cr
    t4t = rd("T4_graph_robustness.csv"); res["T4"] = _check_table(c, t4t, ["analysis", "graph", "K", "comparator_method", "matched_units"], t4)
    # T5-T7 are row subsets of T2/T3
    t5, t6, t7 = rd("T5_planning_scale.csv"), rd("T6_cohort_decomposition.csv"), rd("T7_labels_flags.csv")
    key = ["K", "comparator_method", "metric"]
    res["T5_subset_of_T2"] = len(t5.merge(t2, on=list(t5.columns), how="inner")) == len(t5)
    for nm, tb in (("T6", t6), ("T7", t7)):
        parts = [tb[tb.table == "vs_utb"].drop(columns="table").dropna(axis=1, how="all").merge(t2, how="inner"),
                 tb[tb.table == "vs_btu"].drop(columns="table").dropna(axis=1, how="all").merge(t3, how="inner")]
        res[f"{nm}_rows_matched_in_T2_T3"] = f"{sum(map(len, parts))}/{len(tb)}"
        res[f"{nm}_missing_comparator_method"] = int(tb.comparator_method.isna().sum())
    # Pareto tables
    par = []
    for K in KS:
        s = c.vgae(K)
        for comp in ("redcap", "skater"):
            cr = c.utb(comp, c.budgets["R6_primary"][f"vgae_R6_K{K}"]); par.append(("T2", K, comp, s, cr))
        for fam, meth, feat in CONTROLS[:] + [("btu", "kmeans", "R5"), ("btu", "kmeans", "X4")] + ([("bound", "coordinate", "-"), ("bound", "random", "-")] if K == 8 else []):
            cr = c.sel(fam, meth, feat, K=K); par.append(("T3", K, f"{meth}|{feat}", s, cr))
    t2p, t3p = rd("T2_pareto.csv"), rd("T3_pareto.csv"); pbad = []
    for tab, K, comp, s, cr in par:
        cv = {k: float(np.median(np.atleast_1d(cr[k]))) for k, _ in PARETO}
        med = {k: float(np.median(s[k])) for k, _ in PARETO}
        per = pd.Series([I.pareto(r, cv, PARETO) for r in s[[k for k, _ in PARETO]].to_dict("records")]).value_counts().to_dict()
        st = I.pareto(med, cv, PARETO)
        row = (t2p[(t2p.K == K) & (t2p.comparator_method == comp)] if tab == "T2" else t3p[(t3p.K == K) & (t3p.comparator_method == comp)])
        stored = eval(row.per_seed_counts.iat[0]) if len(row) else None
        if not len(row) or row.status_of_median.iat[0] != st or stored != per:
            pbad.append((tab, K, comp, st, per, stored))
    res["pareto_recomputed"] = {"rows": len(par), "mismatches": pbad}
    S["A2"] = res


# ------------------------------------------------------------------------------------------------------------ A3
def a3_identities(c: Campaign, out: Path, S: dict):
    M = c.M; res = {}
    var = M.unit_var_total
    res["var_total_distinct_values"] = {"min": float(var.min()), "max": float(var.max()), "rel_spread": float((var.max() - var.min()) / var.mean())}
    dev = (M.unit_R2_between - (1 - M.unit_wRMSE ** 2 / M.unit_var_total)).abs()
    res["R2_identity_max_abs_dev"] = float(dev.max()); res["sigma_w"] = float(np.sqrt(var.mean()))
    res["W1_le_wMAE_le_wRMSE_all_rows"] = bool(((M.unit_W1 <= M.unit_wMAE + 1e-15) & (M.unit_wMAE <= M.unit_wRMSE + 1e-15)).all())
    res["W1_over_wMAE"] = {"min": float((M.unit_W1 / M.unit_wMAE).min()), "median": float((M.unit_W1 / M.unit_wMAE).median()), "max": float((M.unit_W1 / M.unit_wMAE).max())}
    own = M[(M.analysis == "own_graph") & (M.graph == PRIMARY)]
    from scipy.stats import kendalltau, spearmanr
    res["rank_corr_R2_vs_wRMSE_primary"] = float(spearmanr(own.unit_R2_between, -own.unit_wRMSE).correlation)
    res["rank_corr_W1_vs_wRMSE_primary"] = {"spearman": float(spearmanr(own.unit_W1, own.unit_wRMSE).correlation),
                                           "kendall": float(kendalltau(own.unit_W1, own.unit_wRMSE).correlation), "rows": len(own)}
    # where W1 and wRMSE disagree, within comparable unit counts (K = 8 matched set and the controls at K = 8)
    k8 = own[(own.K == 8) | (own.family == "utb")]
    k8 = k8[(k8.ds_index == 0) | (k8.family == "utb")]
    pairs = list(itertools.combinations(range(len(k8)), 2)); a, b = np.array(pairs).T
    sw = np.sign(k8.unit_wRMSE.to_numpy()[a] - k8.unit_wRMSE.to_numpy()[b]); s1 = np.sign(k8.unit_W1.to_numpy()[a] - k8.unit_W1.to_numpy()[b])
    res["pairwise_order_disagreement_W1_vs_wRMSE_K8_and_UTB"] = float(np.mean(sw != s1))
    rows = []
    for K in KS:
        s = c.vgae(K)
        for comp in ("redcap", "skater"):
            cr = c.utb(comp, c.budgets["R6_primary"][f"vgae_R6_K{K}"])
            rows.append({"K": K, "comparator": comp, "seeds_better_wRMSE": int((s.unit_wRMSE < cr.unit_wRMSE).sum()),
                         "seeds_better_R2": int((s.unit_R2_between > cr.unit_R2_between).sum()), "seeds_better_W1": int((s.unit_W1 < cr.unit_W1).sum()),
                         "seeds_better_wMAE": int((s.unit_wMAE < cr.unit_wMAE).sum()),
                         "vgae_W1_over_wRMSE_median": float(np.median(s.unit_W1 / s.unit_wRMSE)), "comp_W1_over_wRMSE": float(cr.unit_W1 / cr.unit_wRMSE)})
    pd.DataFrame(rows).to_csv(out / "A3_matched_family12_counts.csv", index=False); res["matched"] = rows
    S["A3"] = res


# ------------------------------------------------------------------------------------------------------------ A4
def a4_counts(c: Campaign, out: Path, S: dict):
    rows, per_seed, bound = [], [], []
    utb_b = sorted(set(c.budgets["R6_primary"].values()))
    for K in KS:
        s = c.vgae(K); n = s.units.to_numpy(int); b = c.budgets["R6_primary"][f"vgae_R6_K{K}"]
        alld = c.sel("neural", "vgae", "R6", K=K, ds=None).units
        rows.append({"K": K, "seeds": len(n), "min": n.min(), "q1": q(n, .25), "median": float(np.median(n)), "q3": q(n, .75), "max": n.max(),
                     "range_pct_of_budget": 100 * (n.max() - n.min()) / b, "budget": b, "seeds_below": int((n < b).sum()), "seeds_equal": int((n == b).sum()),
                     "seeds_above": int((n > b).sum()), "all_5_downstream_min": int(alld.min()), "all_5_downstream_max": int(alld.max()),
                     "spearman_units_vs_wRMSE": float(s[["units", "unit_wRMSE"]].corr("spearman").iat[0, 1])})
        per_seed += [{"K": K, "seed_index": int(r.seed_index), "units": int(r.units), "budget": b} for r in s.itertuples()]
        lo = max([x for x in utb_b if x <= n.min()], default=None); hi = min([x for x in utb_b if x >= n.max()], default=None)
        for comp in ("redcap", "skater"):
            for m, low in (("unit_wRMSE", True), ("unit_W1", True), ("unit_R2_between", False), ("unit_extent_km_median", True), ("unit_extent_km_popw_median", True)):
                best = s[m].min() if low else s[m].max(); worst = s[m].max() if low else s[m].min()
                r = {"K": K, "comparator": comp, "metric": m, "vgae_best_seed": best, "vgae_worst_seed": worst, "vgae_min_units": int(n.min()), "vgae_max_units": int(n.max()),
                     "comp_at_matched": float(c.utb(comp, b)[m]), "budget_le_min_seed_count": lo, "comp_at_fewer_units": float(c.utb(comp, lo)[m]) if lo else np.nan,
                     "budget_ge_max_seed_count": hi, "comp_at_more_units": float(c.utb(comp, hi)[m]) if hi else np.nan}
                better = (lambda x, y: x < y) if low else (lambda x, y: x > y)
                r["comp_with_fewer_units_beats_every_seed"] = bool(lo and better(r["comp_at_fewer_units"], best))
                r["comp_with_more_units_beats_every_seed"] = bool(hi and better(r["comp_at_more_units"], best))
                r["every_seed_beats_comp_with_more_units"] = bool(hi and better(worst, r["comp_at_more_units"]))
                r["every_seed_beats_comp_with_fewer_units"] = bool(lo and better(worst, r["comp_at_fewer_units"]))
                bound.append(r)
    pd.DataFrame(rows).to_csv(out / "A4_vgae_unit_counts.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out / "A4_vgae_unit_counts_per_seed.csv", index=False)
    pd.DataFrame(bound).to_csv(out / "A4_count_bounding_descriptive.csv", index=False)
    S["A4"] = {"counts": rows, "utb_budgets_available": utb_b}


# ------------------------------------------------------------------------------------------------------------ A5
def _structure(c: Campaign, units) -> dict:
    t = I.unit_table(units, c.nodes, c.lat0); e, p, n = t.extent_km.to_numpy(), t.fe_population.to_numpy(), t.n_clusters.to_numpy(); W = p.sum()
    big = np.argmax(p); ps = np.sort(p)[::-1]
    o = np.argsort(e, kind="stable"); cum = np.cumsum(p[o]) / W; med_unit = o[np.searchsorted(cum, .5 - 1e-12)]
    top_node = int(np.argmax(c.w)); u = I.canonical(units)
    r = {"units": len(t), "singletons": int((n == 1).sum()), "singleton_share_of_units": float((n == 1).mean()), "units_lt3": int((n < 3).sum()),
         "fe_pop_share_singletons": float(p[n == 1].sum() / W), "size_median": float(np.median(n)), "size_p90": q(n, .9), "size_max": int(n.max()),
         "fe_pop_per_unit_median": float(np.median(p)), "fe_pop_per_unit_p90": q(p, .9),
         "fe_pop_share_top1pct_units": float(ps[:max(1, int(np.ceil(.01 * len(ps))))].sum() / W), "fe_pop_share_top10pct_units": float(ps[:max(1, int(np.ceil(.1 * len(ps))))].sum() / W),
         "largest_unit_fe_pop_share": float(p[big] / W), "largest_unit_extent_km": float(e[big]), "largest_unit_clusters": int(n[big]),
         "unit_of_largest_cluster_extent_km": float(e[u[top_node]]), "unit_of_largest_cluster_fe_pop_share": float(p[u[top_node]] / W),
         "popw_median_unit_extent_km": float(e[med_unit]), "popw_median_unit_clusters": int(n[med_unit]), "popw_median_unit_fe_pop_share": float(p[med_unit] / W)}
    for pp in (.1, .25, .5, .75, .9):
        r[f"extent_p{int(pp * 100)}"] = q(e, pp)
    r["extent_max"] = float(e.max()); r["extent_median_non_singletons"] = float(np.median(e[n > 1]))
    for pp in (.25, .5, .75, .9):
        r[f"extent_popw_p{int(pp * 100)}"] = I._wquantile(e, p, pp)
    for km in (50, 100, 200):
        r[f"fe_pop_share_units_extent_ge{km}km"] = float(p[e >= km].sum() / W)
    return r


def a5_extent(c: Campaign, out: Path, S: dict):
    rows = []
    for K in KS:
        b = c.budgets["R6_primary"][f"vgae_R6_K{K}"]
        for jid in c.job_of("neural", "vgae", "R6"):
            P = c.part(jid); rows.append({"K": K, "partition": "vgae", "seed_index": int(c.jobs.loc[jid].seed_index)} | _structure(c, P[f"unit_K{K}_d0"]))
        for comp in ("redcap", "skater"):
            rows.append({"K": K, "partition": comp, "seed_index": np.nan} | _structure(c, c.part(c.utb_job(comp, b))["unit"]))
    d = pd.DataFrame(rows); d.to_csv(out / "A5_extent_structure_per_partition.csv", index=False)
    summ = []
    cols = [x for x in d.columns if x not in ("K", "partition", "seed_index")]
    for K in KS:
        v = d[(d.K == K) & (d.partition == "vgae")]
        for col in cols:
            summ.append({"K": K, "quantity": col, "vgae_median": float(v[col].median()), "vgae_min": float(v[col].min()), "vgae_max": float(v[col].max()),
                         "redcap": float(d[(d.K == K) & (d.partition == "redcap")][col].iat[0]), "skater": float(d[(d.K == K) & (d.partition == "skater")][col].iat[0])})
    pd.DataFrame(summ).to_csv(out / "A5_extent_structure_summary.csv", index=False)
    # exploratory: Pareto status with the extent component replaced (the protocol vector is unchanged and remains the reported result)
    ex = []
    for K in KS:
        b = c.budgets["R6_primary"][f"vgae_R6_K{K}"]; s = c.vgae(K)
        sv = d[(d.K == K) & (d.partition == "vgae")].set_index("seed_index")
        for comp in ("redcap", "skater"):
            cr = c.utb(comp, b); cd = d[(d.K == K) & (d.partition == comp)].iloc[0]
            for name, key, cval in (("protocol: unweighted median extent", "unit_extent_km_median", None),
                                    ("exploratory: FE-population-weighted median extent", "unit_extent_km_popw_median", None),
                                    ("exploratory: median extent of non-singleton units", "extent_median_non_singletons", cd.extent_median_non_singletons)):
                vec = (("unit_wRMSE", True), ("unit_W1", True), ("x", True))
                per = []
                for r in s.itertuples():
                    a = {"unit_wRMSE": r.unit_wRMSE, "unit_W1": r.unit_W1, "x": getattr(r, key) if key in s.columns else sv.loc[r.seed_index, key]}
                    bb = {"unit_wRMSE": cr.unit_wRMSE, "unit_W1": cr.unit_W1, "x": cr[key] if key in cr.index else cval}
                    per.append(I.pareto(a, bb, vec))
                ex.append({"K": K, "comparator": comp, "vector": name} | pd.Series(per).value_counts().to_dict())
    ex = pd.DataFrame(ex).fillna(0); ex.to_csv(out / "A5_pareto_extent_variants_EXPLORATORY.csv", index=False)
    S["A5"] = {"pareto_variants": ex.to_dict("records")}


# ------------------------------------------------------------------------------------------------------------ A6
COHORT_METRICS = ["unit_C1_wRMSE", "unit_C2_wRMSE", "unit_cs_C1_wRMSE", "unit_cs_C2_wRMSE", "unit_C1_W1", "unit_C2_W1", "unit_cs_C1_W1", "unit_cs_C2_W1",
                  "unit_var_total", "unit_var_between_units", "unit_var_within_unit", "unit_var_within_unit_within_cohort", "unit_var_within_unit_between_cohort",
                  "unit_share_between_cohort_of_within_unit", "unit_share_between_cohort_of_total", "units_mixing_cohorts_share", "fe_pop_share_in_cohort_mixing_units"]


def a6_cohorts(c: Campaign, out: Path, S: dict):
    rows = []
    for K in KS:
        b = c.budgets["R6_primary"][f"vgae_R6_K{K}"]; s = c.vgae(K)
        for m in COHORT_METRICS:
            v = s[m].to_numpy(float)
            rows.append({"K": K, "metric": m, "vgae_median": float(np.median(v)), "vgae_q1": q(v, .25), "vgae_q3": q(v, .75), "vgae_min": v.min(), "vgae_max": v.max(),
                         "redcap": float(c.utb("redcap", b)[m]), "skater": float(c.utb("skater", b)[m])})
    pd.DataFrame(rows).to_csv(out / "A6_cohort_metrics.csv", index=False)
    n = c.nodes; node = []
    for (coh, tech), g in n.groupby(["cohort", "fe_technology"]):
        w = g.fe_weight_people.to_numpy(float); l = g.fe_lcoe_usd_per_kwh.to_numpy(float)
        node.append({"cohort": coh, "technology": tech, "clusters": len(g), "fe_population": w.sum(), "horizon_years": sorted(g.fe_lcoe_horizon_years.unique()),
                     "step": sorted(g.fe_step.unique()), "lcoe_wmean": np.average(l, weights=w), "lcoe_p10": I._wquantile(l, w, .1),
                     "lcoe_p50": I._wquantile(l, w, .5), "lcoe_p90": I._wquantile(l, w, .9)})
    for coh, g in n.groupby("cohort"):
        w = g.fe_weight_people.to_numpy(float); l = g.fe_lcoe_usd_per_kwh.to_numpy(float)
        node.append({"cohort": coh, "technology": "all", "clusters": len(g), "fe_population": w.sum(), "horizon_years": sorted(g.fe_lcoe_horizon_years.unique()),
                     "step": sorted(g.fe_step.unique()), "lcoe_wmean": np.average(l, weights=w), "lcoe_p10": I._wquantile(l, w, .1),
                     "lcoe_p50": I._wquantile(l, w, .5), "lcoe_p90": I._wquantile(l, w, .9)})
    pd.DataFrame(node).to_csv(out / "A6_node_lcoe_by_cohort_technology.csv", index=False)
    # within mixed units: gap between the cohort-specific means
    medoid = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))["medoid"]["job_id"]
    b = c.budgets["R6_primary"]["vgae_R6_K8"]; gaps = []
    for name, units in (("vgae_medoid", c.part(medoid)["unit_K8_d0"]), ("redcap", c.part(c.utb_job("redcap", b))["unit"]),
                        ("skater", c.part(c.utb_job("skater", b))["unit"])):
        df = pd.DataFrame({"u": np.asarray(units), "c": n.cohort, "w": c.w, "wl": c.w * c.l})
        g = df.groupby(["u", "c"])[["w", "wl"]].sum().unstack("c")
        mixed = g["w"].notna().all(1); gg = g[mixed]
        gap = (gg["wl"]["C1"] / gg["w"]["C1"] - gg["wl"]["C2"] / gg["w"]["C2"]).to_numpy(); wu = gg["w"].sum(1).to_numpy()
        gaps.append({"partition": name, "mixed_units": int(mixed.sum()), "fe_pop_share_in_mixed_units": float(wu.sum() / c.w.sum()),
                     "gap_C1_minus_C2_popw_median": I._wquantile(gap, wu, .5), "gap_popw_p10": I._wquantile(gap, wu, .1), "gap_popw_p90": I._wquantile(gap, wu, .9),
                     "abs_gap_popw_median": I._wquantile(np.abs(gap), wu, .5),
                     "fe_pop_share_abs_gap_ge_0.02": float(wu[np.abs(gap) >= .02].sum() / c.w.sum()), "fe_pop_share_abs_gap_ge_0.05": float(wu[np.abs(gap) >= .05].sum() / c.w.sum())})
    pd.DataFrame(gaps).to_csv(out / "A6_mixed_unit_cohort_gaps.csv", index=False)
    S["A6"] = {"gaps": gaps}


# ------------------------------------------------------------------------------------------------------------ A7
def a7_epochs(c: Campaign, out: Path, S: dict):
    rows, deltas, p150, p300, curves = [], [], {}, {}, []
    metric_cols = [x for x in c.M.columns if x.startswith(("unit_", "units", "fe_pop_share", "diag_", "band_")) and pd.api.types.is_numeric_dtype(c.M[x])]
    for i in range(10):
        a = c.part(c.job_of("neural", "vgae", "R6", seed_index=i)); bjid = c.job_of("neural_sens_epochs", "vgae", "R6", seed_index=i); b = c.part(bjid)
        p150[i], p300[i] = a, b
        r = {"seed_index": i}
        for K in KS:
            r[f"band_ARI_K{K}"] = I.ari(a[f"label_K{K}_d0"], b[f"label_K{K}_d0"]); r[f"unit_ARI_K{K}"] = I.ari(a[f"unit_K{K}_d0"], b[f"unit_K{K}_d0"])
            r[f"units150_K{K}"], r[f"units300_K{K}"] = int(a[f"unit_K{K}_d0"].nunique()), int(b[f"unit_K{K}_d0"].nunique())
        lab, fl = {}, {}
        for tag, part in (("150", a), ("300", b)):
            u = I.canonical(part["unit_K8_d0"]); sh = I.shares(u, c.nodes); lab[tag] = I.labels_of(sh)[u]; fl[tag] = I.flags_of(u, c.nodes, sh)
        r["label_agreement_fe_pop_share"] = float(c.w[lab["150"] == lab["300"]].sum() / c.w.sum())
        f1, f2 = fl["150"].flag.to_numpy(), fl["300"].flag.to_numpy()
        r["flag_jaccard"] = float((f1 & f2).sum() / (f1 | f2).sum()) if (f1 | f2).any() else np.nan
        r |= {"flags150": int(f1.sum()), "flags300": int(f2.sum()), "flags_cf_available150": int(fl["150"].cf_available.sum()),
              "flags_cf_available300": int(fl["300"].cf_available.sum())}
        for nm in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
            r[f"delta_label_share_{nm}"] = float((c.w[lab["300"] == nm].sum() - c.w[lab["150"] == nm].sum()) / c.w.sum())
        rows.append(r)
        m150 = c.vgae(8); m150 = m150[m150.seed_index == i].iloc[0]; m300 = c.sel("neural_sens_epochs", "vgae", "R6", K=8); m300 = m300[m300.seed_index == i].iloc[0]
        deltas.append({"seed_index": i} | {m: float(m300[m] - m150[m]) for m in metric_cols if pd.notna(m150[m]) and pd.notna(m300[m])})
        log = [json.loads(x) for x in (c.run / "jobs" / bjid / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        e = {x["epoch"]: x for x in log}
        auc = {k: v for k, v in e.items() if "recon_auc" in v}
        curves.append({"seed_index": i, "total_150": e[150]["total"], "total_300": e[300]["total"], "rel_change_total_150_300": e[300]["total"] / e[150]["total"] - 1,
                       "mean_abs_slope_140_150": float(np.mean([abs(e[k]["total"] - e[k - 1]["total"]) for k in range(141, 151)])),
                       "mean_abs_slope_290_300": float(np.mean([abs(e[k]["total"] - e[k - 1]["total"]) for k in range(291, 301)])),
                       "kl_share_150": e[150]["kl_scaled"] / e[150]["total"], "kl_share_300": e[300]["kl_scaled"] / e[300]["total"],
                       "auc_epochs_logged": sorted(auc)[:3] + ["…"] + sorted(auc)[-2:] if auc else [],
                       "recon_auc_150": auc.get(150, {}).get("recon_auc", np.nan), "recon_auc_300": auc.get(300, {}).get("recon_auc", np.nan),
                       "embedding_drift_300": e[300].get("embedding_drift", np.nan), "embedding_drift_150": e[150].get("embedding_drift", np.nan)})
    per = pd.DataFrame(rows); per.to_csv(out / "A7_t9_per_seed_recomputed.csv", index=False)
    dl = pd.DataFrame(deltas); dl.to_csv(out / "A7_metric_deltas_all_metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "A7_training_curves.csv", index=False)
    # check against the stored T9
    t9 = pd.read_csv(c.res / "T9_epochs_per_seed.csv").set_index("seed_index")
    common = [x for x in per.columns if x in t9.columns and x != "seed_index"]
    t9_bad = [(int(r.seed_index), col) for r in per.itertuples() for col in common if abs(float(getattr(r, col)) - float(t9.loc[r.seed_index, col])) > 1e-12]
    # between-seed reference at 150 and at 300 (same ten seeds)
    ref = []
    for K in KS:
        for kind in ("label", "unit"):
            b150 = [I.ari(p150[i][f"{kind}_K{K}_d0"], p150[j][f"{kind}_K{K}_d0"]) for i, j in itertools.combinations(range(10), 2)]
            b300 = [I.ari(p300[i][f"{kind}_K{K}_d0"], p300[j][f"{kind}_K{K}_d0"]) for i, j in itertools.combinations(range(10), 2)]
            within = per[f"{'band' if kind == 'label' else 'unit'}_ARI_K{K}"]
            ref.append({"K": K, "partition": "band" if kind == "label" else "unit", "same_seed_150_vs_300": dist(within),
                        "between_seeds_at_150": dist(b150), "between_seeds_at_300": dist(b300),
                        "same_seed_median_minus_between_150_median": float(np.median(within) - np.median(b150))})
    pd.DataFrame(ref).to_csv(out / "A7_ari_same_seed_vs_between_seed.csv", index=False)
    # metric deltas against the between-seed spread at 150 (ten seeds)
    s150 = c.vgae(8); s150 = s150[s150.seed_index < 10]; ds = []
    for m in [x for x in dl.columns if x != "seed_index"]:
        iqr = q(s150[m], .75) - q(s150[m], .25); v = dl[m].to_numpy(float)
        ds.append({"metric": m, "delta_median": float(np.median(v)), "delta_min": v.min(), "delta_max": v.max(), "seeds_increasing": int((v > 0).sum()),
                   "between_seed_IQR_at_150": iqr, "median_delta_over_IQR": float(np.median(v) / iqr) if iqr > 0 else np.nan,
                   "median_at_150": float(np.median(s150[m]))})
    ds = pd.DataFrame(ds); ds.to_csv(out / "A7_metric_deltas_summary.csv", index=False)
    # directions against REDCAP / SKATER (independent recomputation of the 74 statements) with magnitudes
    dirs = []
    s300 = c.sel("neural_sens_epochs", "vgae", "R6", K=8)
    mcols = [m for m in metric_cols if direction(m) is not None and m in c.M and not m.startswith("band_")]
    for comp in ("redcap", "skater"):
        c150, c300 = c.utb(comp, c.budgets["R6_primary"]["vgae_R6_K8"]), c.utb(comp, c.budgets["R6_primary"]["vgae_R6_e300_K8"])
        for m in mcols:
            if m in ("unit_conservation_fe_pop_abs_diff", "unit_decomposition_rel_error", "unit_var_total") or m.startswith("unit_share_le_"):
                continue
            if pd.isna(c150[m]) or s150[m].isna().all():
                continue
            d150, d300 = np.sign(np.median(s150[m]) - c150[m]), np.sign(np.median(s300[m]) - c300[m])
            dirs.append({"comparator": comp, "metric": m, "median150": float(np.median(s150[m])), "comp150": float(c150[m]), "median300": float(np.median(s300[m])),
                         "comp300": float(c300[m]), "sign150": d150, "sign300": d300, "same": bool(d150 == d300)})
    dirs = pd.DataFrame(dirs); dirs.to_csv(out / "A7_directions_vs_utb.csv", index=False)
    S["A7"] = {"t9_stored_vs_recomputed_mismatches": t9_bad[:10], "n_t9_mismatch": len(t9_bad), "directions": len(dirs), "directions_same": int(dirs.same.sum()),
               "utb_budget_300": c.budgets["R6_primary"]["vgae_R6_e300_K8"]}


# ------------------------------------------------------------------------------------------------------------ A8
def a8_controls(c: Campaign, out: Path, S: dict):
    rows = []
    for K in KS:
        s = c.vgae(K)
        for fam, meth, feat in [("neural", "vgae", "R6")] + CONTROLS:
            cr = c.sel(fam, meth, feat, K=K)
            r = {"K": K, "config": f"{meth}|{feat}", "n": len(cr)}
            for m in KEY:
                r[m] = float(np.median(cr[m]))
                r[f"{m}_min"], r[f"{m}_max"] = float(cr[m].min()), float(cr[m].max())
            if (fam, meth, feat) != ("neural", "vgae", "R6"):
                for m in ("unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"):
                    low = direction(m); a, b = s[m].to_numpy()[:, None], cr[m].to_numpy()[None, :]
                    r[f"vgae_minus_control_{m}"] = float(np.median(s[m]) - np.median(cr[m]))
                    r[f"share_pairs_vgae_better_{m}"] = float(((a < b) if low else (a > b)).mean())
                per = pd.Series([I.pareto(x, {k: float(np.median(cr[k])) for k, _ in PARETO}, PARETO) for x in s.to_dict("records")]).value_counts().to_dict()
                r["pareto_per_seed"] = json.dumps(per)
            rows.append(r)
    eqk = pd.DataFrame(rows); eqk.to_csv(out / "A8_controls_equal_K.csv", index=False)
    # each configuration against REDCAP/SKATER at its own K = 8 native count (amendment 01 §1.1 item 2; runs exist for every count)
    cn = []
    for fam, meth, feat in [("neural", "vgae", "R6")] + CONTROLS:
        key = f"{meth}_{feat.replace('_', '-')}_K8" if meth != "vgae" or feat != "R6" else "vgae_R6_K8"
        b = c.budgets["R6_primary"].get(key)
        if b is None:
            continue
        cr = c.sel(fam, meth, feat, K=8)
        r = {"config": f"{meth}|{feat}", "seeds": len(cr), "native_K8_median_units": b}
        for m in ("unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"):
            r[m] = float(np.median(cr[m]))
            for comp in ("redcap", "skater"):
                r[f"{comp}_{m}"] = float(c.utb(comp, b)[m])
                r[f"ratio_to_{comp}_{m}"] = r[m] / r[f"{comp}_{m}"]
        cn.append(r)
    cn = pd.DataFrame(cn); cn.to_csv(out / "A8_each_config_vs_utb_at_own_count.csv", index=False)
    # KL contribution at epoch 150 (main jobs), VGAE vs GAE
    kl = []
    for jid in c.job_of("neural", "vgae", "R6") + c.job_of("neural", "gae", "R6"):
        e = {x["epoch"]: x for x in map(json.loads, (c.run / "jobs" / jid / "train_log.jsonl").read_text(encoding="utf-8").splitlines())}
        kl.append({"job_id": jid, "method": c.jobs.loc[jid].method, "kl_scaled_share_150": e[150]["kl_scaled"] / e[150]["total"],
                   "recon_150": e[150]["recon"], "recon_auc_150": e[150].get("recon_auc", np.nan)})
    kl = pd.DataFrame(kl); kl.to_csv(out / "A8_training_terms_epoch150.csv", index=False)
    S["A8"] = {"kl_share_150": kl.groupby("method").kl_scaled_share_150.describe().to_dict("index"),
               "recon_auc_150": kl.groupby("method").recon_auc_150.median().to_dict()}


# ------------------------------------------------------------------------------------------------------------ A9
def a9_flags(c: Campaign, out: Path, S: dict):
    medoid = json.loads((c.res / "summaries.json").read_text(encoding="utf-8"))["medoid"]
    b = c.budgets["R6_primary"]["vgae_R6_K8"]
    parts = {"vgae_medoid": c.part(medoid["job_id"])["unit_K8_d0"].to_numpy(), "redcap": c.part(c.utb_job("redcap", b))["unit"].to_numpy(),
             "skater": c.part(c.utb_job("skater", b))["unit"].to_numpy()}
    comp, summ, grid_chk, mv = [], [], [], []
    n = c.nodes; W = c.w.sum()
    for name, u in parts.items():
        u = I.canonical(u); sh = I.shares(u, n); f = I.flags_of(u, n, sh); fl = f.flag.to_numpy()
        pen = (f.cf_lcoe - n.fe_lcoe_usd_per_kwh)[f.cf_available]
        summ.append({"partition": name, "flags": int(fl.sum()), "flagged_fe_population": float(c.w[fl].sum()), "flagged_fe_pop_share": float(c.w[fl].sum() / W),
                     "cf_available": int(f.cf_available.sum()), "cf_available_share": float(f.cf_available.sum() / fl.sum()) if fl.any() else np.nan,
                     "units_ge30": int((sh.n_clusters >= 30).sum()), "units_with_flags": int(pd.Series(u[fl]).nunique()),
                     "penalty_median_usd_kwh": float(pen.median()) if len(pen) else np.nan, "penalty_min": float(pen.min()) if len(pen) else np.nan,
                     "penalty_max": float(pen.max()) if len(pen) else np.nan, "penalty_negative": int((pen < 0).sum())})
        for (own, dom), g in f[fl].groupby(["own", "dominant"]):
            comp.append({"partition": name, "own_technology": own, "unit_dominant": dom, "flags": len(g), "fe_population": float(c.w[g.index].sum()),
                         "cf_available": int(g.cf_available.sum())})
        lab = I.labels_of(sh)[u]
        for nm in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
            m = lab == nm
            if m.any():
                mvv = n.mv_dist_km_gep.to_numpy(float)[m]; ww = c.w[m]
                mv.append({"partition": name, "label": nm, "clusters": int(m.sum()), "fe_pop_share": float(ww.sum() / W),
                           "mv_dist_km_popw_p25": I._wquantile(mvv, ww, .25), "mv_dist_km_popw_median": I._wquantile(mvv, ww, .5),
                           "mv_dist_km_popw_p75": I._wquantile(mvv, ww, .75), "mv_dist_km_unweighted_median": float(np.median(mvv))})
        # threshold grids recomputed (F6)
        for m_ in (1, 10, 30, 50, 100):
            for d_ in (0.5, 0.6, 0.7, 0.8):
                f2 = I.flags_of(u, n, sh, m_, d_)
                grid_chk.append({"partition": name, "min_clusters": m_, "dominance": d_, "n_flags": int(f2.flag.sum()),
                                 "flag_fe_population_share": float(c.w[f2.flag.to_numpy()].sum() / W), "flags_with_counterfactual": int(f2.cf_available.sum())})
    pd.DataFrame(summ).to_csv(out / "A9_flags_summary_K8.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "A9_flag_composition_K8.csv", index=False)
    pd.DataFrame(mv).to_csv(out / "A9_label_mv_distance_K8.csv", index=False)
    gc = pd.DataFrame(grid_chk); gc.to_csv(out / "A9_flag_grid_recomputed.csv", index=False)
    f6 = pd.read_csv(c.res / "F6_flag_grid.csv").merge(gc, on=["partition", "min_clusters", "dominance"], suffixes=("", "_audit"))
    f6_ok = bool(len(f6) == len(gc) and (f6.n_flags == f6.n_flags_audit).all() and (f6.flags_with_counterfactual == f6.flags_with_counterfactual_audit).all()
                 and np.allclose(f6.flag_fe_population_share, f6.flag_fe_population_share_audit, rtol=1e-12, atol=0))
    # seed and K distribution of flags (from the job metrics, which A1 recomputed independently)
    sd = []
    for K in KS:
        s = c.vgae(K); bb = c.budgets["R6_primary"][f"vgae_R6_K{K}"]
        for m in ("diag_flags", "diag_flag_fe_pop_share", "diag_flags_with_counterfactual_share", "diag_label_fe_pop_share_grid_favourable",
                  "diag_label_fe_pop_share_mini_grid_candidate", "diag_label_fe_pop_share_offgrid_solar_favourable", "diag_label_fe_pop_share_mixed_transition"):
            sd.append({"K": K, "metric": m, "vgae": dist(s[m]), "redcap": float(c.utb("redcap", bb)[m]), "skater": float(c.utb("skater", bb)[m])})
    pd.DataFrame(sd).to_csv(out / "A9_flags_labels_by_K_and_seed.csv", index=False)
    # per-node flag frequency over the 30 VGAE R6 seeds at K = 8
    cnt = np.zeros(len(n), int)
    for jid in c.job_of("neural", "vgae", "R6"):
        u = I.canonical(c.part(jid)["unit_K8_d0"]); cnt += I.flags_of(u, n, I.shares(u, n)).flag.to_numpy()
    ever = cnt > 0
    freq = {"clusters_ever_flagged": int(ever.sum()), "fe_pop_ever_flagged_share": float(c.w[ever].sum() / W),
            "clusters_flagged_in_all_30": int((cnt == 30).sum()), "clusters_flagged_in_ge15": int((cnt >= 15).sum()),
            "share_of_ever_flagged_flagged_in_lt5_seeds": float((ever & (cnt < 5)).sum() / ever.sum()),
            "fe_pop_flagged_in_ge15_share": float(c.w[cnt >= 15].sum() / W)}
    for name in ("redcap", "skater"):
        u = I.canonical(parts[name]); fl = I.flags_of(u, n, I.shares(u, n)).flag.to_numpy()
        freq[f"{name}_flags_also_flagged_in_ge15_vgae_seeds"] = f"{int((fl & (cnt >= 15)).sum())}/{int(fl.sum())}"
    pd.Series(cnt, name="seeds_flagged").value_counts().sort_index().to_csv(out / "A9_flag_frequency_over_30_seeds.csv")
    lg = pd.read_csv(c.res / "F6_label_grid.csv")
    lgs = lg.groupby("partition").fe_pop_share_label_changed.describe()[["min", "50%", "max"]].reset_index()
    lgs.to_csv(out / "A9_label_grid_sensitivity_summary.csv", index=False)
    S["A9"] = {"F6_flag_grid_reproduced": f6_ok, "summary": summ, "flag_frequency": freq}


# ------------------------------------------------------------------------------------------------------------ A12
QUAL_METRICS = ["unit_wRMSE", "unit_wMAE", "unit_R2_between", "unit_W1", "unit_abs_error_le_0.10", "unit_abs_error_le_0.20", "unit_abs_error_le_0.30",
                "unit_lcoe_sd_popw_median", "unit_extent_km_median", "unit_extent_km_p90", "unit_extent_km_popw_median", "unit_C1_wRMSE", "unit_C2_wRMSE",
                "unit_cs_C1_wRMSE", "unit_cs_C2_wRMSE"]


def a12_qualifiers(c: Campaign, out: Path, S: dict):
    """Amendment 01 §1.2 robustness qualifiers for VGAE R6 against REDCAP and SKATER, from the verified tables: does the seed-median
    direction hold (a) at all five K-matched counts, (b) for the k = 4, k = 16 and 20 km retrains, (c) for R5 and X4; and
    (d) how VGAE compares with the best Â^hX configuration and with GAE at equal K."""
    rd = lambda f: pd.read_csv(c.res / f, low_memory=False)
    t2, t3, t4, t10 = rd("T2_matched_comparison.csv"), rd("T3_btu_equal_K.csv"), rd("T4_graph_robustness.csv"), rd("T10_feature_sensitivities.csv")
    sgn = lambda r, low: "VGAE better" if (r.seed_median < r.comparator if low else r.seed_median > r.comparator) else (
        "equal" if r.seed_median == r.comparator else "VGAE worse")
    rows = []
    for m in QUAL_METRICS:
        low = direction(m)
        for comp in ("redcap", "skater"):
            r = {"metric": m, "comparator": comp}
            for K in KS:
                x = t2[(t2.K == K) & (t2.comparator_method == comp) & (t2.metric == m)].iloc[0]; r[f"K{K}"] = sgn(x, low)
            for g in SENS:
                x = t4[(t4.analysis == "retrain") & (t4.graph == g) & (t4.comparator_method == comp) & (t4.metric == m)].iloc[0]; r[f"retrain_{g}"] = sgn(x, low)
            for f in ("R5", "X4"):
                x = t10[(t10.features == f) & (t10.comparator_method == comp) & (t10.metric == m)].iloc[0]; r[f"features_{f}"] = sgn(x, low)
            vals = [v for k, v in r.items() if k not in ("metric", "comparator")]
            r["holds_everywhere"] = "VGAE better everywhere" if all(v == "VGAE better" for v in vals) else (
                "VGAE worse everywhere" if all(v == "VGAE worse" for v in vals) else f"mixed ({sum(v == 'VGAE better' for v in vals)}/{len(vals)} better)")
            rows.append(r)
    qa = pd.DataFrame(rows); qa.to_csv(out / "A12_qualifiers_a_b_c_vs_utb.csv", index=False)
    rows = []
    for m in QUAL_METRICS:
        low = direction(m)
        for K in KS:
            h = t3[(t3.K == K) & (t3.metric == m) & t3.comparator_method.str.startswith("smoothing_h")]
            best = h.loc[h.comparator_median.idxmin() if low else h.comparator_median.idxmax()]
            gae = t3[(t3.K == K) & (t3.metric == m) & (t3.comparator_method == "gae|R6")].iloc[0]
            better = lambda a, b: a < b if low else a > b
            rows.append({"metric": m, "K": K, "vgae_median": best.seed_median, "best_smoothing": best.comparator_method, "best_smoothing_median": best.comparator_median,
                         "vs_best_smoothing": "VGAE better" if better(best.seed_median, best.comparator_median) else "VGAE not better",
                         "share_pairs_better_vs_best_smoothing": best.share_pairs_better, "gae_median": gae.comparator_median,
                         "vs_gae": "VGAE better" if better(gae.seed_median, gae.comparator_median) else "VGAE not better", "share_pairs_better_vs_gae": gae.share_pairs_better})
    qd = pd.DataFrame(rows); qd.to_csv(out / "A12_qualifier_d_vs_controls.csv", index=False)
    S["A12"] = {"a_b_c": qa[["metric", "comparator", "holds_everywhere"]].to_dict("records"),
                "d_summary": qd.groupby("metric")[["vs_best_smoothing", "vs_gae"]].agg(lambda x: f"{(x == 'VGAE better').sum()}/{len(x)} K").to_dict("index")}


# ------------------------------------------------------------------------------------------------------------ T11 and medoid
def preserved_share(a, b, w) -> float:
    """FE-population share of nodes whose unit has exactly the same member set in both partitions."""
    a, b = I.canonical(a), I.canonical(b)
    pairs = pd.DataFrame({"a": a, "b": b}).drop_duplicates()
    one_a = pairs.groupby("a").b.nunique() == 1; one_b = pairs.groupby("b").a.nunique() == 1
    keep = one_a.reindex(a).to_numpy() & one_b.reindex(b).to_numpy()
    return float(w[keep].sum() / w.sum())


def a11_stability(c: Campaign, out: Path, S: dict):
    t11 = pd.read_csv(c.res / "T11_seed_stability.csv"); rows, bad = [], []
    seeded = c.jobs[c.jobs.seed_stream.notna() & c.jobs.family.isin(["neural", "btu"])]
    for (fam, meth, feat, g), grp in seeded.groupby(["family", "method", "features", "graph"]):
        parts = {int(r.seed_index): c.part(r.job_id) for r in grp.itertuples()}
        order = sorted(parts)
        for K in KS:
            for kind in ("label", "unit"):
                v = [I.ari(parts[i][f"{kind}_K{K}_d0"], parts[j][f"{kind}_K{K}_d0"]) for i, j in itertools.combinations(order, 2)]
                r = {"family": fam, "method": meth, "features": feat, "graph": g, "K": K, "partition": kind, "pairs": len(v),
                     "ARI_median": float(np.median(v)), "ARI_min": float(np.min(v)), "ARI_max": float(np.max(v))}
                st = t11[(t11.family == fam) & (t11.method == meth) & (t11.features == feat) & (t11.graph == g) & (t11.K == K) & (t11.partition == kind)]
                if len(st) != 1 or any(abs(st[k].iat[0] - r[k]) > 1e-12 for k in ("ARI_median", "ARI_min", "ARI_max")) or st.pairs.iat[0] != r["pairs"]:
                    bad.append((fam, meth, feat, g, K, kind))
                if kind == "unit" and K == 8:
                    pv = [preserved_share(parts[i][f"unit_K8_d0"], parts[j][f"unit_K8_d0"], c.w) for i, j in itertools.combinations(order, 2)]
                    r["fe_pop_share_in_identical_units_median"] = float(np.median(pv))
                rows.append(r)
        if (fam, meth, feat, g) == ("neural", "vgae", "R6", PRIMARY):
            n = len(order); Mx = np.eye(n)
            for i, j in itertools.combinations(range(n), 2):
                Mx[i, j] = Mx[j, i] = I.ari(parts[order[i]]["unit_K8_d0"], parts[order[j]]["unit_K8_d0"])
            mean = (Mx.sum(1) - 1) / (n - 1); k = int(np.argmax(mean))
            S["medoid_recomputed"] = {"seed_index": order[k], "mean_ARI": float(mean[k]), "second_best": float(np.sort(mean)[-2]),
                                      "mean_ARI_range": [float(mean.min()), float(mean.max())]}
    pd.DataFrame(rows).to_csv(out / "A11_t11_recomputed.csv", index=False)
    S["A11"] = {"rows": len(rows), "mismatches_vs_T11": bad[:10], "n_mismatch": len(bad), "T11_rows": len(t11)}
    # 150 vs 300: same membership measure, against the between-seed reference among the same ten seeds
    pv = []
    for i in range(10):
        a = c.part(c.job_of("neural", "vgae", "R6", seed_index=i))["unit_K8_d0"]; b = c.part(c.job_of("neural_sens_epochs", "vgae", "R6", seed_index=i))["unit_K8_d0"]
        pv.append(preserved_share(a, b, c.w))
    S["A7_identical_unit_share_150_vs_300_K8"] = dist(pv)


# ------------------------------------------------------------------------------------------------------------ A13
def a13_graph_ari(c: Campaign, out: Path, S: dict):
    """PROTOCOL §6 family 6, 'ARI across graph variants' (not in any final table). Fixed labels: units of the same K = 8 labels on the
    primary vs each sensitivity graph. Retrained: VGAE R6 seeds on each graph vs the 30 primary seeds, against the between-seed
    reference on the primary graph."""
    prim = {i: c.part(c.job_of("neural", "vgae", "R6", seed_index=i)) for i in range(30)}
    b = c.budgets["R6_primary"]["vgae_R6_K8"]; utbp = {m: c.part(c.utb_job(m, b))["unit"].to_numpy() for m in ("redcap", "skater")}
    ref_band = [I.ari(prim[i]["label_K8_d0"], prim[j]["label_K8_d0"]) for i, j in itertools.combinations(range(30), 2)]
    ref_unit = [I.ari(prim[i]["unit_K8_d0"], prim[j]["unit_K8_d0"]) for i, j in itertools.combinations(range(30), 2)]
    rows = [{"comparison": "between seeds, primary graph (reference)", "graph": PRIMARY, "partition": "band", "ARI": dist(ref_band)},
            {"comparison": "between seeds, primary graph (reference)", "graph": PRIMARY, "partition": "unit", "ARI": dist(ref_unit)}]
    for g in SENS:
        fl = [I.ari(prim[i]["unit_K8_d0"], I.units_from_labels(prim[i]["label_K8_d0"].to_numpy(), *c.E[g])) for i in range(30)]
        rows.append({"comparison": "fixed labels: units on primary vs on this graph (VGAE R6, 30 seeds)", "graph": g, "partition": "unit", "ARI": dist(fl)})
        for m, u in utbp.items():
            rows.append({"comparison": f"fixed labels: {m} U{b} units on primary vs on this graph", "graph": g, "partition": "unit",
                         "ARI": f"{I.ari(u, I.units_from_labels(u, *c.E[g])):.4g}"})
        gp = [c.part(j) for j in c.job_of("neural", "vgae", "R6", graph=g)]
        for kind in ("label", "unit"):
            v = [I.ari(p[f"{kind}_K8_d0"], prim[i][f"{kind}_K8_d0"]) for p in gp for i in range(30)]
            rows.append({"comparison": "retrained: VGAE R6 seeds on this graph vs primary seeds (all pairs)", "graph": g,
                         "partition": "band" if kind == "label" else "unit", "ARI": dist(v)})
    pd.DataFrame(rows).to_csv(out / "A13_ari_across_graphs.csv", index=False)
    S["A13"] = rows


# ------------------------------------------------------------------------------------------------------------ report tables
def report_tables(c: Campaign, out: Path, S: dict):
    """Markdown tables for the audit report, generated from the files written above (no new numbers)."""
    rd = lambda f: pd.read_csv(out / f, low_memory=False)
    t2 = pd.read_csv(c.res / "T2_matched_comparison.csv")
    f4 = lambda x: "–" if pd.isna(x) else f"{x:.4g}"
    sec = []
    # RT1 matched comparison
    km = ["unit_wRMSE", "unit_wMAE", "unit_R2_between", "unit_W1", "unit_abs_error_le_0.10", "unit_abs_error_le_0.20", "unit_abs_error_le_0.30",
          "unit_lcoe_sd_popw_median", "unit_extent_km_median", "unit_extent_km_p90", "unit_extent_km_popw_median", "unit_singletons", "units_lt3_clusters",
          "fe_pop_share_top10pct_units"]
    rows = []
    for m in km:
        a = t2[(t2.K == 8) & (t2.metric == m)].set_index("comparator_method")
        if not len(a):
            continue
        r = a.loc["redcap"]
        rows.append({"metric": m, "direction": r.direction, "VGAE R6 median [IQR; min–max] (30 seeds)": f"{f4(r.seed_median)} [{f4(r.seed_q1)}–{f4(r.seed_q3)}; {f4(r.seed_min)}–{f4(r.seed_max)}]",
                     "REDCAP": f4(r.comparator), "seeds better than REDCAP": "–" if pd.isna(r.share_seeds_better) else f"{round(30 * r.share_seeds_better)}/30",
                     "SKATER": f4(a.loc["skater"].comparator),
                     "seeds better than SKATER": "–" if pd.isna(a.loc["skater"].share_seeds_better) else f"{round(30 * a.loc['skater'].share_seeds_better)}/30"})
    sec.append(("RT1. Matched comparison at K = 8 (483 units), from T2", md(pd.DataFrame(rows))))
    rows = []
    for K in KS:
        for m in ("unit_wRMSE", "unit_W1", "unit_extent_km_median", "unit_extent_km_popw_median"):
            a = t2[(t2.K == K) & (t2.metric == m)].set_index("comparator_method")
            rows.append({"K": K, "matched units": int(a.matched_units.iat[0]), "metric": m, "VGAE median [min–max]": f"{f4(a.seed_median.iat[0])} [{f4(a.seed_min.iat[0])}–{f4(a.seed_max.iat[0])}]",
                         "REDCAP": f4(a.loc["redcap"].comparator), "SKATER": f4(a.loc["skater"].comparator),
                         "seeds better (R / S)": f"{round(30 * a.loc['redcap'].share_seeds_better)} / {round(30 * a.loc['skater'].share_seeds_better)}"})
    sec.append(("RT2. Matched comparison at every K, Pareto-vector metrics and FE-population-weighted extent (T2)", md(pd.DataFrame(rows))))
    sec.append(("RT3. VGAE R6 native unit counts (downstream seed 0) and the matched budgets (A4)", md(rd("A4_vgae_unit_counts.csv"))))
    b = rd("A4_count_bounding_descriptive.csv")
    b = b[b.metric.isin(["unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"])][
        ["K", "comparator", "metric", "vgae_best_seed", "vgae_worst_seed", "vgae_min_units", "vgae_max_units", "comp_at_matched", "budget_le_min_seed_count",
         "comp_at_fewer_units", "comp_with_fewer_units_beats_every_seed", "budget_ge_max_seed_count", "comp_at_more_units", "every_seed_beats_comp_with_more_units"]]
    sec.append(("RT4. Descriptive count bounding: comparators at existing budgets below the smallest / above the largest VGAE count (A4; no interpolation)", md(b)))
    s5 = rd("A5_extent_structure_summary.csv")
    keep = ["units", "singletons", "units_lt3", "fe_pop_share_singletons", "size_median", "size_p90", "size_max", "fe_pop_per_unit_median",
            "fe_pop_share_top1pct_units", "fe_pop_share_top10pct_units", "largest_unit_clusters", "largest_unit_extent_km", "largest_unit_fe_pop_share",
            "extent_p10", "extent_p25", "extent_p50", "extent_p75", "extent_p90", "extent_max", "extent_median_non_singletons", "extent_popw_p25", "extent_popw_p50",
            "extent_popw_p75", "extent_popw_p90", "popw_median_unit_clusters", "fe_pop_share_units_extent_ge50km", "fe_pop_share_units_extent_ge100km",
            "fe_pop_share_units_extent_ge200km"]
    x = s5[(s5.K == 8) & s5.quantity.isin(keep)].set_index("quantity").loc[keep].reset_index()
    sec.append(("RT5. Unit structure at K = 8 (A5; VGAE: median and range over 30 seeds)", md(x.drop(columns="K"))))
    y = s5[s5.quantity.isin(["singletons", "extent_p50", "extent_median_non_singletons", "extent_popw_p50", "fe_pop_share_top10pct_units", "fe_pop_share_units_extent_ge100km"])]
    sec.append(("RT6. Unit structure at every K (A5)", md(y[["K", "quantity", "vgae_median", "vgae_min", "vgae_max", "redcap", "skater"]])))
    ex = rd("A5_pareto_extent_variants_EXPLORATORY.csv")
    sec.append(("RT7. Pareto status per seed with the extent component varied (A5; only the first vector is the protocol result)", md(ex)))
    a6 = rd("A6_cohort_metrics.csv")
    sec.append(("RT8. Cohort metrics at K = 8 (A6, from the job metrics)", md(a6[a6.K == 8].drop(columns="K"))))
    sec.append(("RT9. Node-level FE LCOE by cohort and technology (FE-population weighted; A6)", md(rd("A6_node_lcoe_by_cohort_technology.csv"))))
    sec.append(("RT10. Gap between the C1 and C2 means inside cohort-mixing units, K = 8 (A6)", md(rd("A6_mixed_unit_cohort_gaps.csv"))))
    sec.append(("RT11. ARI between 150 and 300 epochs (same seed) against between-seed ARI (ten seeds; A7)", md(rd("A7_ari_same_seed_vs_between_seed.csv"))))
    ds = rd("A7_metric_deltas_summary.csv")
    ds = ds[ds.metric.isin(["units", "unit_wRMSE", "unit_R2_between", "unit_W1", "unit_extent_km_median", "unit_extent_km_popw_median", "unit_singletons",
                            "fe_pop_share_top10pct_units", "unit_share_between_cohort_of_within_unit", "diag_flags", "diag_flag_fe_pop_share",
                            "diag_flags_with_counterfactual_share", "diag_label_fe_pop_share_grid_favourable", "band_wRMSE"])]
    sec.append(("RT12. Change from 150 to 300 epochs, K = 8 (300 minus 150; ten seeds; A7)", md(ds)))
    cu = rd("A7_training_curves.csv").drop(columns="auc_epochs_logged")
    sec.append(("RT13. Training curves of the ten 300-epoch runs (A7; median over seeds)", md(cu.drop(columns="seed_index").median().to_frame("median over seeds").reset_index())))
    pt = rd("A7_t9_per_seed_recomputed.csv")[["seed_index", "units150_K8", "units300_K8", "unit_ARI_K8", "label_agreement_fe_pop_share", "flag_jaccard", "flags150", "flags300",
                                              "flags_cf_available150", "flags_cf_available300"]]
    sec.append(("RT14. Per-seed 150 vs 300 epochs at K = 8 (A7)", md(pt)))
    e = rd("A8_controls_equal_K.csv")
    e = e[e.K == 8][["config", "n", "units", "units_min", "units_max", "unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median",
                     "unit_singletons", "share_pairs_vgae_better_unit_wRMSE", "share_pairs_vgae_better_unit_W1", "share_pairs_vgae_better_unit_extent_km_median", "pareto_per_seed"]]
    sec.append(("RT15. Bottom-up configurations at equal K = 8 (medians; A8)", md(e)))
    cn = rd("A8_each_config_vs_utb_at_own_count.csv")
    cn = cn[["config", "seeds", "native_K8_median_units", "unit_wRMSE", "ratio_to_redcap_unit_wRMSE", "ratio_to_skater_unit_wRMSE", "unit_W1", "ratio_to_redcap_unit_W1",
             "ratio_to_skater_unit_W1", "unit_extent_km_median", "ratio_to_redcap_unit_extent_km_median", "unit_extent_km_popw_median", "ratio_to_redcap_unit_extent_km_popw_median"]]
    sec.append(("RT16. Each configuration against REDCAP/SKATER run at that configuration's own K = 8 count (ratio > 1: configuration worse; A8)", md(cn)))
    st = rd("A11_t11_recomputed.csv")
    st = st[(st.graph == PRIMARY) & (st.K == 8) & (st.partition == "unit")][["family", "method", "features", "pairs", "ARI_median", "ARI_min", "ARI_max", "fe_pop_share_in_identical_units_median"]]
    sec.append(("RT17. Between-seed stability of K = 8 units, primary graph (A11, recomputed T11)", md(st)))
    sec.append(("RT18. Heterogeneity flags at K = 8, default thresholds (A9)", md(rd("A9_flags_summary_K8.csv"))))
    sec.append(("RT19. Flag composition by technology pair at K = 8 (A9)", md(rd("A9_flag_composition_K8.csv").sort_values(["partition", "flags"], ascending=[True, False]))))
    fg = pd.read_csv(c.res / "F6_flag_grid.csv").pivot_table(index=["min_clusters", "dominance"], columns="partition", values="n_flags").reset_index()
    sec.append(("RT20. Flag counts over the threshold grid (F6, reproduced by A9)", md(fg)))
    sec.append(("RT21. Flags and labels across seeds at K = 8 (A9)", md(rd("A9_flags_labels_by_K_and_seed.csv").query("K == 8").drop(columns="K"))))
    sec.append(("RT22. FE-population-weighted MV distance by planning label at K = 8 (A9)", md(rd("A9_label_mv_distance_K8.csv"))))
    sec.append(("RT23. Label-threshold grid: FE-population share whose label changes from the default rule (F6; 162 settings per partition)",
                md(rd("A9_label_grid_sensitivity_summary.csv"))))
    qa = rd("A12_qualifiers_a_b_c_vs_utb.csv")
    sec.append(("RT24. Amendment-01 robustness qualifiers (a)–(c): VGAE R6 seed median against REDCAP/SKATER (A12)", md(qa)))
    qd = rd("A12_qualifier_d_vs_controls.csv")
    sec.append(("RT25. Qualifier (d): VGAE R6 against the best Â^hX configuration and GAE at equal K (A12; note unequal unit counts)",
                md(qd[qd.metric.isin(["unit_wRMSE", "unit_W1", "unit_R2_between", "unit_extent_km_median", "unit_extent_km_popw_median"])])))
    sec.append(("RT26. ARI across graph variants (A13; PROTOCOL §6 family 6)", md(rd("A13_ari_across_graphs.csv"))))
    a1 = rd("A1_independent_recomputation.csv")
    sec.append(("RT27. Independent recomputation of the stored metrics (A1)", md(a1)))
    eq = rd("A2_final_vs_superseded.csv")
    cols = [x for x in ["table", "rows_final", "rows_superseded", "byte_identical", "cols_only_final", "cols_only_superseded", "differing_cells_by_column",
                        "superseded_comparator_numeric_rows", "superseded_comparator_label_rows", "numeric_comparator_equal", "label_rows_equal_to_comparator_method",
                        "comparator_method_missing_in_superseded_only", "renamed_label_column_equal"] if x in eq.columns]
    sec.append(("RT28. Final vs superseded results, row by row (A2)", md(eq[cols])))
    (out / "report_tables.md").write_text("# Report tables (generated by revision/scripts/audit_r1.py from this folder)\n\n" +
                                          "\n\n".join(f"## {h}\n\n{t}" for h, t in sec) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    c = Campaign()
    out = c.O / "stage4_2" / "analysis" / f"{RUN_ID}_audit_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    import subprocess
    repo = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    S = {"run_id": RUN_ID, "final_results": FINAL, "superseded_results": SUPERSEDED, "gate": GATE, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "analysis_commit": git("rev-parse", "HEAD"), "analysis_uncommitted": git("status", "--porcelain"),
         "nodes": len(c.nodes), "fe_population": float(c.w.sum()), "metric_rows": len(c.M), "jobs": len(c.jobs)}
    for f in (a1_integrity, a2_tables, a3_identities, a4_counts, a5_extent, a6_cohorts, a7_epochs, a8_controls, a9_flags, a11_stability, a12_qualifiers, a13_graph_ari):
        t = time.time(); f(c, out, S); print(f"{f.__name__}: {time.time() - t:.0f} s", flush=True)
    (out / "audit_summary.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    report_tables(c, out, S)
    print(f"out {out}")


if __name__ == "__main__":
    main()
