"""Resumable batch runner for the experiment matrix (PROTOCOL §5 as amended by PROTOCOL_AMENDMENT_01.md).

Integrity rules:
- One campaign = one run id = one clean commit, code hash, input/graph hashes and package environment. They are
  recorded in CAMPAIGN.json at creation, and a resume that finds any of them changed stops.
- Each job is written to a temporary folder, completed with record.json (inputs, environment, timings, output hashes)
  and DONE, renamed into place and made read-only. Completed jobs are verified and skipped on resume.
- No implicit retries. A failed job is recorded under jobs/_failed and is rerun only with --rerun-failed, with the
  identical specification. Incomplete temporary folders from an interruption are moved to jobs/_aborted, never deleted.
- Phase 2 (REDCAP/SKATER) budgets are derived from completed phase-1 jobs by amendment 01 §1.1 and written once
  (budgets.json). The sentinel reruns the first VGAE R6 training and compares the embedding hash.
Every partition is evaluated with evaluate_v3 (amendment 02 §1) on the R6 primary feature matrix, so η² is comparable across methods.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from revision import config as C
from revision import design as D
from revision import graph as G
from revision.evaluate import evaluate_v3
from revision.features import feature_matrix
from revision.protocol_seeds import STREAM_SIZES, seeds
from revision.units import units_from_bands

GRAPHS = ("primary_union8", "sens_union4", "sens_union16", "sens_union8_cap20km")
PRIMARY = "primary_union8"
SENS_GRAPHS = GRAPHS[1:]
FEATURE_SENSITIVITIES = ("R6|tier=exclude", "R6|tier=zscore", "R6|solar=ghi", "R6|solar=none")
NEURAL = [("vgae", "R6", PRIMARY, "vgae_R6"), ("vgae", "R5", PRIMARY, "vgae_R5"), ("vgae", "X4", PRIMARY, "vgae_X4"),
          ("vgae_topology", "none", PRIMARY, "vgae_topology"), ("gae", "R6", PRIMARY, "gae_R6"),
          ("vgae", "R6", "sens_union4", "vgae_R6_k4"), ("vgae", "R6", "sens_union16", "vgae_R6_k16"),
          ("vgae", "R6", "sens_union8_cap20km", "vgae_R6_cap20"), ("vgae", "R6|tier=exclude", PRIMARY, "vgae_R6_tierExclude"),
          ("vgae", "R6|tier=zscore", PRIMARY, "vgae_R6_tierZ"), ("vgae", "R6|solar=ghi", PRIMARY, "vgae_R6_ghi"),
          ("vgae", "R6|solar=none", PRIMARY, "vgae_R6_noSolar")]


# ------------------------------------------------------------------ enumeration
def _tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")


def _job(family, method, features, graph, stream=None, idx=None, **extra) -> dict:
    seed = seeds(stream)[idx] if stream else None
    jid = "__".join([family, method, _tag(features), graph] + ([f"{stream}{idx:02d}"] if stream else []) +
                    ([f"U{extra['budget']}"] if "budget" in extra else []))
    return {"job_id": jid, "family": family, "method": method, "features": features, "graph": graph, "seed_stream": stream,
            "seed_index": idx, "seed": seed} | extra


def phase1_jobs() -> list[dict]:
    jobs = [_job("neural", k, f, g, s, i) for k, f, g, s in NEURAL for i in range(STREAM_SIZES[s])]
    for f in ("R6", "R5", "X4") + FEATURE_SENSITIVITIES:
        jobs += [_job("btu", "kmeans", f, PRIMARY, "kmeans_features", i) for i in range(STREAM_SIZES["kmeans_features"])]
    jobs += [_job("btu", f"costbins_{r}", "fe_lcoe", PRIMARY) for r in ("historical", "tie_aware")]
    for h, f in [(1, "R6"), (2, "R6"), (4, "R6")] + [(2, f) for f in FEATURE_SENSITIVITIES]:
        jobs += [_job("btu", f"smoothing_h{h}", f, PRIMARY, "smoothing", i) for i in range(STREAM_SIZES["smoothing"])]
    for g in SENS_GRAPHS:                                  # amendment 02 §2 (S16)
        for h in D.SMOOTHING_SENSITIVITY_HOPS:
            jobs += [_job("btu", f"smoothing_h{h}", "R6", g, "smoothing", i) for i in range(STREAM_SIZES["smoothing"])]
    jobs += [_job("neural_sens_epochs", "vgae", "R6", PRIMARY, "vgae_R6", i, epochs=D.S9_SENS_EPOCHS,   # amendment 02 §4 (S9)
                  checkpoint_epoch=D.S9_CHECKPOINT_EPOCH) for i in D.S9_SENS_SEED_INDICES]
    for m in ("coordinate", "random"):
        jobs += [_job("bound", m, "-", PRIMARY, "bounds", i) for i in range(STREAM_SIZES["bounds"])]
    return jobs


def _config_key(job) -> tuple:
    return (job["family"], job["method"], job["features"], job["graph"])


def derive_budgets(native: pd.DataFrame) -> dict:
    """Amendment 01 §1.1. `native` has columns family, method, features, graph, K, units (one row per phase-1 job and K,
    downstream seed index 0, own graph)."""
    def med(family, method, features, graph, K):
        v = native[(native.family == family) & (native.method == method) & (native.features == features) & (native.graph == graph) & (native.K == K)].units
        if v.empty:
            raise KeyError((family, method, features, graph, K))
        return D.median_count(v)
    primary = {f"vgae_R6_K{K}": med("neural", "vgae", "R6", PRIMARY, K) for K in D.VGAE_MATCHED_K}
    K8 = D.OTHER_MATCHED_K
    others = [("neural", "vgae", "R5"), ("neural", "vgae", "X4"), ("neural", "vgae_topology", "none"), ("neural", "gae", "R6"),
              ("btu", "kmeans", "R6"), ("btu", "kmeans", "R5"), ("btu", "kmeans", "X4"), ("btu", "costbins_historical", "fe_lcoe"),
              ("btu", "costbins_tie_aware", "fe_lcoe"), ("btu", "smoothing_h1", "R6"), ("btu", "smoothing_h2", "R6"), ("btu", "smoothing_h4", "R6")]
    primary |= {f"{m}_{_tag(f)}_K{K8}": med(fam, m, f, PRIMARY, K8) for fam, m, f in others}
    primary |= {f"fixed_{b}": b for b in D.UTB_FIXED_BUDGETS}
    primary["vgae_R6_e300_K8"] = med("neural_sens_epochs", "vgae", "R6", PRIMARY, K8)   # amendment 02 §4
    features = {f: med("neural", "vgae", f, PRIMARY, K8) for f in ("R5", "X4") + FEATURE_SENSITIVITIES}
    graphs = {g: med("neural", "vgae", "R6", g, K8) for g in SENS_GRAPHS}
    return {"R6_primary": primary, "features_primary": features, "R6_graphs": graphs}


def phase2_jobs(budgets: dict) -> list[dict]:
    jobs = []
    for m in ("redcap", "skater"):
        for b in sorted(set(budgets["R6_primary"].values())):
            sources = sorted(k for k, v in budgets["R6_primary"].items() if v == b)
            jobs.append(_job("utb", m, "R6", PRIMARY, budget=int(b), budget_sources=sources))
        for f, b in budgets["features_primary"].items():
            jobs.append(_job("utb", m, f, PRIMARY, budget=int(b), budget_sources=[f"vgae_{_tag(f)}_K8"]))
        for g, b in budgets["R6_graphs"].items():
            jobs.append(_job("utb", m, "R6", g, budget=int(b), budget_sources=[f"vgae_R6_{g}_K8"]))
    return jobs


# ------------------------------------------------------------------ data and execution
class Context:
    """Active F nodes, graphs and feature matrices, loaded once per process from a data root (ZVR_OUT layout)."""

    def __init__(self, data_root: Path, epochs: int = D.VGAE_EPOCHS_MATRIX, threads: int = 4):
        self.root = Path(data_root); self.epochs = epochs; self.threads = threads
        n = pd.read_parquet(self.root / "data" / "fq2_nodes.parquet")
        self.nodes = n[n.active].sort_values("gep_id").reset_index(drop=True)
        ids = self.nodes.gep_id.values; pos = pd.Series(np.arange(len(ids)), index=ids)
        self.A, self.edges_idx = {}, {}
        for g in GRAPHS:
            e = pd.read_parquet(self.root / "graph" / f"{g}.parquet")
            self.A[g] = G.adjacency(e, ids)
            self.edges_idx[g] = np.vstack([pos.loc[e.gep_a].values, pos.loc[e.gep_b].values])
        self.X_eval, self.eval_names = self.features("R6")

    def features(self, spec: str):
        base, *opts = spec.split("|")
        kw = dict(o.split("=") for o in opts)
        return feature_matrix(self.nodes, base, tier=kw.get("tier", C.PRIMARY_TIER_CODING), solar=kw.get("solar", C.PRIMARY_SOLAR))

    def input_hashes(self) -> dict:
        files = [self.root / "data" / "fq2_nodes.parquet"] + [self.root / "graph" / f"{g}.parquet" for g in GRAPHS]
        return {f.relative_to(self.root).as_posix(): sha256_file(f) for f in files}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _evaluate_labels(ctx: Context, labels: dict, own_graph: str, has_bands: bool) -> list[dict]:
    """labels: {(K, ds_index): band or unit labels}. Units on the own graph for every entry; fixed-label re-evaluation
    on each sensitivity graph for K = 8, downstream index 0 when the own graph is the primary graph (amendment 01 §2)."""
    rows, parts = [], {}
    for (K, d), lab in labels.items():
        units = units_from_bands(lab, ctx.A[own_graph]) if has_bands else lab
        sfx = "" if K is None else f"_K{K}_d{d}"            # UTB partitions have no K or downstream seed
        parts[f"label{sfx}"] = lab; parts[f"unit{sfx}"] = units
        rows.append({"K": K, "ds_index": d, "eval_graph": own_graph, "analysis": "own_graph"} |
                    evaluate_v3(ctx.nodes, units, ctx.A[own_graph], ctx.X_eval, ctx.eval_names, lab if has_bands else None))
    ref = next((k for k in labels if k[0] in (C.BAND_K_REFERENCE, None) and k[1] in (D.DOWNSTREAM_REALISATION_INDEX, None)), None)
    if own_graph == PRIMARY and ref is not None:
        for g in SENS_GRAPHS:
            u = units_from_bands(labels[ref], ctx.A[g])
            rows.append({"K": ref[0], "ds_index": ref[1], "eval_graph": g, "analysis": "fixed_label"} |
                        evaluate_v3(ctx.nodes, u, ctx.A[g], ctx.X_eval, ctx.eval_names, labels[ref] if has_bands else None))
    return rows, parts


def execute(job: dict, ctx: Context, out: Path) -> dict:
    """Run one job into folder `out`; return extra record fields."""
    from revision.methods import nonspatial as NS
    from revision.methods.smoothing import smoothing_bands
    extra = {}
    km = seeds("downstream_kmeans")
    if job["family"] in ("neural", "neural_sens_epochs"):
        from revision.methods.neural import train
        X = None if job["features"] == "none" else ctx.features(job["features"])[0]
        sens = job["family"] == "neural_sens_epochs"        # amendment 02 §4: longer run with the main-length checkpoint
        if sens and job["checkpoint_epoch"] != ctx.epochs:
            raise RuntimeError("sensitivity checkpoint must equal the main training length")
        mu, summary = train(job["method"], X, ctx.edges_idx[job["graph"]], len(ctx.nodes), job["seed"], out / "train_log.jsonl",
                            epochs=job["epochs"] if sens else ctx.epochs, threads=ctx.threads,
                            snapshot_epochs=(job["checkpoint_epoch"],) if sens else (), snapshot_dir=out if sens else None)
        np.save(out / "embedding_mu.npy", mu); extra["training"] = summary
        if sens:
            ck = np.load(out / f"mu_epoch{job['checkpoint_epoch']:04d}.npy")
            extra["checkpoint_sha256"] = hashlib.sha256(np.ascontiguousarray(ck).tobytes()).hexdigest()
        t = time.perf_counter()
        labels = {(K, d): NS.kmeans_bands(mu, K, s) for K in C.BAND_K_GRID for d, s in enumerate(km)}
        extra["downstream_seconds"] = time.perf_counter() - t
        rows, parts = _evaluate_labels(ctx, labels, job["graph"], True)
    elif job["family"] in ("btu", "bound"):
        m = job["method"]
        if m == "kmeans":
            X = ctx.features(job["features"])[0]; labels = {(K, 0): NS.kmeans_bands(X, K, job["seed"]) for K in C.BAND_K_GRID}
        elif m.startswith("costbins"):
            l, w = ctx.nodes.fe_lcoe_usd_per_kwh.to_numpy(), ctx.nodes.fe_weight_people.to_numpy()
            labels = {(K, 0): (NS.costbins_historical(l, K) if m.endswith("historical") else NS.costbins_tie_aware(l, w, K)) for K in C.BAND_K_GRID}
        elif m.startswith("smoothing_h"):
            X = ctx.features(job["features"])[0]; h = int(m.split("_h")[1])
            labels = {(K, 0): smoothing_bands(ctx.A[job["graph"]], X, h, K, job["seed"]) for K in C.BAND_K_GRID}
        elif m == "coordinate":
            labels = {(C.BAND_K_REFERENCE, 0): NS.coordinate_bounds(ctx.nodes.lat_deg.to_numpy(), ctx.nodes.lon_deg.to_numpy(), C.BAND_K_REFERENCE, job["seed"])}
        elif m == "random":
            labels = {(C.BAND_K_REFERENCE, 0): NS.random_bounds(len(ctx.nodes), C.BAND_K_REFERENCE, job["seed"])}
        else:
            raise ValueError(m)
        rows, parts = _evaluate_labels(ctx, labels, job["graph"], True)
    elif job["family"] == "utb":
        from revision.methods import regionalisation as RG
        if RG.PYGEODA_THREADS != D.PYGEODA_THREADS:
            raise RuntimeError("pygeoda thread setting differs from amendment 01 §1.4")
        X = ctx.features(job["features"])[0]
        t = time.perf_counter()
        lab, rep = RG.regionalise(job["method"], X, ctx.nodes.lat_deg.to_numpy(), ctx.nodes.lon_deg.to_numpy(), ctx.A[job["graph"]], job["budget"])
        extra["regionalisation_seconds"] = time.perf_counter() - t; extra["regionalisation_report"] = rep
        rows, parts = _evaluate_labels(ctx, {(None, None): lab}, job["graph"], False)
    else:
        raise ValueError(job["family"])
    pd.DataFrame({"gep_id": ctx.nodes.gep_id.to_numpy()} | parts).to_parquet(out / "partitions.parquet", index=False)
    pd.DataFrame(rows).to_parquet(out / "metrics.parquet", index=False)
    return extra


# ------------------------------------------------------------------ campaign
def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": dict(sorted((d.metadata["Name"].lower(), d.version) for d in metadata.distributions()))}


def code_state(repo: Path) -> dict:
    raw = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True).stdout
    git = lambda *a: raw(*a).decode("utf-8").strip()
    files = sorted(f for f in git("ls-files", "revision", "tests_revision").splitlines() if f.endswith((".py", ".md", ".sha256")))
    h = hashlib.sha256()
    for f in files:                                       # committed blobs (bytes), so the hash identifies the commit's code
        h.update(f.encode()); h.update(raw("show", f"HEAD:{f}"))
    return {"commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--porcelain"), "code_sha256": h.hexdigest(), "files": len(files)}


class Campaign:
    def __init__(self, run_dir: Path, ctx: Context, repo: Path, allow_dirty: bool = False):
        self.dir = Path(run_dir); self.ctx = ctx; self.jobs_dir = self.dir / "jobs"
        state = {"code": code_state(repo), "inputs": ctx.input_hashes(), "environment": environment(),
                 "epochs": ctx.epochs, "torch_threads": ctx.threads, "design": {k: getattr(D, k) for k in dir(D) if k.isupper()}}
        if state["code"]["uncommitted"] and not allow_dirty:
            raise RuntimeError(f"uncommitted changes; commit before running:\n{state['code']['uncommitted']}")
        f = self.dir / "CAMPAIGN.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            for k in ("code", "inputs", "environment", "epochs", "torch_threads", "design"):
                a, b = json.dumps(rec["state"][k], sort_keys=True, default=str), json.dumps(state[k], sort_keys=True, default=str)
                if a != b:
                    raise RuntimeError(f"campaign {self.dir.name}: {k} differs from the campaign record; start a new run id")
        else:
            self.dir.mkdir(parents=True, exist_ok=False)
            f.write_text(json.dumps({"run_id": self.dir.name, "created_utc": _now(), "state": state}, indent=1, default=str), encoding="utf-8")
        for d in ("", "_failed", "_aborted"):
            (self.jobs_dir / d).mkdir(parents=True, exist_ok=True)
        for tmp in self.jobs_dir.glob(".tmp_*"):            # interrupted jobs: keep the evidence, never delete
            shutil.move(str(tmp), str(self.jobs_dir / "_aborted" / f"{tmp.name[5:]}_{int(time.time())}"))
        self.code = state["code"]

    def status(self, job) -> str:
        d = self.jobs_dir / job["job_id"]
        if (d / "DONE").exists():
            rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
            if (d / "DONE").read_text().strip() != sha256_file(d / "record.json") or any(sha256_file(d / n) != h for n, h in rec["outputs"].items()):
                raise RuntimeError(f"completed job {job['job_id']} fails verification")
            if json.dumps(rec["spec"], sort_keys=True) != json.dumps(job, sort_keys=True):
                raise RuntimeError(f"completed job {job['job_id']} has a different specification")
            return "done"
        return "failed" if (self.jobs_dir / "_failed" / f"{job['job_id']}.json").exists() else "pending"

    def run_job(self, job, rerun_failed=False, log=print) -> str:
        st = self.status(job)
        if st == "done" or (st == "failed" and not rerun_failed):
            return st
        if st == "failed":
            fail = self.jobs_dir / "_failed" / f"{job['job_id']}.json"
            fail.rename(fail.with_name(f"{fail.stem}.superseded_{int(time.time())}.json"))
        tmp = self.jobs_dir / f".tmp_{job['job_id']}"
        tmp.mkdir()
        (tmp / "spec.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
        import psutil
        t0, start = time.perf_counter(), _now()
        try:
            with PeakRSS() as mem:
                extra = execute(job, self.ctx, tmp)
        except Exception:
            (self.jobs_dir / "_failed" / f"{job['job_id']}.json").write_text(json.dumps(
                {"spec": job, "started_utc": start, "failed_utc": _now(), "traceback": traceback.format_exc()}, indent=1), encoding="utf-8")
            shutil.move(str(tmp), str(self.jobs_dir / "_aborted" / f"{job['job_id']}_{int(time.time())}"))
            log(f"FAILED {job['job_id']}")
            return "failed"
        outputs = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}
        rec = {"spec": job, "run_id": self.dir.name, "commit": self.code["commit"], "code_sha256": self.code["code_sha256"],
               "inputs": json.loads((self.dir / "CAMPAIGN.json").read_text(encoding="utf-8"))["state"]["inputs"],
               "started_utc": start, "finished_utc": _now(), "wall_seconds": time.perf_counter() - t0,
               "rss_start_mb": mem.start_mb, "rss_peak_during_job_mb": mem.peak_mb, "rss_sample_interval_s": mem.interval,
               "peak_rss_mb_process_cumulative": getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1e6 or None,
               "outputs": outputs} | extra
        (tmp / "record.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
        (tmp / "DONE").write_text(sha256_file(tmp / "record.json"), encoding="utf-8")
        final = self.jobs_dir / job["job_id"]
        tmp.rename(final)
        for p in final.iterdir():
            os.chmod(p, stat.S_IREAD)
        log(f"done {job['job_id']} {rec['wall_seconds']:.0f}s")
        return "done"

    def native_counts(self) -> pd.DataFrame:
        rows = []
        for job in phase1_jobs():
            if job["family"] == "bound" or self.status(job) != "done":
                continue
            m = pd.read_parquet(self.jobs_dir / job["job_id"] / "metrics.parquet")
            m = m[(m.analysis == "own_graph") & (m.ds_index == D.DOWNSTREAM_REALISATION_INDEX)]
            rows += [{"family": job["family"], "method": job["method"], "features": job["features"], "graph": job["graph"],
                      "K": int(r.K), "units": int(r.units)} for r in m.itertuples()]
        return pd.DataFrame(rows)

    def budgets(self) -> dict:
        f = self.dir / "budgets.json"
        pending = [j["job_id"] for j in phase1_jobs() if j["family"] != "bound" and self.status(j) != "done"]
        if pending:
            raise RuntimeError(f"{len(pending)} phase-1 jobs are not complete; budgets cannot be derived")
        b = derive_budgets(self.native_counts())
        if f.exists():
            if json.loads(f.read_text())["budgets"] != json.loads(json.dumps(b)):
                raise RuntimeError("budgets.json differs from the recomputed budgets")
        else:
            f.write_text(json.dumps({"derived_utc": _now(), "rule": "amendment 01 §1.1", "budgets": b}, indent=1), encoding="utf-8")
            os.chmod(f, stat.S_IREAD)
        return b

    def sentinel(self, log=print) -> dict:
        """Rerun the first VGAE R6 training and compare its embedding hash with the completed job's record."""
        f = self.dir / "SENTINEL.json"
        if f.exists():
            return json.loads(f.read_text())
        job = phase1_jobs()[0]
        assert job["seed_stream"] == "vgae_R6" and job["seed_index"] == 0
        rec = json.loads((self.jobs_dir / job["job_id"] / "record.json").read_text())
        from revision.methods.neural import train
        X = self.ctx.features(job["features"])[0]
        d = self.dir / "sentinel"; d.mkdir(exist_ok=False)
        _, s = train(job["method"], X, self.ctx.edges_idx[job["graph"]], len(self.ctx.nodes), job["seed"], d / "train_log.jsonl",
                     epochs=self.ctx.epochs, threads=self.ctx.threads)
        res = {"job_id": job["job_id"], "recorded_sha256": rec["training"]["embedding_sha256"], "rerun_sha256": s["embedding_sha256"],
               "identical": rec["training"]["embedding_sha256"] == s["embedding_sha256"], "checked_utc": _now()}
        matched = []                                       # amendment 02 §4: epoch-150 checkpoints equal the main embeddings
        for sj in (j for j in phase1_jobs() if j["family"] == "neural_sens_epochs"):
            main = next(j for j in phase1_jobs() if j["family"] == "neural" and j["seed_stream"] == sj["seed_stream"] and j["seed_index"] == sj["seed_index"])
            if self.status(sj) == "done" and self.status(main) == "done":
                a = json.loads((self.jobs_dir / sj["job_id"] / "record.json").read_text())["checkpoint_sha256"]
                b = json.loads((self.jobs_dir / main["job_id"] / "record.json").read_text())["training"]["embedding_sha256"]
                matched.append({"sensitivity_job": sj["job_id"], "main_job": main["job_id"], "identical": a == b})
        res["matched_checkpoints"] = matched
        res["identical"] = res["identical"] and all(m["identical"] for m in matched)
        f.write_text(json.dumps(res, indent=1), encoding="utf-8"); os.chmod(f, stat.S_IREAD)
        log(f"sentinel identical={res['identical']}")
        return res


class PeakRSS:
    """Samples this process's resident memory every `interval` seconds while a job runs (per-job memory record).
    All jobs share one process, so the process-lifetime peak cannot attribute memory to a job; the sampled peak during
    the job can (it includes the interpreter and data baseline, reported separately as rss_start_mb)."""

    def __init__(self, interval: float = 0.2):
        import threading
        import psutil
        self.proc, self.interval, self.stop_evt = psutil.Process(), interval, threading.Event()
        self.start_mb = self.peak_mb = self.proc.memory_info().rss / 1e6
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_evt.wait(self.interval):
            self.peak_mb = max(self.peak_mb, self.proc.memory_info().rss / 1e6)

    def __enter__(self):
        self.thread.start(); return self

    def __exit__(self, *exc):
        self.stop_evt.set(); self.thread.join()
        self.peak_mb = max(self.peak_mb, self.proc.memory_info().rss / 1e6)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
