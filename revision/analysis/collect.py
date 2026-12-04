"""Read-only collection and verification of a campaign folder (ZVR_OUT/matrix_runs/<run id>).

Nothing here writes into the campaign folder. Every completed job is re-verified: DONE holds the SHA-256 of record.json,
every output listed in record.json matches its hash, and no unrecorded file is present.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

SPEC = ["job_id", "family", "method", "features", "graph", "seed_stream", "seed_index", "seed", "budget", "epochs", "checkpoint_epoch"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_job(d: Path) -> list[str]:
    """Problems with a completed job folder (empty list = verified)."""
    if not (d / "DONE").exists() or not (d / "record.json").exists():
        return ["incomplete: DONE or record.json missing"]
    problems = []
    if (d / "DONE").read_text().strip() != sha256_file(d / "record.json"):
        problems.append("DONE does not match record.json")
    rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
    for name, h in rec["outputs"].items():
        if not (d / name).exists():
            problems.append(f"missing output {name}")
        elif sha256_file(d / name) != h:
            problems.append(f"hash mismatch {name}")
    extra = {p.name for p in d.iterdir()} - set(rec["outputs"]) - {"record.json", "DONE"}
    if extra:
        problems.append(f"unrecorded files {sorted(extra)}")
    return problems


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def collect(run_dir) -> dict:
    """Campaign state, one row per completed job (spec, verification, resources), all metric rows, failures and leftovers."""
    run_dir = Path(run_dir); jd = run_dir / "jobs"
    rows, mets = [], []
    for d in sorted(p for p in jd.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        problems = verify_job(d)
        rec = _json(d / "record.json") or {}
        spec, tr = rec.get("spec", {}), rec.get("training", {})
        rows.append({k: spec.get(k) for k in SPEC} | {
            "job_dir": d.name, "verified": not problems, "problems": "; ".join(problems), "commit": rec.get("commit"),
            "code_sha256": rec.get("code_sha256"), "started_utc": rec.get("started_utc"), "finished_utc": rec.get("finished_utc"),
            "wall_seconds": rec.get("wall_seconds"), "rss_start_mb": rec.get("rss_start_mb"), "rss_peak_during_job_mb": rec.get("rss_peak_during_job_mb"),
            "train_seconds": tr.get("train_seconds"), "train_epochs": tr.get("epochs"), "train_peak_rss_mb": tr.get("peak_rss_mb"),
            "embedding_sha256": tr.get("embedding_sha256"), "checkpoint_sha256": rec.get("checkpoint_sha256"),
            "downstream_seconds": rec.get("downstream_seconds"), "regionalisation_seconds": rec.get("regionalisation_seconds"),
            "outputs": json.dumps(rec.get("outputs", {}), sort_keys=True), "spec_json": json.dumps(spec, sort_keys=True)})
        if (d / "metrics.parquet").exists() and not problems:
            m = pd.read_parquet(d / "metrics.parquet")
            for k in reversed(SPEC):
                m.insert(0, k, spec.get(k))
            mets.append(m)
    failed = [(_json(p) or {}) | {"file": p.name} for p in sorted((jd / "_failed").glob("*.json"))] if (jd / "_failed").exists() else []
    return {"campaign": _json(run_dir / "CAMPAIGN.json"), "budgets": _json(run_dir / "budgets.json"), "sentinel": _json(run_dir / "SENTINEL.json"),
            "jobs": pd.DataFrame(rows), "metrics": pd.concat(mets, ignore_index=True) if mets else pd.DataFrame(),
            "failed_active": [f for f in failed if ".superseded_" not in f["file"]], "failed_superseded": [f for f in failed if ".superseded_" in f["file"]],
            "aborted": sorted(p.name for p in (jd / "_aborted").iterdir()) if (jd / "_aborted").exists() else [],
            "tmp_leftovers": sorted(p.name for p in jd.glob(".tmp_*")),
            "run_log": (run_dir / "run_log.txt").read_text(encoding="utf-8").splitlines() if (run_dir / "run_log.txt").exists() else []}


def native_counts(metrics: pd.DataFrame) -> pd.DataFrame:
    """Native unit counts per phase-1 job and K (own graph, downstream index 0), as the runner derives budgets."""
    m = metrics[(metrics.analysis == "own_graph") & (metrics.ds_index == 0) & metrics.family.isin(["neural", "neural_sens_epochs", "btu"])]
    return m[["family", "method", "features", "graph", "K", "units"]].assign(K=lambda d: d.K.astype(int), units=lambda d: d.units.astype(int))
