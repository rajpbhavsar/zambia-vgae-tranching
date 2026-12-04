"""Write a source-to-result dependency record: for every pipeline step, the script hash, input hashes, output hashes,
the git commit and the environment. Output: ZVR_OUT/PROVENANCE.json"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from revision import config as C

STEPS = [
    ("build_data", "revision/scripts/build_data.py", ["$ZVR_GEP_CSV", "$ZVR_GEP_POLYGONS", "$ZVR_DRE_CSV"], ["data"]),
    ("feature_checks", "revision/scripts/feature_checks.py", ["data/fq2_nodes.parquet"], ["spec/feature_checks.json"]),
    ("graph_spec", "revision/scripts/graph_spec.py", ["data/fq2_nodes.parquet"], ["graph"]),
    ("preflight_neural", "revision/scripts/preflight_neural.py", ["data/fq2_nodes.parquet", "graph/primary_union8.parquet"], ["preflight/neural"]),
    ("preflight_regionalisation", "revision/scripts/preflight_regionalisation.py",
     ["data/fq2_nodes.parquet", "graph/primary_union8.parquet", "preflight/neural/preflight_neural.json"],
     ["preflight/regionalisation/preflight_regionalisation.json", "preflight/regionalisation/redcap_partition.parquet",
      "preflight/regionalisation/skater_partition.parquet"]),
    ("preflight_threads", "revision/scripts/preflight_threads.py", ["data/fq2_nodes.parquet", "graph/primary_union8.parquet"],
     ["preflight/regionalisation/thread_determinism.json"]),
    ("experiment_matrix", "revision/scripts/experiment_matrix.py", [], ["matrix/experiment_matrix.csv"]),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files(base: Path, rel: str) -> dict:
    p = base / rel
    targets = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else ([p] if p.exists() else [])
    return {str(t.relative_to(base)).replace("\\", "/"): sha256(t) for t in targets}


def mtimes(base: Path, names) -> dict:
    """Output modification times (UTC), so outputs can be related to the commit history."""
    return {k: datetime.fromtimestamp((base / k).stat().st_mtime, timezone.utc).isoformat(timespec="seconds") for k in names}


def main():
    out, repo = C.output_dir(), C.REPO_ROOT
    env = {"ZVR_GEP_CSV": C.gep_csv(), "ZVR_GEP_POLYGONS": C.gep_polygons(), "ZVR_DRE_CSV": C.dre_csv()}
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout.strip().splitlines()
    rec = {"branch_commit": commit, "uncommitted_paths": dirty, "python": platform.python_version(), "platform": platform.platform(),
           "packages": {d: metadata.version(d) for d in ("numpy", "pandas", "scipy", "scikit-learn", "geopandas", "shapely", "pyarrow",
                                                          "torch", "torch_geometric", "pygeoda", "psutil") if _has(d)},
           "steps": []}
    # every tracked code file, because step scripts import revision/ modules that the script hash alone does not cover
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "revision", "tests_revision"], capture_output=True, text=True).stdout.split()
    rec["code_sha256"] = {f: sha256(repo / f) for f in tracked if f.endswith(".py")}
    missing = []
    for name, script, inputs, outputs in STEPS:
        ins = {}
        for i in inputs:
            if i.startswith("$"):
                pth = env[i[1:]]; ins[i] = {"path": str(pth), "sha256": sha256(pth)}
            else:
                ins |= files(out, i)
        outs = {k: v for o in outputs for k, v in files(out, o).items()}
        missing += [f"{name}: {o}" for o in outputs if not (out / o).exists()]
        rec["steps"].append({"step": name, "script": script, "script_sha256": sha256(repo / script), "inputs": ins,
                             "outputs": outs, "outputs_mtime_utc": mtimes(out, outs)})
    rec["missing_outputs"] = missing
    (out / "PROVENANCE.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"steps recorded: {len(rec['steps'])}; commit {commit}; uncommitted paths: {len(dirty)}; code files: {len(rec['code_sha256'])}; "
          f"missing outputs: {missing}")


def _has(dist):
    try:
        metadata.version(dist); return True
    except metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
