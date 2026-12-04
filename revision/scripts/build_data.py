"""Build the production F/Q2 dataset from the official source files.

Environment: ZVR_GEP_CSV, ZVR_GEP_POLYGONS, ZVR_DRE_CSV, ZVR_OUT (see revision/config.py).
Outputs (ZVR_OUT/data/): fq2_nodes.parquet, fq2_exclusions.parquet, dre_gep_overlaps.parquet, fq2_reconciliation.json,
fq2_coverage.csv, residual_dispersed_layer.csv, fq2_data_dictionary.csv, inputs_sha256.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from revision import config as C
from revision import data_fq2 as D


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    out = C.output_dir() / "data"; out.mkdir(parents=True, exist_ok=True)
    inputs = {"gep_csv": C.gep_csv(), "gep_polygons_shp": C.gep_polygons(), "dre_csv": C.dre_csv()}
    shp = C.gep_polygons()
    for ext in (".dbf", ".shx", ".prj"):
        inputs[f"gep_polygons{ext}"] = shp.with_suffix(ext)
    hashes = {k: {"path": str(v), "sha256": sha256(v), "bytes": v.stat().st_size} for k, v in inputs.items()}
    t = time.time()
    gep = D.load_gep(C.gep_csv())
    dre = pd.read_csv(C.dre_csv(), usecols=["geohash", "pv_value", "population"], low_memory=False)
    pairs_path = out / "dre_gep_overlaps.parquet"
    pairs = D.compute_overlaps(C.gep_polygons(), C.dre_csv())
    pairs.to_parquet(pairs_path, index=False)
    nodes, excl, rec, _ = D.build_fq2(gep, pairs, dre)
    nodes.to_parquet(out / "fq2_nodes.parquet", index=False)
    excl.to_parquet(out / "fq2_exclusions.parquet", index=False)
    D.coverage_table(gep, nodes).to_csv(out / "fq2_coverage.csv")
    D.residual_dispersed_layer(gep, nodes).to_csv(out / "residual_dispersed_layer.csv", index=False)
    D.dictionary_frame().to_csv(out / "fq2_data_dictionary.csv", index=False)
    rec["build_seconds"] = round(time.time() - t, 1)
    (out / "fq2_reconciliation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    (out / "inputs_sha256.json").write_text(json.dumps(hashes, indent=1), encoding="utf-8")
    outputs = {p.name: sha256(p) for p in sorted(out.glob("*")) if p.name != "outputs_sha256.json"}
    (out / "outputs_sha256.json").write_text(json.dumps(outputs, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
