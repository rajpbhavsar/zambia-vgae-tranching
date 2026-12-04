"""Crosswalk from GEP's nine-class Admin1 field (pre-2011 provinces) to the ten current provinces,
for maps and residual-layer reporting only (no effect on F/Q2, units or training).

Every GEP zm-2 record's centroid (X_deg, Y_deg) is assigned to the current province polygon containing it. Centroids
outside every polygon (border slivers) take the nearest polygon, with the distance reported. Counts and cluster
first-electrification (FE) population are cross-tabulated for all records, active F and the residual layer (C1/C2 outside
F), with conservation checks against the source totals.
Usage: python revision/scripts/province_crosswalk.py <ADM1 boundary file> [layer]
(the analysis used GADM 4.1 `gadm41_ZMB.gpkg`, layer ADM_ADM_1; GADM licence: academic
non-commercial use, no redistribution, so it is not stored in the repository).
Output: ZVR_OUT/stage4_1/province_crosswalk/"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import numpy as np
import pandas as pd

from revision import config as C


def main(path: str, layer: str = "ADM_ADM_1"):
    out = C.output_dir() / "stage4_1" / "province_crosswalk"; out.mkdir(parents=True, exist_ok=False)
    adm = gpd.read_file(path, layer=layer)[["NAME_1", "geometry"]].rename(columns={"NAME_1": "province_current"})
    g = pd.read_csv(C.gep_csv(), usecols=["id", "X_deg", "Y_deg", "Admin1", "ElecStart", "ElecStatusIn2025", "NewConnections2025", "NewConnections2030"])
    g["cohort"] = np.select([g.ElecStart == 1, g.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")
    g["fe_pop"] = np.select([g.cohort == "C1", g.cohort == "C2"], [g.NewConnections2025, g.NewConnections2030], 0.0)
    pts = gpd.GeoDataFrame(g[["id"]], geometry=gpd.points_from_xy(g.X_deg, g.Y_deg), crs="EPSG:4326")
    j = gpd.sjoin(pts, adm, predicate="within", how="left").drop(columns="index_right")
    if j.id.duplicated().any():
        raise RuntimeError("a centroid falls in more than one province polygon")
    miss = j.province_current.isna()
    near = gpd.sjoin_nearest(pts[miss.values].to_crs(C.EQUAL_AREA_CRS), adm.to_crs(C.EQUAL_AREA_CRS), distance_col="dist_m", how="left")
    near = near[~near.id.duplicated()]
    g["province_current"] = j.province_current.values
    g.loc[miss.values, "province_current"] = near.province_current.values
    g["assigned_by"] = np.where(miss.values, "nearest", "within")
    nodes = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet", columns=["gep_id", "active"])
    act = set(nodes.gep_id[nodes.active]); inF = set(nodes.gep_id)
    scopes = {"all_records": np.ones(len(g), bool), "F_active": g.id.isin(act).to_numpy(),
              "residual_C1C2_outside_F": ((g.cohort != "C0") & ~g.id.isin(inF)).to_numpy()}
    summary = {"boundary_file": Path(path).name, "boundary_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "layer": layer,
               "gep_admin1_classes": sorted(g.Admin1.unique().tolist()), "current_provinces": sorted(adm.province_current.tolist()),
               "assigned_nearest": int(miss.sum()), "nearest_distance_m": {q: float(near.dist_m.quantile(v)) for q, v in (("p50", .5), ("p99", .99))} | {"max": float(near.dist_m.max())} if miss.any() else {}}
    for name, m in scopes.items():
        s = g[m]
        ct_n = pd.crosstab(s.Admin1, s.province_current)
        ct_p = s.pivot_table(index="Admin1", columns="province_current", values="fe_pop", aggfunc="sum", fill_value=0.0)
        ct_n.to_csv(out / f"crosswalk_counts_{name}.csv"); ct_p.to_csv(out / f"crosswalk_fe_population_{name}.csv")
        diag = {a: float(ct_p.loc[a, a]) / float(ct_p.loc[a].sum()) if a in ct_p.columns and ct_p.loc[a].sum() > 0 else None for a in ct_p.index}
        summary[name] = {"records": int(m.sum()), "fe_population": float(s.fe_pop.sum()),
                         "conservation_records": int(ct_n.to_numpy().sum()) == int(m.sum()),
                         "conservation_fe_population_abs_diff": float(abs(ct_p.to_numpy().sum() - s.fe_pop.sum())),
                         "same_name_fe_population_share_by_admin1": diag,
                         "muchinga_from": {a: float(ct_p.loc[a, "Muchinga"]) for a in ct_p.index if "Muchinga" in ct_p.columns and ct_p.loc[a, "Muchinga"] > 0},
                         "records_by_current_province": s.province_current.value_counts().to_dict()}
    resid = pd.read_csv(C.output_dir() / "data" / "residual_dispersed_layer.csv")
    summary["residual_layer_file_conserves"] = {"clusters": int(resid.clusters.sum()) == summary["residual_C1C2_outside_F"]["records"],
                                                "fe_population_abs_diff": float(abs(resid.fe_population_people.sum() - summary["residual_C1C2_outside_F"]["fe_population"]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
