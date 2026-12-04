"""Fetch and verify the openly licensed map layers for F1 (no layer is stored in the repository).

  python revision/scripts/fetch_map_layers.py [--layer NAME]   download into ZVR_OUT/external_layers/<layer>/ (each a new folder)
  python revision/scripts/fetch_map_layers.py --layer NAME --from-file PATH   register a manually downloaded file (same hashing and provenance)
  python revision/scripts/fetch_map_layers.py --verify          re-hash the stored files against PROVENANCE.json
  python revision/scripts/fetch_map_layers.py --validate NAME   (re)run the content checks of a registered line layer and record them

A layer marked "validate": "lines" is checked for content after registration (validate_lines): readable, CRS present, line geometries
only, no null or invalid geometries, extent inside Zambia, at least 95% of features intersecting Zambia, plus feature count, length
and attribute summary. Only a layer whose PROVENANCE.json records content_validation.passed = true may be drawn on a figure.

Layers (licences checked at the source on retrieval; recorded in PROVENANCE.json):
- geoBoundaries gbOpen ZMB ADM1 and ADM2, release commit 9469f09 (CC BY 4.0; Runfola et al. 2020, PLoS ONE 15(4): e0231866).
- Natural Earth 10m populated places (public domain).
- Zambia Overhead MV Distribution Lines, mapped by ZESCO (World Bank Group, energydata.info; CC0 1.0; data period 2020-2022,
  released 2022). Used only for an alternative layout of Fig 1. It shows observed, published MV infrastructure. It is not the
  network GEP used as input, and not a planned network.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(os.environ.get("ZVR_OUT", Path(__file__).resolve().parents[2] / "outputs")) / "external_layers"
GB = "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/ZMB/{lvl}/geoBoundaries-ZMB-{lvl}_simplified.geojson"
LAYERS = {
    "geoboundaries_ZMB_ADM1": {"url": GB.format(lvl="ADM1"), "meta": "https://www.geoboundaries.org/api/current/gbOpen/ZMB/ADM1/"},
    "geoboundaries_ZMB_ADM2": {"url": GB.format(lvl="ADM2"), "meta": "https://www.geoboundaries.org/api/current/gbOpen/ZMB/ADM2/"},
    "naturalearth_10m_populated_places": {"url": "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_populated_places.zip", "meta": None,
                                          "licence": "public domain (Natural Earth terms of use)"},
    "zesco_mv_overhead_lines": {"url": "https://energydata.info/dataset/4873edb3-10c2-4c82-a99f-9a922d45a94d/resource/869bb1ac-d1eb-4a90-9910-3ae4ada975f5/"
                                       "download/distribution_medium_voltage_overhead_line_network.zip",
                                "meta": None, "ckan": "https://energydata.info/api/3/action/package_show?id=zambia-overhead-mv-distribution-lines",
                                "validate": "lines"},
}
ZMB_BBOX = (21.9, -18.1, 33.8, -8.1)        # lon/lat bounds of Zambia (approximate, for the extent check)
CKAN_KEYS = ("title", "notes", "license_id", "license_title", "license_url", "start_date", "end_date", "release_date", "status", "group", "author",
             "metadata_created", "metadata_modified", "country_code")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "zvr-research/1.0"}), timeout=120) as r:
        return r.read()


def fetch(only: str | None = None, from_file: Path | None = None):
    for name, spec in LAYERS.items():
        if only and name != only:
            continue
        d = OUT / name
        data = from_file.read_bytes() if from_file else get(spec["url"])  # fetch before creating the folder, so a failure leaves nothing
        d.mkdir(parents=True, exist_ok=False)                      # each download in its own new folder
        f = d / spec["url"].rsplit("/", 1)[1]; f.write_bytes(data)
        prov = {"layer": name, "url": spec["url"], "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "retrieval": f"manual download registered from {from_file.name}" if from_file else "scripted download",
                "files": {f.name: {"sha256": sha(f), "bytes": f.stat().st_size}}}
        if spec.get("ckan"):
            m = json.loads(get(spec["ckan"]))["result"]
            prov["source_metadata"] = {k: m.get(k) for k in CKAN_KEYS}
            prov["source_metadata"]["resource"] = [{k: r.get(k) for k in ("name", "format", "url", "size", "created", "last_modified")} for r in m["resources"]]
            prov["licence"] = f"{m.get('license_title')} ({m.get('license_url')})"
            prov["citation"] = ("World Bank Group (2022). Zambia Overhead MV Distribution Lines (overhead MV lines mapped by ZESCO). "
                                "energydata.info, dataset zambia-overhead-mv-distribution-lines. CC0 1.0.")
        elif spec["meta"]:
            m = json.loads(get(spec["meta"]))
            prov["source_metadata"] = {k: m.get(k) for k in ("boundaryID", "boundaryYearRepresented", "boundaryType", "boundaryCanonical", "boundarySource",
                                                             "boundaryLicense", "licenseSource", "sourceDataUpdateDate", "buildDate", "admUnitCount")}
            prov["licence"] = m.get("boundaryLicense")
            prov["citation"] = "Runfola, D. et al. (2020) geoBoundaries: A global database of political administrative boundaries. PLoS ONE 15(4): e0231866."
        else:
            prov["licence"] = spec["licence"]
            with zipfile.ZipFile(f) as z:
                ver = [n for n in z.namelist() if n.endswith("VERSION.txt")]
                prov["version"] = z.read(ver[0]).decode().strip() if ver else None
            prov["citation"] = "Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com."
        (d / "PROVENANCE.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
        print(name, prov["licence"], prov.get("version") or prov["source_metadata"].get("boundaryYearRepresented") or prov["source_metadata"].get("release_date"))
        if spec.get("validate") == "lines":
            validate(name)


def zambia_boundary():
    """Union of the registered geoBoundaries ADM1 polygons (EPSG:4326), or None if that layer is not present."""
    import geopandas as gpd
    f = next((OUT / "geoboundaries_ZMB_ADM1").glob("*.geojson"), None)
    return None if f is None else gpd.read_file(f).to_crs("EPSG:4326").union_all()


def validate_lines(path: Path, boundary=None, bbox=ZMB_BBOX, min_inside=0.95) -> dict:
    """Content checks for a line layer (zip of a shapefile, GeoJSON or GeoPackage). Returns a JSON-serialisable record."""
    import geopandas as gpd
    import numpy as np
    src = f"zip://{path}" if str(path).lower().endswith(".zip") else str(path)
    r = {"file": Path(path).name, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        g = gpd.read_file(src)
    except Exception as e:                                                       # unreadable archive or format
        return r | {"readable": False, "error": repr(e), "passed": False}
    r |= {"readable": True, "features": int(len(g)), "crs": None if g.crs is None else g.crs.to_string(),
          "columns": [c for c in g.columns if c != "geometry"], "geometry_types": sorted(map(str, g.geom_type.dropna().unique()))}
    r["null_or_empty_geometries"] = int((g.geometry.isna() | g.geometry.is_empty).sum())
    r["invalid_geometries"] = int((~g.geometry.dropna().is_valid).sum())
    ok = r["features"] > 0 and r["crs"] is not None and set(r["geometry_types"]) <= {"LineString", "MultiLineString"} and r["null_or_empty_geometries"] == 0
    if r["crs"] is not None and r["features"]:
        w = g.to_crs("EPSG:4326"); b = [float(v) for v in w.total_bounds]
        r["bounds_lonlat"] = [round(v, 4) for v in b]
        r["extent_inside_zambia_bbox"] = bool(b[0] >= bbox[0] - 0.5 and b[1] >= bbox[1] - 0.5 and b[2] <= bbox[2] + 0.5 and b[3] <= bbox[3] + 0.5)
        if boundary is not None:
            r["share_features_intersecting_zambia"] = float(np.mean(w.geometry.intersects(boundary.buffer(0.05))))
        r["total_length_km"] = round(float(w.to_crs("ESRI:102022").length.sum() / 1000), 1)
        dates = [c for c in r["columns"] if any(k in c.lower() for k in ("date", "year", "time"))]
        r["date_like_columns"] = {c: [str(w[c].min()), str(w[c].max())] for c in dates if w[c].notna().any()}
        ok = ok and r["extent_inside_zambia_bbox"] and r.get("share_features_intersecting_zambia", 1.0) >= min_inside
    r["passed"] = bool(ok and r["invalid_geometries"] == 0)
    return r


def validate(name: str) -> dict:
    d = OUT / name; prov = json.loads((d / "PROVENANCE.json").read_text(encoding="utf-8"))
    (fn,) = prov["files"]
    res = validate_lines(d / fn, zambia_boundary())
    prov["content_validation"] = res
    (d / "PROVENANCE.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    print(name, "content validation:", "PASSED" if res["passed"] else "FAILED", {k: res.get(k) for k in ("features", "crs", "geometry_types", "invalid_geometries",
          "extent_inside_zambia_bbox", "share_features_intersecting_zambia", "total_length_km")})
    return res


def verify() -> bool:
    ok = True
    for name in LAYERS:
        if not (OUT / name / "PROVENANCE.json").exists():
            print(name, "not downloaded"); continue
        prov = json.loads((OUT / name / "PROVENANCE.json").read_text(encoding="utf-8"))
        for fn, meta in prov["files"].items():
            same = sha(OUT / name / fn) == meta["sha256"]; ok &= same
            print(name, fn, "ok" if same else "HASH MISMATCH")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--validate" in a:
        sys.exit(0 if validate(a[a.index("--validate") + 1])["passed"] else 1)
    sys.exit(0 if verify() else 1) if "--verify" in a else fetch(a[a.index("--layer") + 1] if "--layer" in a else None,
                                                               Path(a[a.index("--from-file") + 1]) if "--from-file" in a else None)
