"""Content validation of a registered line layer (fetch_map_layers.validate_lines) on synthetic data: a valid layer inside Zambia
passes; a layer outside Zambia, a point layer and an unreadable file fail. No network access and no real layer are used."""
import sys
import zipfile
from pathlib import Path

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, Point, box  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision" / "scripts"))
import fetch_map_layers as F  # noqa: E402

ZMB = box(21.9, -18.1, 33.8, -8.1)


def _zip(tmp, gdf, name):
    d = tmp / name; d.mkdir(); gdf.to_file(d / f"{name}.shp")
    z = tmp / f"{name}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in d.iterdir():
            zf.write(f, f.name)
    return z


def test_valid_lines_inside_zambia_pass(tmp_path):
    g = gpd.GeoDataFrame({"voltage": [11, 33]}, geometry=[LineString([(28.0, -15.0), (28.5, -15.2)]), LineString([(30.0, -12.0), (30.4, -12.3)])], crs="EPSG:4326")
    r = F.validate_lines(_zip(tmp_path, g, "ok"), ZMB)
    assert r["passed"] and r["features"] == 2 and r["share_features_intersecting_zambia"] == 1.0 and r["total_length_km"] > 0


def test_lines_outside_zambia_fail(tmp_path):
    g = gpd.GeoDataFrame({"v": [1]}, geometry=[LineString([(0.0, 50.0), (1.0, 51.0)])], crs="EPSG:4326")
    r = F.validate_lines(_zip(tmp_path, g, "far"), ZMB)
    assert not r["passed"] and not r["extent_inside_zambia_bbox"]


def test_points_fail(tmp_path):
    g = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(28.0, -15.0)], crs="EPSG:4326")
    assert not F.validate_lines(_zip(tmp_path, g, "pts"), ZMB)["passed"]


def test_unreadable_file_fails(tmp_path):
    z = tmp_path / "junk.zip"; z.write_bytes(b"not a zip")
    r = F.validate_lines(z, ZMB)
    assert r["readable"] is False and not r["passed"]
