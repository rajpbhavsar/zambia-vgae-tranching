"""Paths, constants and fixed design parameters for the revision analysis.

Third-party source files are never stored in the repository. Their locations are read from
environment variables so that the code can run on any machine holding private copies.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path | None = None) -> Path:
    value = os.environ.get(name)
    if value:
        return Path(value)
    if default is None:
        raise KeyError(f"environment variable {name} is not set")
    return default


def gep_csv() -> Path:
    """GEP v2 zm-2 scenario 2_1_0_0_0_0 full results (official download)."""
    return _env_path("ZVR_GEP_CSV")


def gep_polygons() -> Path:
    """GEP cluster polygons (zm-1 Zambia_final_clusters.shp); ids identical to zm-2."""
    return _env_path("ZVR_GEP_POLYGONS")


def dre_csv() -> Path:
    """Official World Bank DRE Atlas Zambia settlements export (24,552 rows, with polygons)."""
    return _env_path("ZVR_DRE_CSV")


def output_dir() -> Path:
    path = _env_path("ZVR_OUT", REPO_ROOT / "outputs")
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---- source-model constants (OnSSET / GEP v2; see revision/docs/FEATURE_GRAPH_SPEC.md) ----
DISCOUNT_RATE = 0.08                      # gep-onsset runner.py L189
STEP_START_YEAR = {2025: 2020, 2030: 2025}
LCOE_HORIZON_YEARS = {2025: 11, 2030: 6}  # project_life = 2030 - step_start + 1
LCOE_SENTINEL = 99.0                      # technology LCOE not stored (did not win / not considered)
EARTH_RADIUS_KM = 6371.0
EQUAL_AREA_CRS = "ESRI:102022"            # Africa Albers equal-area

# ---- fixed design parameters (set in the analysis protocol, PROTOCOL.md, before the experimental runs) ----
K_NEIGHBOURS = 8
K_SENSITIVITY = (4, 16)
EDGE_CAP_KM = 20.0
BAND_K_REFERENCE = 8
BAND_K_GRID = (4, 6, 8, 12, 16)
KMEANS_N_INIT = 20
MASTER_SEED = 20261103
N_SEEDS_PRIMARY = 30
N_SEEDS_SECONDARY = 10
VGAE_HIDDEN = 32
VGAE_LATENT = 8
VGAE_LR = 0.01
VGAE_EPOCHS = 150
PRIMARY_FEATURES = "R6"
PRIMARY_TIER_CODING = "binary01"   # pre-specified from feature geometry only (FEATURE_GRAPH_SPEC.md §3.1); sensitivities: exclude, zscore
PRIMARY_SOLAR = "pvout"            # FEATURE_GRAPH_SPEC.md §3.2; sensitivity: ghi
