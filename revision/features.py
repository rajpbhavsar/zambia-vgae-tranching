"""Feature configurations for the revision analysis (identical preprocessing for every method).

R6  full:            size, demand tier, solar resource, MV distance, first-electrification LCOE, investment per person
R5  no-LCOE:         R6 without LCOE. Still contains an OnSSET economic output (investment per person); it is NOT
                     an economic-information-free control.
X4  exogenous only:  size, demand tier, solar resource, MV distance (no OnSSET optimisation outputs)
L7  legacy-literal:  the seven submitted concepts rebuilt from GEP fields (degenerate: four collinear size
                     variables); continuity sensitivity only.

Continuous features are z-scored over the active nodes. solar="none" drops the solar-resource feature
(pre-specified sensitivity: PVOUT has a small physical range but the largest leave-one-out influence on partitions). The demand tier is binary (two OnSSET tiers);
its coding is an explicit, pre-specified option (see revision/docs/FEATURE_GRAPH_SPEC.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIER_CODINGS = ("binary01", "zscore", "exclude")
SOLAR = {"pvout": "pvout_kwh_kwp_day", "pvout_aw": "pvout_area_weighted_kwh_kwp_day", "ghi": "ghi_annual_kwh_m2"}


def _z(v: pd.Series) -> np.ndarray:
    v = v.to_numpy(dtype=float)
    sd = v.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("constant or invalid feature")
    return (v - v.mean()) / sd


def _tier(nodes: pd.DataFrame, coding: str):
    urban = (nodes.demand_tier_kwh_per_person_yr > 400).astype(float)
    if coding == "binary01":
        return urban.to_numpy()
    if coding == "zscore":
        return _z(urban)
    return None


def feature_matrix(nodes: pd.DataFrame, config: str, tier: str = "binary01", solar: str = "pvout"):
    """Return (X, names) for ACTIVE nodes in the given row order. Raises if any value is missing."""
    if not nodes.active.all():
        raise ValueError("feature matrices are defined for active (C1/C2) nodes only")
    if tier not in TIER_CODINGS:
        raise ValueError(tier)
    if solar != "none" and solar not in SOLAR:
        raise ValueError(solar)
    cols, names = [], []

    def add(name, values):
        cols.append(values); names.append(name)

    if config == "L7":
        add("log1p_pop2020", _z(np.log1p(nodes.pop2020_people)))
        add("log1p_fe_energy", _z(np.log1p(nodes.fe_energy_kwh_per_year)))
        add("ghi", _z(nodes.ghi_annual_kwh_m2))
        add("log1p_mv_dist", _z(np.log1p(nodes.mv_dist_km_gep)))
        add("fe_lcoe", _z(nodes.fe_lcoe_usd_per_kwh))
        add("log1p_fe_investment", _z(np.log1p(nodes.fe_investment_usd_step_start)))
        add("log1p_fe_connections", _z(np.log1p(nodes.fe_new_connections_people)))
    elif config in ("R6", "R5", "X4"):
        add("log1p_pop2020", _z(np.log1p(nodes.pop2020_people)))
        t = _tier(nodes, tier)
        if t is not None:
            add(f"demand_tier_{tier}", t)
        if solar != "none":
            add(f"solar_{solar}", _z(nodes[SOLAR[solar]]))
        add("log1p_mv_dist", _z(np.log1p(nodes.mv_dist_km_gep)))
        if config == "R6":
            add("fe_lcoe", _z(nodes.fe_lcoe_usd_per_kwh))
        if config in ("R6", "R5"):
            add("log_investment_per_person", _z(np.log(nodes.investment_per_fe_person_usd)))
    else:
        raise ValueError(config)
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        raise ValueError("non-finite feature values")
    return X, names
