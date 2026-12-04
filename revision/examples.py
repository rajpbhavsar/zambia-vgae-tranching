"""Rule-based selection of the four illustrative units (amendment 01 §4).

Applied to the medoid VGAE R6 realisation (K = 8, downstream seed index 0). Deterministic: every ranking ends with
the smallest member GEP id, so the result does not depend on unit label values or row order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from revision import design as D
from revision.metrics import unit_table

ROLES = ("typical", "high_population", "technology_heterogeneous", "spatially_economically_extreme")


def percentile_ranks(t: pd.DataFrame, cols) -> pd.DataFrame:
    """Mid-rank percentiles in (0, 1) among all units."""
    return pd.DataFrame({c: (t[c].rank(method="average") - 0.5) / len(t) for c in cols}, index=t.index)


def select_examples(nodes: pd.DataFrame, units) -> pd.DataFrame:
    """Return the four selected units with their criterion value and percentiles among all units."""
    t = unit_table(units, nodes.fe_lcoe_usd_per_kwh, nodes.fe_weight_people, nodes.lat_deg, nodes.lon_deg, nodes.gep_id, nodes.fe_technology)
    pct = percentile_ranks(t, ["n_clusters", "fe_population", "mean_lcoe", "lcoe_sd", "extent_km", "dominant_share"])
    keys = {
        "typical": ((pct[["n_clusters", "fe_population", "lcoe_sd", "extent_km"]] - 0.5) ** 2).sum(1),   # ascending
        "high_population": -t.fe_population,
        "technology_heterogeneous": t.dominant_share,                                                     # then larger population
        "spatially_economically_extreme": -(pct.extent_km + pct.lcoe_sd) / 2,
    }
    eligible = t.index[t.n_clusters >= D.EXAMPLE_MIN_CLUSTERS]
    chosen, rows = [], []
    for role in ROLES:
        cand = pd.DataFrame({"k": keys[role], "pop": -t.fe_population, "gid": t.min_gep_id}).loc[eligible].drop(index=chosen)
        order = ["k", "pop", "gid"] if role == "technology_heterogeneous" else ["k", "gid"]
        u = cand.sort_values(order, kind="stable").index[0]
        chosen.append(u)
        rows.append({"role": role, "unit": u, "criterion": float(keys[role][u]), **t.loc[u].to_dict(),
                     **{f"pct_{c}": float(pct.at[u, c]) for c in pct.columns}})
    return pd.DataFrame(rows)


def window(nodes: pd.DataFrame, units, unit) -> dict:
    """Map window: the unit's bounding box plus 10% of its larger side (at least 5 km) on every side, in degrees."""
    m = np.asarray(units) == unit
    lat, lon = nodes.lat_deg.to_numpy()[m], nodes.lon_deg.to_numpy()[m]
    lat0 = np.radians(lat.mean()); kx, ky = 111.32 * np.cos(lat0), 110.57
    side_km = max((lon.max() - lon.min()) * kx, (lat.max() - lat.min()) * ky)
    margin = max(D.EXAMPLE_WINDOW_MARGIN_FRAC * side_km, D.EXAMPLE_WINDOW_MIN_MARGIN_KM)
    return {"lon_min": float(lon.min() - margin / kx), "lon_max": float(lon.max() + margin / kx),
            "lat_min": float(lat.min() - margin / ky), "lat_max": float(lat.max() + margin / ky)}
