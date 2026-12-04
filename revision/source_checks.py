"""Row-level consistency checks of the GEP zm-2 fields that define F/Q2, and zm-1 polygon alignment.

Expected semantics are those traced in the OnSSET source (onsset.py V.2.0 747928c; zm-2.yml
tech_code_update). Every check counts violations; none corrects data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from revision import config as C
from revision.graph import haversine_km

TECHS = ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Wind_Hybrid", "MG_Hydro")
INTERNAL_CODE = {"Grid": 1, "SA_PV": 3, "MG_Hydro": 7, "MG_PV_Hybrid": 8, "MG_Wind_Hybrid": 9}  # onsset.py L2363-2375
FINAL_CODE = {1: 2, 3: 3, 7: 7, 8: 5, 9: 6}   # tech_code_update L2672-2680; internal 1 -> 2 (new grid) when FinalElecCode2020 != 1
GRID_GEN_CAPEX_USD_PER_KW = 1441              # runner L197: grid generation capacity investment in InvestmentCost
MG_FIXED_TD_USD = 10_000                      # onsset.py L280-281: fixed mini-grid T&D investment per step


def step_checks(g: pd.DataFrame, y: int, scope: str, bad: list) -> dict:
    s = str(y)
    name = g[f"MinimumOverall{s}"].str.replace(s, "", regex=False)
    code, final = g[f"MinimumOverallCode{s}"], g[f"FinalElecCode{s}"]
    lcoe = g[f"MinimumOverallLCOE{s}"]
    tech_lcoe = g[[f"{t}{s}" for t in TECHS]].to_numpy()
    col = name.map({t: j for j, t in enumerate(TECHS)}).to_numpy(); ok = ~pd.isna(col)
    own = np.full(len(g), np.nan); own[ok] = tech_lcoe[np.where(ok)[0], col[ok].astype(int)]
    expected_final = code.map(FINAL_CODE)
    expected_final = expected_final.where(~((code == 1) & (g.FinalElecCode2020 == 1)), 1)
    inv, conn, cap, capita = g[f"InvestmentCost{s}"], g[f"NewConnections{s}"], g[f"NewCapacity{s}"], g[f"InvestmentCapita{s}"]
    tests = {
        "status_not_electrified_in_step": g[f"ElecStatusIn{s}"] != 1,
        "final_code_is_99": final == 99,
        "name_not_a_technology": ~name.isin(TECHS),
        "name_code_mismatch": name.map(INTERNAL_CODE) != code,
        "final_code_mismatch": expected_final != final,
        "lcoe_differs_from_own_technology_column": ~np.isclose(lcoe, own, rtol=0, atol=1e-12),
        "lcoe_not_row_minimum": ~np.isclose(lcoe, tech_lcoe.min(1), rtol=0, atol=1e-12),
        "lcoe_sentinel_or_generation_only": (lcoe >= C.LCOE_SENTINEL) | np.isclose(lcoe, 0.024),
        "grid_lcoe_stored_iff_grid_chosen_violated": (g[f"Grid{s}"] < C.LCOE_SENTINEL) != (code == 1),
        "investment_not_positive": ~(inv > 0),
        "new_connections_not_positive": ~(conn > 0),
        "new_capacity_not_positive": ~(cap > 0),
        "new_connections_ne_population": ~np.isclose(conn, g[f"Pop{s}"], rtol=1e-9, atol=1e-6),
        "investment_capita_ne_cost_over_connections": ~np.isclose(capita, inv / conn, rtol=1e-6),
        "grid_investment_below_generation_capex": (code == 1) & (inv < GRID_GEN_CAPEX_USD_PER_KW * cap * (1 - 1e-9)),
        "minigrid_investment_below_fixed_td": code.isin([7, 8, 9]) & (inv < MG_FIXED_TD_USD * (1 - 1e-9)),
    }
    out = {"rows": int(len(g)), "violations": {k: int(v.sum()) for k, v in tests.items()}}
    for k, v in tests.items():
        if v.any():
            bad.append(g.loc[v, ["id", "cohort"]].assign(scope=scope, step=y, check=k))
    out["technology_counts"] = {k: int(v) for k, v in name.value_counts().items()}
    out["final_code_counts"] = {int(k): int(v) for k, v in final.value_counts().items()}
    out["max_abs_lcoe_minus_own_column"] = float(np.nanmax(np.abs(lcoe - own))) if len(g) else None
    tie = (np.isclose(tech_lcoe, tech_lcoe.min(1, keepdims=True), rtol=0, atol=1e-12)).sum(1) > 1
    out["rows_with_tied_minimum_lcoe"] = int(tie.sum())
    out["wind_lcoe_below_sentinel"] = int((g[f"MG_Wind_Hybrid{s}"] < C.LCOE_SENTINEL).sum())
    by = g.assign(t=name, ipp=inv / conn, usd_per_kw=inv / cap).groupby("t")
    out["investment_per_person_usd_quantiles"] = {t: {q: float(d.ipp.quantile(v)) for q, v in (("p01", .01), ("p50", .5), ("p99", .99))} for t, d in by}
    out["investment_per_kw_usd_quantiles"] = {t: {q: float(d.usd_per_kw.quantile(v)) for q, v in (("p01", .01), ("p50", .5), ("p99", .99))} for t, d in by}
    return out


def later_step_c1(g: pd.DataFrame) -> dict:
    """C1 rows in the 2030 step: technology switches and growth investment, which Q2 excludes by definition."""
    c1 = g[g.cohort == "C1"]
    t25 = c1.MinimumOverall2025.str.replace("2025", "", regex=False); t30 = c1.MinimumOverall2030.str.replace("2030", "", regex=False)
    sw = c1.FinalElecCode2025 != c1.FinalElecCode2030
    return {"rows": int(len(c1)), "final_code_changes_2025_to_2030": int(sw.sum()),
            "technology_switches": {f"{a}->{b}": int(n) for (a, b), n in pd.crosstab(t25[sw], t30[sw]).stack().items() if n},
            "investment_2030_on_c1_rows_usd": float(c1.InvestmentCost2030.sum()),
            "new_connections_2030_on_c1_rows": float(c1.NewConnections2030.sum())}


def polygon_alignment(g: pd.DataFrame, f_ids: set) -> dict:
    import pyogrio
    import shapely

    info = pyogrio.read_info(C.gep_polygons())
    poly = pyogrio.read_dataframe(C.gep_polygons(), columns=["id", "Area", "Population"])
    out = {"crs": str(info.get("crs")), "polygons": int(len(poly)), "polygon_ids_unique": bool(poly.id.is_unique),
           "id_sets_equal": set(poly.id) == set(g.id)}
    m = g[["id", "X_deg", "Y_deg", "GridCellArea", "Pop"]].merge(poly, on="id", how="inner", validate="one_to_one")
    cen = shapely.centroid(m.geometry.values)
    cx, cy = shapely.get_x(cen), shapely.get_y(cen)
    off_m = haversine_km(m.Y_deg.values, m.X_deg.values, cy, cx) * 1000
    inside = shapely.contains_xy(m.geometry.values, m.X_deg.values, m.Y_deg.values)
    for scope, sel in (("all", np.ones(len(m), bool)), ("F", m.id.isin(f_ids).to_numpy())):
        o = off_m[sel]
        out[scope] = {"rows": int(sel.sum()),
                      "area_max_abs_diff": float(np.abs(m.Area.values[sel] - m.GridCellArea.values[sel]).max()),
                      "population_max_abs_diff": float(np.abs(m.Population.values[sel] - m.Pop.values[sel]).max()),
                      "centroid_offset_m": {q: float(np.quantile(o, v)) for q, v in (("p50", .5), ("p99", .99), ("p999", .999))} | {"max": float(o.max())},
                      "offset_gt_1m": int((o > 1).sum()), "offset_gt_10m": int((o > 10).sum()), "offset_gt_100m": int((o > 100).sum()),
                      "point_inside_polygon_share": float(inside[sel].mean()),
                      "outside_and_offset_gt_10m": int((~inside[sel] & (o > 10)).sum())}
    worst = np.argsort(-off_m)[:10]
    out["largest_offsets"] = [{"id": int(m.id.iat[i]), "offset_m": float(off_m[i]), "area_km2": float(m.Area.iat[i]), "inside": bool(inside[i]),
                               "in_F": bool(m.id.iat[i] in f_ids)} for i in worst]
    return out
