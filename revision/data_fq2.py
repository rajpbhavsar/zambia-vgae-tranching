"""Production F/Q2 dataset.

F  : GEP zm-2 population clusters whose polygon (zm-1 shapefile; ids, areas and populations identical to
     zm-2) intersects at least one DRE Atlas settlement polygon.
Q2 : cluster first-electrification population and its step quantities. C1 clusters (first electrified in
     the 2025 step) take 2025-step values; C2 clusters (2030 step) take 2030-step values. C0 clusters
     (electrified at the 2020 start) have undefined Q2 quantities and are geographic context only.

Scope limits (must be stated wherever results are reported): F holds 41.0% of national cluster
first-electrification population, 81.5% of grid, 66.9% of PV mini-grid and 4.5% of stand-alone PV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from revision import config as C

GEP_COLUMNS = [
    "id", "X_deg", "Y_deg", "Admin1", "IsUrban", "GridCellArea", "Pop2020", "Pop2025", "Pop2030", "ElecPopCalib",
    "ElecStart", "ElecStatusIn2025", "ElecStatusIn2030", "FinalElecCode2025", "FinalElecCode2030",
    "NewConnections2025", "NewConnections2030", "EnergyPerSettlement2025", "EnergyPerSettlement2030",
    "InvestmentCost2025", "InvestmentCost2030", "MinimumOverall2025", "MinimumOverall2030",
    "MinimumOverallLCOE2025", "MinimumOverallLCOE2030", "Grid2025", "Grid2030", "SA_PV2025", "SA_PV2030",
    "MG_PV_Hybrid2025", "MG_PV_Hybrid2030", "MG_Hydro2025", "MG_Hydro2030", "GHI", "CurrentMVLineDist",
]
COUNTERFACTUAL = {"grid": "Grid", "sa_pv": "SA_PV", "mg_pv": "MG_PV_Hybrid", "mg_hydro": "MG_Hydro"}
STEP_QUANTITIES = {
    "fe_population_people": "Pop",
    "fe_new_connections_people": "NewConnections",
    "fe_energy_kwh_per_year": "EnergyPerSettlement",
    "fe_investment_usd_step_start": "InvestmentCost",
    "fe_lcoe_usd_per_kwh": "MinimumOverallLCOE",
}


def load_gep(path) -> pd.DataFrame:
    g = pd.read_csv(path, usecols=GEP_COLUMNS, low_memory=False)
    if g.id.duplicated().any():
        raise ValueError("duplicate GEP ids")
    g["cohort"] = np.select([g.ElecStart == 1, g.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")
    return g


def compute_overlaps(gep_polygons_path, dre_csv_path) -> pd.DataFrame:
    """All intersecting (GEP cluster, DRE settlement) polygon pairs with equal-area overlap areas."""
    import geopandas as gpd
    from shapely import wkt

    poly = gpd.read_file(gep_polygons_path, columns=["id"])[["id", "geometry"]]
    dre = pd.read_csv(dre_csv_path, usecols=["geohash", "geometry"], low_memory=False)
    dre = gpd.GeoDataFrame(dre[["geohash"]], geometry=dre.geometry.apply(wkt.loads), crs="EPSG:4326")
    poly = poly.to_crs(C.EQUAL_AREA_CRS); dre = dre.to_crs(C.EQUAL_AREA_CRS)
    j = gpd.sjoin(dre, poly, predicate="intersects", how="inner")[["geohash", "id", "index_right"]]
    dg = dre.geometry.loc[j.index].values; pg = poly.geometry.loc[j.index_right].values
    inter = gpd.GeoSeries(dg, crs=C.EQUAL_AREA_CRS).intersection(gpd.GeoSeries(pg, crs=C.EQUAL_AREA_CRS), align=False)
    out = pd.DataFrame({"gep_id": j.id.values, "geohash": j.geohash.values, "overlap_km2": inter.area.values / 1e6,
                        "gep_area_km2": gpd.GeoSeries(pg).area.values / 1e6, "dre_area_km2": gpd.GeoSeries(dg).area.values / 1e6})
    return out[out.overlap_km2 > 0].sort_values(["gep_id", "geohash"]).reset_index(drop=True)


def _by_step(df: pd.DataFrame, stem: str) -> np.ndarray:
    return np.select([df.fe_step == 2025, df.fe_step == 2030], [df[f"{stem}2025"], df[f"{stem}2030"]], np.nan)


def build_fq2(gep: pd.DataFrame, pairs: pd.DataFrame, dre: pd.DataFrame):
    """Return (nodes, exclusions, reconciliation, attribution)."""
    universe = set(pairs.gep_id)
    in_f = gep.id.isin(universe)
    exclusions = gep.loc[~in_f, ["id", "cohort"]].rename(columns={"id": "gep_id"}).assign(
        reason="cluster polygon intersects no DRE settlement polygon")
    f = gep[in_f].copy()
    f["active"] = f.cohort != "C0"
    f["fe_step"] = np.select([f.cohort == "C1", f.cohort == "C2"], [2025, 2030], 0).astype(int)
    for out, stem in STEP_QUANTITIES.items():
        f[out] = _by_step(f, stem)
    f["fe_technology"] = pd.Series(np.select([f.fe_step == 2025, f.fe_step == 2030],
                                             [f.MinimumOverall2025.str.replace("2025", "", regex=False),
                                              f.MinimumOverall2030.str.replace("2030", "", regex=False)], ""), index=f.index).replace("", None)
    f["fe_tech_code"] = _by_step(f, "FinalElecCode")
    f["fe_lcoe_horizon_years"] = f.fe_step.map(C.LCOE_HORIZON_YEARS)
    start = f.fe_step.map(C.STEP_START_YEAR)
    f["fe_investment_pv2020_usd"] = f.fe_investment_usd_step_start / (1 + C.DISCOUNT_RATE) ** (start - 2020)
    f["fe_weight_people"] = f.fe_new_connections_people.fillna(0.0)
    f["demand_tier_kwh_per_person_yr"] = f.fe_energy_kwh_per_year / f.fe_new_connections_people
    f["investment_per_fe_person_usd"] = f.fe_investment_usd_step_start / f.fe_new_connections_people
    for key, stem in COUNTERFACTUAL.items():
        v = _by_step(f, stem)
        f[f"cf_lcoe_{key}_usd_per_kwh"] = np.where(v >= C.LCOE_SENTINEL, np.nan, v)

    # PVOUT attribution: largest-overlap DRE polygon (ties broken by geohash), plus diagnostics
    p = pairs.merge(dre[["geohash", "pv_value"]], on="geohash", how="left")
    p["frac_of_gep"] = (p.overlap_km2 / p.gep_area_km2).clip(upper=1.0)
    p["frac_of_dre"] = (p.overlap_km2 / p.dre_area_km2).clip(upper=1.0)
    best = p.sort_values(["gep_id", "overlap_km2", "geohash"], ascending=[True, False, True]).drop_duplicates("gep_id")
    comp = p.groupby("gep_id").agg(n_dre_overlaps=("geohash", "nunique"), pvout_min=("pv_value", "min"), pvout_max=("pv_value", "max"))
    aw = p.assign(w=p.overlap_km2 * p.pv_value).groupby("gep_id").apply(lambda d: d.w.sum() / d.overlap_km2.sum(), include_groups=False)
    attribution = best[["gep_id", "geohash", "pv_value", "frac_of_gep", "frac_of_dre"]].rename(
        columns={"geohash": "dre_primary_geohash", "pv_value": "pvout_kwh_kwp_day", "frac_of_gep": "pvout_overlap_frac_of_gep",
                 "frac_of_dre": "pvout_overlap_frac_of_dre"}).merge(comp, on="gep_id").assign(
        pvout_area_weighted_kwh_kwp_day=lambda d: aw.reindex(d.gep_id).values)
    f = f.rename(columns={"id": "gep_id"}).merge(attribution, on="gep_id", how="left")

    f = f.rename(columns={"X_deg": "lon_deg", "Y_deg": "lat_deg", "GridCellArea": "cluster_area_km2", "Pop2020": "pop2020_people",
                          "GHI": "ghi_annual_kwh_m2", "CurrentMVLineDist": "mv_dist_km_gep", "ElecPopCalib": "elecpop_calib_2020_people"})
    keep = ["gep_id", "lon_deg", "lat_deg", "Admin1", "IsUrban", "cluster_area_km2", "cohort", "active", "fe_step", "fe_technology",
            "fe_tech_code", "fe_population_people", "fe_new_connections_people", "fe_weight_people", "fe_energy_kwh_per_year",
            "demand_tier_kwh_per_person_yr", "fe_investment_usd_step_start", "fe_investment_pv2020_usd", "investment_per_fe_person_usd",
            "fe_lcoe_usd_per_kwh", "fe_lcoe_horizon_years"] + [f"cf_lcoe_{k}_usd_per_kwh" for k in COUNTERFACTUAL] + [
            "pop2020_people", "ghi_annual_kwh_m2", "mv_dist_km_gep", "pvout_kwh_kwp_day", "pvout_area_weighted_kwh_kwp_day",
            "dre_primary_geohash", "n_dre_overlaps", "pvout_overlap_frac_of_gep", "pvout_overlap_frac_of_dre", "pvout_min", "pvout_max",
            "elecpop_calib_2020_people"]
    f = f[keep].sort_values("gep_id").reset_index(drop=True)

    fe_src = np.where(gep.ElecStart == 1, 0.0, np.where(gep.ElecStatusIn2025 == 1, gep.NewConnections2025, gep.NewConnections2030))
    act = f[f.active]
    reconciliation = {
        "source_records": int(len(gep)), "universe_records": int(len(f)), "excluded_records": int(len(exclusions)),
        "universe_by_cohort": {k: int(v) for k, v in f.cohort.value_counts().items()},
        "fe_population_national": float(fe_src.sum()),
        "fe_population_universe": float(act.fe_new_connections_people.sum()),
        "fe_population_universe_from_source_rows": float(fe_src[in_f.values].sum()),
        "fe_population_excluded": float(fe_src[~in_f.values].sum()),
        "fe_investment_step_start_usd_by_step": {int(k): float(v) for k, v in act.groupby("fe_step").fe_investment_usd_step_start.sum().items()},
        "fe_investment_pv2020_usd_total": float(act.fe_investment_pv2020_usd.sum()),
        "national_realised_investment_usd_api_identity": float((gep.InvestmentCost2025 * gep.ElecStatusIn2025).sum() + gep.InvestmentCost2030.sum()),
    }
    return f, exclusions, reconciliation, p


def coverage_table(gep: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    """Share of national cluster first-electrification population represented by F, by first-electrification technology."""
    g = gep[gep.cohort != "C0"].copy()
    g["fe_tech"] = np.where(g.cohort == "C1", g.MinimumOverall2025.str.replace("2025", ""), g.MinimumOverall2030.str.replace("2030", ""))
    g["fe_pop"] = np.where(g.cohort == "C1", g.NewConnections2025, g.NewConnections2030)
    g["in_F"] = g.id.isin(set(nodes.gep_id))
    t = g.groupby("fe_tech").apply(lambda d: pd.Series({"national_fe_population": d.fe_pop.sum(), "F_fe_population": d.fe_pop[d.in_F].sum(),
                                                         "national_clusters": len(d), "F_clusters": int(d.in_F.sum())}), include_groups=False)
    t.loc["All"] = t.sum()
    t["F_share_of_national_fe_population"] = t.F_fe_population / t.national_fe_population
    return t


def residual_dispersed_layer(gep: pd.DataFrame, nodes: pd.DataFrame) -> pd.DataFrame:
    """Cohort C1/C2 clusters outside F, aggregated by GEP Admin1 x first-electrification technology.

    Reported as totals only. These records are NOT partitioned into connected planning units and must not be
    presented as the same kind of object as F units."""
    g = gep[(gep.cohort != "C0") & ~gep.id.isin(set(nodes.gep_id))].copy()
    c1 = g.cohort == "C1"
    g["fe_tech"] = np.where(c1, g.MinimumOverall2025.str.replace("2025", ""), g.MinimumOverall2030.str.replace("2030", ""))
    g["fe_pop"] = np.where(c1, g.NewConnections2025, g.NewConnections2030)
    g["fe_inv"] = np.where(c1, g.InvestmentCost2025, g.InvestmentCost2030)
    g["fe_inv_pv2020"] = np.where(c1, g.InvestmentCost2025, g.InvestmentCost2030 / (1 + C.DISCOUNT_RATE) ** 5)
    g["fe_lcoe"] = np.where(c1, g.MinimumOverallLCOE2025, g.MinimumOverallLCOE2030)
    out = g.groupby(["Admin1", "fe_tech"]).apply(lambda d: pd.Series({
        "clusters": len(d), "fe_population_people": d.fe_pop.sum(), "median_cluster_population": d.fe_pop.median(),
        "fe_investment_usd_step_start": d.fe_inv.sum(), "fe_investment_pv2020_usd": d.fe_inv_pv2020.sum(),
        "fe_lcoe_population_weighted": np.average(d.fe_lcoe, weights=d.fe_pop) if d.fe_pop.sum() > 0 else np.nan}), include_groups=False)
    return out.reset_index()


DICTIONARY = [
    ("gep_id", "GEP zm-2 `id` (= zm-1 cluster polygon id)", "-", "-", "identifier", "none"),
    ("lon_deg, lat_deg", "GEP `X_deg`, `Y_deg` (cluster centroid)", "degrees (WGS84)", "-", "location", "none"),
    ("Admin1, IsUrban", "GEP `Admin1` (9 pre-2011 provinces), `IsUrban` (0 rural, 2 urban)", "-", "2020 base", "descriptor", "none"),
    ("cluster_area_km2", "GEP `GridCellArea` (= zm-1 polygon `Area`)", "km2", "-", "descriptor", "none"),
    ("cohort", "C0 if `ElecStart`==1; C1 if `ElecStatusIn2025`==1; else C2", "-", "-", "OnSSET prioritisation output", "rule"),
    ("active", "cohort in {C1, C2}", "bool", "-", "derived", "rule"),
    ("fe_step", "first-electrification step: 2025 (C1), 2030 (C2), 0 (C0)", "year", "-", "derived", "rule"),
    ("fe_technology, fe_tech_code", "`MinimumOverall{step}` without year suffix; `FinalElecCode{step}` (2 grid, 3 SA PV, 5 PV mini-grid, 7 hydro mini-grid)", "-", "step", "OnSSET output", "select by step"),
    ("fe_population_people", "`Pop{step}` (cluster first-electrification population)", "people", "2025 (C1) or 2030 (C2)", "projection, selected by an output-dependent step", "select by step"),
    ("fe_new_connections_people", "`NewConnections{step}`; identical to fe_population_people for C1/C2 (OnSSET identity)", "people", "step", "OnSSET output", "select by step"),
    ("fe_weight_people", "fe_new_connections_people; 0 for C0", "people", "step", "analysis weight", "C0 -> 0 (documented)"),
    ("fe_energy_kwh_per_year", "`EnergyPerSettlement{step}` = per-capita demand x NewConnections", "kWh/year", "step", "OnSSET derived", "select by step"),
    ("demand_tier_kwh_per_person_yr", "fe_energy / fe_new_connections (two values in F: 163.9 rural tier, 610.8 urban tier)", "kWh/person/year", "scenario", "scenario input (tier)", "ratio"),
    ("fe_investment_usd_step_start", "`InvestmentCost{step}`: undiscounted capex placed at the step start (2020 for C1, 2025 for C2)", "USD, constant prices (price year undocumented)", "step start", "OnSSET output", "select by step"),
    ("fe_investment_pv2020_usd", "fe_investment_usd_step_start / 1.08^(step_start - 2020)", "USD, present value 2020 at 8%", "2020", "derived for budgeting comparisons", "discount"),
    ("investment_per_fe_person_usd", "fe_investment_usd_step_start / fe_new_connections_people", "USD/person", "step start", "OnSSET output (intensity)", "ratio"),
    ("fe_lcoe_usd_per_kwh", "`MinimumOverallLCOE{step}`; never the generation-only 0.024 under Q2", "USD/kWh", "step", "OnSSET output", "select by step"),
    ("fe_lcoe_horizon_years", "OnSSET project life = 2030 - step_start + 1", "years", "-", "metadata", "rule"),
    ("cf_lcoe_<tech>_usd_per_kwh", "`Grid|SA_PV|MG_PV_Hybrid|MG_Hydro{step}`; values >= 99 set to missing (technology did not win or was not considered)", "USD/kWh", "step", "OnSSET output", "sentinel -> missing"),
    ("pop2020_people", "GEP `Pop2020` (= `PopStartYear`)", "people", "2020", "exogenous input", "none"),
    ("ghi_annual_kwh_m2", "GEP `GHI` (documented as 'kWh/km^2'; magnitudes 1826-2131 imply annual kWh/m2)", "kWh/m2/year", "climatology", "exogenous input (irradiance)", "none"),
    ("mv_dist_km_gep", "GEP `CurrentMVLineDist`", "km", "GEP base data", "exogenous input", "none"),
    ("pvout_kwh_kwp_day", "DRE `pv_value` (Solargis PVOUT) of the largest-overlap DRE polygon", "kWh/kWp/day", "long-term average", "exogenous (external; PV yield)", "attach, non-additive"),
    ("pvout_area_weighted_kwh_kwp_day", "overlap-area-weighted DRE `pv_value` over all intersecting DRE polygons", "kWh/kWp/day", "long-term average", "exogenous (external)", "area-weighted attach"),
    ("dre_primary_geohash, n_dre_overlaps", "largest-overlap DRE `geohash`; number of intersecting DRE polygons", "-", "-", "linkage provenance", "overlay"),
    ("pvout_overlap_frac_of_gep, pvout_overlap_frac_of_dre", "overlap area / GEP polygon area; overlap area / DRE polygon area (selected pair)", "fraction", "-", "linkage diagnostic", "overlay"),
    ("pvout_min, pvout_max", "range of DRE `pv_value` over all intersecting DRE polygons", "kWh/kWp/day", "-", "linkage diagnostic", "overlay"),
    ("elecpop_calib_2020_people", "GEP `ElecPopCalib` (ignored by OnSSET NewConnections for C1/C2)", "people", "2020", "calibration input", "none"),
]


def dictionary_frame() -> pd.DataFrame:
    return pd.DataFrame(DICTIONARY, columns=["column", "source", "unit", "year_or_step", "role", "transformation"])
