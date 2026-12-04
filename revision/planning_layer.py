"""Planning-unit characterisation: FE-population-weighted technology shares, sequential planning labels and
technology-heterogeneity flags (formerly 'review candidates'), with counterfactual-cost availability.

Flags are descriptive: a flagged cluster's own first-electrification technology differs from the dominant
technology of its unit. They are not reassignments. For most flags GEP reports no cost for the dominant
technology at that cluster (stored as missing), so the flag cannot be adjudicated with source-model costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TECHS = ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro")
CF_COLUMN = {"Grid": "cf_lcoe_grid_usd_per_kwh", "SA_PV": "cf_lcoe_sa_pv_usd_per_kwh",
             "MG_PV_Hybrid": "cf_lcoe_mg_pv_usd_per_kwh", "MG_Hydro": "cf_lcoe_mg_hydro_usd_per_kwh"}


def unit_shares(units, technology, weights) -> pd.DataFrame:
    df = pd.DataFrame({"u": np.asarray(units), "t": np.asarray(technology), "w": np.asarray(weights, float)})
    s = df.pivot_table(index="u", columns="t", values="w", aggfunc="sum", fill_value=0.0).reindex(columns=list(TECHS), fill_value=0.0)
    tot = s.sum(1)
    if (tot <= 0).any():
        raise ValueError("unit with zero first-electrification weight")
    sh = s.div(tot, axis=0)
    sh["dominant"] = sh[list(TECHS)].idxmax(axis=1)
    sh["dominant_share"] = sh[list(TECHS)].max(axis=1)
    sh["n_clusters"] = df.groupby("u").size()
    return sh


def planning_labels(shares: pd.DataFrame, grid=0.60, minigrid=0.25, standalone=0.50, order="gms") -> pd.Series:
    g, s, m = shares.Grid, shares.SA_PV, shares.MG_PV_Hybrid + shares.MG_Hydro
    tests = {"g": (g >= grid, "grid_favourable"), "m": (m >= minigrid, "mini_grid_candidate"), "s": (s >= standalone, "offgrid_solar_favourable")}
    lab = pd.Series("mixed_transition", index=shares.index)
    for key in reversed(order):                       # earlier keys in `order` take precedence
        cond, name = tests[key]
        lab[cond] = name
    return lab


def heterogeneity_flags(nodes: pd.DataFrame, units, shares: pd.DataFrame, min_clusters=30, dominance=0.60) -> pd.DataFrame:
    u = pd.Series(np.asarray(units), index=nodes.index)
    dom = shares.dominant.reindex(u).to_numpy(); dsh = shares.dominant_share.reindex(u).to_numpy(); n = shares.n_clusters.reindex(u).to_numpy()
    tech = nodes.fe_technology.to_numpy()
    flag = (n >= min_clusters) & (dsh >= dominance) & (tech != dom)
    cf = np.array([nodes[CF_COLUMN[d]].iat[i] if flag[i] else np.nan for i, d in enumerate(dom)])
    out = pd.DataFrame({"unit": u.to_numpy(), "flag": flag, "own_technology": tech, "unit_dominant": dom,
                        "dominant_counterfactual_lcoe": cf, "counterfactual_available": flag & np.isfinite(cf)}, index=nodes.index)
    out["penalty_usd_per_kwh"] = np.where(out.counterfactual_available, out.dominant_counterfactual_lcoe - nodes.fe_lcoe_usd_per_kwh, np.nan)
    return out


def flag_grid(nodes, units, weights, sizes=(1, 10, 30, 50, 100), dominances=(0.5, 0.6, 0.7, 0.8)) -> pd.DataFrame:
    sh = unit_shares(units, nodes.fe_technology, weights); rows = []
    for m in sizes:
        for d in dominances:
            f = heterogeneity_flags(nodes, units, sh, m, d)
            rows.append({"min_clusters": m, "dominance": d, "n_flags": int(f.flag.sum()),
                         "flag_fe_population_share": float(np.asarray(weights)[f.flag.to_numpy()].sum() / np.sum(weights)),
                         "flags_with_counterfactual": int(f.counterfactual_available.sum())})
    return pd.DataFrame(rows)
