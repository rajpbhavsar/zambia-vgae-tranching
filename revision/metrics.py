"""Common evaluation functions (six metric families; no composite score).

1 economic reconstruction   : connection-weighted RMSE / MAE of node LCOE vs group LCOE; between-group R2
2 distributional cost error : 1-Wasserstein distance between node-level and aggregated supply curves;
                              decision check (population attainable at or below cost thresholds)
3 feature homogeneity       : per-feature eta^2 (favourable by construction to Ward-type objectives)
4 spatial structure         : band components / largest-component share (BTU only); unit geographic extent
5 planning scale            : unit sizes and first-electrification population per unit
6 stability                 : pairwise ARI; medoid realisation
Groups may be bands or units. Weights are first-electrification population.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score


def group_means(groups, values, weights) -> np.ndarray:
    """Weighted group mean of `values`, broadcast to nodes."""
    g = pd.Series(np.asarray(groups))
    w = pd.Series(np.asarray(weights, dtype=float))
    v = pd.Series(np.asarray(values, dtype=float))
    num = (v * w).groupby(g).sum()
    den = w.groupby(g).sum()
    return (num / den).reindex(g).to_numpy()


def lcoe_reconstruction(groups, lcoe, weights) -> dict:
    lcoe = np.asarray(lcoe, float); w = np.asarray(weights, float)
    agg = group_means(groups, lcoe, w)
    total = np.average((lcoe - np.average(lcoe, weights=w)) ** 2, weights=w)
    within = np.average((lcoe - agg) ** 2, weights=w)
    return {"wRMSE": float(np.sqrt(within)), "wMAE": float(np.average(np.abs(lcoe - agg), weights=w)),
            "R2_between": float(1 - within / total) if total > 0 else np.nan}


def wasserstein1_supply(groups, lcoe, weights) -> float:
    """W1 between the weighted distribution of node LCOE and of group-mean LCOE (area between the two supply curves,
    with cumulative population normalised to 1)."""
    lcoe = np.asarray(lcoe, float); w = np.asarray(weights, float) / np.sum(weights)
    agg = group_means(groups, lcoe, weights)
    grid = np.union1d(lcoe, agg)
    o1, o2 = np.argsort(lcoe, kind="stable"), np.argsort(agg, kind="stable")
    F1 = np.r_[0, np.cumsum(w[o1])][np.searchsorted(lcoe[o1], grid, side="right")]
    F2 = np.r_[0, np.cumsum(w[o2])][np.searchsorted(agg[o2], grid, side="right")]
    return float(np.sum(np.abs(F1 - F2)[:-1] * np.diff(grid)))


def decision_check(groups, lcoe, weights, thresholds=(0.10, 0.20, 0.30)) -> dict:
    """Share of first-electrification population with LCOE <= c, true vs as implied by group means."""
    lcoe = np.asarray(lcoe, float); w = np.asarray(weights, float)
    agg = group_means(groups, lcoe, w)
    out = {}
    for c in thresholds:
        true, implied = w[lcoe <= c].sum() / w.sum(), w[agg <= c].sum() / w.sum()
        out[f"share_le_{c:.2f}_true"], out[f"share_le_{c:.2f}_implied"], out[f"abs_error_le_{c:.2f}"] = float(true), float(implied), float(abs(implied - true))
    return out


def eta_squared(groups, X, names) -> dict:
    g = pd.Series(np.asarray(groups)); sizes = g.value_counts()
    out = {}
    for j, nm in enumerate(names):
        x = pd.Series(X[:, j]); var = x.var(ddof=0)
        within = (x.groupby(g).var(ddof=0).fillna(0) * sizes).sum() / len(x)
        out[f"eta2_{nm}"] = float(1 - within / var) if var > 0 else np.nan
    return out


def band_contiguity(bands, A) -> dict:
    bands = np.asarray(bands); comps, lcs = [], 0
    for b in np.unique(bands):
        idx = np.where(bands == b)[0]
        k, lab = connected_components(A[idx][:, idx], directed=False)
        comps.append(k); lcs += np.bincount(lab).max()
    return {"band_mean_components": float(np.mean(comps)), "band_weighted_largest_component_share": float(lcs / len(bands))}


def _xy_km(lat, lon):
    lat0 = np.radians(np.mean(lat))
    return np.c_[np.asarray(lon) * 111.32 * np.cos(lat0), np.asarray(lat) * 110.57]


def unit_extent(units, lat, lon) -> pd.Series:
    """Bounding-box diagonal (km, local equirectangular approximation) per unit; 0 for singletons."""
    xy = _xy_km(lat, lon)
    d = pd.DataFrame({"u": np.asarray(units), "x": xy[:, 0], "y": xy[:, 1]}).groupby("u").agg(
        x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max"))
    return np.hypot(d.x1 - d.x0, d.y1 - d.y0)


def planning_scale(units, weights, min_clusters=(10, 30)) -> dict:
    u = pd.Series(np.asarray(units)); w = pd.Series(np.asarray(weights, float))
    size = u.value_counts(); pop = w.groupby(u).sum()
    out = {"units": int(size.size), "singletons": int((size == 1).sum()), "size_median": float(size.median()), "size_p90": float(size.quantile(.9)),
           "fe_pop_per_unit_median": float(pop.median()), "fe_pop_per_unit_p90": float(pop.quantile(.9))}
    for m in min_clusters:
        big = size[size >= m].index
        out[f"fe_pop_share_in_units_ge{m}"] = float(pop.reindex(big).sum() / pop.sum())
    return out


def ari(a, b) -> float:
    return float(adjusted_rand_score(a, b))


def medoid_realisation(partitions: list) -> tuple[int, np.ndarray]:
    """Index of the partition with the highest mean ARI to all others, and the ARI matrix."""
    n = len(partitions); M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = adjusted_rand_score(partitions[i], partitions[j])
    mean = (M.sum(1) - 1) / (n - 1)
    return int(np.argmax(mean)), M


def unit_supply_curve(units, lcoe, weights) -> pd.DataFrame:
    u = pd.Series(np.asarray(units)); w = pd.Series(np.asarray(weights, float)); l = pd.Series(np.asarray(lcoe, float))
    t = pd.DataFrame({"fe_population": w.groupby(u).sum(), "weighted_lcoe": (l * w).groupby(u).sum() / w.groupby(u).sum()})
    t = t.sort_values(["weighted_lcoe", "fe_population"], kind="stable")
    t["cumulative_fe_population"] = t.fe_population.cumsum()
    return t.reset_index().rename(columns={"index": "unit"})


# ---- additions for amendment 01 §3 (4 November 2026); the functions above are unchanged ----
def weighted_quantile(values, weights, q: float) -> float:
    """Smallest value whose cumulative weight share reaches q (values sorted ascending, stable)."""
    v = np.asarray(values, float); w = np.asarray(weights, float)
    o = np.argsort(v, kind="stable"); c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, q - 1e-12)])


def w1_between(x, y, weights) -> float:
    """1-Wasserstein distance between the weighted distributions of x and y (same weights)."""
    x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(weights, float) / np.sum(weights)
    grid = np.union1d(x, y); ox, oy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    F1 = np.r_[0, np.cumsum(w[ox])][np.searchsorted(x[ox], grid, side="right")]
    F2 = np.r_[0, np.cumsum(w[oy])][np.searchsorted(y[oy], grid, side="right")]
    return float(np.sum(np.abs(F1 - F2)[:-1] * np.diff(grid)))


def unit_table(units, lcoe, weights, lat, lon, gep_id, technology=None) -> pd.DataFrame:
    """One row per unit: clusters, FE population, FE-weighted mean and SD of node LCOE, extent, smallest member GEP id
    and, if `technology` is given, the dominant technology and its FE-population share."""
    df = pd.DataFrame({"u": np.asarray(units), "l": np.asarray(lcoe, float), "w": np.asarray(weights, float), "g": np.asarray(gep_id)})
    gb = df.groupby("u")
    t = pd.DataFrame({"n_clusters": gb.size(), "fe_population": gb.w.sum(), "min_gep_id": gb.g.min()})
    t["mean_lcoe"] = (df.l * df.w).groupby(df.u).sum() / t.fe_population
    dev = (df.l - t.mean_lcoe.reindex(df.u).to_numpy()) ** 2 * df.w
    t["lcoe_sd"] = np.sqrt(dev.groupby(df.u).sum() / t.fe_population)
    t["extent_km"] = unit_extent(units, lat, lon).reindex(t.index)
    if technology is not None:
        s = df.assign(t=np.asarray(technology)).pivot_table(index="u", columns="t", values="w", aggfunc="sum", fill_value=0.0)
        t["dominant"] = s.idxmax(axis=1).reindex(t.index); t["dominant_share"] = (s.max(axis=1) / s.sum(axis=1)).reindex(t.index)
    return t


def extended_unit_metrics(units, lcoe, weights, lat, lon, gep_id, cohort, technology, investment) -> dict:
    """Amendment 01 §3: within-unit dispersion, cohort and technology splits, conservation, population-weighted extent,
    concentration and tiny units."""
    units = np.asarray(units); lcoe = np.asarray(lcoe, float); w = np.asarray(weights, float); cohort = np.asarray(cohort)
    technology = np.asarray(technology); inv = np.asarray(investment, float)
    t = unit_table(units, lcoe, w, lat, lon, gep_id)
    if len(units) != len(lcoe) or not np.isclose(t.fe_population.sum(), w.sum(), rtol=1e-12) or \
            not np.isclose(pd.Series(inv).groupby(units).sum().sum(), inv.sum(), rtol=1e-12):
        raise RuntimeError("unit totals do not conserve node totals")
    agg = group_means(units, lcoe, w)
    out = {"unit_conservation_fe_pop_abs_diff": float(abs(t.fe_population.sum() - w.sum())),
           "unit_lcoe_sd_popw_median": weighted_quantile(t.lcoe_sd, t.fe_population, .5),
           "unit_lcoe_sd_popw_p90": weighted_quantile(t.lcoe_sd, t.fe_population, .9),
           "unit_extent_km_popw_median": weighted_quantile(t.extent_km, t.fe_population, .5)}
    for c in ("C1", "C2"):
        m = cohort == c
        out[f"unit_{c}_wRMSE"] = float(np.sqrt(np.average((lcoe[m] - agg[m]) ** 2, weights=w[m])))
        out[f"unit_{c}_wMAE"] = float(np.average(np.abs(lcoe[m] - agg[m]), weights=w[m]))
        out[f"unit_{c}_W1"] = w1_between(lcoe[m], agg[m], w[m])
    mixed = pd.Series(cohort).groupby(units).nunique() > 1
    out["units_mixing_cohorts_share"] = float(mixed.mean())
    out["fe_pop_share_in_cohort_mixing_units"] = float(t.fe_population[mixed.reindex(t.index).to_numpy()].sum() / w.sum())
    for tech in np.unique(technology):
        m = technology == tech
        out[f"unit_wMAE_tech_{tech}"] = float(np.average(np.abs(lcoe[m] - agg[m]), weights=w[m]))
    pop = t.fe_population.sort_values(ascending=False, kind="stable").to_numpy()
    for frac, nm in ((0.01, "top1pct"), (0.10, "top10pct")):
        out[f"fe_pop_share_{nm}_units"] = float(pop[:max(1, int(np.ceil(frac * len(pop))))].sum() / w.sum())
    out["units_lt3_clusters"] = int((t.n_clusters < 3).sum())
    out["fe_pop_share_singletons"] = float(t.fe_population[t.n_clusters == 1].sum() / w.sum())
    out["fe_pop_share_lt3_clusters"] = float(t.fe_population[t.n_clusters < 3].sum() / w.sum())
    return out


# ---- additions for amendment 02 §1 (S15; 4 November 2026); the functions above are unchanged ----
COHORTS = ("C1", "C2")


def cohort_unit_means(units, lcoe, weights, cohort) -> pd.DataFrame:
    """One row per (unit, cohort) present: FE population and FE-weighted mean node LCOE of that cohort in that unit, plus
    the pooled unit mean. Units holding one cohort have a cohort mean equal to the pooled mean."""
    df = pd.DataFrame({"u": np.asarray(units), "c": np.asarray(cohort), "l": np.asarray(lcoe, float), "w": np.asarray(weights, float)})
    g = df.assign(wl=df.w * df.l).groupby(["u", "c"])[["w", "wl"]].sum()
    g["cohort_mean_lcoe"] = g.wl / g.w
    pooled = g.groupby(level="u").wl.sum() / g.groupby(level="u").w.sum()
    g["pooled_mean_lcoe"] = pooled.reindex(g.index.get_level_values("u")).to_numpy()
    return g.rename(columns={"w": "fe_population"}).drop(columns="wl").reset_index().rename(columns={"u": "unit", "c": "cohort"})


def cohort_decomposition(units, lcoe, weights, cohort) -> dict:
    """Exact FE-weighted SSE decomposition of node LCOE:
        total = between units + within unit (pooled unit mean)
        within unit = within unit-and-cohort + between cohorts within unit,
    with cohort-specific unit means. The between-cohort part measures every difference between the C1 and C2 clusters
    of a unit (cost horizon, step, prioritisation, size, technology); it is not attributable to the horizon alone.
    Also reports C1/C2 wRMSE, wMAE and W1 of node LCOE against the cohort-specific unit mean (amendment 02 §1)."""
    units = np.asarray(units); l = np.asarray(lcoe, float); w = np.asarray(weights, float); c = np.asarray(cohort)
    W = w.sum()
    m_unit = group_means(units, l, w)
    key = pd.Series(units).astype(str) + "|" + pd.Series(c).astype(str)
    m_uc = group_means(key.to_numpy(), l, w)
    sse_total = float(np.sum(w * (l - np.average(l, weights=w)) ** 2))
    sse_between_units = float(np.sum(w * (m_unit - np.average(l, weights=w)) ** 2))
    sse_within_uc = float(np.sum(w * (l - m_uc) ** 2))
    sse_between_c = float(np.sum(w * (m_uc - m_unit) ** 2))
    sse_within_unit = float(np.sum(w * (l - m_unit) ** 2))
    out = {"var_total": sse_total / W, "var_between_units": sse_between_units / W, "var_within_unit": sse_within_unit / W,
           "var_within_unit_within_cohort": sse_within_uc / W, "var_within_unit_between_cohort": sse_between_c / W,
           "share_between_cohort_of_within_unit": sse_between_c / sse_within_unit if sse_within_unit > 0 else np.nan,
           "share_between_cohort_of_total": sse_between_c / sse_total if sse_total > 0 else np.nan,
           "decomposition_rel_error": abs(sse_within_unit - sse_within_uc - sse_between_c) / sse_total + abs(
               sse_total - sse_between_units - sse_within_unit) / sse_total}
    for k in COHORTS:
        m = c == k
        if m.any():
            out[f"cs_{k}_wRMSE"] = float(np.sqrt(np.average((l[m] - m_uc[m]) ** 2, weights=w[m])))
            out[f"cs_{k}_wMAE"] = float(np.average(np.abs(l[m] - m_uc[m]), weights=w[m]))
            out[f"cs_{k}_W1"] = w1_between(l[m], m_uc[m], w[m])
    return out


def cohort_supply_curves(units, lcoe, weights, cohort) -> dict:
    """Separate unit-level supply curves per cohort, from cohort-specific unit means (amendment 02 §1)."""
    t = cohort_unit_means(units, lcoe, weights, cohort)
    curves = {}
    for k in COHORTS:
        s = t[t.cohort == k].sort_values(["cohort_mean_lcoe", "fe_population", "unit"], kind="stable").reset_index(drop=True)
        s["cumulative_fe_population"] = s.fe_population.cumsum()
        curves[k] = s[["unit", "fe_population", "cohort_mean_lcoe", "cumulative_fe_population"]]
    return curves
