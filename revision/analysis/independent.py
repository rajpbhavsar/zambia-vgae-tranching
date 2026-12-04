"""Independent re-implementation of the R1-matrix evaluation quantities, for the post-run audit.

Written from the definitions in PROTOCOL.md §6 and amendments 01 and 02, without importing revision.metrics, revision.units,
revision.comparison or revision.planning_layer, so that agreement with the campaign's stored values is a genuine cross-check.
Different algorithms are used where the definition allows it:
- units: one global connected-components pass over the edges whose endpoints share a label (campaign: one pass per band);
- group means: np.bincount (campaign: pandas groupby);
- W1: integral of |F^-1 - G^-1| over population share (campaign: integral of |F - G| over cost);
- ARI: pair counts from a sparse contingency table (campaign: scikit-learn).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

TECHS = ("Grid", "SA_PV", "MG_PV_Hybrid", "MG_Hydro")       # column order fixes ties in the dominant technology
CF = {"Grid": "cf_lcoe_grid_usd_per_kwh", "SA_PV": "cf_lcoe_sa_pv_usd_per_kwh", "MG_PV_Hybrid": "cf_lcoe_mg_pv_usd_per_kwh",
      "MG_Hydro": "cf_lcoe_mg_hydro_usd_per_kwh"}


def canonical(labels) -> np.ndarray:
    """Labels renumbered by first appearance: two partitions are equal iff their canonical forms are equal."""
    return pd.factorize(np.asarray(labels))[0]


def edge_index(edges: pd.DataFrame, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = pd.Series(np.arange(len(ids)), index=ids)
    return pos.loc[edges.gep_a].to_numpy(), pos.loc[edges.gep_b].to_numpy()


def units_from_labels(labels, ei: np.ndarray, ej: np.ndarray) -> np.ndarray:
    """Connected components of the graph keeping only edges whose two endpoints carry the same label."""
    lab = np.asarray(labels); n = len(lab); keep = lab[ei] == lab[ej]
    A = sparse.coo_matrix((np.ones(keep.sum()), (ei[keep], ej[keep])), shape=(n, n))
    return connected_components(A, directed=False)[1]


def _wquantile(v, w, q):
    o = np.argsort(v, kind="stable"); c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, q - 1e-12)])


def w1_quantile(x, y, w) -> float:
    """W1 between the w-weighted distributions of x and y, as the integral over population share of |F_x^-1 - F_y^-1|."""
    x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float) / np.sum(w)
    ox, oy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    cx, cy = np.cumsum(w[ox]), np.cumsum(w[oy])
    t = np.union1d(cx, cy); t = t[t > 0]
    mid = (np.r_[0.0, t[:-1]] + t) / 2
    qx = x[ox][np.minimum(np.searchsorted(cx, mid), len(x) - 1)]
    qy = y[oy][np.minimum(np.searchsorted(cy, mid), len(y) - 1)]
    return float(np.sum(np.abs(qx - qy) * np.diff(np.r_[0.0, t])))


def ari(a, b) -> float:
    """Adjusted Rand index from pair counts (Hubert and Arabie 1985)."""
    a, b = canonical(a), canonical(b); n = len(a)
    nij = np.unique(a.astype(np.int64) * (b.max() + 1) + b, return_counts=True)[1].astype(float)
    c2 = lambda x: x * (x - 1) / 2
    s, sa, sb = c2(nij).sum(), c2(np.bincount(a).astype(float)).sum(), c2(np.bincount(b).astype(float)).sum()
    exp = sa * sb / c2(float(n)); mx = (sa + sb) / 2
    return 1.0 if mx == exp else float((s - exp) / (mx - exp))


def unit_table(units, nodes: pd.DataFrame, lat0: float) -> pd.DataFrame:
    """One row per unit (canonical order): clusters, FE population, FE-weighted mean and SD of LCOE, extent (km)."""
    u = canonical(units); l = nodes.fe_lcoe_usd_per_kwh.to_numpy(float); w = nodes.fe_weight_people.to_numpy(float)
    k = u.max() + 1; W = np.bincount(u, w, k); m = np.bincount(u, w * l, k) / W
    sd = np.sqrt(np.bincount(u, w * (l - m[u]) ** 2, k) / W)
    x = nodes.lon_deg.to_numpy(float) * 111.32 * np.cos(np.radians(lat0)); y = nodes.lat_deg.to_numpy(float) * 110.57
    lo_x, hi_x, lo_y, hi_y = (np.full(k, np.inf), np.full(k, -np.inf), np.full(k, np.inf), np.full(k, -np.inf))
    np.minimum.at(lo_x, u, x); np.maximum.at(hi_x, u, x); np.minimum.at(lo_y, u, y); np.maximum.at(hi_y, u, y)
    return pd.DataFrame({"n_clusters": np.bincount(u, minlength=k), "fe_population": W, "mean_lcoe": m, "lcoe_sd": sd,
                         "extent_km": np.hypot(hi_x - lo_x, hi_y - lo_y)})


def shares(units, nodes: pd.DataFrame) -> pd.DataFrame:
    u = canonical(units); w = nodes.fe_weight_people.to_numpy(float); t = nodes.fe_technology.to_numpy(); k = u.max() + 1
    S = np.column_stack([np.bincount(u, w * (t == x), k) for x in TECHS]); S = S / S.sum(1, keepdims=True)
    out = pd.DataFrame(S, columns=TECHS)
    out["dominant"] = np.array(TECHS)[S.argmax(1)]; out["dominant_share"] = S.max(1); out["n_clusters"] = np.bincount(u, minlength=k)
    return out


def labels_of(sh: pd.DataFrame, grid=0.60, minigrid=0.25, standalone=0.50, order="gms") -> np.ndarray:
    tests = {"g": (sh.Grid >= grid, "grid_favourable"), "m": (sh.MG_PV_Hybrid + sh.MG_Hydro >= minigrid, "mini_grid_candidate"),
             "s": (sh.SA_PV >= standalone, "offgrid_solar_favourable")}
    lab = np.full(len(sh), "mixed_transition", dtype=object)
    for key in reversed(order):
        cond, name = tests[key]; lab[cond.to_numpy()] = name
    return lab


def flags_of(units, nodes: pd.DataFrame, sh: pd.DataFrame, min_clusters=30, dominance=0.60) -> pd.DataFrame:
    u = canonical(units); dom = sh.dominant.to_numpy()[u]
    flag = (sh.n_clusters.to_numpy()[u] >= min_clusters) & (sh.dominant_share.to_numpy()[u] >= dominance) & (nodes.fe_technology.to_numpy() != dom)
    cf = np.full(len(u), np.nan)
    for t, col in CF.items():
        m = flag & (dom == t); cf[m] = nodes[col].to_numpy(float)[m]
    return pd.DataFrame({"unit": u, "flag": flag, "own": nodes.fe_technology.to_numpy(), "dominant": dom, "cf_lcoe": cf,
                         "cf_available": flag & np.isfinite(cf)})


def evaluate(units, nodes: pd.DataFrame, lat0: float, bands=None) -> dict:
    """The audited subset of evaluate_v3 (families 1, 2, 4, 5, cohort decomposition and the diagnostic layer; not eta^2)."""
    l = nodes.fe_lcoe_usd_per_kwh.to_numpy(float); w = nodes.fe_weight_people.to_numpy(float); c = nodes.cohort.to_numpy()
    W = w.sum(); u = canonical(units); t = unit_table(u, nodes, lat0); agg = t.mean_lcoe.to_numpy()[u]
    mu = (w * l).sum() / W; var_total = (w * (l - mu) ** 2).sum() / W; within = (w * (l - agg) ** 2).sum() / W
    r = {"units": len(t), "unit_wRMSE": np.sqrt(within), "unit_wMAE": (w * np.abs(l - agg)).sum() / W, "unit_R2_between": 1 - within / var_total,
         "unit_W1": w1_quantile(l, agg, w)}
    for th in (0.10, 0.20, 0.30):
        r[f"unit_abs_error_le_{th:.2f}"] = abs(w[agg <= th].sum() - w[l <= th].sum()) / W
    e, p, n = t.extent_km.to_numpy(), t.fe_population.to_numpy(), t.n_clusters.to_numpy()
    r |= {"unit_extent_km_median": float(np.median(e)), "unit_extent_km_p90": float(np.quantile(e, .9)), "unit_extent_km_popw_median": _wquantile(e, p, .5),
          "unit_singletons": int((n == 1).sum()), "unit_size_median": float(np.median(n)), "unit_size_p90": float(np.quantile(n, .9)),
          "unit_fe_pop_per_unit_median": float(np.median(p)), "unit_fe_pop_per_unit_p90": float(np.quantile(p, .9)),
          "unit_fe_pop_share_in_units_ge10": p[n >= 10].sum() / W, "unit_fe_pop_share_in_units_ge30": p[n >= 30].sum() / W,
          "units_lt3_clusters": int((n < 3).sum()), "fe_pop_share_singletons": p[n == 1].sum() / W, "fe_pop_share_lt3_clusters": p[n < 3].sum() / W,
          "unit_lcoe_sd_popw_median": _wquantile(t.lcoe_sd.to_numpy(), p, .5), "unit_lcoe_sd_popw_p90": _wquantile(t.lcoe_sd.to_numpy(), p, .9)}
    ps = np.sort(p)[::-1]
    for frac, nm in ((0.01, "top1pct"), (0.10, "top10pct")):
        r[f"fe_pop_share_{nm}_units"] = ps[:max(1, int(np.ceil(frac * len(ps))))].sum() / W
    # cohort decomposition (amendment 02 §1)
    uc = canonical(pd.Series(u).astype(str) + "|" + c)
    Wuc = np.bincount(uc, w); m_uc = (np.bincount(uc, w * l) / Wuc)[uc]
    sse_uc, sse_bc = (w * (l - m_uc) ** 2).sum(), (w * (m_uc - agg) ** 2).sum()
    r |= {"unit_var_total": var_total, "unit_var_between_units": (w * (agg - mu) ** 2).sum() / W, "unit_var_within_unit": within,
          "unit_var_within_unit_within_cohort": sse_uc / W, "unit_var_within_unit_between_cohort": sse_bc / W,
          "unit_share_between_cohort_of_within_unit": sse_bc / (within * W), "unit_share_between_cohort_of_total": sse_bc / (var_total * W)}
    mixed = pd.Series(c).groupby(u).nunique().to_numpy() > 1
    r |= {"units_mixing_cohorts_share": float(mixed.mean()), "fe_pop_share_in_cohort_mixing_units": p[mixed].sum() / W}
    for k in ("C1", "C2"):
        m = c == k
        r[f"unit_{k}_wRMSE"] = np.sqrt(np.average((l[m] - agg[m]) ** 2, weights=w[m])); r[f"unit_{k}_W1"] = w1_quantile(l[m], agg[m], w[m])
        r[f"unit_cs_{k}_wRMSE"] = np.sqrt(np.average((l[m] - m_uc[m]) ** 2, weights=w[m])); r[f"unit_cs_{k}_W1"] = w1_quantile(l[m], m_uc[m], w[m])
    # diagnostic planning layer at the default thresholds
    sh = shares(u, nodes); lab = labels_of(sh)[u]
    for nm in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
        r[f"diag_label_fe_pop_share_{nm}"] = w[lab == nm].sum() / W
    f = flags_of(u, nodes, sh)
    r |= {"diag_flags": int(f.flag.sum()), "diag_flag_fe_pop_share": w[f.flag.to_numpy()].sum() / W,
          "diag_flags_with_counterfactual_share": f.cf_available.sum() / f.flag.sum() if f.flag.any() else np.nan}
    if bands is not None:
        b = canonical(bands); mb = (np.bincount(b, w * l) / np.bincount(b, w))[b]
        r |= {"bands": int(b.max() + 1), "band_wRMSE": np.sqrt((w * (l - mb) ** 2).sum() / W), "band_W1": w1_quantile(l, mb, w)}
    return {k: float(v) for k, v in r.items()}


def median_count(counts) -> int:
    """Amendment 01 §1.1: median over seeds, rounded half up."""
    return int(np.floor(np.median(np.asarray(counts, float)) + 0.5))


def position(seed_values, comparator: float, lower_is_better: bool) -> tuple[float, str]:
    """Share of seeds strictly better than a deterministic comparator, and the comparator's position in the seed distribution."""
    v = np.asarray(seed_values, float); q1, q3 = np.quantile(v, [.25, .75])
    better = float(np.mean(v < comparator if lower_is_better else v > comparator))
    pos = ("below_min" if comparator < v.min() else "min_to_Q1" if comparator < q1 else "within_IQR" if comparator <= q3
           else "Q3_to_max" if comparator <= v.max() else "above_max")
    return better, pos


def pareto(a: dict, b: dict, metrics) -> str:
    """'dominates', 'dominated', 'equal' or 'trade-off' of a against b on (metric, lower_is_better) pairs."""
    sgn = [np.sign(b[k] - a[k]) if low else np.sign(a[k] - b[k]) for k, low in metrics]
    better, worse = sum(s > 0 for s in sgn), sum(s < 0 for s in sgn)
    return "equal" if not (better or worse) else "dominates" if not worse else "dominated" if not better else "trade-off"
