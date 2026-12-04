"""Reporting rules of amendment 01 §1.2: per-metric comparison of a seeded method against a comparator, and Pareto
status on the fixed metric vector. No composite score, no family verdict, no overall winner."""
from __future__ import annotations

import numpy as np

from revision.design import PARETO_METRICS


def _better(x, y, lower_is_better: bool):
    return (np.asarray(x) < y) if lower_is_better else (np.asarray(x) > y)


def position_vs_seeds(seed_values, comparator: float, lower_is_better: bool) -> dict:
    """A deterministic comparator value against the seed distribution of a stochastic method."""
    v = np.asarray(seed_values, float)
    q1, med, q3 = np.quantile(v, [.25, .5, .75]); lo, hi = v.min(), v.max()
    if comparator < lo:
        pos = "below_min"
    elif comparator < q1:
        pos = "min_to_Q1"
    elif comparator <= q3:
        pos = "within_IQR"
    elif comparator <= hi:
        pos = "Q3_to_max"
    else:
        pos = "above_max"
    return {"seed_median": float(med), "seed_q1": float(q1), "seed_q3": float(q3), "seed_min": float(lo), "seed_max": float(hi),
            "n_seeds": int(v.size), "comparator": float(comparator), "median_minus_comparator": float(med - comparator),
            "share_seeds_better": float(_better(v, comparator, lower_is_better).mean()), "comparator_position": pos}


def share_pairs_better(a_values, b_values, lower_is_better: bool) -> float:
    """Share of all (a seed, b seed) pairs in which a is better than b (both methods seeded)."""
    a = np.asarray(a_values, float)[:, None]; b = np.asarray(b_values, float)[None, :]
    return float(((a < b) if lower_is_better else (a > b)).mean())


def pareto_status(a: dict, b: dict, metrics=PARETO_METRICS) -> str:
    """'dominates' (a no worse on every metric and better on one), 'dominated', 'equal' or 'trade-off'."""
    better = worse = 0
    for key, lower in metrics:
        x, y = float(a[key]), float(b[key])
        if x == y:
            continue
        if (x < y) == lower:
            better += 1
        else:
            worse += 1
    if not better and not worse:
        return "equal"
    return "dominates" if not worse else "dominated" if not better else "trade-off"


def pareto_vs_comparator(seed_rows: list[dict], comparator: dict, metrics=PARETO_METRICS) -> dict:
    """Pareto status of the seed-median metric vector, and the share of individual seeds with that same status."""
    med = {k: float(np.median([r[k] for r in seed_rows])) for k, _ in metrics}
    status = pareto_status(med, comparator, metrics)
    per_seed = [pareto_status(r, comparator, metrics) for r in seed_rows]
    return {"status_of_median": status, "share_seeds_same_status": float(np.mean([s == status for s in per_seed])),
            "per_seed_counts": {s: per_seed.count(s) for s in sorted(set(per_seed))}}
