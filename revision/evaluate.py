"""One evaluation entry point for every method (identical metric code for BTU and UTB partitions)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from revision import metrics as M
from revision.units import validate_units


def evaluate(nodes, units, A, X, feature_names, bands=None) -> dict:
    """nodes: active nodes aligned with A/X rows. Returns a flat dict of the six metric families."""
    lcoe = nodes.fe_lcoe_usd_per_kwh.to_numpy()
    w = nodes.fe_weight_people.to_numpy()
    v = validate_units(units, A, bands)
    if v["disconnected_units"] or v["band_mixed_units"]:
        raise RuntimeError(f"invalid units: {v}")
    row = {"units": v["units"]}
    row |= {f"unit_{k}": x for k, x in M.lcoe_reconstruction(units, lcoe, w).items()}
    row["unit_W1"] = M.wasserstein1_supply(units, lcoe, w)
    row |= {f"unit_{k}": x for k, x in M.decision_check(units, lcoe, w).items()}
    row |= {f"unit_{k}": x for k, x in M.eta_squared(units, X, feature_names).items()}
    ext = M.unit_extent(units, nodes.lat_deg.to_numpy(), nodes.lon_deg.to_numpy())
    row |= {"unit_extent_km_median": float(ext.median()), "unit_extent_km_p90": float(ext.quantile(.9))}
    row |= {f"unit_{k}": x for k, x in M.planning_scale(units, w).items() if k != "units"}
    if bands is not None:
        row["bands"] = int(len(np.unique(bands)))
        row |= {f"band_{k}": x for k, x in M.lcoe_reconstruction(bands, lcoe, w).items()}
        row["band_W1"] = M.wasserstein1_supply(bands, lcoe, w)
        row |= M.band_contiguity(bands, A)
    return row


def evaluate_v2(nodes, units, A, X, feature_names, bands=None) -> dict:
    """evaluate() plus the amendment-01 §3 metrics and the diagnostic planning layer (labels and heterogeneity flags at
    the default thresholds; never a performance criterion)."""
    from revision import planning_layer as P

    row = evaluate(nodes, units, A, X, feature_names, bands)
    w = nodes.fe_weight_people.to_numpy()
    row |= M.extended_unit_metrics(units, nodes.fe_lcoe_usd_per_kwh.to_numpy(), w, nodes.lat_deg.to_numpy(), nodes.lon_deg.to_numpy(),
                                   nodes.gep_id.to_numpy(), nodes.cohort.to_numpy(), nodes.fe_technology.to_numpy(),
                                   nodes.fe_investment_usd_step_start.to_numpy())
    sh = P.unit_shares(units, nodes.fe_technology, w)
    lab = P.planning_labels(sh)
    pop = pd.Series(w).groupby(np.asarray(units)).sum()
    for name in ("grid_favourable", "mini_grid_candidate", "offgrid_solar_favourable", "mixed_transition"):
        row[f"diag_label_fe_pop_share_{name}"] = float(pop[lab.index[lab == name]].sum() / w.sum())
    f = P.heterogeneity_flags(nodes.reset_index(drop=True), units, sh)
    row["diag_flags"] = int(f.flag.sum())
    row["diag_flag_fe_pop_share"] = float(w[f.flag.to_numpy()].sum() / w.sum())
    row["diag_flags_with_counterfactual_share"] = float(f.counterfactual_available.sum() / f.flag.sum()) if f.flag.any() else np.nan
    return row


def evaluate_v3(nodes, units, A, X, feature_names, bands=None) -> dict:
    """evaluate_v2 plus the amendment-02 §1 cohort metrics for the units (and, for BTU methods, the bands)."""
    row = evaluate_v2(nodes, units, A, X, feature_names, bands)
    l, w, c = nodes.fe_lcoe_usd_per_kwh.to_numpy(), nodes.fe_weight_people.to_numpy(), nodes.cohort.to_numpy()
    row |= {f"unit_{k}": v for k, v in M.cohort_decomposition(units, l, w, c).items()}
    if bands is not None:
        row |= {f"band_{k}": v for k, v in M.cohort_decomposition(bands, l, w, c).items()}
    return row
