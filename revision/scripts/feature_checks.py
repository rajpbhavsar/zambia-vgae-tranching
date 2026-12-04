"""Final feature checks (protocol §3): demand-tier scaling, PVOUT attribution, economic-feature redundancy.
Descriptive geometry only; no method comparison. Output: ZVR_OUT/spec/feature_checks.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from revision import config as C
from revision.features import feature_matrix
from revision.methods.nonspatial import kmeans_bands


def main():
    out = C.output_dir() / "spec"; out.mkdir(parents=True, exist_ok=True)
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    rng = np.random.default_rng(C.MASTER_SEED)
    i, j = rng.integers(0, len(a), 300_000), rng.integers(0, len(a), 300_000)
    keep = i != j; i, j = i[keep], j[keep]
    res = {}

    # 3.1 demand tier
    urban = (a.demand_tier_kwh_per_person_yr > 400).to_numpy()
    p = urban.mean()
    tier = {"n_urban": int(urban.sum()), "n_rural": int((~urban).sum()), "tier_values_kwh_per_person_yr": sorted(a.demand_tier_kwh_per_person_yr.round(1).unique().tolist()),
            "zscore_separation_sd": float(1 / np.sqrt(p * (1 - p))), "share_of_pairs_urban_rural": float(2 * p * (1 - p))}
    parts = {}
    for coding in ("zscore", "binary01", "exclude"):
        X, names = feature_matrix(a, "R6", tier=coding)
        d2 = (X[i] - X[j]) ** 2
        tot = d2.sum(1)
        row = {"features": names}
        if coding != "exclude":
            k = names.index(f"demand_tier_{coding}")
            mixed = urban[i] != urban[j]
            row["tier_share_of_total_sq_distance_all_pairs"] = float(d2[:, k].sum() / tot.sum())
            row["tier_share_of_sq_distance_in_urban_rural_pairs_median"] = float(np.median(d2[mixed, k] / tot[mixed]))
        km = kmeans_bands(X, C.BAND_K_REFERENCE, C.MASTER_SEED)
        parts[coding] = km
        ct = pd.crosstab(km, urban)
        row["kmeans_K8_clusters_containing_urban"] = int((ct[True] > 0).sum()) if True in ct else 0
        row["kmeans_K8_max_urban_share_in_one_cluster"] = float((ct[True] / ct[True].sum()).max()) if True in ct else 0.0
        row["kmeans_K8_urban_purity_of_that_cluster"] = float((ct[True] / ct.sum(1)).max()) if True in ct else 0.0
        tier[coding] = row
    tier["ARI_kmeansK8_zscore_vs_binary01"] = adjusted_rand_score(parts["zscore"], parts["binary01"])
    tier["ARI_kmeansK8_binary01_vs_exclude"] = adjusted_rand_score(parts["binary01"], parts["exclude"])
    tier["ARI_kmeansK8_zscore_vs_exclude"] = adjusted_rand_score(parts["zscore"], parts["exclude"])
    res["3.1_demand_tier"] = tier

    # 3.2 PVOUT attribution
    fg, fd, nd = a.pvout_overlap_frac_of_gep, a.pvout_overlap_frac_of_dre, a.n_dre_overlaps
    spread = a.pvout_max - a.pvout_min
    sd = a.pvout_kwh_kwp_day.std(ddof=0)
    q = lambda s: {k: float(s.quantile(v)) for k, v in [("p01", .01), ("p10", .1), ("median", .5), ("p90", .9)]}
    res["3.2_pvout_attribution"] = {
        "frac_of_gep_polygon_in_selected_dre": q(fg), "frac_of_selected_dre_polygon_in_gep": q(fd),
        "n_dre_overlaps_distribution": {int(k): int(v) for k, v in nd.value_counts().sort_index().head(8).items()},
        "clusters_with_competing_dre": int((nd > 1).sum()),
        "minimal_overlap_both_below_1pct": int(((fg < .01) & (fd < .01)).sum()),
        "selected_overlap_below_5pct_of_gep": int((fg < .05).sum()),
        "pvout_sd_kwh_kwp_day": float(sd),
        "competing_pvout_spread_kwh_kwp_day": q(spread[nd > 1]) | {"max": float(spread.max())},
        "competing_pvout_spread_in_sd_units_p99": float(spread[nd > 1].quantile(.99) / sd) if (nd > 1).any() else 0.0,
        "abs_primary_minus_area_weighted_p99": float((a.pvout_kwh_kwp_day - a.pvout_area_weighted_kwh_kwp_day).abs().quantile(.99)),
        "spearman_pvout_ghi": float(a.pvout_kwh_kwp_day.corr(a.ghi_annual_kwh_m2, method="spearman")),
        "pearson_pvout_ghi": float(a.pvout_kwh_kwp_day.corr(a.ghi_annual_kwh_m2)),
        "ghi_units": "kWh/m2/year (GEP column description reads 'kWh/km^2'; values 1826-2131)",
        "pvout_units": "kWh/kWp/day (DRE dictionary says yearly; values 4.08-4.79 imply daily)",
    }
    Xp, _ = feature_matrix(a, "R6", solar="pvout"); Xg, _ = feature_matrix(a, "R6", solar="ghi")
    res["3.2_pvout_attribution"]["ARI_kmeansK8_pvout_vs_ghi"] = adjusted_rand_score(kmeans_bands(Xp, 8, C.MASTER_SEED), kmeans_bands(Xg, 8, C.MASTER_SEED))

    # 3.3 economic redundancy and effective influence
    X, names = feature_matrix(a, "R6", tier="binary01")
    corr = pd.DataFrame(X, columns=names).corr()
    vif = {nm: float(np.linalg.inv(corr.values)[k, k]) for k, nm in enumerate(names)}
    evals = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    base = kmeans_bands(X, 8, C.MASTER_SEED)
    loo = {nm: adjusted_rand_score(base, kmeans_bands(np.delete(X, k, axis=1), 8, C.MASTER_SEED)) for k, nm in enumerate(names)}
    res["3.3_economic_redundancy"] = {
        "pearson_fe_lcoe_vs_log_inv_per_person": float(corr.loc["fe_lcoe", "log_investment_per_person"]),
        "spearman_fe_lcoe_vs_inv_per_person": float(a.fe_lcoe_usd_per_kwh.corr(a.investment_per_fe_person_usd, method="spearman")),
        "correlation_matrix_R6": corr.round(3).to_dict(), "VIF_R6": vif,
        "pca_variance_share_R6": (evals / evals.sum()).round(4).tolist(),
        "leave_one_feature_out_ARI_kmeansK8": loo,
        "note": "R5 removes LCOE but keeps investment per person (an OnSSET economic output); X4 is the only output-free configuration.",
    }
    (out / "feature_checks.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
