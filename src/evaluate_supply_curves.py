import numpy as np
import pandas as pd
from src.config import TABLES_DIR

INFILE = TABLES_DIR / "all_methods_supply_curves.csv"
SUMMARY_OUT = TABLES_DIR / "supply_curve_summary.csv"
DETAIL_OUT = TABLES_DIR / "supply_curve_detailed_metrics.csv"


def summarize_method(g: pd.DataFrame) -> dict:
    g = g.sort_values("tranche_rank").reset_index(drop=True).copy()

    g["lcoe_jump"] = g["weighted_gep_lcoe"].diff()
    g["inv_cost_jump"] = g["weighted_gep_investment_cost"].diff()
    g["conn_jump"] = g["cum_new_connections"].diff().fillna(g["cum_new_connections"])
    g["demand_jump"] = g["cum_demand"].diff().fillna(g["cum_demand"])

    positive_lcoe_jumps = g["lcoe_jump"].dropna()
    positive_lcoe_jumps = positive_lcoe_jumps[positive_lcoe_jumps > 0]

    median_jump = positive_lcoe_jumps.median() if len(positive_lcoe_jumps) > 0 else 0
    pathological_jumps = (
        (g["lcoe_jump"] > 3 * median_jump).sum() if median_jump > 0 else 0
    )

    return {
        "method": g["method"].iloc[0],
        "n_tranches": len(g),
        "total_new_connections": g["total_new_connections"].sum(),
        "total_demand": g["total_demand"].sum(),
        "first_tranche_conn_share": g["total_new_connections"].iloc[0] / g["total_new_connections"].sum(),
        "first_tranche_demand_share": g["total_demand"].iloc[0] / g["total_demand"].sum(),
        "mean_lcoe_jump": g["lcoe_jump"].dropna().mean(),
        "max_lcoe_jump": g["lcoe_jump"].dropna().max(),
        "std_lcoe_jump": g["lcoe_jump"].dropna().std(),
        "pathological_lcoe_jumps": pathological_jumps,
        "is_monotonic_lcoe": bool((g["weighted_gep_lcoe"].diff().dropna() >= -1e-12).all()),
    }


def main():
    df = pd.read_csv(INFILE, low_memory=False)

    detail_frames = []
    summaries = []

    for method, g in df.groupby("method"):
        g = g.sort_values("tranche_rank").reset_index(drop=True).copy()
        g["lcoe_jump"] = g["weighted_gep_lcoe"].diff()
        g["inv_cost_jump"] = g["weighted_gep_investment_cost"].diff()
        g["conn_jump"] = g["cum_new_connections"].diff().fillna(g["cum_new_connections"])
        g["demand_jump"] = g["cum_demand"].diff().fillna(g["cum_demand"])
        detail_frames.append(g)
        summaries.append(summarize_method(g))

    detail_df = pd.concat(detail_frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    detail_df.to_csv(DETAIL_OUT, index=False)
    summary_df.to_csv(SUMMARY_OUT, index=False)

    print("\nSupply curve summary:")
    print(summary_df)

    print("\nSaved:")
    print(SUMMARY_OUT)
    print(DETAIL_OUT)


if __name__ == "__main__":
    main()