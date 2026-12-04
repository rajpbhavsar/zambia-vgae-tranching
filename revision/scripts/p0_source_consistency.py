"""Row-level consistency of the GEP zm-2 fields that define F/Q2, and zm-1 polygon alignment.

For the first-electrification step of every cohort (C1: 2025, C2: 2030), nationally and within active F, checks that
the assigned technology (MinimumOverall name, MinimumOverallCode, FinalElecCode), the cost used for it
(MinimumOverallLCOE vs the technology's own LCOE column and the row minimum) and the realised investment
(InvestmentCost, InvestmentCapita, NewCapacity) agree. Expected semantics are those traced in the OnSSET source
(onsset.py V.2.0 747928c; zm-2.yml tech_code_update).
Also checks that the zm-1 cluster polygons align with the zm-2 records (ids, Area, Population, centroid offset).
Read-only on all inputs. Output: ZVR_OUT/p0/source_consistency.json and ZVR_OUT/p0/disagreements.csv"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from revision import config as C
from revision.source_checks import TECHS, later_step_c1, polygon_alignment, step_checks


def main():
    out = C.output_dir() / "p0"; out.mkdir(parents=True, exist_ok=False)
    cols = ["id", "X_deg", "Y_deg", "ElecStart", "FinalElecCode2020", "Pop2025", "Pop2030", "GridCellArea", "Pop"]
    for s in ("2025", "2030"):
        cols += [f"{c}{s}" for c in ("ElecStatusIn", "FinalElecCode", "MinimumOverall", "MinimumOverallCode", "MinimumOverallLCOE", "InvestmentCost",
                                     "InvestmentCapita", "NewConnections", "NewCapacity")] + [f"{t}{s}" for t in TECHS]
    g = pd.read_csv(C.gep_csv(), usecols=cols, low_memory=False)
    g["cohort"] = np.select([g.ElecStart == 1, g.ElecStatusIn2025 == 1], ["C0", "C1"], "C2")
    nodes = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet", columns=["gep_id", "cohort", "active"])
    f_ids, f_active = set(nodes.gep_id), set(nodes.gep_id[nodes.active])
    bad = []
    report = {"inputs": {"gep_csv": str(C.gep_csv().name), "gep_polygons": str(C.gep_polygons().name)},
              "cohort_definitions": {"C0_ElecStart_ne_FinalElecCode2020_eq_1": int(((g.ElecStart == 1) != (g.FinalElecCode2020 == 1)).sum()),
                                     "C2_not_electrified_by_2030": int(((g.cohort == "C2") & (g.ElecStatusIn2030 != 1)).sum()),
                                     "C2_with_2025_final_code_not_99": int(((g.cohort == "C2") & (g.FinalElecCode2025 != 99)).sum())}}
    for coh, y in (("C1", 2025), ("C2", 2030)):
        nat = g[g.cohort == coh]
        report[f"{coh}_{y}_national"] = step_checks(nat, y, "national", bad)
        report[f"{coh}_{y}_F_active"] = step_checks(nat[nat.id.isin(f_active)], y, "F_active", bad)
    report["C1_2030_step_national"] = later_step_c1(g)
    report["C1_2030_step_F_active"] = later_step_c1(g[g.id.isin(f_active)])
    report["polygon_alignment"] = polygon_alignment(g, f_ids)
    (pd.concat(bad) if bad else pd.DataFrame(columns=["id", "cohort", "scope", "step", "check"])).to_csv(out / "disagreements.csv", index=False)
    (out / "source_consistency.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
