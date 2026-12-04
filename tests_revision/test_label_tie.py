"""Regression test for the 0.50 planning-label threshold tie. The planning-layer code of the experimental runs is exercised, never changed.

A unit whose stand-alone PV share is exactly one half in exact arithmetic can be computed as 0.49999999999999994 by the
pandas summation used in the runs, so the reference rule (share >= 0.50) labels it `mixed_transition` instead of
`offgrid_solar_favourable`. In R1-matrix this affects one five-cluster unit (308 FE people) in five fixed-label rows
of the k-means `R6|solar=none` sensitivity on union4; no reported comparison uses those rows.
"""
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import planning_layer as P

SA = ["55.204771", "77.810187", "55.823608"]          # synthetic weights (not campaign data) with an exact 1/2 share
GRID = ["92.245389", "96.593177"]


def test_frozen_rule_mislabels_an_exact_half():
    w = np.array([float(x) for x in SA + GRID]); tech = pd.Series(["SA_PV"] * 3 + ["Grid"] * 2)
    exact = sum(map(Fraction, w[:3])) / sum(map(Fraction, w))
    sh = P.unit_shares(np.zeros(5, int), tech, w)
    assert exact == Fraction(1, 2)                                            # the inputs' exact share is one half
    assert float(sh.SA_PV.iat[0]) == 0.49999999999999994                     # floating-point result of the reference code
    assert P.planning_labels(sh).iat[0] == "mixed_transition"                 # reference behaviour (documented, not changed)
    assert float(sh.SA_PV.iat[0]) >= 0.50 - 1e-12                             # a tolerance-aware rule would say off-grid solar


OUT = Path(os.environ.get("ZVR_OUT", "")) if os.environ.get("ZVR_OUT") else None


@pytest.mark.skipif(OUT is None or not (OUT / "matrix_runs" / "R1-matrix").exists(), reason="needs the stored R1-matrix outputs (ZVR_OUT)")
def test_r1_matrix_tie_is_one_unit_of_308_people_and_stored_values_match_frozen_code():
    from revision.analysis import independent as I
    n = pd.read_parquet(OUT / "data" / "fq2_nodes.parquet"); n = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = pd.read_parquet(OUT / "graph" / "sens_union4.parquet"); ei, ej = I.edge_index(e, n.gep_id.to_numpy())
    w = n.fe_weight_people.to_numpy(float)
    for i in range(5):
        job = OUT / "matrix_runs" / "R1-matrix" / "jobs" / f"btu__kmeans__R6-solar-none__primary_union8__kmeans_features{i:02d}"
        lab = pd.read_parquet(job / "partitions.parquet")["label_K8_d0"].to_numpy()
        u = I.canonical(I.units_from_labels(lab, ei, ej))
        sh = P.unit_shares(u, n.fe_technology, w)
        frozen = P.planning_labels(sh)
        tolerant = P.planning_labels(sh.assign(SA_PV=np.where(np.isclose(sh.SA_PV, 0.5, rtol=0, atol=1e-12), 0.5, sh.SA_PV)))
        diff = frozen.index[frozen != tolerant]
        assert len(diff) == 1                                                  # exactly one tied unit
        k = diff[0]; members = u == k
        assert members.sum() == 5 and abs(w[members].sum() - 308.0471) < 1e-3
        stored = pd.read_parquet(job / "metrics.parquet")
        row = stored[(stored.analysis == "fixed_label") & (stored.eval_graph == "sens_union4")].iloc[0]
        lab_n = frozen.reindex(u).to_numpy()
        assert w[lab_n == "mixed_transition"].sum() / w.sum() == pytest.approx(row["diag_label_fe_pop_share_mixed_transition"], abs=1e-15)
