import pytest

import validate_release as vr


def _run(check_fn):
    start = len(vr.RESULTS)
    check_fn()
    slice_ = vr.RESULTS[start:]
    failures = [(name, detail) for name, ok, detail in slice_ if not ok]
    assert not failures, f"{check_fn.__name__} failures: {failures}"


def test_base_table():
    _run(vr.validate_base_table)


def test_technology_counts():
    _run(vr.validate_technology_counts)


def test_assignment_tables():
    _run(vr.validate_assignment_tables)


def test_graph_and_embeddings():
    _run(vr.validate_graph_and_embeddings)


def test_table2_spatial_contiguity_and_supply_curve_metrics():
    _run(vr.validate_table2)


def test_planning_units():
    _run(vr.validate_planning_units)


def test_table3_planning_band_summary():
    _run(vr.validate_table3)


def test_k_sensitivity():
    _run(vr.validate_k_sensitivity)
