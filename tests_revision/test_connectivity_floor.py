"""Exact bounds of the connectivity-floor decomposition on small synthetic graphs: T >= P >= max(c(G), K) and T = P + X."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision" / "scripts"))
pytest.importorskip("scipy")
from stage12b_connectivity_floor import floor_terms, graph_components  # noqa: E402


def _terms(edges, n, lab):
    ei, ej = (np.array(x, dtype=np.int64) for x in zip(*edges)) if edges else (np.array([], np.int64), np.array([], np.int64))
    c, comp = graph_components(ei, ej, n)
    return floor_terms(np.array(lab), ei, ej, comp, c)


def test_path_graph_two_labels():
    # path 0-1-2-3-4-5, labels A A B B A A: label A splits into two pieces on one connected graph
    T, P, X, F, K = _terms([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6, [0, 0, 1, 1, 0, 0])
    assert (T, P, X, F, K) == (3, 2, 1, 2, 2)


def test_aabb_counterexample_partition_divides_graph_but_x_is_zero():
    # path 0-1-2-3 with labels A A B B: one graph component is divided into two regions, yet X = 0.
    # X counts repeated same-tranche fragments within one graph component, not all divisions created by the labelling.
    T, P, X, F, K = _terms([(0, 1), (1, 2), (2, 3)], 4, [0, 0, 1, 1])
    assert (T, P, X, F, K) == (2, 2, 0, 2, 2)


def test_isolates_count_in_floor_not_in_splits():
    # two isolated nodes plus an edge; every node its own label class except the edge pair
    T, P, X, F, K = _terms([(0, 1)], 4, [0, 0, 1, 1])
    assert T == 3 and P == 3 and X == 0 and F == 3 and K == 2


def test_random_graphs_satisfy_bounds():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 40)); m = int(rng.integers(0, 2 * n))
        edges = sorted({tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(m)})
        lab = rng.integers(0, int(rng.integers(1, 6)), n)
        T, P, X, F, K = _terms(edges, n, lab)
        assert T >= P >= F and T == P + X and X >= 0
