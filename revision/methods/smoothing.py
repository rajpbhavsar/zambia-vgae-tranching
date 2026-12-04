"""Untrained graph feature smoothing (GCN propagation without learned weights) followed by k-means."""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags, identity

from revision.methods.nonspatial import kmeans_bands


def normalised_adjacency(A):
    """D^-1/2 (A + I) D^-1/2, the propagation operator used by GCNConv with default settings."""
    At = A + identity(A.shape[0], format="csr")
    d = np.asarray(At.sum(1)).ravel()
    Dm = diags(1.0 / np.sqrt(d))
    return (Dm @ At @ Dm).tocsr()


def smoothed_features(A, X: np.ndarray, hops: int) -> np.ndarray:
    Ah = normalised_adjacency(A)
    S = X.copy()
    for _ in range(hops):
        S = Ah @ S
    return np.asarray(S)


def smoothing_bands(A, X: np.ndarray, hops: int, k: int, seed: int) -> np.ndarray:
    return kmeans_bands(smoothed_features(A, X, hops), k, seed)
