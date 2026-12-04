"""Non-spatial band methods and diagnostic bounds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from revision.config import KMEANS_N_INIT


def kmeans_bands(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT).fit_predict(X)


def costbins_historical(lcoe: np.ndarray, k: int) -> np.ndarray:
    """Submitted rule: equal-count bins of rank(method='first'). Ties are split by row order, so callers must pass
    rows in ascending GEP id for determinism."""
    r = pd.Series(lcoe).rank(method="first")
    return pd.qcut(r, q=k, labels=False).to_numpy()


def costbins_tie_aware(lcoe: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    """Equal-population bins by LCOE; nodes with identical LCOE always share a bin (a value is assigned to the bin
    in which its cumulative population starts)."""
    df = pd.DataFrame({"l": lcoe, "w": weights}).groupby("l", sort=True).w.sum()
    start = (df.cumsum() - df) / df.sum()
    bin_of_value = np.minimum((start * k).astype(int), k - 1)
    return pd.Series(lcoe).map(bin_of_value).to_numpy()


def coordinate_bounds(lat: np.ndarray, lon: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Diagnostic spatial-ceiling partition (location only). Not a planning benchmark."""
    lat0 = np.radians(np.mean(lat))
    xy = np.c_[np.asarray(lon) * 111.32 * np.cos(lat0), np.asarray(lat) * 110.57]
    return KMeans(n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT).fit_predict(xy)


def random_bounds(n: int, k: int, seed: int) -> np.ndarray:
    """Diagnostic fidelity-floor partition (equal-size random bands). Not a planning benchmark."""
    return np.random.default_rng(seed).permutation(np.arange(n) % k)
