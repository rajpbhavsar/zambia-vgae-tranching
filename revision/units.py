"""Connected planning units.

Primary rule ('active_induced'): within each band, units are connected components of the graph restricted to
active (C1/C2) nodes of that band. Excluded nodes (C0) can never connect two units, because they are not
nodes of the primary graph at all.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components


def units_from_bands(bands: np.ndarray, A) -> np.ndarray:
    """Unit id per node: components of A restricted to each band. A is the active-node adjacency (CSR)."""
    bands = np.asarray(bands)
    out = np.full(len(bands), -1, dtype=np.int64)
    offset = 0
    for b in np.unique(bands):
        idx = np.where(bands == b)[0]
        k, lab = connected_components(A[idx][:, idx], directed=False)
        out[idx] = lab + offset
        offset += k
    return out


def validate_units(units: np.ndarray, A, bands: np.ndarray | None = None) -> dict:
    """Check that every unit is connected in A and (optionally) lies within a single band."""
    units = np.asarray(units)
    if (units < 0).any():
        raise ValueError("unassigned node")
    disconnected, mixed = [], []
    for u in np.unique(units):
        idx = np.where(units == u)[0]
        if len(idx) > 1 and connected_components(A[idx][:, idx], directed=False)[0] != 1:
            disconnected.append(int(u))
        if bands is not None and len(np.unique(np.asarray(bands)[idx])) != 1:
            mixed.append(int(u))
    return {"units": int(len(np.unique(units))), "disconnected_units": disconnected, "band_mixed_units": mixed}
