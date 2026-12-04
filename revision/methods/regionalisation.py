"""Contiguity-constrained regionalisation with pygeoda (REDCAP full-order Ward linkage; SKATER).

pygeoda fails natively on disconnected weights, so the algorithms are run separately on each connected
component of the active graph. No artificial bridge edges are added. A total unit budget U is split across
components deterministically (largest-remainder rule, at least one unit and at most n_c units per component),
the final unit count is enforced exactly, and every unit's connectivity is validated.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from revision.units import validate_units

PYGEODA_RANDOM_SEED = 123456789
PYGEODA_THREADS = 1


def allocate_budget(component_sizes: np.ndarray, total_units: int) -> np.ndarray:
    """Largest-remainder allocation of `total_units` across components, proportional to size, with 1 <= u_c <= n_c.
    Ties in remainders are broken by larger component, then lower component index. Deterministic."""
    n = np.asarray(component_sizes, dtype=int)
    if total_units < len(n) or total_units > n.sum():
        raise ValueError(f"budget {total_units} infeasible for {len(n)} components with {n.sum()} nodes")
    quota = total_units * n / n.sum()
    u = np.clip(np.floor(quota).astype(int), 1, n)
    while u.sum() != total_units:
        if u.sum() < total_units:
            rem = np.where(u < n, quota - u, -np.inf)
            order = np.lexsort((np.arange(len(n)), -n, -rem))
            u[order[0]] += 1
        else:
            rem = np.where(u > 1, u - quota, -np.inf)
            order = np.lexsort((np.arange(len(n)), n, -rem))
            u[order[0]] -= 1
    return u


def _write_gal(path: Path, A) -> None:
    with open(path, "w") as f:
        f.write(f"0 {A.shape[0]} component ID\n")
        for i in range(A.shape[0]):
            nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
            f.write(f"{i + 1} {len(nb)}\n{' '.join(str(j + 1) for j in nb)}\n")


def _pygeoda_component(method: str, X: np.ndarray, lat, lon, A, k: int) -> np.ndarray:
    import geopandas as gpd
    import pygeoda

    m = X.shape[0]
    gdf = gpd.GeoDataFrame({f"f{j}": X[:, j] for j in range(X.shape[1])}, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    gda = pygeoda.open(gdf)
    with tempfile.TemporaryDirectory() as td:
        gal = Path(td) / "w.gal"
        _write_gal(gal, A)
        w = pygeoda.read_gal(str(gal), [str(i) for i in range(1, m + 1)])
    data = gda[[f"f{j}" for j in range(X.shape[1])]]
    kw = dict(scale_method="raw", random_seed=PYGEODA_RANDOM_SEED, cpu_threads=PYGEODA_THREADS)
    if method == "redcap":
        res = pygeoda.redcap(k, w, data, "fullorder-wardlinkage", **kw)
    elif method == "skater":
        res = pygeoda.skater(k, w, data, **kw)
    else:
        raise ValueError(method)
    return np.asarray(res["Clusters"], dtype=np.int64)


def regionalise(method: str, X: np.ndarray, lat: np.ndarray, lon: np.ndarray, A, total_units: int) -> tuple[np.ndarray, dict]:
    """Return (unit labels, report). Units are numbered consecutively across components."""
    nc, comp = connected_components(A, directed=False)
    sizes = np.bincount(comp)
    alloc = allocate_budget(sizes, total_units)
    labels = np.full(len(X), -1, dtype=np.int64); offset = 0; per_comp = []
    for c in np.argsort(-sizes, kind="stable"):
        idx = np.where(comp == c)[0]; k = int(alloc[c])
        if k == 1:
            lab = np.zeros(len(idx), dtype=np.int64)
        elif k == len(idx):
            lab = np.arange(len(idx), dtype=np.int64)
        else:
            lab = _pygeoda_component(method, X[idx], lat[idx], lon[idx], A[idx][:, idx].tocsr(), k)
        _, lab = np.unique(lab, return_inverse=True)
        if lab.max() + 1 != k:
            raise RuntimeError(f"{method}: component {c} returned {lab.max() + 1} units, expected {k}")
        labels[idx] = lab + offset; offset += k
        per_comp.append({"component_nodes": int(len(idx)), "units": k})
    report = validate_units(labels, A)
    if report["units"] != total_units or report["disconnected_units"]:
        raise RuntimeError(f"{method}: unit validation failed: {report}")
    report.update({"method": method, "components": int(nc), "allocation": per_comp})
    return labels, report
