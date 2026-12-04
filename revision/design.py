"""Design constants fixed by revision/docs/PROTOCOL_AMENDMENT_01.md (4 November 2026).

config.py holds the parameters frozen with PROTOCOL.md and is not edited. Everything that amendment 01 adds or
clarifies lives here, so that the runner, the comparison functions and the convergence check read one source.
"""
from __future__ import annotations

from revision import config as C

AMENDMENT = "PROTOCOL_AMENDMENT_01.md"

# §1.1 comparison points
UTB_FIXED_BUDGETS = (500, 1000, 2000, 4000)
VGAE_MATCHED_K = C.BAND_K_GRID            # REDCAP/SKATER at the VGAE R6 median native count for every K
OTHER_MATCHED_K = C.BAND_K_REFERENCE      # all other BTU configurations: K = 8
DOWNSTREAM_REALISATION_INDEX = 0          # downstream k-means seed index used for realisation-level partitions

# §1.2 Pareto vector: (metric key in evaluate_v2 output, lower_is_better)
PARETO_METRICS = (("unit_wRMSE", True), ("unit_W1", True), ("unit_extent_km_median", True))

# §1.4 pygeoda threads (protocol setting retained)
PYGEODA_THREADS = 1

# §4 illustrative units
EXAMPLE_MIN_CLUSTERS = 10
EXAMPLE_WINDOW_MARGIN_FRAC = 0.10
EXAMPLE_WINDOW_MIN_MARGIN_KM = 5.0

# §5 training-duration check
CONVERGENCE_SEED_INDICES = (0, 1, 2)      # first three vgae_R6 seeds
CONVERGENCE_EPOCHS = 300
CONVERGENCE_EXTENDED_EPOCHS = 450
CONVERGENCE_SNAPSHOTS = (150, 200, 250, 300)
PREFLIGHT_EMBEDDING_SHA256 = "d08b160a0c624396642eb3460c8670902b20fd18f5d71b849aa3812ce7ffd5cb"

# Training length used by the matrix: the frozen reference unless the §5 check selects otherwise (recorded in DEVIATIONS.md)
VGAE_EPOCHS_MATRIX = C.VGAE_EPOCHS


def median_count(counts) -> int:
    """Median native unit count over seeds, rounded half up (amendment 01 §1.1)."""
    import numpy as np
    return int(np.floor(np.median(np.asarray(counts, float)) + 0.5))


# ---- amendment 02 (4 November 2026; PROTOCOL_AMENDMENT_02.md) ----
AMENDMENT_02 = "PROTOCOL_AMENDMENT_02.md"
# §2 (S16): untrained graph-smoothing controls on each sensitivity graph (R6 features, `smoothing` seed stream)
SMOOTHING_SENSITIVITY_HOPS = (1, 2, 4)
# §4 (S9): 300-epoch sensitivity for the first ten vgae_R6 seeds; the epoch-150 checkpoint must equal the main job's embedding
S9_SENS_SEED_INDICES = tuple(range(10))
S9_SENS_EPOCHS = 300
S9_CHECKPOINT_EPOCH = C.VGAE_EPOCHS
