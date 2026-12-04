"""Fixed, documented seed assignment. Every stream is derived from MASTER_SEED with numpy SeedSequence and a stream
name, so seeds are reproducible, disjoint across streams, and independent of run order. Fixed with the analysis protocol."""
from __future__ import annotations

import hashlib

import numpy as np

from revision.config import MASTER_SEED

STREAM_SIZES = {"vgae_R6": 30, "vgae_R5": 10, "vgae_X4": 10, "vgae_topology": 10, "gae_R6": 10,
                "vgae_R6_k4": 10, "vgae_R6_k16": 10, "vgae_R6_cap20": 10,
                "vgae_R6_tierExclude": 10, "vgae_R6_tierZ": 10, "vgae_R6_ghi": 10, "vgae_R6_noSolar": 10, "downstream_kmeans": 5,
                "kmeans_features": 5, "smoothing": 5, "bounds": 5}


def seeds(stream: str) -> list[int]:
    if stream not in STREAM_SIZES:
        raise KeyError(stream)
    key = int(hashlib.sha256(stream.encode()).hexdigest()[:8], 16)
    ss = np.random.SeedSequence([MASTER_SEED, key])
    return [int(x) for x in ss.generate_state(STREAM_SIZES[stream], dtype=np.uint32) % (2**31 - 1)]
