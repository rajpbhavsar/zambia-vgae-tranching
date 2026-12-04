"""Code-path tests for the neural harness on a toy graph (few epochs; not an experiment)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from revision.methods.neural import train


@pytest.mark.parametrize("kind,use_x", [("vgae", True), ("gae", True), ("vgae_topology", False)])
def test_train_runs_logs_and_is_deterministic(tmp_path, kind, use_x):
    rng = np.random.default_rng(0); n = 40
    edges = np.array([[i, (i + 1) % n] for i in range(n)] + [[i, (i + 5) % n] for i in range(n)]).T
    X = rng.normal(size=(n, 6)) if use_x else None
    mu1, s1 = train(kind, X, edges, n, seed=7, log_path=tmp_path / "a.jsonl", epochs=12, threads=1)
    mu2, s2 = train(kind, X, edges, n, seed=7, log_path=tmp_path / "b.jsonl", epochs=12, threads=1)
    assert mu1.shape == (n, 8) and np.isfinite(mu1).all()
    assert s1["embedding_sha256"] == s2["embedding_sha256"]                       # deterministic given seed
    rows = [json.loads(l) for l in open(tmp_path / "a.jsonl")]
    assert len(rows) == 12 and {"pos_loss", "neg_loss", "recon", "kl_raw", "kl_scaled", "total", "grad_norm"} <= set(rows[0])
    assert "recon_auc" in rows[9] and "embedding_drift" in rows[11]
    if kind == "gae":
        assert all(r["kl_raw"] == 0 for r in rows)
    else:
        assert np.isclose(rows[0]["kl_scaled"], rows[0]["kl_raw"] / n)
        assert np.isclose(rows[0]["total"], rows[0]["recon"] + rows[0]["kl_scaled"], rtol=1e-6)


def test_snapshot_equals_shorter_run(tmp_path):
    """Snapshots do not perturb training: mu saved at epoch 10 of a 20-epoch run equals the final mu of a 10-epoch run,
    and the 20-epoch result is identical with and without snapshots (training-length check)."""
    rng = np.random.default_rng(1); n = 40
    edges = np.array([[i, (i + 1) % n] for i in range(n)] + [[i, (i + 7) % n] for i in range(n)]).T
    X = rng.normal(size=(n, 6))
    mu10, _ = train("vgae", X, edges, n, seed=3, log_path=tmp_path / "a.jsonl", epochs=10, threads=1)
    mu20s, s20s = train("vgae", X, edges, n, seed=3, log_path=tmp_path / "b.jsonl", epochs=20, threads=1, snapshot_epochs=(10, 20), snapshot_dir=tmp_path)
    _, s20 = train("vgae", X, edges, n, seed=3, log_path=tmp_path / "c.jsonl", epochs=20, threads=1)
    assert np.array_equal(np.load(tmp_path / "mu_epoch0010.npy"), mu10)
    assert np.array_equal(np.load(tmp_path / "mu_epoch0020.npy"), mu20s)
    assert s20s["embedding_sha256"] == s20["embedding_sha256"]
    with pytest.raises(ValueError):
        train("vgae", X, edges, n, seed=3, log_path=tmp_path / "d.jsonl", epochs=20, threads=1, snapshot_epochs=(15,), snapshot_dir=tmp_path)
