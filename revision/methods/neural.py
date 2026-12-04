"""Graph autoencoders (VGAE reference architecture, deterministic GAE control, topology-only VGAE) with full logging.

Architecture and optimisation follow the submitted reference (src/vgae_baseline.py): two GCN layers
(hidden 32, latent 8), Adam lr 0.01, 150 epochs, PyTorch Geometric 2.7.0 reconstruction loss
(mean BCE over positive edges + mean BCE over an equal number of negatives resampled every epoch) and,
for VGAE, KL per-node mean scaled by 1/N. The embedding passed downstream is mu (evaluation mode).
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np

from revision import config as C

EPS = 1e-15


def _versions() -> dict:
    import sklearn
    import torch
    import torch_geometric
    return {"python": platform.python_version(), "torch": torch.__version__, "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "platform": platform.platform()}


def build_model(kind: str, in_dim: int | None, n_nodes: int):
    import torch
    from torch_geometric.nn import GAE, GCNConv, VGAE

    class Encoder(torch.nn.Module):
        def __init__(self, d_in, variational):
            super().__init__()
            self.variational = variational
            self.conv1 = GCNConv(d_in, C.VGAE_HIDDEN)
            self.conv_mu = GCNConv(C.VGAE_HIDDEN, C.VGAE_LATENT)
            if variational:
                self.conv_logstd = GCNConv(C.VGAE_HIDDEN, C.VGAE_LATENT)

        def forward(self, x, edge_index):
            h = torch.relu(self.conv1(x, edge_index))
            mu = self.conv_mu(h, edge_index)
            return (mu, self.conv_logstd(h, edge_index)) if self.variational else mu

    class TopologyOnly(torch.nn.Module):
        """Learnable per-node input embedding (dimension 32) replaces the feature matrix: equivalent to the
        featureless VGAE* with identity features, without a dense N x N identity."""
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(n_nodes, C.VGAE_HIDDEN)
            self.enc = Encoder(C.VGAE_HIDDEN, True)

        def forward(self, x, edge_index):
            return self.enc(self.emb.weight, edge_index)

    if kind == "vgae":
        return VGAE(Encoder(in_dim, True))
    if kind == "gae":
        return GAE(Encoder(in_dim, False))
    if kind == "vgae_topology":
        return VGAE(TopologyOnly())
    raise ValueError(kind)


def train(kind: str, X: np.ndarray | None, edges_idx: np.ndarray, n_nodes: int, seed: int, log_path: Path,
          epochs: int = C.VGAE_EPOCHS, threads: int = 4, snapshot_epochs: tuple = (), snapshot_dir: Path | None = None) -> tuple[np.ndarray, dict]:
    """Train one model and return (mu embedding, run summary). `edges_idx` is a (2, E) array of undirected edges
    over node positions; it is made directed in both orientations as in the frozen code.
    `snapshot_epochs` (multiples of 10; used by the training-length check) saves the evaluation-mode mu that is
    already computed at those epochs to `snapshot_dir`/mu_epochNNNN.npy. It draws no random numbers, so the
    training trajectory is unchanged."""
    if any(e % 10 or e > epochs for e in snapshot_epochs) or (snapshot_epochs and snapshot_dir is None):
        raise ValueError("snapshot epochs must be multiples of 10 within the run, with a snapshot_dir")
    import psutil
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from torch_geometric.utils import negative_sampling, to_undirected

    random.seed(seed)   # PyG negative_sampling draws from Python's `random` (_negative_sampling.py L329)
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    ei = to_undirected(torch.as_tensor(edges_idx, dtype=torch.long), num_nodes=n_nodes)
    x = torch.as_tensor(X, dtype=torch.float32) if X is not None else torch.zeros((n_nodes, 1))
    model = build_model(kind, None if X is None else X.shape[1], n_nodes)
    opt = torch.optim.Adam(model.parameters(), lr=C.VGAE_LR)
    gen = torch.Generator().manual_seed(seed + 1)
    eval_neg = torch.randint(0, n_nodes, (2, 50_000), generator=gen)
    eval_pos = ei[:, torch.randperm(ei.size(1), generator=gen)[:50_000]]
    proc = psutil.Process(); peak = proc.memory_info().rss; prev_mu = None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train(); opt.zero_grad()
            z = model.encode(x, ei)
            pos = -torch.log(model.decoder(z, ei, sigmoid=True) + EPS).mean()
            neg_ei = negative_sampling(ei, z.size(0))
            neg = -torch.log(1 - model.decoder(z, neg_ei, sigmoid=True) + EPS).mean()
            recon = pos + neg
            if kind.startswith("vgae"):
                kl_raw = model.kl_loss(); kl_scaled = kl_raw / n_nodes
                loss = recon + kl_scaled
            else:
                kl_raw = kl_scaled = torch.tensor(0.0); loss = recon
            loss.backward()
            gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None)))
            opt.step()
            rec = {"epoch": epoch, "pos_loss": pos.item(), "neg_loss": neg.item(), "recon": recon.item(), "kl_raw": kl_raw.item(),
                   "kl_scaled": kl_scaled.item(), "total": loss.item(), "grad_norm": gnorm, "epoch_s": time.perf_counter() - t0}
            if epoch % 10 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    mu = model.encode(x, ei)
                    s = torch.cat([model.decoder(mu, eval_pos, sigmoid=True), model.decoder(mu, eval_neg, sigmoid=True)]).numpy()
                    y = np.r_[np.ones(eval_pos.size(1)), np.zeros(eval_neg.size(1))]
                    rec["recon_auc"], rec["recon_ap"] = float(roc_auc_score(y, s)), float(average_precision_score(y, s))
                    if prev_mu is not None:
                        rec["embedding_drift"] = float(torch.linalg.norm(mu - prev_mu) / torch.linalg.norm(mu))
                    prev_mu = mu.clone()
                    if epoch in snapshot_epochs:
                        np.save(Path(snapshot_dir) / f"mu_epoch{epoch:04d}.npy", mu.numpy().astype(np.float64))
            peak = max(peak, proc.memory_info().rss)
            log.write(json.dumps(rec) + "\n")
    model.eval()
    with torch.no_grad():
        mu = model.encode(x, ei).numpy().astype(np.float64)
    total_s = time.perf_counter() - t_start
    hist = [json.loads(l) for l in open(log_path, encoding="utf-8")]
    last20 = [h["total"] for h in hist[-20:]]
    summary = {"kind": kind, "seed": seed, "epochs": epochs, "n_nodes": n_nodes, "n_directed_edges": int(ei.size(1)),
               "n_features": None if X is None else int(X.shape[1]), "threads": threads, "train_seconds": total_s,
               "peak_rss_mb": peak / 1e6, "final": hist[-1], "rel_change_total_last20": float((last20[0] - last20[-1]) / abs(last20[0])),
               "embedding_sha256": hashlib.sha256(np.ascontiguousarray(mu).tobytes()).hexdigest(),
               "embedding_shape": list(mu.shape), "embedding_finite": bool(np.isfinite(mu).all()), "versions": _versions()}
    return mu, summary
