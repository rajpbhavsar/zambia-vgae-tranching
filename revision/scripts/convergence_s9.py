"""Amendment 01 §5 training-duration check. Diagnostic only: not a matrix run, never used to compare methods.

Default: three vgae_R6 seeds trained continuously for 300 epochs with evaluation-mode snapshots at 150/200/250/300,
then the stability measures and the pre-stated decision rule. `--extend` runs the 450-epoch step (snapshots at 300
and 450), which the rule calls for only if 150 epochs are not retained. `--analyse-only` re-analyses saved snapshots
without training. Outputs are write-once.
Output: ZVR_OUT/stage4_1/convergence_s9/ (decision.json, analysis.json, per-seed logs and snapshots)."""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes

from revision import config as C
from revision import design as D
from revision import graph as G
from revision.evaluate import evaluate_v2
from revision.features import feature_matrix
from revision.methods.neural import train
from revision.methods.nonspatial import kmeans_bands
from revision.metrics import ari
from revision.protocol_seeds import seeds
from revision.units import units_from_bands


def load():
    n = pd.read_parquet(C.output_dir() / "data" / "fq2_nodes.parquet")
    a = n[n.active].sort_values("gep_id").reset_index(drop=True)
    e = pd.read_parquet(C.output_dir() / "graph" / "primary_union8.parquet")
    A = G.adjacency(e, a.gep_id.values)
    pos = pd.Series(np.arange(len(a)), index=a.gep_id.values)
    edges_idx = np.vstack([pos.loc[e.gep_a].values, pos.loc[e.gep_b].values])
    X, names = feature_matrix(a, C.PRIMARY_FEATURES, tier=C.PRIMARY_TIER_CODING, solar=C.PRIMARY_SOLAR)
    return a, A, edges_idx, X, names


def array_sha(mu) -> str:
    return hashlib.sha256(np.ascontiguousarray(mu).tobytes()).hexdigest()


def rel_procrustes(m1, m2) -> float:
    """Relative Frobenius change after optimal rotation of centred m1 onto centred m2."""
    a, b = m1 - m1.mean(0), m2 - m2.mean(0)
    R, _ = orthogonal_procrustes(a, b)
    return float(np.linalg.norm(a @ R - b) / np.linalg.norm(b))


def snapshot_partitions(mu, A):
    km = seeds("downstream_kmeans")
    bands = {K: [kmeans_bands(mu, K, s) for s in km] for K in C.BAND_K_GRID}
    units8 = units_from_bands(bands[C.BAND_K_REFERENCE][D.DOWNSTREAM_REALISATION_INDEX], A)
    return bands, units8


def train_runs(out: Path, epochs: int, snapshots: tuple, tag: str, data) -> dict:
    a, A, edges_idx, X, names = data
    summaries = {}
    for idx in D.CONVERGENCE_SEED_INDICES:
        seed = seeds("vgae_R6")[idx]
        sd = out / f"seed{idx}_{tag}"; sd.mkdir(parents=True, exist_ok=False)
        _, s = train("vgae", X, edges_idx, len(a), seed, sd / "log.jsonl", epochs=epochs, snapshot_epochs=snapshots, snapshot_dir=sd)
        (sd / "summary.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
        summaries[idx] = s
    return summaries


def analyse(out: Path, tag: str, epochs_list: tuple, ref_epoch: int, cmp_epoch: int, data) -> dict:
    """Stability of partitions between ref_epoch and cmp_epoch within seeds vs between seeds at ref_epoch."""
    a, A, edges_idx, X, names = data
    snap, part, metrics, logs = {}, {}, {}, {}
    for idx in D.CONVERGENCE_SEED_INDICES:
        sd = out / f"seed{idx}_{tag}"
        logs[idx] = [json.loads(l) for l in open(sd / "log.jsonl", encoding="utf-8")]
        for E in epochs_list:
            mu = np.load(sd / f"mu_epoch{E:04d}.npy"); snap[idx, E] = mu
            t = time.perf_counter(); part[idx, E] = snapshot_partitions(mu, A)
            bands8 = part[idx, E][0][C.BAND_K_REFERENCE][D.DOWNSTREAM_REALISATION_INDEX]
            metrics[idx, E] = evaluate_v2(a, part[idx, E][1], A, X, names, bands8) | {
                "native_units_by_K": {K: int(len(np.unique(units_from_bands(part[idx, E][0][K][D.DOWNSTREAM_REALISATION_INDEX], A))))
                                      for K in C.BAND_K_GRID}, "partition_seconds": time.perf_counter() - t}
    r = D.DOWNSTREAM_REALISATION_INDEX
    within = {idx: {"band_ARI_by_K": {K: ari(part[idx, ref_epoch][0][K][r], part[idx, cmp_epoch][0][K][r]) for K in C.BAND_K_GRID},
                    "unit_ARI_K8": ari(part[idx, ref_epoch][1], part[idx, cmp_epoch][1]),
                    "procrustes_rel_change": rel_procrustes(snap[idx, ref_epoch], snap[idx, cmp_epoch]),
                    "intermediate_band_ARI_K8_to_final": {E: ari(part[idx, E][0][C.BAND_K_REFERENCE][r], part[idx, cmp_epoch][0][C.BAND_K_REFERENCE][r])
                                                          for E in epochs_list}}
              for idx in D.CONVERGENCE_SEED_INDICES}
    pairs = list(itertools.combinations(D.CONVERGENCE_SEED_INDICES, 2))
    between = {"band_ARI_by_K": {K: {f"{i}-{j}": ari(part[i, ref_epoch][0][K][r], part[j, ref_epoch][0][K][r]) for i, j in pairs} for K in C.BAND_K_GRID},
               "unit_ARI_K8": {f"{i}-{j}": ari(part[i, ref_epoch][1], part[j, ref_epoch][1]) for i, j in pairs},
               "procrustes_rel_change": {f"{i}-{j}": rel_procrustes(snap[i, ref_epoch], snap[j, ref_epoch]) for i, j in pairs}}
    min_between_band = {K: min(v.values()) for K, v in between["band_ARI_by_K"].items()}
    min_between_unit = min(between["unit_ARI_K8"].values())
    passes = {idx: {"bands": {K: within[idx]["band_ARI_by_K"][K] >= min_between_band[K] for K in C.BAND_K_GRID},
                    "units_K8": within[idx]["unit_ARI_K8"] >= min_between_unit} for idx in D.CONVERGENCE_SEED_INDICES}
    stable = all(all(p["bands"].values()) and p["units_K8"] for p in passes.values())
    dynamics = {}
    for idx, h in logs.items():
        by = {x["epoch"]: x for x in h}
        w0 = {E: max(1, E - 19) for E in epochs_list}       # first epoch of the 20-epoch window ending at E
        dynamics[idx] = {E: {"rel_change_total_last20": (by[w0[E]]["total"] - by[E]["total"]) / abs(by[w0[E]]["total"]),
                             "rel_change_recon_last20": (by[w0[E]]["recon"] - by[E]["recon"]) / abs(by[w0[E]]["recon"]),
                             "kl_raw_change_last20": by[E]["kl_raw"] - by[w0[E]]["kl_raw"], "kl_scaled": by[E]["kl_scaled"],
                             "kl_share_of_total": by[E]["kl_scaled"] / by[E]["total"], "grad_norm": by[E]["grad_norm"],
                             "embedding_drift_last10": by[E].get("embedding_drift"), "recon_auc": by[E].get("recon_auc")} for E in epochs_list}
    keep = ["units", "unit_R2_between", "unit_wRMSE", "unit_W1", "unit_extent_km_median", "unit_extent_km_p90", "unit_singletons", "band_R2_between"]
    return {"ref_epoch": ref_epoch, "cmp_epoch": cmp_epoch, "within_seed": within, "between_seed_at_ref": between,
            "min_between_seed_band_ARI_by_K": min_between_band, "min_between_seed_unit_ARI_K8": min_between_unit,
            "criterion_passes": passes, "stable": stable, "dynamics": dynamics,
            "metrics_descriptive": {f"seed{idx}_epoch{E}": {k: metrics[idx, E][k] for k in keep} | {"native_units_by_K": metrics[idx, E]["native_units_by_K"]}
                                    for idx in D.CONVERGENCE_SEED_INDICES for E in epochs_list},
            "metrics_full": {f"seed{idx}_epoch{E}": metrics[idx, E] for idx in D.CONVERGENCE_SEED_INDICES for E in epochs_list}}


def main(argv):
    out = C.output_dir() / "stage4_1" / "convergence_s9"
    data = load()
    if "--extend" not in argv:
        if "--analyse-only" in argv:                       # re-analyse saved snapshots; never retrains
            summ = {i: json.loads((out / f"seed{i}_300" / "summary.json").read_text()) for i in D.CONVERGENCE_SEED_INDICES}
            if (out / "decision.json").exists():
                raise SystemExit("decision.json exists; analysis outputs are write-once")
        else:
            out.mkdir(parents=True, exist_ok=False)
            summ = train_runs(out, D.CONVERGENCE_EPOCHS, D.CONVERGENCE_SNAPSHOTS, "300", data)
        s150 = array_sha(np.load(out / "seed0_300" / f"mu_epoch{C.VGAE_EPOCHS:04d}.npy"))
        trajectory = {"seed0_epoch150_sha256": s150, "preflight_sha256": D.PREFLIGHT_EMBEDDING_SHA256, "identical": s150 == D.PREFLIGHT_EMBEDDING_SHA256}
        if not trajectory["identical"]:
            (out / "decision.json").write_text(json.dumps({"trajectory_check": trajectory, "decision": "INVALID: trajectory check failed; stop"}, indent=1))
            raise SystemExit("trajectory check failed")
        res = analyse(out, "300", D.CONVERGENCE_SNAPSHOTS, C.VGAE_EPOCHS, D.CONVERGENCE_EPOCHS, data)
        decision = "retain 150 epochs" if res["stable"] else "150 not retained: run the 450-epoch step (--extend)"
        res["train_summaries"] = {i: {k: s[k] for k in ("seed", "epochs", "train_seconds", "peak_rss_mb", "embedding_sha256")} for i, s in summ.items()}
    else:
        prior = json.loads((out / "decision.json").read_text())
        if prior["decision"] != "150 not retained: run the 450-epoch step (--extend)":
            raise SystemExit("the rule does not call for the 450-epoch step")
        if (out / "decision_450.json").exists():
            raise SystemExit("decision_450.json exists; analysis outputs are write-once")
        if "--analyse-only" in argv:
            summ = {i: json.loads((out / f"seed{i}_450" / "summary.json").read_text()) for i in D.CONVERGENCE_SEED_INDICES}
        else:
            summ = train_runs(out, D.CONVERGENCE_EXTENDED_EPOCHS, (D.CONVERGENCE_EPOCHS, D.CONVERGENCE_EXTENDED_EPOCHS), "450", data)
        res = analyse(out, "450", (D.CONVERGENCE_EPOCHS, D.CONVERGENCE_EXTENDED_EPOCHS), D.CONVERGENCE_EPOCHS, D.CONVERGENCE_EXTENDED_EPOCHS, data)
        decision = "select 300 epochs" if res["stable"] else "unresolved at 450: refer to the authors"
        trajectory = prior["trajectory_check"]
    (out / f"analysis_{'450' if '--extend' in argv else '300'}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (out / ("decision_450.json" if "--extend" in argv else "decision.json")).write_text(json.dumps({"trajectory_check": trajectory, "stable": res["stable"], "decision": decision,
                                                   "rule": "amendment 01 §5", "min_between_seed_band_ARI_by_K": res["min_between_seed_band_ARI_by_K"],
                                                   "min_between_seed_unit_ARI_K8": res["min_between_seed_unit_ARI_K8"],
                                                   "within_seed": {i: {"band_ARI_by_K": w["band_ARI_by_K"], "unit_ARI_K8": w["unit_ARI_K8"]}
                                                                   for i, w in res["within_seed"].items()}}, indent=1, default=float), encoding="utf-8")
    print(decision)


if __name__ == "__main__":
    main(sys.argv[1:])
