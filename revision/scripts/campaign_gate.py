"""Phase gate and results manifest for a campaign (read-only on the campaign folder).

  python revision/scripts/campaign_gate.py RUN_ID --phase 1     # after phase 1: completeness, validation, derived budgets
  python revision/scripts/campaign_gate.py RUN_ID --phase all   # after phase 2 and the sentinel: full validation and manifest
Strict: exits with status 1 unless every check passes and every phase-defining check is present.
Output (write-once): ZVR_OUT/stage4_2/analysis/<RUN_ID>_gate<phase>_<UTC time>/
  validation.json, jobs.csv (spec, verification, resources, output hashes), failures.json, file_manifest_sha256.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from revision import config as C
from revision.analysis.collect import collect, sha256_file
from revision.analysis.validate import validate


def gate_passed(checks: list[dict], phase: str) -> bool:
    """Strict gate: every check must pass, and the phase-defining checks must be present (an absent check is a failure)."""
    required = {"campaign locked to the approved clean commit", "every expected job completed", "no unexpected job folders",
                "every completed job re-verifies (DONE, output hashes, no unrecorded files)", "no unresolved failed job",
                "no interrupted temporary folder left", "every job ran at the campaign commit",
                "every job's recorded specification equals the enumeration exactly (seeds, budgets, epochs)",
                "metric rows per job (own graph: 25/5/1; fixed-label: 3 on the primary graph)", "FE population conserved in every partition",
                "cohort SSE decomposition exact (rel. error < 1e-12)", "no missing core metric",
                "main VGAE R6 seed 0 embedding equals the preflight embedding (d08b160a)",
                "300-epoch runs: epoch-150 checkpoints equal the main embeddings",
                "300-epoch seeds 0-2 equal the stage-4.1 convergence runs (separate session, b2ba512)"}
    required |= ({"phase-2 budgets derivable from phase 1 (budgets.json not yet written)"} if phase == "1" else
                 {"budgets.json equals budgets re-derived from the metrics", "REDCAP/SKATER unit counts equal their budgets exactly",
                  "sentinel: retrained seed-0 embedding and all ten matched checkpoints identical"})
    names = {x["check"] for x in checks}
    return required <= names and all(x["passed"] for x in checks)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id"); ap.add_argument("--phase", choices=["1", "all"], required=True)
    ap.add_argument("--campaign-commit", default="0c08a667c12aa0ce4036e591626a1c287ee404ba")
    a = ap.parse_args(argv)
    run_dir = C.output_dir() / "matrix_runs" / a.run_id
    out = C.output_dir() / "stage4_2" / "analysis" / f"{a.run_id}_gate{a.phase}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=False)
    c = collect(run_dir)
    checks = validate(c, a.campaign_commit, a.phase, C.output_dir() / "stage4_1" / "convergence_s9")
    summary = {"run_id": a.run_id, "phase": a.phase, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "jobs_completed": int(len(c["jobs"])), "jobs_by_family": c["jobs"].groupby("family").size().to_dict() if len(c["jobs"]) else {},
               "metric_rows": int(len(c["metrics"])), "all_checks_pass": all(x["passed"] for x in checks),
               "gate_passed": gate_passed(checks, a.phase), "checks": checks,
               "failed_active": [f["file"] for f in c["failed_active"]], "failed_superseded": [f["file"] for f in c["failed_superseded"]],
               "aborted": c["aborted"], "budgets_json": c["budgets"], "sentinel": c["sentinel"]}
    (out / "validation.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    c["jobs"].to_csv(out / "jobs.csv", index=False)
    (out / "failures.json").write_text(json.dumps(c["failed_active"] + c["failed_superseded"], indent=1), encoding="utf-8")
    with open(out / "file_manifest_sha256.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "sha256", "bytes"])
        for p in sorted(run_dir.rglob("*")):
            if p.is_file():
                w.writerow([p.relative_to(run_dir).as_posix(), sha256_file(p), p.stat().st_size])
    for x in checks:
        print(("PASS " if x["passed"] else "FAIL ") + x["check"] + (f"  [{x['detail'][:160]}]" if x["detail"] else ""))
    print(f"jobs {summary['jobs_completed']} {summary['jobs_by_family']} | metric rows {summary['metric_rows']} | report {out}")
    print("GATE PASSED" if summary["gate_passed"] else "GATE FAILED: do not proceed")
    if not summary["gate_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
