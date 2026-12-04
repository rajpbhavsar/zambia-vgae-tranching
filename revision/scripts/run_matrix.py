"""Run or resume the experiment matrix (PROTOCOL §5 as amended by PROTOCOL_AMENDMENT_01.md).

Execution requires --approval, which records who authorised the campaign and when (PROTOCOL §10).
  Dry run (writes nothing):  python revision/scripts/run_matrix.py --run-id RUN --dry-run
  Execute or resume:         python revision/scripts/run_matrix.py --run-id RUN --phase all --approval "<who, date>"
The identical command resumes an interrupted campaign: completed jobs are verified and skipped, failed jobs are not
retried unless --rerun-failed is given, and the campaign stops if the commit, code, inputs or environment changed.
Output: ZVR_OUT/matrix_runs/RUN/"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd

from revision import config as C
from revision import design as D
from revision import runner as R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--phase", choices=["1", "2", "sentinel", "all"], default="all")
    ap.add_argument("--only", default=None, help="regular expression on job ids")
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--rerun-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--approval", default=None)
    a = ap.parse_args(argv)
    run_dir = C.output_dir() / "matrix_runs" / a.run_id
    sel = (lambda j: re.search(a.only, j["job_id"]) is not None) if a.only else (lambda j: True)

    if a.dry_run:
        p1 = pd.DataFrame(R.phase1_jobs())
        print(p1.groupby(["family", "method", "features", "graph"]).size().to_string())
        n_sens = int((p1.family == "neural_sens_epochs").sum())
        print(f"phase 1 jobs: {len(p1)} (neural trainings: {int((p1.family == 'neural').sum()) + n_sens}, of which {n_sens} are the "
              f"{D.S9_SENS_EPOCHS}-epoch sensitivity)")
        bfile = run_dir / "budgets.json"
        if bfile.exists():
            p2 = R.phase2_jobs(json.loads(bfile.read_text())["budgets"])
            print(f"phase 2 jobs (from budgets.json): {len(p2)}")
        else:
            n_primary = len(D.UTB_FIXED_BUDGETS) + len(D.VGAE_MATCHED_K) + 12 + 1     # + 300-epoch VGAE K = 8 (amendment 02 §4)
            print(f"phase 2 jobs: at most {2 * (n_primary + 6 + 3)} (2 methods x [<= {n_primary} distinct R6 primary budgets + 6 feature + 3 graph]);"
                  " exact count after phase 1 (coinciding budgets run once)")
        return
    if not a.approval:
        raise SystemExit("execution requires --approval \"<who, date>\" (PROTOCOL §10; BLOCKERS S14)")

    ctx = R.Context(C.output_dir())
    camp = R.Campaign(run_dir, ctx, REPO)
    logf = open(run_dir / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"invocation phase={a.phase} only={a.only} max_jobs={a.max_jobs} rerun_failed={a.rerun_failed} approval={a.approval!r} commit={camp.code['commit']}")
    ran = 0

    def run(jobs):
        nonlocal ran
        for j in filter(sel, jobs):
            if a.max_jobs is not None and ran >= a.max_jobs:
                return
            if camp.status(j) == "pending" or (a.rerun_failed and camp.status(j) == "failed"):
                ran += 1
            camp.run_job(j, rerun_failed=a.rerun_failed, log=log)

    if a.phase in ("1", "all"):
        run(R.phase1_jobs())
    if a.phase in ("2", "all"):
        run(R.phase2_jobs(camp.budgets()))
    if a.phase in ("sentinel", "all"):
        camp.sentinel(log=log)
    failed = sorted(p.stem for p in (run_dir / "jobs" / "_failed").glob("*.json") if ".superseded_" not in p.name)
    log(f"finished; failed jobs: {len(failed)}" + (f" {failed}" if failed else ""))


if __name__ == "__main__":
    main()
