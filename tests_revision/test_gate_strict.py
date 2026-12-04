"""The production gate is strict: one failed check, or a missing phase-defining check, fails the gate."""
from revision.scripts.campaign_gate import gate_passed

PHASE1 = ["campaign locked to the approved clean commit", "every expected job completed", "no unexpected job folders",
          "every completed job re-verifies (DONE, output hashes, no unrecorded files)", "no unresolved failed job",
          "no interrupted temporary folder left", "every job ran at the campaign commit",
          "every job's recorded specification equals the enumeration exactly (seeds, budgets, epochs)",
          "metric rows per job (own graph: 25/5/1; fixed-label: 3 on the primary graph)", "FE population conserved in every partition",
          "cohort SSE decomposition exact (rel. error < 1e-12)", "no missing core metric",
          "main VGAE R6 seed 0 embedding equals the preflight embedding (d08b160a)",
          "300-epoch runs: epoch-150 checkpoints equal the main embeddings",
          "300-epoch seeds 0-2 equal the stage-4.1 convergence runs (separate session, b2ba512)",
          "phase-2 budgets derivable from phase 1 (budgets.json not yet written)"]


def test_gate_requires_every_check():
    ok = [{"check": c, "passed": True} for c in PHASE1]
    assert gate_passed(ok, "1")
    assert not gate_passed(ok[:-1], "1")                                    # a missing phase-defining check fails
    assert not gate_passed(ok[:3] + [{"check": ok[3]["check"], "passed": False}] + ok[4:], "1")   # one failure fails
    assert not gate_passed(ok, "all")                                       # phase-2 checks absent
