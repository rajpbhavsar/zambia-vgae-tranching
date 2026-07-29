# results/reproduced/

This directory holds outputs regenerated locally by
`scripts/reproduce_paper_results.py` (figures), `scripts/validate_release.py`
and `python -m pytest` (validation logs and reports). It is created at run
time if missing.

Only this file is tracked in Git. `figures/`, `tables/`, and `validation/`
under this directory are git-ignored -- run the reproduction and validation
commands in [../../REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) to
regenerate them locally.
