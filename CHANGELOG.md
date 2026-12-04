# Changelog

## v1.1.0 (2026-12-04)

Analysis of the study *Improved electrification planning through graph-based spatial aggregation*. The v1.0.0
files (`src/`, `scripts/`, `tests/`, `data/processed/`, `results/`, `data/external/`) are unchanged.

- Analysis code in `revision/` and its tests in `tests_revision/`: data build from the GEP v2 Zambia scenario
  results and the DRE Atlas settlement polygons (20,055 settlement clusters), feature and graph construction, the
  VGAE and comparison methods (graph autoencoder, graph-only VGAE, neighbourhood averaging, k-means, cost bins,
  REDCAP, SKATER, diagnostic controls), the 339-run experiment campaign runner, evaluation metrics, independent
  recomputation, post-run checks, analysis tables and figures.
- Supplementary Data 1 in `data/supplementary_data_1/`: every printed table panel as CSV, per-run results of the 339
  runs, sensitivity, robustness and diagnostic results, a data dictionary (`README.md`) and SHA-256 checksums;
  attached to the release as `Supplementary_Data_1.zip`.
- Stored campaign outputs attached to the release (analysis-ready dataset, graphs, experiment matrix and seeds,
  method assignments, stored representations and metrics of every run, post-run analysis outputs).
- `requirements-revision.txt` (environment of the v1.1.0 analysis); README, REPRODUCIBILITY, DATA_LICENSE,
  CITATION.cff and data documentation updated; `checksums/release_files.sha256` regenerated for all tracked
  files.

## v1.0.0

Initial public release supporting the manuscript's connected planning-unit
contribution.

- Frozen-input reproduction of Figures 2-9 and Figures S1-S2 from the
  released analysis-ready table, method-assignment tables, stored proximity
  graph outputs, and result tables. Figure 1 is included as a
  checksum-pinned manual asset.
- Connected planning-unit outputs: per-tranche connected-component
  decomposition of the VGAE tranches on the stored proximity graph, with
  review-candidate flags, planning-band classification, and per-unit supply
  curves.
- World Bank Zambia DRE Atlas and GEP V2 source attribution documented in
  [data/source_attribution.md](data/source_attribution.md); raw provider
  files are not redistributed.
- Documented limitations: the Stage-0 raw-to-interim preparation script and
  the original K-sensitivity metric-generation script were not recovered
  from project history; exact reproduction does not retrain the VGAE or
  rebuild the stored proximity graph. See
  [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the full reproduction
  boundary.
