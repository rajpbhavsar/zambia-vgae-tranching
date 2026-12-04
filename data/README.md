# data/

- `supplementary_data_1/` -- Supplementary Data 1 of release v1.1.0: every
  printed table panel of the article and its Supplementary Information as CSV,
  per-run results of the 339 runs, and sensitivity, robustness and diagnostic
  results. Its `README.md` is the data dictionary and `MANIFEST_sha256.csv`
  lists the SHA-256 of every file. The analysis-ready dataset, graphs and
  per-run model outputs of v1.1.0 are attached to the release as a separate
  archive (see [../REPRODUCIBILITY.md](../REPRODUCIBILITY.md#release-v110)).
- `processed/` -- v1.0.0: archived analysis-ready table, method-assignment
  tables, stored proximity graph, and persisted VGAE embeddings. See
  [../checksums/frozen_artifacts.csv](../checksums/frozen_artifacts.csv) for
  the full manifest with SHA-256 checksums and roles.
- `external/natural_earth/` -- pinned Natural Earth 1:10m Admin-0 countries
  boundary files (public domain), used for basemap rendering.

Raw and interim provider files are not included in this repository. See
[source_attribution.md](source_attribution.md) and
[../DATA_LICENSE.md](../DATA_LICENSE.md) for provenance, licensing, and
acquisition instructions.
