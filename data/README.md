# data/

- `processed/` -- frozen analysis-ready table, method-assignment tables,
  stored proximity graph, and persisted VGAE embeddings. See
  [../checksums/frozen_artifacts.csv](../checksums/frozen_artifacts.csv) for
  the full manifest with SHA-256 checksums and roles.
- `external/natural_earth/` -- pinned Natural Earth 1:10m Admin-0 countries
  boundary files (public domain), used for basemap rendering.

Raw and interim provider files are not included in this repository. See
[source_attribution.md](source_attribution.md) and
[../DATA_LICENSE.md](../DATA_LICENSE.md) for provenance, licensing, and
acquisition instructions.
