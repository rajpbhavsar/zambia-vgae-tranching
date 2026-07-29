# Changelog

## v1.0.0 (in preparation)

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
