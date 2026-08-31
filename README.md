# zambia-vgae-tranching

Settlement-scale graph representation learning for spatial electrification planning in Zambia.

[Reproduce results](#quick-start) · [Reproducibility boundary](REPRODUCIBILITY.md) · [Citation](CITATION.cff)

### At a glance

- 24,550 settlement-scale planning points
- proximity graph + variational graph autoencoder
- comparison against k-means and cost-bin tranching
- connected planning units for local investment interpretation
- reproducible paper figures and validation checks from frozen artifacts

### Why this matters

Electrification models often return granular point-level technology and cost outputs that are difficult to translate directly into investable planning units. This work adds a topology-aware aggregation layer that preserves spatial structure while producing connected, interpretable planning units and supply-curve bands.

Code and analysis-ready data for a settlement-scale, graph-based spatial
aggregation study of electrification planning in Zambia. The repository
supports the paper's connected-planning-unit contribution: a topology-aware
aggregation layer that converts point-level electrification outputs into
connected, technology-characterised planning units and interpretable
supply-curve bands.

## Scientific purpose

Using 24,550 Zambia settlements (World Bank Distributed Renewable Energy
Atlas settlement locations, matched to World Bank Global Electrification
Platform V2 2030 scenario outputs), this repository compares three
tranching methods for grouping settlements into electrification-planning
bands:

- **k-means** on standardised features (feature-space baseline),
- **cost-bin** tranching on ordered levelised cost of electricity (LCOE),
- **VGAE** (Variational Graph Auto-Encoder) tranching, using a learned
  embedding of a settlement proximity graph, clustered at K=8.

The comparative evaluation measures spatial contiguity and supply-curve
smoothness across the three methods. The repository's core contribution is
the connected-planning-unit layer: each VGAE tranche is decomposed into
connected components under a stored settlement proximity graph, producing
local, spatially connected planning units with review-candidate flags and
per-unit supply curves, in addition to the national-scale tranche bands.

## Quick start

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/verify_checksums.py
python scripts/reproduce_paper_results.py
python scripts/validate_release.py
```

`requirements-dev.txt` additionally installs `pytest` for the test suite
(`python -m pytest -q`). `requirements-training.txt` lists the optional,
heavier dependencies (PyTorch, PyTorch Geometric) needed only to inspect or
rerun the VGAE training code; they are not required for exact paper
reproduction (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

## Repository layout

```
data/
  processed/            frozen analysis-ready table, method assignments, stored graph, embeddings
  external/natural_earth/  pinned Natural Earth Admin-0 boundary files
src/
  config.py, prepare_*.py, *_baseline.py, evaluate_*.py, build_supply_curves.py
  figures/               one script per manuscript figure
scripts/
  reproduce_paper_results.py   regenerates Figures 2-9, S1-S2 from frozen inputs
  verify_checksums.py          validates the frozen-artifact bundle
  validate_release.py          structural + numerical validation against reported values
results/
  tables/                frozen result tables (contiguity, supply curves, planning units, K-sensitivity)
  figures/paper/          11 canonical reference figures (checksum-pinned)
  reproduced/              regenerated outputs (git-ignored except README.md)
checksums/
  frozen_artifacts.csv, release_files.sha256
tests/
  pytest suite covering structure, frozen artifacts, reported results, figure inputs, hygiene
```

## Expected outputs

Running `scripts/reproduce_paper_results.py` regenerates Figures 2-9 and
Figures S1-S2 under `results/reproduced/figures/`, and writes a run log and
JSON summary under `results/reproduced/validation/` (both git-ignored).
Figure 1 (the workflow diagram) is a checksum-pinned manual asset and is not
regenerated. `scripts/validate_release.py` independently recomputes the
manuscript's headline planning-band totals (Table 3) from the released
frozen planning-unit tables and checks them against the reported values.

## Frozen-input release boundary

This release defines **exact paper reproduction** as regenerating the
reported figures and tables from the versioned, frozen analysis artifacts
and accompanying code in this repository:

> The reported figures and tables can be reproduced from the versioned
> frozen analysis artifacts and accompanying code.

This release does **not** claim that the entire study can be reconstructed
exactly from fresh downloads of the original DRE and GEP source datasets.
The VGAE is not retrained, the stored proximity graph is not rebuilt, and
the k-means, cost-bin and VGAE tranche assignments are not re-estimated
during exact reproduction. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for
the full boundary, including the one documented limitation (the K-sensitivity
metric table's original generating script was not recovered; Figure S2 is
reproduced exactly from the frozen 12-row metric table).

## Source attribution summary

The analysis-ready table and derived outputs descend from the World Bank
Group's Zambia Distributed Renewable Energy (DRE) Atlas and Zambia Global
Electrification Platform (GEP) V2 (scenario `2_1_0_0_0_0`, 2030 fields),
both CC BY 4.0. Raw provider files are not redistributed in this
repository. Natural Earth 1:10m Admin-0 boundary files (public domain) are
pinned for deterministic offline map rendering. Full attribution is in
[data/source_attribution.md](data/source_attribution.md).

## Code and data licence summary

Project-authored code and documentation are released under the **MIT
License** ([LICENSE](LICENSE)). World Bank-derived processed data carries a
CC BY 4.0 attribution requirement, and Natural Earth assets are public
domain; neither is overridden by the MIT code licence. See
[DATA_LICENSE.md](DATA_LICENSE.md) for the full breakdown.

## Citation

See [CITATION.cff](CITATION.cff). The version corresponding to this study
is intended to be archived as release `v1.0.0` of this repository.
