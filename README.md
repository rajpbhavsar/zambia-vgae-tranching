# zambia-vgae-tranching

Graph-based spatial aggregation of settlement-scale electrification planning outputs for Zambia.

[Releases](#releases) · [Reproducibility](REPRODUCIBILITY.md) · [Supplementary Data 1](data/supplementary_data_1/README.md) · [Data licence](DATA_LICENSE.md) · [Citation](CITATION.cff)

This repository holds the code, analysis-ready data, stored model outputs and numerical results of the study
*Improved electrification planning through graph-based spatial aggregation* (Raj P. Bhavsar and Adam Hawkes,
Imperial College London).

## The study

Least-cost electrification models such as the OnSSET - Global Electrification Platform (GEP) report technology choices and
costs for many thousands of small settlement clusters, too fine for investment planning. The study groups these
clusters into a few cost tranches and then into connected planning units, and asks whether a graph neural network
(a variational graph autoencoder, VGAE, trained on a nearest-neighbour graph of the clusters) yields planning units
that are spatially coherent while retaining the cost information of the underlying model.

- **Data:** 20,055 settlement clusters of the GEP v2 Zambia scenario `2_1_0_0_0_0` first electrified in its 2025 or
  2030 step, linked to the Zambia Distributed Renewable Energy (DRE) Atlas settlements; six input features; the
  newly electrified population as weight.
- **Reference configuration:** VGAE on the union 8-nearest-neighbour graph, 30 training seeds, K = 8 tranches; the
  representative run has 440 connected planning units.
- **Comparisons:** a graph autoencoder without the probabilistic term, a graph-only VGAE, untrained
  neighbourhood averaging, k-means, cost bins, and the contiguity-constrained regionalisation methods REDCAP and
  SKATER at matched unit budgets; location-only and random grouping as diagnostic controls.
- **Sensitivity analyses:** feature variants, alternative graphs (4 and 16 neighbours; 8 neighbours with a 20 km
  cap), the number of tranches K, downstream k-means seeds and training length.
- **Diagnostics:** independent recomputation of the evaluation metrics, adjacency sensitivity of fragmentation, a
  connectivity-floor decomposition, representation probes, cohort-specific costs, review candidate nodes and
  within-unit cost dispersion.

The study comprises 339 experimental runs, all executed from one fixed code version. Exploratory quantities in the post-run
checks are labelled as such in the code and outputs and do not replace a reported result.

## Releases

| Release | Content |
|---|---|
| **v1.1.0** (current) | The analysis described above: code in `revision/` and `tests_revision/`, Supplementary Data 1 in `data/supplementary_data_1/`, and the stored experimental outputs (analytical dataset, graphs, configurations and seeds, method assignments, stored representations and per-run metrics) as a release asset. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md#release-v110). |
| **v1.0.0** | The earlier analysis of 24,550 DRE Atlas settlements matched to GEP 2030 results (k-means, cost-bin and VGAE tranching at K = 8): `src/`, `scripts/`, `tests/`, `data/processed/`, `results/`. These files are unchanged in v1.1.0 and are reproduced as described below. |

The v1.0.0 tag is not moved; it remains the reproduction reference for that analysis.

## Release v1.1.0: quick start

The analysis environment is pinned in `requirements-revision.txt` (Python 3.13, CPU).

```bash
python -m venv venv                   # separate from the v1.0.0 environment (.venv)
venv\Scripts\activate                 # Windows; macOS/Linux: source venv/bin/activate
python -m pip install -r requirements-revision.txt
python -m pytest tests_revision       # tests that need the source data or stored outputs are skipped
```

To check the reported numbers against the stored outputs, download
`zambia-vgae-tranching-v1.1.0-experimental-outputs.zip` from the release page, extract it in the repository root
(it creates `outputs/`) and follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md#release-v110). Supplementary Data 1 is
in `data/supplementary_data_1/` (also attached to the release as `Supplementary_Data_1.zip`); its `README.md` is
the data dictionary and `MANIFEST_sha256.csv` lists the SHA-256 of every file.

## Release v1.0.0: quick start

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows; macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/verify_checksums.py
python scripts/reproduce_paper_results.py
python scripts/validate_release.py
```

`requirements-dev.txt` additionally installs `pytest` for the test suite (`python -m pytest -q tests`).
`requirements-training.txt` lists the optional dependencies (PyTorch, PyTorch Geometric) needed only to inspect or
rerun the v1.0.0 VGAE training code. `scripts/reproduce_paper_results.py` regenerates the v1.0.0 Figures 2-9 and
S1-S2 under `results/reproduced/` from archived inputs; Figure 1 of v1.0.0 is a checksum-pinned manual asset.

## Repository layout

```
revision/                     analysis code of release v1.1.0
  config.py, design.py          fixed design parameters, seeds (MASTER_SEED) and input paths (ZVR_* variables)
  data_fq2.py, features.py, graph.py, units.py, metrics.py, evaluate.py, runner.py
  methods/                      VGAE/GAE, non-spatial baselines, neighbourhood averaging, REDCAP/SKATER
  analysis/                     result collection, validation, independent recomputation, figure data
  scripts/                      pipeline steps: data build, experiment matrix and runner, post-run checks, tables, figures
tests_revision/               tests of the v1.1.0 code
data/
  supplementary_data_1/         Supplementary Data 1 (v1.1.0): table panels and per-run results as CSV, data dictionary, checksums
  processed/                    archived v1.0.0 analysis-ready table, method assignments, graph and embeddings
  external/natural_earth/       Natural Earth 1:10m Admin-0 boundaries (public domain)
src/, scripts/, tests/        v1.0.0 analysis, reproduction and validation code
results/                      v1.0.0 result tables and reference figures
checksums/                    v1.0.0 archived-input manifest; SHA-256 of every tracked file
```

## Source data and licences

The analysis derives from the World Bank Group's Global Electrification Platform (GEP) v2 for Zambia and the
Zambia Distributed Renewable Energy (DRE) Atlas, both licensed under CC BY 4.0. Raw source files are not
redistributed; the code reads them from paths given in environment variables. Project code and documentation are
released under the MIT License ([LICENSE](LICENSE)); data licensing and attribution are in
[DATA_LICENSE.md](DATA_LICENSE.md) and [data/source_attribution.md](data/source_attribution.md).

> Contains data derived from the World Bank Group's Zambia Distributed Renewable Energy Atlas and Zambia Global
> Electrification Platform (GEP) V2, licensed under CC BY 4.0.

## Citation

See [CITATION.cff](CITATION.cff). Cite the release you used (v1.1.0 for the analysis described above).
