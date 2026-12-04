# Data licence and attribution

This file documents licensing for the data included in this repository. It
is separate from, and not overridden by, the MIT code licence in
[LICENSE](LICENSE) (see "Separation of code and data licensing" below).

## Approved project code licence

Project-authored code and documentation in this repository (everything
under `src/`, `scripts/`, `tests/`, `revision/`, `tests_revision/`, and the
top-level documentation files)
is released under the **MIT License** (full text in [LICENSE](LICENSE)).
The MIT License applies only to this project's authored code and
documentation -- it does not apply to, and does not override, the data
licensing described below.

## Processed World Bank-derived data

`data/processed/*.csv` and `results/tables/*.csv` descend from:

- **World Bank Group, Zambia -- Distributed Renewable Energy (DRE) Atlas**
  settlement data, licensed **CC BY 4.0**.
- **World Bank Group, Zambia -- Global Electrification Platform (GEP) V2**,
  scenario `2_1_0_0_0_0`, 2030 result fields, licensed **CC BY 4.0**.

### CC BY 4.0 attribution obligations

Any reuse of the processed tables in this repository (or figures/tables
derived from them) must attribute the World Bank Group as the source of the
underlying DRE and GEP data, and comply with the World Bank Dataset Terms
of Use. A suggested attribution line:

> Contains data derived from the World Bank Group's Zambia Distributed
> Renewable Energy Atlas and Zambia Global Electrification Platform (GEP)
> V2, licensed under CC BY 4.0.

Project-authored derived outputs (tranche assignments, the stored proximity
graph, VGAE embeddings, evaluation tables, planning-unit tables, and
rendered figures) are original analytical work of this project, but because
they descend from the CC BY 4.0 DRE/GEP inputs, the same attribution is
recommended when reusing them.

## Release v1.1.0 data

Supplementary Data 1 (`data/supplementary_data_1/`, also `Supplementary_Data_1.zip`) and the stored campaign
outputs attached to release v1.1.0 derive from:

- **World Bank Group, Zambia -- Global Electrification Platform (GEP) V2**: scenario `2_1_0_0_0_0` full results
  (`zm-2`) and the settlement-cluster polygons (`zm-1`, `Zambia_final_clusters`) of the same dataset, licensed
  **CC BY 4.0** (ENERGYDATA.INFO dataset `06fac4c5-6dc3-47da-9106-1d6faa9ef3b9`).
- **World Bank Group, Zambia -- Distributed Renewable Energy (DRE) Atlas** settlements with polygons, licensed
  **CC BY 4.0** (ENERGYDATA.INFO dataset `0fb15830-22fb-4b58-a869-75b4f1ee3848`).

The licences were checked against the ENERGYDATA.INFO catalogue records of both datasets. No source file and no
polygon geometry is redistributed. Supplementary Data 1 holds aggregated statistics only. The stored outputs hold
the analysis-ready per-cluster table (GEP cluster id, centroid coordinates and derived attributes), graphs as id
pairs with distances, polygon overlaps as id pairs with areas, and model outputs; CC BY 4.0 permits this
redistribution of derived data with attribution. The attribution line above applies to both. Map layers used by
the figure code are downloaded by the user (`revision/scripts/fetch_map_layers.py`: geoBoundaries, CC BY 4.0;
Natural Earth, public domain); the optional GADM file read by `revision/scripts/province_crosswalk.py` may not be
redistributed and is not included.

## Natural Earth public-domain assets

`data/external/natural_earth/ne_10m_admin_0_countries.*` are Natural Earth
1:10m Cultural Vectors, Admin 0 -- Countries (v5.1.1), which are in the
**public domain**. Per Natural Earth's terms of use, no permission or
attribution is required, though crediting the authors is welcomed. These
files are pinned in this repository (rather than fetched at run time) to
support deterministic offline map rendering.

## Raw DRE/GEP source files -- not redistributed

The raw provider files (`data/raw/dre/settlements.csv`,
`data/raw/gep/2_1_0_0_0_0.csv` in the development environment) are **not**
included in this repository, regardless of their CC BY 4.0 licence
permissiveness. To acquire them directly from the providers:

- Zambia DRE Atlas: search ENERGYDATA.INFO (World Bank Group) for the
  "Zambia -- Distributed Renewable Energy (DRE)" settlement resource.
- Zambia GEP V2: search ENERGYDATA.INFO (World Bank Group) for the
  "Zambia -- Global Electrification Platform (GEP)" country dataset
  (V2 scenario results), and select scenario file `2_1_0_0_0_0.csv`.

This repository's exact-reproduction path begins from the released,
processed, analysis-ready table (see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md)), not from these raw files.

The v1.1.0 analysis reads the GEP scenario results, the GEP settlement-cluster
polygons and the DRE Atlas settlements from user-supplied paths; these files
are not redistributed either. Their SHA-256 values are given in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md#source-data-not-redistributed).

## Separation of code and data licensing

The MIT License in [LICENSE](LICENSE) applies only to this project's
authored code and documentation. It does not, and cannot, override:

- the CC BY 4.0 terms on World Bank-derived data described above;
- the Natural Earth public-domain terms described above;
- the licences of third-party software dependencies listed in
  `requirements.txt`, `requirements-dev.txt`, `requirements-training.txt`,
  and `requirements-revision.txt`.
