# Source attribution

## Zambia DRE Atlas

World Bank Group, Zambia -- Distributed Renewable Energy (DRE) Atlas
settlement data, from ENERGYDATA.INFO. Licensed **CC BY 4.0**; World Bank
Group attribution and Dataset Terms of Use apply. Used as the master
settlement table (settlement identifiers, coordinates, population, demand,
PVOUT, distance-to-grid, administrative fields).

## Zambia GEP V2

World Bank Group, Zambia -- Global Electrification Platform (GEP) V2
country dataset (distinct from the separately licensed, MIT-licensed global
GEP Application software), from ENERGYDATA.INFO. Licensed **CC BY 4.0**;
World Bank Group attribution and Dataset Terms of Use apply.

- **Scenario file used:** `2_1_0_0_0_0.csv`
- **Fields used:** the 2030-horizon result fields only
  (`MinimumOverall2030`, `MinimumOverallLCOE2030`, `InvestmentCost2030`,
  `NewConnections2030`), matched to the nearest DRE settlement by
  Haversine nearest-neighbour search.

This project deliberately used only this one GEP V2 scenario and only its
2030 fields -- not the GEP Climate results, not the full ~95-scenario GEP V2
collection, and not a fresh OnSSET rerun.

## Release v1.1.0 sources

The v1.1.0 analysis uses the same two World Bank Group datasets (both
CC BY 4.0, ENERGYDATA.INFO) in a different form:

- GEP V2 Zambia, scenario `2_1_0_0_0_0`: the full results file
  (`zm-2-2_1_0_0_0_0.csv`), from which the 2025 and 2030 first-electrification
  fields of every settlement cluster are read, and the settlement-cluster
  polygons of the same dataset (`Zambia_final_clusters`, `zm-1`).
- DRE Atlas Zambia settlements with polygons (24,552 rows), linked to the GEP
  clusters by polygon overlap (PVOUT and settlement attributes).

File hashes, variables and acquisition are given in
[../REPRODUCIBILITY.md](../REPRODUCIBILITY.md#source-data-not-redistributed).
The definitions of the fields used are in
`data/fq2_data_dictionary.csv` of the stored outputs and in
[supplementary_data_1/README.md](supplementary_data_1/README.md).

## 2030 fields and terminology (v1.0.0)

- **PVOUT** (internal field `solar_ghi`, sourced from the DRE `pv_value`
  field): long-term average daily photovoltaic electricity output per
  installed capacity, reported in **kWh/kWp/day**. This is a daily
  specific-yield quantity, not an annual total, and must not be described as
  global horizontal irradiation.
- **Projected newly connected population** (internal field
  `gep_new_connections`, sourced from GEP's `NewConnections2030`): per the
  official GEP V2 documentation, this is defined on a **people** basis
  ("total population minus non-electrified population in cluster"), not a
  household or customer-connection count. Metrics weighted by this field
  (e.g. weighted LCOE, weighted technology shares, weighted mean grid
  distance) are described in this repository as
  *newly-connected-population-weighted*, not household-service-connection
  weighted. The shorter phrase "projected new connections" may be used only
  where defined once against this GEP measure.

## Natural Earth

Natural Earth 1:10m Cultural Vectors, Admin 0 -- Countries, version 5.1.1.
Public domain; no permission or attribution is required by the provider's
terms of use. Pinned locally under `external/natural_earth/` for
deterministic offline map rendering; see
`external/natural_earth/ne_10m_admin_0_countries.VERSION.txt` for the exact
version string and `checksums/frozen_artifacts.csv` for per-file checksums.

## Raw-file non-redistribution

The raw DRE settlement export and raw GEP scenario export are not
redistributed as files in this repository, regardless of their CC BY 4.0
licence permissiveness. See [../DATA_LICENSE.md](../DATA_LICENSE.md) for
acquisition instructions from the original providers.
