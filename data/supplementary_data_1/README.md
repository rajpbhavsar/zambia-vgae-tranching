# Supplementary numerical data

Numerical data for the tables of the article and its Supplementary Information, and the per-run results that the tables summarise. All values were computed from the Global Electrification Platform (GEP v2, OnSSET) results for Zambia and the DRE settlement polygons by the analysis code; per-run values are the stored outputs of each of the 339 runs of the experiment.

## Conventions

- Review candidate nodes (the term used in the article and its Supplementary Information): clusters whose modelled technology differs from the dominant technology of their connected unit, in units of at least 30 clusters with a technology holding at least 0.60 of the newly electrified population. Machine-readable names keep the historical term 'flag': file names (for example Flags_full.csv, Flag_composition.csv) and per-run columns (flags, flagged_population_share, flags_with_alternative_cost_share; n_flags in figure data) refer to review candidate nodes.
- Clusters: the 20,055 settlement clusters included in the analysis (first electrified in GEP's 2025 or 2030 step), out of 21,871 linked settlement clusters.
- Newly electrified population: the number of people projected by GEP to gain electricity access at their cluster's first electrification step (GEP NewConnections, counted in people). It is the weight of every population-weighted statistic; 'population' below means this quantity.
- LCOE: GEP's least-cost levelised cost of electricity at the cluster's first electrification step (USD/kWh); 11-year horizon for the 2025 cohort and 6-year horizon for the 2030 cohort. All cost statistics compare unit or tranche means with these modelled values, not with observed costs.
- K: number of tranches (first-stage aggregation groups); connected units are the connected components of each tranche on the 8-nearest-neighbour graph. B: number of connected units; REDCAP and SKATER produce B units directly (B = 483 at K = 8, the median VGAE unit count over 30 runs).
- Representative VGAE run: the training run whose connected units agree most with those of the other 29 runs, chosen by a rule fixed before the results were seen.
- Ranges [min–max] and quantiles over runs describe variability across training runs; they are not confidence intervals.
- Table CSVs hold the printed cells as text (thousands separators, ranges in brackets, '–' for not applicable). Per-run CSVs hold full-precision numbers; empty = not applicable.

## Checksums, code and source data

- MANIFEST_sha256.csv gives the size (bytes) and SHA-256 of every other file in this folder.
- The same files, the analysis code and the stored outputs of the 339 runs are in release v1.1.0 of https://github.com/rajpbhavsar/zambia-vgae-tranching (folder data/supplementary_data_1).
- Source data: World Bank Group, Zambia Global Electrification Platform (GEP) v2 (scenario 2_1_0_0_0_0) and Zambia Distributed Renewable Energy (DRE) Atlas, both licensed under CC BY 4.0. These files hold derived statistics only; no source file or geometry is included. Attribution: "Contains data derived from the World Bank Group's Zambia Distributed Renewable Energy Atlas and Zambia Global Electrification Platform (GEP) V2, licensed under CC BY 4.0."

## Printed tables (one CSV per panel, named by table and panel)

Each entry gives the caption, the columns (units in brackets in the column names) and the notes printed with the panel.

### Table1.csv

Table 1. Variables used in the tranching workflow: sources, units, preprocessing and roles

Columns: Feature; Source field (GEP or DRE); Unit; Transformation and preprocessing; Role.

- Values describe the 20,055 settlement clusters in the analysis, none of which has a missing value in any feature or in the weight; {step}: the GEP step (2025 or 2030) in which a cluster is first electrified.
- z-score: standardised over the clusters in the analysis. The six preprocessed features are the five z-scored features and the binary demand tier. Value ranges: Section S1.3; feature variants: Table S4a.
- Newly electrified population: the number of people projected by GEP to gain electricity access at their cluster's first electrification step (GEP NewConnections, counted in people, not households or customers).

### Table2.csv

Table 2. Spatial coherence and characteristics of settlement tranches (K = 8; 20,055 settlement clusters)

Columns: Method; Fragments per tranche, 8-NN training graph; LCOE R² between tranches (population-weighted); Within-tranche LCOE variance, pooled ((USD/kWh)²); η² solar resource, PVOUT (cluster-weighted); η² MV distance (cluster-weighted); Largest step between adjacent tranche means (USD/kWh).

- Fragments: mean number of connected components per tranche on the training graph (other graphs and repeated fragments: Table S3). VGAE: median [min–max] over 30 training runs, an empirical range, not a confidence interval; other rows: medians over the number of runs in parentheses, or deterministic values. Per-run values: Supplementary Data 1.
- R² and pooled within-tranche variance are weighted by newly electrified population (total variance 0.00754 (USD/kWh)²); η² weights clusters equally and is not comparable with R².
- Location only (k-means on projected coordinates) and random grouping are references, not bounds. The largest step describes the smoothness of the ordered tranche curve, not retained cost information.

### Table3.csv

Table 3. Retained cost information, spatial scale and size of connected planning units (K = 8)

Columns: Metric; VGAE median [min–max]; REDCAP; SKATER.

- K = 8. REDCAP and SKATER have 483 units, the rounded median VGAE unit count (the VGAE runs have 382–543 units), so the comparison is median-matched rather than run by run.
- VGAE: median [min–max] over 30 training runs of each partition's statistic (the median over its units in the median rows, its number of units in the singleton and fewer-than-3-cluster rows), an empirical range, not a confidence interval. No VGAE run had a lower wRMSE, pooled variance or W1, or a higher R², than either benchmark; all 30 had a smaller median extent and none a smaller population-weighted extent; one had a smaller 0.10 USD/kWh threshold error than REDCAP.
- LCOE statistics, population shares and the population-weighted extent are weighted by newly electrified population; other rows are unweighted. Cost rows measure information retained from the modelled GEP cluster LCOE, not accuracy against observed costs (metrics: Section 3.5; thresholds of 0.20 and 0.30 USD/kWh: Table S4c).
- Household equivalents: newly electrified people divided by GEP's people per household (5.3 rural, 4.5 urban), not customer counts. Cohort and technology detail: Table S6; within-unit dispersion: Table S4d.

### TableS1a.csv

Table S1a. Coverage of the national scenario and polygon support of the settlement linkage (Coverage by technology at first electrification)

Columns: Technology (GEP); Clusters in the analysis; Newly electrified population; Share of analysed newly electrified population (%); National clusters; National newly electrified population; Analysed share of national newly electrified population (%); Analysed share of national clusters (%).

- National: all GEP v2 Zambia settlement clusters first electrified in the 2025 or 2030 step. The clusters in the analysis are not nationally representative.
- Newly electrified population: people projected by GEP to gain electricity access at the cluster's first electrification step, not households or customers.
- GEP populations are fractional and every cell is rounded independently, so rounded rows can differ from the rounded total by one person.

### TableS1b.csv

Table S1b. Coverage of the national scenario and polygon support of the settlement linkage (Polygon support of the linked settlement clusters)

Columns: Quantity; Value.

- Selected DRE polygon: the intersecting DRE settlement polygon with the largest overlap, which supplies PVOUT (ties broken by the DRE geohash). Percentiles are unweighted over the linked settlement clusters, which include clusters already electrified in 2020 that are not analysed.
- Set A: overlap below 1% of both polygons; set B: overlap below 5% of the GEP polygon (A is a subset of B). Section S1.2 reports the effect of excluding them from the evaluation.

### TableS2.csv

Table S2. Methods compared

Columns: Method; Input features; Use of the graph; K or B; Seeds.

- All methods use the 20,055 settlement clusters in the analysis and, where a graph is used, the 8-nearest-neighbour graph of Section 3.1 of the main paper. Six features: the preprocessed features of Table 1.
- K: number of tranches, whose connected components form the units, so their number is an outcome. B: number of units, set in advance for REDCAP and SKATER, which run on each graph component with the budget allocated by largest remainder, without observation weights or a minimum region size (pygeoda 0.1.3). Variants change one factor at a time (Sections S1.3, S2.1 and S6); per-run records of all 339 runs: Supplementary Data 1.

### TableS3a.csv

Table S3a. Tranche fragmentation on alternative graphs and within-tranche dispersion of LCOE (K = 8) (Fragments and repeated fragments per tranche on three evaluation graphs)

Columns: Method; 8-NN (training): fragments; 8-NN (training): repeated; 10 km radius: fragments; 10 km radius: repeated; 5 km radius: fragments; 5 km radius: repeated.

- Fragments: mean number of connected components per tranche. Repeated fragments: components beyond the first that a tranche has within each connected component of the graph (Section S2.5). Medians over runs, with the number of runs in brackets.
- Minimum set by the graph: max(C, K)/K for a graph with C connected components. The 10 km and 5 km graphs join every pair of clusters within that distance; they evaluate saved groupings only and are exploratory.

### TableS3b.csv

Table S3b. Tranche fragmentation on alternative graphs and within-tranche dispersion of LCOE (K = 8) (Evaluation graphs and fragment ratios over every K and non-spatial baseline)

Columns: Evaluation graph; Status; Edges; Connected components; Isolated clusters; Minimum set by the graph at K = 8 (fragments per tranche); Raw fragment ratio, non-spatial / VGAE (range over K and baselines); Ratio of fragments above the graph minimum (range); Repeated fragment ratio (range).

- Ratios: non-spatial baseline over VGAE (ratio of medians), ranges over K = 4–16 and the three non-spatial baselines; every ratio exceeds 1. The ratio above the graph minimum uses fragments in excess of that minimum. Ratios for each K, graph and baseline are in Supplementary Data 1.

### TableS3c.csv

Table S3c. Tranche fragmentation on alternative graphs and within-tranche dispersion of LCOE (K = 8) (Within-tranche LCOE dispersion)

Columns: Method (runs); Pooled within-tranche SD (USD/kWh); Individual tranche SD, smallest to largest (USD/kWh); Individual tranche SD, population-weighted median (USD/kWh).

- USD/kWh, weighted by newly electrified population. Pooled within-tranche SD: the root of the pooled within-tranche variance (tranche wRMSE). Individual tranche SDs: range over tranches and population-weighted median (medians over runs). Individual tranches of the mapped groupings are in Supplementary Data 1.

### TableS4a.csv

Table S4a. Retained cost information of connected units: resolutions, variants, benchmarks with fewer units, thresholds and dispersion (Cost information at every tested K and under graph and feature variants (median-matched unit counts))

Columns: Setting; Comparator units (B); wRMSE: VGAE median [min–max]; wRMSE: REDCAP; wRMSE: SKATER; W1: VGAE median [min–max]; W1: REDCAP; W1: SKATER.

- USD/kWh, weighted by newly electrified population. Comparator units: REDCAP and SKATER at the median VGAE unit count of each setting. VGAE: 30 training runs at each K, median [min–max]; 10 runs per variant, median. Variants change one factor at a time at K = 8 and are retrained; –: W1 not tabulated (Supplementary Data 1).
- No VGAE run had a lower wRMSE than REDCAP or SKATER in any row, or a lower W1 at any K.

### TableS4b.csv

Table S4b. Retained cost information of connected units: resolutions, variants, benchmarks with fewer units, thresholds and dispersion (REDCAP and SKATER with fewer units than any VGAE run (wRMSE, USD/kWh))

Columns: K; Comparator units (B); Fewest VGAE units (30 seeds); Best VGAE seed; REDCAP; SKATER; Comparator better than every VGAE seed (REDCAP / SKATER).

- Comparator units: the largest saved budget that does not exceed the smallest VGAE unit count; no such budget exists at K = 4. Descriptive, not a hypothesis test.

### TableS4c.csv

Table S4c. Retained cost information of connected units: resolutions, variants, benchmarks with fewer units, thresholds and dispersion (Threshold errors when unit means replace cluster costs (K = 8))

Columns: Cost threshold (USD/kWh); Population share with cluster LCOE at or below the threshold (proportion); Absolute error, VGAE median [min–max] (percentage points); Absolute error, REDCAP (percentage points); Absolute error, SKATER (percentage points); VGAE runs with a smaller error than REDCAP / SKATER (of 30).

- Absolute difference, in percentage points, between the population shares at or below the threshold under unit means and under cluster LCOE; the direction of the error is not shown. REDCAP and SKATER at 483 units. VGAE: median [min–max] over 30 training runs, an empirical range, not a confidence interval.

### TableS4d.csv

Table S4d. Retained cost information of connected units: resolutions, variants, benchmarks with fewer units, thresholds and dispersion (Within-unit LCOE dispersion (K = 8))

Columns: Partition; Unit SD, population-weighted median (USD/kWh); Unit SD, population-weighted 90th percentile (USD/kWh); Unit SD, unweighted median (USD/kWh); Largest unit SD (USD/kWh); Newly electrified population in zero-variance units (%).

- Standard deviation of cluster LCOE within each unit (USD/kWh), summarised over units. VGAE population-weighted median: median [min–max] over runs; other VGAE cells: medians over runs. The pooled within-unit variance and wRMSE are in Table 3 of the main paper.
- REDCAP and SKATER: 483 units, the rounded median VGAE unit count at K = 8. Representative VGAE run: 440 units, selected as in Section 3.6 of the main paper.

### TableS5a.csv

Table S5a. Planning labels, MV distance and review candidate nodes (K = 8) (Planning labels and MV distance)

Columns: Partition; Planning label; Clusters; Newly electrified population (%); MV distance, population-weighted median [p25–p75] (km); MV distance, unweighted median (km).

- Label rule: Section 3.4 of the main paper. MV distance: GEP CurrentMVLineDist, the geographic distance to existing MV lines, not electrical connectivity; population-weighted quantiles are lower weighted quantiles.
- REDCAP and SKATER: 483 units, the rounded median VGAE unit count at K = 8. Representative VGAE run: 440 units, selected as in Section 3.6 of the main paper.

### TableS5b.csv

Table S5b. Planning labels, MV distance and review candidate nodes (K = 8) (Review candidate nodes)

Columns: Diagnostic (K = 8); Representative VGAE run; VGAE, 30 runs: median [IQR; min–max]; REDCAP; SKATER.

- Review candidate rule: Section 3.4 of the main paper; a screening diagnostic that changes no GEP assignment. Alternative GEP cost: GEP's stored LCOE of the dominant technology for the review candidate. The three composition rows sum the review candidates by their own and the dominant technology. Full composition, alternative-cost differences and review candidate nodes at every K: Supplementary Data 1.

### TableS5c.csv

Table S5c. Planning labels, MV distance and review candidate nodes (K = 8) (Sensitivity of labels and review candidates to thresholds and training runs)

Columns: Sensitivity (K = 8); Representative VGAE run; REDCAP; SKATER.

- Label settings: the default and 161 alternatives with each threshold changed by up to ±0.10 and every rule order. Review candidate settings: minimum unit size × dominance threshold. Descriptive; no threshold is calibrated. Seed rows: how often a cluster is a review candidate over the 30 VGAE runs.

### TableS5d.csv

Table S5d. Planning labels, MV distance and review candidate nodes (K = 8) (MV distance of clusters in grid-favourable units of the representative VGAE run)

Columns: Group (representative VGAE run, K = 8); Clusters; Newly electrified population (% of total); Current MV distance, population-weighted median [p25–p75] (km); Newly electrified population more than 15 km from current MV (% of group); Current HV distance, population-weighted median (km); Planned HV distance, population-weighted median (km).

- Additional diagnostic: GEP fields joined by cluster identifier (all 20,055 clusters matched). Population-weighted lower quantiles; shares are of each group's newly electrified population.
- GEP's PlannedMVLineDist equals CurrentMVLineDist in all 700,201 national clusters, which rules out planned MV lines as the explanation; PlannedHVLineDist is below CurrentHVLineDist for 4,133 of the 20,055 clusters in the analysis.

### TableS6a.csv

Table S6a. Cohort- and technology-specific errors and concentration of squared LCOE error (K = 8) (Cost information within each cohort)

Columns: Cohort; VGAE 30-seed median (382–543 units); REDCAP (B = 483); SKATER (B = 483); VGAE seeds better than REDCAP / SKATER (of 30).

- wRMSE (USD/kWh) of each cohort's clusters against unit means of that cohort only. Pooled unit means average LCOEs over 11- and 6-year horizons and are not lifetime project costs.
- VGAE: median over 30 runs, each at its own unit count. REDCAP and SKATER: 483 units, the rounded median VGAE unit count at K = 8.

### TableS6b.csv

Table S6b. Cohort- and technology-specific errors and concentration of squared LCOE error (K = 8) (Cost information and technology dominance by first-electrification technology)

Columns: Technology (GEP); Share of newly electrified population; Share of VGAE excess squared error over REDCAP (30-seed median); wRMSE (USD/kWh): VGAE 30-seed median / REDCAP / SKATER; Share of this technology's newly electrified population in units dominated by another technology: VGAE 30-seed median / REDCAP / SKATER.

- Dominated by another technology: the largest share of the unit's newly electrified population belongs to a different technology; no GEP assignment is changed. Excess squared error: the VGAE's squared error beyond that of REDCAP, by technology.
- The analysis covers 4.5% of the national stand-alone PV newly electrified population. Hydro mini-grids (0.1% of the population) are omitted.

### TableS6c.csv

Table S6c. Cohort- and technology-specific errors and concentration of squared LCOE error (K = 8) (Concentration of squared LCOE error across units)

Columns: Partition (K = 8); Units; wRMSE (USD/kWh); Total squared error, sum of E_u (people × (USD/kWh)²); Highest-error units holding 50% of the total; Share of total in the top 1% of units (%); Share of total in the top 10% of units (%).

- E_u: squared error of unit u, the sum over its clusters of newly electrified population × (cluster LCOE − unit mean)²; summed over units it equals total population × wRMSE². Units are ranked by E_u (squared error), not by population. Representative VGAE run (440 units); REDCAP and SKATER at 483 units.

### TableS7a.csv

Table S7a. Learning controls, variability between runs and computational demand (Learning controls at K = 8: equal K and each method's own median unit count)

Columns: Representation; Runs; Units at K = 8, median [min–max]; wRMSE, median [min–max]; W1, median [min–max]; VGAE better in run pairs, wRMSE / W1 (%); Ratio to REDCAP at own median count, wRMSE / W1.

- Equal K: units, wRMSE and W1 (USD/kWh) as median [min–max] over runs; run pairs: share of VGAE × control run pairs in which the VGAE has the lower value. Own median count: ratio of the method's median to REDCAP run at that method's median unit count.
- GAE: trained without the probabilistic term; graph-only VGAE: no settlement features; neighbourhood averaging: features averaged over h hops without training. Adjacency scores, training terms, the 300-epoch sensitivity and probe scores: Section S6 and Supplementary Data 1.

### TableS7b.csv

Table S7b. Learning controls, variability between runs and computational demand (Empirical quantiles over the 30 VGAE training runs (K = 8))

Columns: Metric; Min; 5th pct; 25th pct; Median; 75th pct; 95th pct; Max.

- First downstream k-means seed of each training run. Empirical quantiles of variability between runs, not confidence intervals; they exclude uncertainty in the GEP inputs. All K, downstream k-means variability and agreement between runs: Supplementary Data 1.

### TableS7c.csv

Table S7c. Learning controls, variability between runs and computational demand (Run time and peak memory per run (8-nearest-neighbour graph))

Columns: Method; Runs; Wall time per run, median [max] (s); Peak memory per run, median [max] (GB).

- Wall time: end-to-end time of one run, including evaluation. Peak memory: process working set sampled every 0.2 s, including the Python interpreter and data. Rows pool feature variants, seeds and, for REDCAP and SKATER, all budgets, so they are not identical workloads; one Windows 11 laptop, CPU only. Configurations, other methods and the sensitivity graphs: Supplementary Data 1.

### TableS8.csv

Table S8. Unit-level outputs for energy-system modelling (representative VGAE run, K = 8)

Columns: Category; Unit-level outputs.

- A: unit–cohort totals equal the cluster sums to numerical precision, checked row by row (capacity only as a total over technologies). B: computable from cluster data and unit membership; descriptive, and for household equivalents conditional on GEP's household sizes (Table 3). C: needs aggregation by technology and cohort, further assumptions and verification before use as model inputs. D: not available as validated downstream-model inputs from the data used here; the discount rate in D is the downstream model's own assumption, distinct from the 8% used to discount GEP investment; customer connections are not in the GEP outputs used and are not household equivalents.
- Conceptual only: no OSeMOSYS, PyPSA or other model was built or run, and mapping units to model regions, nodes or technologies is the modeller's choice. Full classification, with potential uses and limitations: Supplementary Data 1.

## Unprinted data

### Cohorts.csv

Coverage by technology and electrification cohorts (Electrification cohorts).

Columns: Cohort; Clusters; Newly electrified population; LCOE horizon (years); Investment placed at.

- The 2025 and 2030 cohorts are first electrified in GEP's 2025 and 2030 steps. Clusters electrified by 2020 are linked settlement clusters but are not analysed.
- The two cohorts' LCOEs cover different horizons and start years and are not on a common basis; pooled unit means are not lifetime project costs.
- Investment: GEP InvestmentCost at the step start (undiscounted, constant prices); the present value in 2020 at 8% is reported separately where used.
- The two cohort populations, rounded independently, sum to 5,326,771; the unrounded total, 5,326,771.94, is shown as 5,326,772 in panel (a).
- Source: authors' analysis of the GEP version 2 Zambia scenario results.

### Linkage_weak_overlap_sets.csv

Settlement linkage, polygon overlap and weak-overlap sensitivity (Weak polygon overlaps between GEP clusters and their selected DRE settlement polygon).

Columns: Set; Definition; Clusters in the analysis; Newly electrified population (people); Share of analysed newly electrified population (%).

- Selected DRE polygon: the DRE settlement polygon with the largest overlap, used for PVOUT. Weak overlaps cover 537 clusters and 0.84% of the analysed newly electrified population.

### Linkage_weak_overlap_evaluation.csv

Settlement linkage, polygon overlap and weak-overlap sensitivity (Fixed-partition materiality: excluding weak-overlap clusters from the evaluation).

Columns: Clusters excluded from the evaluation; wRMSE: VGAE median; wRMSE: REDCAP; wRMSE: SKATER; W1: VGAE median; W1: REDCAP; W1: SKATER; VGAE seeds better than REDCAP / SKATER (wRMSE; W1).

- Groupings held fixed; the excluded clusters are removed from the evaluation only. Five decimals so that the changes are visible. USD/kWh, weighted by newly electrified population.
- Excluding B changes the VGAE median wRMSE by -0.00023 USD/kWh (REDCAP -0.00016, SKATER -0.00021); the largest change for any single grouping is 0.00032 (W1 0.00031). No VGAE seed becomes better than REDCAP or SKATER.

### Configurations_methods_full.csv

Experimental configurations: methods, inputs and sensitivity analyses (Methods).

Columns: Family; Method; Input features; Graph use; Output; Number of tranches K or of connected units B; Jobs (seeds); Evaluation role.

- All methods use the same 20,055 settlement clusters included in the analysis.
- Primary graph: union 8-nearest-neighbour (8-NN) graph of cluster centroids (97,346 edges, 7 components). It represents geographic adjacency, not an electrical network. Connected units are formed and evaluated on this graph, and the VGAE is trained on it.
- Inputs differ by design: VGAE, GAE, neighbourhood averaging, k-means, REDCAP and SKATER use the six features of Table 1; the other methods use only the inputs listed.
- K is the number of tranches (first-stage aggregation groups) in the two-stage methods; their connected planning units are the connected components of each tranche, so the number of units is an outcome. B is the number of connected units; REDCAP and SKATER produce B units directly, with B set in advance.
- Comparator budgets B match the median VGAE unit count at each K (483 at K = 8; range over the 30 seeds 382-543; representative VGAE run 440, Table S5b).
- REDCAP and SKATER are heuristic contiguity-constrained regionalisation algorithms (pygeoda 0.1.3), run on each graph component with the budget allocated by largest remainder, without observation weights or a minimum region size. Their objective is within-region homogeneity of the six features, not population-weighted LCOE.

### Configurations_sensitivities_full.csv

Experimental configurations: methods, inputs and sensitivity analyses (Pre-specified sensitivity analyses).

Columns: Sensitivity; Comparison scope; Jobs by method.

- Graph and feature variants were compared at K = 8 only.

### Fragment_ratios_by_K_and_graph.csv

Graph sensitivity of tranche fragmentation: minimum fragments set by each graph and repeated fragments (Fragments per tranche of each non-spatial baseline relative to VGAE (ratio of medians), by K and evaluation graph).

Columns: Evaluation graph; Baseline; K = 4; K = 6; K = 8; K = 12; K = 16.

- A ratio above 1 means the baseline's tranches are more fragmented than the VGAE's. The VGAE was trained on the 8-NN graph; the radius graphs do not depend on it.
- VGAE has fewer fragments than each non-spatial baseline in all 30 combinations of graph and K (every ratio above 1). The order among the non-spatial baselines varies: k-means is above equal-population cost bins at K = 4 on the 10 km and 4-NN graphs.
- Raw fragments T are the primary metric.

### Repeated_fragment_ratios_by_K_and_graph.csv

Graph sensitivity of tranche fragmentation: minimum fragments set by each graph and repeated fragments (Repeated same-tranche fragments per tranche of each non-spatial baseline relative to VGAE, by K and evaluation graph (diagnostic)).

Columns: Evaluation graph; Baseline; K = 4; K = 6; K = 8; K = 12; K = 16.

- Ratio of medians. Above 1: the baseline's tranches break into more same-tranche fragments inside connected parts of the graph than the VGAE's. Repeated fragments X as defined in panel (a); a supporting diagnostic. Compare panel (b), the primary metric.

### Within_tranche_dispersion_full.csv

Within-tranche LCOE dispersion at K = 8 (Tranches (K = 8)).

Columns: Method (runs); Pooled within-tranche variance ((USD/kWh)²); Pooled within-tranche SD (USD/kWh); Residual share of total variance (1 − R²); Individual tranche SD, smallest to largest (USD/kWh); Individual tranche SD, population-weighted median (USD/kWh).

- Pooled within-group variance: mean squared difference between each cluster's LCOE and its group mean, weighted by newly electrified population, in (USD/kWh)². It equals the squared weighted root-mean-square difference (wRMSE), and its ratio to the total variance of cluster LCOE (0.00754 (USD/kWh)²; SD 0.0869 USD/kWh) is 1 − R².
- An individual group's variance uses the same formula within that group; the pooled variance is the population-weighted mean of the individual group variances.
- Each statistic is computed for each seed (first downstream k-means seed, primary 8-NN graph) and summarised as the median [min–max] over seeds, an empirical range, not a confidence interval; cost bins, REDCAP and SKATER are deterministic.
- Ranges are shown for the pooled variance only; other columns show the median over seeds. With an even number of seeds, the median variance need not equal the square of the median wRMSE.
- Smaller within-tranche variance means tranches that separate cluster costs more; it is not evidence of spatial coherence, and the spatially coherent tranches (VGAE, GAE, neighbourhood averaging) keep most of the cost variance within tranches (Table 2).

### Individual_tranches_K8.csv

Within-tranche LCOE dispersion at K = 8 (Individual tranches of the three groupings mapped in Fig. 3 (K = 8)).

Columns: Grouping (as mapped in Fig. 3); Tranche (T1 = lowest mean LCOE); Clusters; Newly electrified population share (%); Population-weighted mean LCOE (USD/kWh); Within-tranche variance ((USD/kWh)²); Within-tranche SD (USD/kWh).

- Tranches are listed in order of population-weighted mean LCOE: a presentation order for the VGAE and k-means tranches (not a learned ordering), whereas cost bins are ordered by cost by construction.
- One grouping each: the representative VGAE run, k-means seed 0 of 5, and equal-population cost bins (deterministic). The VGAE tranches are those profiled in Fig. S2.

### Cost_information_by_K.csv

Retained cost information at every K, under graph and feature variants, and against benchmarks with fewer units (Cost information retained at every tested K (median-matched budgets)).

Columns: K; Comparator units (B); Metric; VGAE median [min–max]; REDCAP; SKATER; VGAE seeds better than REDCAP / SKATER (of 30).

- USD/kWh, weighted by newly electrified population. B equals the median VGAE unit count at each K.
- wRMSE: root-mean-square difference between each cluster's LCOE and its unit mean, weighted by newly electrified population. W1: Wasserstein-1 distance between the cluster-level and unit-level LCOE distributions. Both in USD/kWh.
- Primary 8-NN graph, used for training and evaluation, unless stated. VGAE results use the first downstream k-means seed; REDCAP and SKATER are deterministic.
- Newly electrified population: the number of people projected by GEP to gain electricity access at their cluster's first electrification step (GEP NewConnections, counted in people, not households or customers).
- [min–max]: empirical range over the 30 training seeds, not a confidence interval.

### Cost_information_variants.csv

Retained cost information at every K, under graph and feature variants, and against benchmarks with fewer units (Robustness of the ranking on retained cost information to graph and feature variants (K = 8; wRMSE, USD/kWh)).

Columns: Variant; Comparator units (B); VGAE median (10 seeds); REDCAP; SKATER; VGAE seeds better than REDCAP / SKATER (of 10).

- VGAE retrained for each variant (10 seeds); REDCAP and SKATER rerun on the same graph and features at the variant's median VGAE unit count; one factor varied at a time (not a crossed design).
- The four exogenous features are size, demand tier, solar resource and MV distance.
- Graph and feature variants were compared at K = 8 only. Definitions as in panel (a).

### Within_unit_dispersion_full.csv

Within-unit LCOE dispersion at K = 8 (Connected units (K = 8; REDCAP and SKATER at the median VGAE unit count)).

Columns: Partition; Pooled within-unit variance ((USD/kWh)²); Pooled within-unit SD = wRMSE (USD/kWh); Residual share (1 − R²); Unit SD, population-weighted median (USD/kWh); Unit SD, population-weighted 90th percentile (USD/kWh); Unit SD, unweighted median (USD/kWh); Largest unit SD (USD/kWh); Newly electrified population in zero-variance units (%).

- Pooled within-unit variance is one statistic over all clusters; the unit-SD columns summarise the distribution of individual unit SDs (population-weighted or unweighted). They are different statistics. Singleton units have zero variance by construction.
- VGAE seeds have 382–543 units (median 482.5); the representative VGAE run has 440 units and is not count-matched to the 483-unit benchmark.
- Representative VGAE run: the training run whose connected units agree most with those of the other 29 seeds (highest mean adjusted Rand index), chosen by a rule fixed before the results were seen.
- Definitions and seed treatment as in Table S3c.

### Within_unit_dispersion_run_range.csv

Within-unit LCOE dispersion at K = 8 (Range over training runs of the population-weighted median unit SD).

Columns: Statistic; VGAE median [min–max]; REDCAP (B = 483); SKATER (B = 483); VGAE seeds better than REDCAP / SKATER (of 30).

- VGAE: median and [min–max] over 30 training runs of each run's population-weighted median unit SD (not a confidence interval). The VGAE row of panel (a) shows the median only.
- Seeds better: runs with a smaller value than REDCAP / SKATER.

### Flags_full.csv

Planning labels, MV distance and review candidate nodes (K = 8) (Review candidate nodes).

Columns: Diagnostic (K = 8); Representative VGAE run; VGAE, 30 seeds: median [IQR; min–max]; REDCAP; SKATER.

- Review candidate node: a cluster whose GEP technology differs from its unit's dominant technology, in a unit of at least 30 clusters whose dominant technology holds at least 0.60 of the unit's newly electrified population. Review candidates are screening diagnostics without Zambia-specific calibration; they are not validated reassignment opportunities, and no GEP technology assignment is changed.
- Alternative GEP cost: GEP's LCOE of the unit-dominant technology for the review candidate (GEP's placeholder value of 99 treated as missing); the difference is that cost minus the cluster's GEP-chosen LCOE (USD/kWh).
- The 30-seed column gives the VGAE distribution over training seeds (median [IQR; min–max]), not a confidence interval. Table S5b repeats the review candidate counts and shares.

### Flag_composition.csv

Planning labels, MV distance and review candidate nodes (K = 8) (Composition of review candidates: identified as review candidates technology against unit-dominant technology).

Columns: Partition; GEP technology of the review candidate; Unit-dominant technology; Review candidate nodes (clusters); Newly electrified population (people); With an alternative GEP cost.

- Review candidate rule as in panel (b).

### Flags_all_K.csv

Planning labels, MV distance and review candidate nodes (K = 8) (Review candidates at every K).

Columns: K; Comparator units (B); Review candidates: VGAE median [IQR; min–max]; Review candidates: REDCAP; Review candidates: SKATER; Newly electrified population in review candidate nodes (%): VGAE; Newly electrified population in review candidate nodes (%): REDCAP; Newly electrified population in review candidate nodes (%): SKATER; Review candidates with an alternative GEP cost (%): VGAE; Review candidates with an alternative GEP cost (%): REDCAP; Review candidates with an alternative GEP cost (%): SKATER.

- VGAE: 30 training seeds, median [IQR; min–max] (empirical ranges, not confidence intervals); REDCAP and SKATER at B equal to the median VGAE unit count. Review candidate rule as in panel (b).

### Flags_eligibility_and_error.csv

Concentration of squared LCOE error and coverage by the review candidate rule (K = 8) (Review candidate nodes and where the error sits).

Columns: Diagnostic; Representative VGAE run (440 units); REDCAP (B = 483); SKATER (B = 483).

- Review candidate rule: a cluster is a review candidate node if its GEP technology differs from the unit's dominant technology, in a unit of at least 30 clusters where that technology holds at least 0.60 of the newly electrified population.
- Review candidates are screening diagnostics without a Zambia-specific calibration, not validated opportunities for technology reassignment; no GEP assignment is changed. Threshold sensitivity: Fig. S5.
- 'Eligible' counts the size condition only (at least 30 clusters); a review candidate also needs a technology at 0.60 or more and a second technology in the unit. 'No review candidate can arise': units below 30 clusters, with no technology at 0.60, or with one technology only.
- Squared LCOE error: sum over clusters of newly electrified population × (cluster LCOE − unit mean)².
- GEP stores a grid LCOE only where grid was chosen, so review candidates in grid-dominated units have no alternative cost.
- Representative VGAE run: the training run whose connected units agree most with those of the other 29 seeds (highest mean adjusted Rand index), chosen by a rule fixed before the results were seen.
- The representative VGAE run has 440 units; REDCAP and SKATER have 483, the median VGAE unit count over 30 seeds. The groupings therefore have different numbers of units eligible for review candidates (120, 200, 163), so raw candidate totals are not a unit-matched comparison.
- VGAE over 30 seeds: median 4,992.5 review candidates (range 3,673–6,124), of which a median 7.4% have an alternative cost.
- Source: authors' analysis of the GEP version 2 Zambia scenario results.

### Largest_error_units.csv

Concentration of squared LCOE error and coverage by the review candidate rule (K = 8) (Largest-error unit of each partition).

Columns: Partition (K = 8); Clusters; Newly electrified population (people); Share of the partition's total squared error (%); Dominant technology (share of unit population, %); 2025 cohort share of unit population (%); Extent (km).

- The largest-error unit of the representative VGAE run is also the 'spatially or economically extreme' illustrative unit of Fig. 8, chosen by a rule fixed before the results were seen; it is extreme by construction, not typical.
- Extent: diagonal of the bounding box of the unit's cluster centroids.

### Error_by_flag_unit_class.csv

Concentration of squared LCOE error and coverage by the review candidate rule (K = 8) (Squared error by unit class under the review candidate node rule).

Columns: Partition (K = 8); Unit class under the review candidate rule; Units; Share of total squared error (%); Share of newly electrified population (%); Units among the top 10% by error; Share of the top-10% units' error (%); Units among the 10 largest-error units.

- Review candidate rule: a review candidate can arise only in units of at least 30 clusters whose dominant technology holds at least 0.60 of the unit's newly electrified population and that contain another technology. In panel (a) 'review candidate-eligible' means at least 30 clusters (the first three classes).
- The 'no candidate possible' row sums the other classes and equals the panel (a) value; panel (a) shows a subset of this panel.

### Learning_controls_own_count.csv

Learning controls, adjacency reconstruction, training length and embedding probes (K = 8) (Each method against REDCAP and SKATER at its own median unit count at K = 8).

Columns: Representation; Seeds; Units at K = 8 (median) = comparator units B; wRMSE: method (median); wRMSE: REDCAP; wRMSE: SKATER; wRMSE ratio to REDCAP; W1: method (median); W1: REDCAP; W1: SKATER; W1 ratio to REDCAP.

- REDCAP and SKATER were run at each method's median unit count at K = 8; ratio = method median / REDCAP.
- K = 8, primary 8-NN graph (used for training and evaluation), six features unless stated; first downstream k-means seed. wRMSE and W1 in USD/kWh, weighted by newly electrified population.
- Values are comparable; no equivalence test was run. The tested VGAE training showed no incremental benefit on the evaluated planning-unit outcomes.

### Learning_controls_equal_K.csv

Learning controls, adjacency reconstruction, training length and embedding probes (K = 8) (VGAE against each control at equal K = 8).

Columns: Representation; Seeds; Units, median [min–max]; wRMSE, median [min–max]; W1, median [min–max]; VGAE × control seed pairs with VGAE better on wRMSE (%); VGAE × control seed pairs with VGAE better on W1 (%).

- Unit counts differ between methods at equal K. Medians and [min–max] over seeds (empirical ranges, not confidence intervals).
- The last two columns give the share of all VGAE seed × control seed pairs in which VGAE has the lower (better) value.
- K = 8, primary 8-NN graph (used for training and evaluation), six features unless stated; first downstream k-means seed. wRMSE and W1 in USD/kWh, weighted by newly electrified population.

### Adjacency_AUC.csv

Learning controls, adjacency reconstruction, training length and embedding probes (K = 8) (Adjacency reconstruction AUC, exploratory diagnostic (outside the principal comparison)).

Columns: Representation; Seeds (median shown); AUC, inner-product score; AUC, negative squared-distance score.

- In-sample AUC on the training graph: 50,000 edges of the primary graph against about 50,000 random node pairs (self-pairs removed); not held-out link prediction.
- Inner-product score: inner product of the two node embeddings (the score the decoders use); distance score: minus their squared Euclidean distance. Learned embeddings: median over seeds.
- Training improves in-sample inner-product reconstruction (VGAE 0.960 against 0.893 for two-hop neighbourhood averaging); the distance scores are close (0.994 against 0.992). This is reconstruction of the training graph, not an aggregation outcome.

### Training_terms_and_length.csv

Learning controls, adjacency reconstruction, training length and embedding probes (K = 8) (Training terms and training length).

Columns: Quantity; Value; Scope; Status.

- Exploratory rows are diagnostics outside the principal comparison; the 300-epoch runs themselves are the planned training-length sensitivity. Training length was not selected from these results.
- Neither 150 nor 300 epochs gives converged partitions.

### Linear_probes.csv

Learning controls, adjacency reconstruction, training length and embedding probes (K = 8) (Linear probes of embeddings: own and neighbourhood-mean LCOE, exploratory diagnostic (outside the principal comparison)).

Columns: Representation; Seeds; Own cluster LCOE: linear probe R², median [min–max]; Neighbourhood-mean LCOE: linear probe R², median [min–max].

- Out-of-fold R² of an ordinary least-squares probe from each representation to the target; random 5-fold split (not spatially blocked, which may favour neighbourhood targets); unweighted over the 20,055 clusters in the analysis.
- Target: the LCOE feature. Neighbourhood mean: mean over the cluster and its primary-graph neighbours. Learned embeddings: median [min–max] over seeds.
- The six input features contain the LCOE feature itself, so their own-LCOE R² is 1 by construction; -0.00 is a negative R² rounded to two decimals. Fig. S6 shows all targets.

### Run_quantiles_cost.csv

Variability across training runs and downstream k-means seeds (Empirical quantiles over the 30 training seeds: information-loss metrics).

Columns: Metric; K; Min; 5th pct; 25th pct; Median; 75th pct; 95th pct; Max.

- VGAE with the six features on the primary 8-NN graph (used for training and evaluation). LCOE in USD/kWh, weighted by newly electrified population where weighted.
- Cohorts: the 2025 cohort is first electrified in GEP's 2025 step (11-year LCOE horizon) and the 2030 cohort in the 2030 step (6-year horizon).
- Empirical quantiles (linear interpolation) over the 30 training seeds at the first downstream k-means seed. These are empirical ranges and quantiles over training seeds, not confidence intervals, and they do not include GEP input uncertainty.
- wRMSE: root-mean-square difference between each cluster's LCOE and its unit mean; W1: Wasserstein-1 distance between the cluster-level and unit-level LCOE distributions; within-unit LCOE SD: population-weighted SD in each unit, summarised by its population-weighted median over units.
- Cohort wRMSE: each cohort's clusters against unit means of that cohort only.

### Run_quantiles_units_extent.csv

Variability across training runs and downstream k-means seeds (Empirical quantiles over the 30 training seeds: unit count, extent and cohort mixing).

Columns: Metric; K; Min; 5th pct; 25th pct; Median; 75th pct; 95th pct; Max.

- As panel (a). Extent: diagonal of the bounding box of the unit's cluster centroids (km); the weighted statistic is the lower population-weighted median of unit extents, not an extent per person.
- The median unit count, rounded half up, is the REDCAP and SKATER budget B at each K (254, 371, 483, 660, 800). Cohort-mixing share in %. These are empirical ranges and quantiles over training seeds, not confidence intervals, and they do not include GEP input uncertainty.

### Downstream_seed_variability.csv

Variability across training runs and downstream k-means seeds (Downstream k-means variability: all 5 downstream seeds of each training seed).

Columns: Metric; K; Runs (training × downstream seeds); Min; 5th pct; Median; 95th pct; Max; Within-seed downstream range: median [max] over training seeds.

- All 5 downstream k-means seeds of each of the 30 training seeds (150 runs per K). Min, quantiles and max over the 150 runs; within-seed range = max minus min over the 5 downstream runs of one training seed, summarised as median and maximum over the 30 training seeds.
- The main tables use the first downstream seed. No run is at or below the REDCAP or SKATER wRMSE at any K. These are empirical ranges and quantiles over training seeds, not confidence intervals, and they do not include GEP input uncertainty.

### Run_agreement_ARI.csv

Variability across training runs and downstream k-means seeds (Agreement between training seeds).

Columns: K; Seed pairs; Tranche labels: ARI median [min–max]; Connected units: ARI median [min–max].

- Pairwise adjusted Rand index (ARI) over all 435 pairs of the 30 seeds (first downstream seed). Tranche labels: the K k-means classes; connected units: the connected components of each tranche.
- At K = 8 a median 1.3% of newly electrified population lies in units identical between two seeds. This is variability of the learned groupings, not uncertainty of GEP inputs.

### Runtime_memory_primary_graph.csv

Runtime and peak memory per job, with measurement definitions (Primary graph (union 8-NN)).

Columns: Family; Method; Evaluation graph; Jobs; Configurations included; Wall time per job, median [max] (s); Total wall time (min); Peak working set per job, median [max] (GB); Training time per epoch, median (s); Regionalisation call, median (s).

- All 339 jobs of the computational experiment. One job is one seed of one configuration on one graph, or one unit budget for REDCAP and SKATER; the deterministic cost bins have one job each.
- Rows pool feature configurations and budgets as listed: on the primary graph VGAE pools the six features (30 seeds) and six feature variants (10 seeds each); REDCAP and SKATER pool the six features at 22 budgets (254–5,713 units) and six feature variants at their matched budgets.
- Wall time: end-to-end time of one job, including evaluation. Training time per epoch: neural training only. Regionalisation call: the pygeoda REDCAP or SKATER call only.
- Peak working set: resident memory of the process, sampled every 0.2 s and including the interpreter and data. On Windows this can be well below private commit: REDCAP and SKATER needed about 5.6–5.7 GB private commit per job when run one job per process. 1 GB = 1,000,000,000 bytes.
- Peaks depend on process history: the first 277 jobs ran in one process; of the remaining REDCAP and SKATER jobs, the first 17 ran in two processes of 9 and 8 jobs and the other 45 each in a fresh process.
- Wall time varies by about 30–40% between sessions on this machine: Intel, 10 physical / 12 logical cores, 16.7 GB RAM, Windows 11, CPU only.
- Software: Python 3.13.3, torch 2.11.0+cpu (4 threads), torch-geometric 2.7.0, pygeoda 0.1.3 (1 thread), scikit-learn 1.8.0.
- Total wall time over all 339 jobs: 7.64 h. Implementation- and hardware-specific; not tested at national scale.

### Runtime_memory_sensitivity_graphs.csv

Runtime and peak memory per job, with measurement definitions (Pre-specified sensitivity graphs).

Columns: Family; Method; Evaluation graph; Jobs; Configurations included; Wall time per job, median [max] (s); Total wall time (min); Peak working set per job, median [max] (GB); Training time per epoch, median (s); Regionalisation call, median (s).

- VGAE retrained on each graph (10 seeds); REDCAP and SKATER at the median VGAE unit count at K = 8 on that graph (1,217 / 225 / 528 units for 4-NN / 16-NN / 8-NN with 20 km cap).
- Definitions, machine and process history as in panel (a).

### Model_interface_classification.csv

Energy-system modelling interface: classification of unit-level outputs and conserved unit-cohort totals.

Columns: Category; Unit-level output (representative VGAE run; 440 units, 777 unit-cohort records); Status in this study; Potential downstream use (conceptual); Principal limitation.

- Conceptual only: no OSeMOSYS, PyPSA or other optimisation model was built, run or validated, and no planning or modelling benefit is claimed. How units map to model regions, nodes or technologies is a choice the modeller must make and justify.
- Category A: totals checked row by row from clusters to the 777 unit-cohort records of the representative VGAE run (Table S5b; 440 units), not the 483-unit benchmark of Table 3.
- Category B: computed from the cluster data and unit memberships without further assumptions. Categories C and D: not established here.
- Values from Table S1a, Table S5b, Table S4d.

### Tranche_comparison_K8_all_graphs.csv

Tranches at K = 8 on the three evaluation graphs (extends Table 2).

Columns: Method; Fragments, 8-NN (training graph); Fragments, 10 km radius; Fragments, 5 km radius; LCOE R² between tranches (population-weighted); Within-tranche LCOE variance, pooled ((USD/kWh)²); η² solar resource, PVOUT (cluster-weighted); η² MV distance (cluster-weighted); Max adjacent jump (USD/kWh; descriptive only).

- Fragments: mean connected components per tranche on each graph (median over runs). Other columns as in Table 2.

### Table1_feature_dictionary_full.csv

Full data dictionary of the inputs with missing values and ranges over the clusters in the analysis (extends Table 1).

Columns: Variable; Source field; Unit / year; Transform; Role; Clusters in the analysis: missing; range.

- Missing values and ranges are over the 20,055 settlement clusters included in the analysis, in source units before transformation.
- z: standardised over the clusters in the analysis; log1p is used where the input can be 0 (minimum MV distance 0 km).
- The demand tier enters as an unstandardised 0/1 indicator; z-scored and excluded variants are sensitivity cases (Table S3b).
- The same preprocessing is applied wherever a method uses these features.
- Newly electrified population: the number of people projected by GEP to gain electricity access at their cluster's first electrification step (GEP NewConnections, counted in people, not households or customers).

### Tranche_steps_and_eta2_per_run_K8.csv

Per-run largest step between adjacent tranche means and between-tranche eta-squared of PVOUT and MV distance at K = 8 on the 8-nearest-neighbour graph (extends Table 2).

Columns: job_id; family; method; features; seed_index; largest_step_between_adjacent_tranche_means_usd_per_kwh; eta2_pvout; eta2_mv_distance.

- Largest step: maximum difference between consecutive population-weighted tranche mean LCOEs, tranches sorted by mean (USD/kWh). Eta-squared: share of the standardised feature's variance between tranches, clusters weighted equally (log(1 + x) of MV distance). First downstream k-means seed of each run; empty where eta-squared was not computed for a configuration.

### Runs_all_metrics.csv

Every evaluation of every run (339 runs; each K, downstream k-means seed and k-nearest-neighbour evaluation graph): the stored per-run values from which the cost, scale and composition statistics of Tables 3, S4, S6 and S7 and Figs 6 and S3 are summarised. Weights: newly electrified population unless stated; group = tranche or connected unit.
5,181 rows.

| Column | Definition |
|---|---|
| run_id | identifier of the run in the released outputs |
| family | method family |
| method | method |
| features | input features |
| graph | neighbourhood graph the run used |
| seed_index | training or k-means seed index (0-29 for VGAE) |
| budget_units | number of connected units B set in advance (REDCAP and SKATER only) |
| K | number of tranches (empty for REDCAP and SKATER) |
| downstream_seed | k-means seed applied to the embedding or features (0 is used in the printed tables) |
| evaluation_graph | graph on which connected units were formed and evaluated |
| evaluation | 'own graph': the run's own graph; 'fixed labels on another graph': the K = 8 labels (or REDCAP and SKATER units) of a primary-graph run re-evaluated on a sensitivity graph |
| units | number of connected units |
| units_wRMSE | connected units: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh) |
| units_wMAE | connected units: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh) |
| units_R2_between | connected units: between-group share of the population-weighted LCOE variance |
| units_W1 | connected units: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh) |
| units_share_le_0.10_cluster_lcoe | connected units: share of newly electrified population whose own LCOE is at or below 0.10 USD/kWh (proportion) |
| units_share_le_0.10_unit_mean | connected units: share of newly electrified population whose unit mean LCOE is at or below 0.10 USD/kWh (proportion) |
| units_abs_error_le_0.10 | connected units: threshold error at 0.10 USD/kWh: absolute difference of the two shares (proportion; x 100 = percentage points) |
| units_share_le_0.20_cluster_lcoe | connected units: share of newly electrified population whose own LCOE is at or below 0.20 USD/kWh (proportion) |
| units_share_le_0.20_unit_mean | connected units: share of newly electrified population whose unit mean LCOE is at or below 0.20 USD/kWh (proportion) |
| units_abs_error_le_0.20 | connected units: threshold error at 0.20 USD/kWh: absolute difference of the two shares (proportion; x 100 = percentage points) |
| units_share_le_0.30_cluster_lcoe | connected units: share of newly electrified population whose own LCOE is at or below 0.30 USD/kWh (proportion) |
| units_share_le_0.30_unit_mean | connected units: share of newly electrified population whose unit mean LCOE is at or below 0.30 USD/kWh (proportion) |
| units_abs_error_le_0.30 | connected units: threshold error at 0.30 USD/kWh: absolute difference of the two shares (proportion; x 100 = percentage points) |
| units_eta2_size | connected units: share of the variance of the standardised feature (size) between groups, clusters weighted equally |
| units_eta2_demand_tier | connected units: share of the variance of the standardised feature (demand_tier) between groups, clusters weighted equally |
| units_eta2_solar_resource | connected units: share of the variance of the standardised feature (solar_resource) between groups, clusters weighted equally |
| units_eta2_mv_distance | connected units: share of the variance of the standardised feature (mv_distance) between groups, clusters weighted equally |
| units_eta2_lcoe | connected units: share of the variance of the standardised feature (lcoe) between groups, clusters weighted equally |
| units_eta2_investment_intensity | connected units: share of the variance of the standardised feature (investment_intensity) between groups, clusters weighted equally |
| units_extent_km_median | connected units: median unit extent over units (km; bounding-box diagonal of member cluster centroids) |
| units_extent_km_p90 | connected units: 90th percentile of unit extents (km) |
| units_singletons | connected units: number of single-cluster units |
| units_size_median | connected units: median clusters per unit |
| units_size_p90 | connected units: 90th percentile of clusters per unit |
| units_population_per_unit_median | connected units: median newly electrified population per unit (people) |
| units_population_per_unit_p90 | connected units: 90th percentile of newly electrified population per unit (people) |
| units_population_share_in_units_ge10 | connected units: share of newly electrified population in units of at least 10 clusters |
| units_population_share_in_units_ge30 | connected units: share of newly electrified population in units of at least 30 clusters |
| tranches | tranches: number of tranches (K) |
| tranches_wRMSE | tranches: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh) |
| tranches_wMAE | tranches: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh) |
| tranches_R2_between | tranches: between-group share of the population-weighted LCOE variance |
| tranches_W1 | tranches: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh) |
| tranches_fragments | tranches: mean number of connected components per tranche on the evaluation graph |
| tranches_largest_fragment_share | tranches: share of clusters lying in the largest connected component of their tranche |
| units_conservation_population_abs_diff | connected units: absolute difference between the summed unit populations and the summed cluster populations (people) |
| units_lcoe_sd_popweighted_median | connected units: population-weighted median over units of the within-unit LCOE SD (USD/kWh) |
| units_lcoe_sd_popweighted_p90 | connected units: population-weighted 90th percentile over units of the within-unit LCOE SD (USD/kWh) |
| units_extent_km_popweighted_median | connected units: lower population-weighted median of unit extents (km) |
| units_cohort2025_vs_pooled_mean_wRMSE | connected units: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the pooled unit mean |
| units_cohort2025_vs_pooled_mean_wMAE | connected units: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the pooled unit mean |
| units_cohort2025_vs_pooled_mean_W1 | connected units: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2025 clusters against the pooled unit mean |
| units_cohort2030_vs_pooled_mean_wRMSE | connected units: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the pooled unit mean |
| units_cohort2030_vs_pooled_mean_wMAE | connected units: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the pooled unit mean |
| units_cohort2030_vs_pooled_mean_W1 | connected units: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2030 clusters against the pooled unit mean |
| units_mixing_cohorts_share | connected units: share of units containing both cohorts |
| population_share_in_cohort_mixing_units | connected units: share of newly electrified population in units containing both cohorts |
| units_wMAE_grid | connected units: population-weighted mean absolute difference between cluster LCOE and unit mean, clusters of technology grid only (USD/kWh) |
| units_wMAE_hydro_mini_grid | connected units: population-weighted mean absolute difference between cluster LCOE and unit mean, clusters of technology hydro_mini_grid only (USD/kWh) |
| units_wMAE_pv_mini_grid | connected units: population-weighted mean absolute difference between cluster LCOE and unit mean, clusters of technology pv_mini_grid only (USD/kWh) |
| units_wMAE_standalone_pv | connected units: population-weighted mean absolute difference between cluster LCOE and unit mean, clusters of technology standalone_pv only (USD/kWh) |
| population_share_top1pct_units | connected units: share of newly electrified population in the most populous 1% of units |
| population_share_top10pct_units | connected units: share of newly electrified population in the most populous 10% of units |
| units_lt3_clusters | connected units: number of units with fewer than 3 clusters |
| population_share_singletons | connected units: number of single-cluster units |
| population_share_lt3_clusters | connected units: share of newly electrified population in units with fewer than 3 clusters |
| label_population_share_grid_favourable | share of newly electrified population in units with planning label grid_favourable |
| label_population_share_mini_grid_candidate | share of newly electrified population in units with planning label mini_grid_candidate |
| label_population_share_offgrid_solar_favourable | share of newly electrified population in units with planning label offgrid_solar_favourable |
| label_population_share_mixed_transition | share of newly electrified population in units with planning label mixed_transition |
| flags | number of review candidate nodes (clusters) |
| flagged_population_share | share of newly electrified population that is identified as review candidates |
| flags_with_alternative_cost_share | share of review candidates for which GEP stores an alternative cost |
| units_var_total | connected units: total population-weighted variance of cluster LCOE ((USD/kWh)²) |
| units_var_between_units | connected units: between-group variance component ((USD/kWh)²) |
| units_var_within_unit | connected units: within-group variance component ((USD/kWh)²) |
| units_var_within_unit_within_cohort | connected units: within-group variance around the cohort-specific group means ((USD/kWh)²) |
| units_var_within_unit_between_cohort | connected units: within-group variance between the two cohort means ((USD/kWh)²) |
| units_share_between_cohort_of_within_unit | connected units: between-cohort share of the within-group variance |
| units_share_between_cohort_of_total | connected units: between-cohort share of the total variance |
| units_decomposition_rel_error | connected units: relative numerical error of the variance decomposition |
| units_cohort2025_vs_cohort_mean_wRMSE | connected units: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| units_cohort2025_vs_cohort_mean_wMAE | connected units: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| units_cohort2025_vs_cohort_mean_W1 | connected units: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| units_cohort2030_vs_cohort_mean_wRMSE | connected units: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the cohort-specific group mean |
| units_cohort2030_vs_cohort_mean_wMAE | connected units: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the cohort-specific group mean |
| units_cohort2030_vs_cohort_mean_W1 | connected units: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2030 clusters against the cohort-specific group mean |
| tranches_var_total | tranches: total population-weighted variance of cluster LCOE ((USD/kWh)²) |
| tranches_var_between_units | tranches: between-group variance component ((USD/kWh)²) |
| tranches_var_within_unit | tranches: within-group variance component ((USD/kWh)²) |
| tranches_var_within_unit_within_cohort | tranches: within-group variance around the cohort-specific group means ((USD/kWh)²) |
| tranches_var_within_unit_between_cohort | tranches: within-group variance between the two cohort means ((USD/kWh)²) |
| tranches_share_between_cohort_of_within_unit | tranches: between-cohort share of the within-group variance |
| tranches_share_between_cohort_of_total | tranches: between-cohort share of the total variance |
| tranches_decomposition_rel_error | tranches: relative numerical error of the variance decomposition |
| tranches_cohort2025_vs_cohort_mean_wRMSE | tranches: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| tranches_cohort2025_vs_cohort_mean_wMAE | tranches: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| tranches_cohort2025_vs_cohort_mean_W1 | tranches: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2025 clusters against the cohort-specific group mean |
| tranches_cohort2030_vs_cohort_mean_wRMSE | tranches: population-weighted root-mean-square difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the cohort-specific group mean |
| tranches_cohort2030_vs_cohort_mean_wMAE | tranches: population-weighted mean absolute difference between cluster LCOE and the group mean (USD/kWh); cohort2030 clusters against the cohort-specific group mean |
| tranches_cohort2030_vs_cohort_mean_W1 | tranches: Wasserstein-1 distance between the cluster-level and group-level LCOE distributions (USD/kWh); cohort2030 clusters against the cohort-specific group mean |

### Runs_resources.csv

Runtime and memory of each of the 339 runs (Table S7c summarises them).
339 rows.

| Column | Definition |
|---|---|
| run_id | identifier of the run in the released outputs |
| family | method family |
| method | method |
| features | input features |
| graph | neighbourhood graph the run used |
| seed_index | training or k-means seed index (0-29 for VGAE) |
| budget_units | number of connected units B set in advance (REDCAP and SKATER only) |
| wall_seconds | end-to-end time of the job, including evaluation (s) |
| peak_memory_mb | peak resident memory of the process during the job, sampled every 0.2 s (1 MB = 1,000,000 bytes) |
| training_seconds | neural training time (s; trained methods only) |
| training_epochs | training epochs |
| regionalisation_seconds | time of the REDCAP or SKATER call (s) |

### Runs_dispersion_K8.csv

Pooled and per-group LCOE dispersion of each run at K = 8 (Tables S3c and S4d summarise them).
94 rows.

| Column | Definition |
|---|---|
| level | tranches or connected units |
| method | method |
| run_id | identifier of the run |
| seed_index | seed index |
| is_representative_vgae_run | True for the representative VGAE run |
| groups | number of tranches or units |
| total_variance | population-weighted variance of cluster LCOE over all clusters ((USD/kWh)²) |
| pooled_within_variance | population-weighted mean squared difference between cluster LCOE and its group mean ((USD/kWh)²) |
| pooled_within_sd | square root of the pooled within-group variance (= wRMSE, USD/kWh) |
| residual_share | pooled within-group variance / total variance (= 1 − R²) |
| pooled_within_variance_from_group_variances | the same quantity computed as the population-weighted mean of the group variances (check) |
| group_sd_popweighted_median | population-weighted median of the group LCOE SDs (USD/kWh) |
| group_sd_popweighted_p90 | population-weighted 90th percentile of the group SDs (USD/kWh) |
| group_sd_unweighted_median | unweighted median of the group SDs (USD/kWh) |
| group_sd_min | smallest group SD (USD/kWh) |
| group_sd_max | largest group SD (USD/kWh) |
| population_share_in_zero_variance_groups | share of newly electrified population in groups with zero LCOE variance |

### Threshold_grid_flags_K8.csv

Review candidate nodes under each of the 20 review candidate-rule settings (Table S5c and Fig. S5 summarise them).
60 rows.

| Column | Definition |
|---|---|
| grouping | grouping (K = 8) |
| minimum_unit_size_clusters | review candidate rule: minimum clusters per unit |
| minimum_dominant_share | review candidate rule: minimum population share of the dominant technology |
| flags | number of review candidate nodes |
| flagged_population_share | share of newly electrified population that is identified as review candidates |
| flags_with_alternative_cost | review candidates for which GEP stores an alternative cost |

### Threshold_grid_labels_K8.csv

Planning labels under each of the 162 label-rule settings (Table S5c and Fig. S5 summarise them).
486 rows.

| Column | Definition |
|---|---|
| grid_threshold | minimum grid share for 'grid-favourable' |
| mini_grid_threshold | minimum mini-grid share for 'mini-grid candidate' |
| standalone_pv_threshold | minimum stand-alone PV share for 'off-grid-solar favourable' |
| rule_order | order in which the rules are applied (g grid, m mini-grid, s stand-alone PV) |
| population_share_label_changed | share of newly electrified population whose label differs from the reference rule |
| population_share_grid_favourable | population share labelled grid-favourable |
| population_share_mini_grid_candidate | population share labelled mini-grid candidate |
| population_share_offgrid_solar_favourable | population share labelled off-grid-solar favourable |
| population_share_mixed_transition | population share labelled mixed / transition |
| grouping | grouping (K = 8) |

### Unit_sizes_K8.csv

Clusters and newly electrified population of every connected unit of the three groupings compared at K = 8 (Fig. S4).
1,406 rows.

| Column | Definition |
|---|---|
| grouping | grouping (K = 8) |
| clusters | clusters in the unit |
| newly_electrified_population | newly electrified population of the unit (people) |
