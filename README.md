# Orthogonal Inference with Learned Common-Component Projections in Fixed-Time Panels

## Research objective

This repository provides computational resources for studying statistical
inference when a common time-domain projection is estimated from panel data.
The analysis distinguishes conditional target alignment, population projection
drift and regression-learning error. A separate bounded linear specification
examines inference under a covariate-selected working rank that can exceed the
factor rank.

The numerical studies evaluate projection stability, nuisance-product rates and
conditional centering. Source-aligned common correlated effects (CCE) and
projected-Lasso comparisons retain
their stated estimator definitions and variance conventions. A randomized
conjoint illustration uses a design-known population projection; it does not
validate observational adjustment for unknown factor confounding.

## Repository organization

| Directory or file | Purpose |
| --- | --- |
| `replication/study/panel_inference/simulation/` | Simulation generators, reference replications, summaries and source-version records |
| `replication/study/panel_inference/reproduction/` | Projection and learner support functions |
| `replication/study/panel_inference/application/` | Conjoint analysis and aggregate reference results |
| `current_resampling/` | Scalar multiplier and randomization draws, execution records and statistic tests |
| `theory/` | Deterministic algebraic identities and rate-boundary checks |
| `figure_reproduction/` | Coverage-figure renderer and saved numerical input |
| `figures/` | Reference vector figure |
| `MANIFEST.json` | SHA-256 hashes and file sizes for the distributed resources |
| `REFERENCE_PROVENANCE.json` | Distribution-source identities and numerical-preservation scope |

Participant-level data and the manuscript are not distributed. Data identifiers
and acquisition requirements are documented in `DATA_ACCESS.txt`.

## Verification without model fitting

Python 3.9 or later is required. The standard-library verification command is:

```sh
python3 quick_check.py
```

It checks file integrity, replication inventories, mechanism-study bias, RMSE
and coverage, and the Wilson intervals displayed in the figure. It performs no
model fitting, simulation, resampling or network request.

For deterministic algebraic checks and reconciliation of the saved resampling
statistics, install NumPy and SymPy and run:

```sh
python3 quick_check.py --extended
```

The extended suite comprises 41 selected algebra/rate checks, ten finite
randomization-statistic tests, and checks of the saved resampling summaries.
These numerical controls test specified identities and implementation behavior;
they are not a machine verification of the general asymptotic results.

## Computational environments

`ENVIRONMENTS.txt` records the reference environments and comparison tolerances.
The mechanism study used Python 3.13.7 and NumPy 2.3.3. The comparator studies
used Python 3.9.6 and NumPy 1.26.4; the Lasso comparison used scikit-learn 1.6.1.
Application and resampling execution records identify their package versions.

The requirements files specify direct dependencies, not a complete transitive
lock. Floating-point equality across operating systems, numerical libraries and
package versions is not assumed. Comparison therefore evaluates all numerical
fields using stated tolerances, while ranks, coverage indicators, fold
assignments and coefficient hashes are checked separately.

## Simulation and application reproduction

The following commands display execution plans. Computation starts only when
`--execute` is explicitly supplied:

```sh
python3 reproduce.py --study mechanism --python /path/to/python --output runs/mechanism
python3 reproduce.py --study cce --python /path/to/python --output runs/cce
python3 reproduce.py --study cpc --python /path/to/python --output runs/cpc
python3 reproduce.py --study application --python /path/to/python --raw /path/to/input.dta --output runs/application
python3 reproduce.py --study resampling --python /path/to/python --raw /path/to/input.dta --output runs/resampling
```

Each execution uses a new isolated directory and refuses to overwrite reference
results. The application and resampling procedures require a local input file
with the documented size and SHA-256 digest; no automatic download is performed
by these entrypoints. The mechanism generator uses one random-number stream
across all 18 cells. Independent cell reseeding defines a different experiment.

After a computation, compare its complete output with the reference records:

```sh
python3 compare_run.py --study cpc --output runs/cpc
```

The comparison command supports all five study names. A successful process exit
alone does not establish numerical agreement. Comparison of copied reference
fixtures tests the comparison interface, not an independently executed study.

The reference records contain 18,000 mechanism panels, 21,600 CCE method records,
3,600 projected-Lasso method records and 4,320 fold-level diagnostics. The
application resampling procedure includes 3,525 nuisance fits and two sets of
9,999 scalar draws. The reported randomization p value is 0.0021, obtained from
20 exceedances with the plus-one convention. Fixed-fit multiplier intervals
are not full-pipeline bootstrap intervals.

## Figure reproduction

Install `requirements-figure.txt` and TeX Live with XeLaTeX, `kpsewhich`,
`unicode-math`, and the TeX Gyre Termes text and mathematics fonts:

```sh
python3 figure_reproduction/draw_coverage.py --output runs/coverage.pdf
python3 figure_reproduction/check.py
```

The figure displays 18 saved coverage estimates and their Wilson intervals.
The check compares the reference and regenerated PDFs' extracted text and
240-dpi rendered pixels on the reference host. Backend- and font-independent
binary equality is not assumed.

## Interpretation and provenance

The comparator programs implement source-aligned estimator configurations;
they are not the source authors' software or reproductions of their published
Monte Carlo tables. Source versions and implementation differences are recorded
in the corresponding manifests. Empirical coverage in the included designs does
not establish uniform coverage, population identification or application
assumptions. The bounded working-rank theorem is accompanied by deterministic
controls, not a new finite-sample calibration experiment.

Distribution paths and nonnumerical labels have been normalized. All numerical
CSV entries and existing JSON numerical values are retained. Original execution
source identities are distinguished from normalized distribution-source
identities. This documentation/source normalization is not a model refit or a
new experiment.

## License and manuscript reference

The code is distributed under the MIT License in `LICENSE`. External datasets
and software dependencies remain subject to their own terms.

Associated manuscript title: *Orthogonal Inference with Learned Common-Component
Projections in Fixed-Time Panels*. No journal citation or DOI is assigned here.
