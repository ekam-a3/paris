# Changelog

All notable changes to PARIS are recorded here, one section per release. Versions follow
`MAJOR.MINOR.PATCH`; while the major version is 0, a minor release may add public API. Defaults
are never changed silently: a change to a default convention is a breaking change and is listed
under **Changed**.

## 0.6.0 — 2026-09-24 — Explainability index and risk of target

### Added
- `paris.ei`: the explainability index (EI) and risk of target (RoT) of Hirsa, Ding and Malhotra
  (2023) as a pipeline of pure functions over the existing statistics — `ei_measures` (every
  measure once on the whole frame; rolling windows with `window` / `step`), `ei_variation`
  (variation across time), `ei_bounds` (the α / 1−α reference quantiles over a pool of funds or
  the windows of an index), `ei_scores` (two-step or one-step transform, orientation, `best=`),
  `ei_aggregate` (category root-mean-square and weighted root-mean-square, or geometric means;
  category or per-measure weights; `skipna`) — and the headline `explainability_index`,
  `risk_of_target` (`relative`, `by_category`) and `ei_table`. `Measure` spec, `CATEGORIES`,
  `DEFAULT_MEASURES` (35 measures) and `ALL_MEASURES` (43). `Portfolio` exposes the four headline
  functions.
- Seven statistics: `morningstar_rar`, `morningstar_risk`, `gain_to_range`, `efficiency_ratio`
  (returns), `jarque_bera` (risk), `cdar` (drawdown), `acceptability_index` (ratios). `stats()`
  rows are unchanged.
- Golden cases for every new function and switch on the sample data.

### Conventions
- EI: 0 is the best score and 1 the worst (`best=1` flips); RoT > 0 means worse than the target.
  Measure directions follow the library's signs (drawdown, VaR, CVaR, CDaR and average loss are
  negative, so for those higher is better). Without `bounds=` the reference quantiles come from
  the frame passed, so a fund's score depends on its companions — pass `bounds=` to fix them. A
  measure undefined for the target against itself (the information ratio, 0/0) is dropped from
  both sides of RoT and of `ei_table`. A NaN measure gives a NaN index unless `skipna=True`.
- `cdar` averages the worst `1 − confidence` share of the per-period drawdown series
  (`method="average"`, median-unbiased quantile); `method="discrete"` averages episode depths.
- `morningstar_rar(gamma=0)` is the annualised geometric excess return; `morningstar_risk` is
  `MRAR(0) − MRAR(γ)`.

## 0.5.1 — 2026-08-28 — Initial public release

### Added
- 108 scalar statistics across `returns`, `risk`, `drawdown`, `ratios` and `relative` — each a
  pure function, Series → scalar, DataFrame → Series by column — plus `drawdown_table`,
  `calendar_returns`, `period_returns`, `regression_stats` and the `stats()` summary table with
  its `ABSOLUTE_METRICS` / `RELATIVE_METRICS` registries.
- `tables`: capture, downside, distribution, annualised-returns, calendar (month grid + annual),
  drawdown-summary and drawdown-ratio tables, and `rolling(fn, window)` over any scalar function;
  every cell is a call to the corresponding scalar function.
- `attribution`: `portfolio_return` from a weight vector or dated weight table with buy-and-hold
  drift and optional rebalancing, `contribution`, `bop_weights` / `eop_weights`,
  `period_contributions`, `active_contribution`, and `brinson` (Brinson–Fachler or
  Brinson–Hood–Beebower; Carino, Menchero or arithmetic linking).
- `budgeting`: Euler contributions to volatility, VaR (Gaussian, Cornish-Fisher) and CVaR
  (historical, Gaussian, Cornish-Fisher) for one weight vector; `marginal_var` / `marginal_cvar`.
- `Portfolio`: a convenience wrapper that pre-fills `benchmark`, `rf`, `periods_per_year` and
  optional weights for every function and table.
- `paris.data`: two frozen sample datasets (`load_managers`, `load_prices`, `describe`) used by
  every example and by the test suite.
- Optional extras: `paris[scipy]` (p-values in `regression_stats`), `paris[polars]` (polars
  frames accepted as input).
- Golden-value test suite (`tests/`, 731 tests): every public function on the sample data against
  its frozen result, plus shape, error-path and degenerate-input checks.

### Conventions
- Inputs are trimmed to their common window; any interior gap raises `GapError` — nothing is ever
  filled, interpolated or dropped. Frequency is inferred from the index (override with
  `periods_per_year`); insufficient samples give `NaN`, bad inputs raise a `ParisError` subclass.
- A scalar `rf` is an **annual** rate, de-annualised geometrically; a Series `rf` is per-period.
  `mar` is per-period. Drawdowns are negative; VaR / CVaR are returned as (negative) returns.
- A weight row dated *d* applies to returns strictly after *d*; rows must sum to 1 within 1e-4
  (`normalize=True` rescales); risk contributions take one weight vector.
- Defaults follow the industry-standard R reference package; every convention that differs
  between the reference implementations and the public portfolio tools is a named keyword switch
  (`ddof`, `method`, `annualize`, `geometric`, `compounding`, ...), documented in the docstring.

### Validation
- The development suite behind this release holds 1,016 automated tests (24 documented skips):
  2,080 values reproduced from the R reference package at rtol 1e-7 plus 20 drawdown tables and the
  summary tables; 49 functions of the Python reference package at rtol 1e-6; two public web tools
  at their display precision plus an independent-data check; hypothesis-based invariants;
  99–100 % line and branch coverage on the metric modules.

### Requirements
- Python >= 3.11 (verified on 3.11, 3.12 and 3.13); numpy >= 1.23; pandas >= 2.2.
