"""Explainability index (EI) and risk of target (RoT): one bounded score from many statistics.

The index of Hirsa, Ding and Malhotra (2023) maps every performance measure of an asset to
``[0, 1]``, orients the scores so that one end is "best", and combines them into a number that can
be decomposed by category and compared with a target. This is a composition layer over the topic
modules — every input is a public PARIS statistic with its documented conventions — and every stage
is a pure function on plain ``DataFrame``s: ``ei_measures -> ei_bounds -> ei_scores -> ei_aggregate``.

Conventions:
* ``0`` is the best score, ``1`` the worst (``best=1`` flips it); a measure whose higher values are
  desirable is reflected, ``1 - s``. Directions follow PARIS's signs (a drawdown, VaR, CVaR or
  average loss is negative, so for those *higher* is better).
* Two-step transform (default): with the ``alpha`` / ``1 - alpha`` quantiles ``lo``, ``hi`` of a measure
  over a reference set and ``a = ln((1 - alpha)/alpha)``, the score ``sigmoid(2a (m - lo)/(hi - lo) - a)``
  is exactly ``alpha`` at ``lo`` and ``1 - alpha`` at ``hi``; ``hi == lo`` gives NaN. One-step:
  ``sigmoid(gamma * m)``, no reference set.
* Category score = root-mean-square of the category's measures; index = weighted root-mean-square
  of the category scores (``"arithmetic"``) or weighted geometric means (``"geometric"``). Weights
  are per category (equal by default) or per measure.
* ``inf`` scores exactly 0 or 1; a NaN measure makes the fund's index NaN unless ``skipna=True``.
* RoT = ``EI(asset) - EI(target)``, positive when the asset is worse, the target scored by the same
  bounds, weights and measures; a measure undefined for the target against itself (the information
  ratio, 0/0) is dropped from both sides so that the comparison is like with like.
* ``ei_measures(window=, step=)`` gives one row per rolling window (the last ends at the last
  observation); ``ei_variation`` replaces each measure by the per-period ``mean/sd`` of its
  window series (rf 0, not annualised).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from paris import drawdown as D
from paris import ratios as Q
from paris import relative as L
from paris import returns as R
from paris import risk as K
from paris._core import prepare

__all__ = [
    "ALL_MEASURES",
    "CATEGORIES",
    "DEFAULT_MEASURES",
    "Measure",
    "ei_aggregate",
    "ei_bounds",
    "ei_measures",
    "ei_scores",
    "ei_table",
    "ei_variation",
    "explainability_index",
    "risk_of_target",
]

CATEGORIES = ("return", "volatility", "drawdown", "variation")


@dataclass(frozen=True)
class Measure:
    """A statistic's column label, its callable (``fn(r, rf=, ppy=)`` absolute, ``fn(r, b, rf, ppy)``
    relative; a Series by fund for a DataFrame ``r``), its category and whether higher is better."""

    label: str
    fn: Callable[..., Any] | None
    category: str
    higher_is_better: bool
    relative: bool = False

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}, got {self.category!r}")


def _se(field: str) -> Callable[..., Any]:
    def fn(r: Any, b: Any, rf: Any, ppy: Any) -> pd.Series:
        t = L.regression_stats(r, b, rf, ppy)
        return t[field] / t[f"{field}_t"]
    return fn


# Appendix A.3 of the paper mapped onto PARIS statistics (labels shared with ``stats()`` where the
# call is identical). Directions are stated under PARIS's sign conventions.
DEFAULT_MEASURES: tuple[Measure, ...] = (
    # return targeting
    Measure("CAGR", lambda r, rf, ppy: R.annualized_return(r, ppy), "return", True),
    Measure("Average Gain", lambda r, rf, ppy: R.avg_win(r), "return", True),
    Measure("Up Period Percent", lambda r, rf, ppy: R.win_rate(r, include_zeros=True), "return", True),
    Measure("M.S. Risk-Adjusted Return", lambda r, rf, ppy: R.morningstar_rar(r, rf, ppy), "return", True),
    Measure("M.S. Return", lambda r, rf, ppy: R.morningstar_rar(r, rf, ppy, gamma=0.0), "return", True),
    Measure("Active Premium", lambda r, b, rf, ppy: L.active_premium(r, b, ppy), "return", True, True),
    Measure("Alpha (ann.)", lambda r, b, rf, ppy: L.alpha(r, b, rf, ppy), "return", True, True),
    Measure("Beta", lambda r, b, rf, ppy: L.beta(r, b, rf, ppy), "return", True, True),
    Measure("Bull Beta", lambda r, b, rf, ppy: L.bull_beta(r, b, rf, ppy), "return", True, True),
    Measure("Batting Average", lambda r, b, rf, ppy: L.batting_average(r, b), "return", True, True),
    Measure("Up Capture", lambda r, b, rf, ppy: L.up_capture(r, b), "return", True, True),
    Measure("Treynor", lambda r, b, rf, ppy: L.treynor_ratio(r, b, rf, ppy), "return", True, True),
    # volatility targeting
    Measure("Volatility (ann.)", lambda r, rf, ppy: K.volatility(r, ppy), "volatility", False),
    Measure("Upside Risk", lambda r, rf, ppy: K.upside_risk(r), "volatility", False),
    Measure("Downside Deviation (0)", lambda r, rf, ppy: K.downside_deviation(r), "volatility", False),
    Measure("Sharpe", lambda r, rf, ppy: Q.sharpe(r, rf, ppy), "volatility", True),
    Measure("M.S. Risk", lambda r, rf, ppy: R.morningstar_risk(r, rf, ppy), "volatility", False),
    Measure("Gain Deviation", lambda r, rf, ppy: K.gain_deviation(r), "volatility", False),
    Measure("Loss Deviation", lambda r, rf, ppy: K.loss_deviation(r), "volatility", False),
    Measure("Sortino", lambda r, rf, ppy: Q.sortino(r, periods_per_year=ppy), "volatility", True),
    Measure("Omega", lambda r, rf, ppy: Q.omega(r), "volatility", True),
    Measure("Kappa", lambda r, rf, ppy: Q.kappa(r, order=3), "volatility", True),
    Measure("Tracking Error", lambda r, b, rf, ppy: L.tracking_error(r, b, ppy), "volatility", False, True),
    Measure("Information Ratio", lambda r, b, rf, ppy: L.information_ratio(r, b, ppy), "volatility", True, True),
    # drawdown targeting
    Measure("Max Drawdown", lambda r, rf, ppy: D.max_drawdown(r), "drawdown", True),
    Measure("Average Loss", lambda r, rf, ppy: R.avg_loss(r), "drawdown", True),
    Measure("Down Period Percent", lambda r, rf, ppy: K.downside_frequency(r), "drawdown", False),
    Measure("Calmar", lambda r, rf, ppy: D.calmar_ratio(r, ppy), "drawdown", True),
    Measure("Down Capture", lambda r, b, rf, ppy: L.down_capture(r, b), "drawdown", False, True),
    Measure("Overall Capture", lambda r, b, rf, ppy: L.capture_ratio(r, b), "drawdown", True, True),
    Measure("Bear Beta", lambda r, b, rf, ppy: L.bear_beta(r, b, rf, ppy), "drawdown", False, True),
    # variation targeting
    Measure("Kurtosis (excess)", lambda r, rf, ppy: K.kurtosis(r), "variation", False),
    Measure("Skewness", lambda r, rf, ppy: K.skewness(r), "variation", True),
    Measure("Jarque-Bera", lambda r, rf, ppy: K.jarque_bera(r), "variation", False),
    Measure("Correlation", lambda r, b, rf, ppy: L.correlation(r, b), "variation", True, True),
)

# Listed in the paper's Appendix A.3 but not used in its illustrations.
ALL_MEASURES: tuple[Measure, ...] = DEFAULT_MEASURES + (
    Measure("VaR 95% (hist.)", lambda r, rf, ppy: K.var(r), "drawdown", True),
    Measure("CVaR 95% (hist.)", lambda r, rf, ppy: K.cvar(r), "drawdown", True),
    Measure("CDaR 95%", lambda r, rf, ppy: D.cdar(r), "drawdown", True),
    Measure("R-squared", lambda r, b, rf, ppy: L.r_squared(r, b, rf), "variation", True, True),
    Measure("Residual Std Dev", lambda r, b, rf, ppy: L.specific_risk(r, b, rf, ppy), "variation", False, True),
    Measure("Appraisal Ratio", lambda r, b, rf, ppy: L.appraisal_ratio(r, b, rf, ppy), "variation", True, True),
    Measure("Std Error Alpha", _se("alpha"), "variation", False, True),
    Measure("Std Error Beta", _se("beta"), "variation", False, True),
)


# --------------------------------------------------------------------------- plumbing
def _specs(measures: Any, with_benchmark: bool = True, default: tuple[Measure, ...] = DEFAULT_MEASURES) -> tuple[Measure, ...]:
    specs = tuple(default if measures is None else measures)
    if any(not isinstance(s, Measure) for s in specs):
        raise TypeError("measures must be Measure objects")
    labels = [s.label for s in specs]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate measure labels")
    return specs if with_benchmark else tuple(s for s in specs if not s.relative)


def _lookup(measures_spec: Any, columns: Any) -> dict[str, Measure]:
    spec = {s.label: s for s in _specs(measures_spec, default=ALL_MEASURES)}  # ALL_MEASURES by default
    unknown = [c for c in columns if c not in spec]
    if unknown:
        raise ValueError(f"no Measure spec for {unknown}; pass measures_spec=")
    return spec


def _measure_frame(df: pd.DataFrame, bench: Any, rf: pd.Series, ppy: int, specs: tuple[Measure, ...]) -> pd.DataFrame:
    """One call per measure on the whole frame: rows = funds (input order), columns = labels."""
    cols = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in specs:
            v = s.fn(df, bench, rf, ppy) if s.relative else s.fn(df, rf=rf, ppy=ppy)
            cols[s.label] = pd.Series(v, index=df.columns, dtype=float) if np.isscalar(v) else pd.Series(v).astype(float)
    return pd.DataFrame(cols, columns=[s.label for s in specs]).reindex(df.columns).rename_axis("fund")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # exact 0 / 1 at -inf / +inf, no overflow


def _unwrap(out: Any, multi: bool, by_category: bool) -> Any:
    return out if multi else (out.iloc[:, 0] if by_category else float(out.iloc[0]))


# --------------------------------------------------------------------------- pipeline
def ei_measures(returns: Any, benchmark: Any = None, rf: Any = 0.0, periods_per_year: int | None = None, *,
                measures: Any = None, window: int | None = None, step: int = 1) -> pd.DataFrame:
    """The raw measures, rows = funds, columns = measure labels (``DEFAULT_MEASURES`` unless
    ``measures`` is given; relative measures are dropped without a benchmark). With ``window``
    (observations, ``step`` apart, the last window ending at the last observation) the rows are a
    MultiIndex ``(fund, window_end)``, one per window."""
    p = prepare(returns, benchmark=benchmark, rf=rf, periods_per_year=periods_per_year)
    specs = _specs(measures, p.benchmark is not None)
    if window is None:
        return _measure_frame(p.returns, p.benchmark, p.rf, p.ppy, specs)
    n = len(p.returns)
    if not isinstance(window, (int, np.integer)) or not 2 <= window <= n:
        raise ValueError(f"window must be an integer between 2 and the {n} observations of the common window")
    if not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step must be a positive integer")
    ends = list(range(n - 1, window - 2, -step))[::-1]
    parts = []
    for e in ends:
        lo, hi = e - window + 1, e + 1
        part = _measure_frame(p.returns.iloc[lo:hi], None if p.benchmark is None else p.benchmark.iloc[lo:hi],
                              p.rf.iloc[lo:hi], p.ppy, specs)
        parts.append(part.set_index(pd.Index([p.returns.index[e]] * len(part), name="window_end"), append=True))
    idx = pd.MultiIndex.from_product([p.returns.columns, p.returns.index[ends]], names=["fund", "window_end"])
    return pd.concat(parts).reindex(idx)


def ei_variation(long_measures: pd.DataFrame) -> pd.DataFrame:
    """Collapse the window level of a rolling ``ei_measures`` frame: each measure becomes the
    per-period Sharpe ratio ``mean / sd`` (``ddof=1``) of its window series, per fund."""
    idx = long_measures.index
    if not isinstance(idx, pd.MultiIndex) or idx.nlevels != 2:
        raise ValueError("ei_variation needs the (fund, window_end) frame of ei_measures(window=...)")
    g = long_measures.groupby(level=0, sort=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (g.mean() / g.std(ddof=1)).rename_axis("fund")


def ei_bounds(measures: pd.DataFrame, alpha: float = 0.1) -> pd.DataFrame:
    """Reference quantiles of each measure over the rows of ``measures`` (funds for pool scaling, rolling
    windows for index scaling): columns ``lo`` (``alpha`` quantile), ``hi`` (``1 - alpha``), ``alpha``; NaN ignored."""
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    q = {"lo": measures.quantile(alpha), "hi": measures.quantile(1.0 - alpha), "alpha": alpha}
    return pd.DataFrame(q).rename_axis("measure")


def ei_scores(measures: pd.DataFrame, bounds: pd.DataFrame | None = None, *, gamma: float | None = None,
              measures_spec: Any = None, best: int = 0) -> pd.DataFrame:
    """Transformed and oriented scores in ``[0, 1]`` (``best`` = 0 or 1 marks the good end): the two-step
    transform with ``bounds`` (from :func:`ei_bounds`; an absent ``alpha`` column means 0.1) or the
    one-step ``sigmoid(gamma * m)``. Directions come from ``measures_spec`` (``ALL_MEASURES`` by default)."""
    if (bounds is None) == (gamma is None):
        raise ValueError("pass exactly one of bounds= or gamma=")
    if best not in (0, 1):
        raise ValueError("best must be 0 or 1")
    spec = _lookup(measures_spec, measures.columns)
    x = measures.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if gamma is not None:
            z = gamma * x
        else:
            b = bounds.reindex(measures.columns)
            if b[["lo", "hi"]].isna().any().any():
                raise ValueError(f"bounds missing for {list(b.index[b[['lo', 'hi']].isna().any(axis=1)])}")
            lo, hi = b["lo"].to_numpy(dtype=float), b["hi"].to_numpy(dtype=float)
            if (hi < lo).any():
                raise ValueError("bounds must satisfy lo <= hi")
            alpha = b["alpha"].to_numpy(dtype=float) if "alpha" in b.columns else np.full(len(b), 0.1)
            a = np.log((1.0 - alpha) / alpha)
            z = 2.0 * a / (hi - lo) * (x - lo) - a
            z[:, hi == lo] = np.nan
        s = _sigmoid(z)
    flip = np.array([spec[c].higher_is_better != (best == 1) for c in measures.columns])  # reflect, then polarity
    return pd.DataFrame(np.where(flip, 1.0 - s, s), index=measures.index, columns=measures.columns)


def _weights(weights: Any, cols: list[str], cats: list[str], present: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-measure within-category weights and per-category weights (see ``ei_aggregate``)."""
    if weights is None:
        return np.ones(len(cols)), np.ones(len(present))
    w = dict(pd.Series(weights).items())
    if any(float(v) < 0 for v in w.values()):
        raise ValueError("weights must be non-negative")
    if all(k in CATEGORIES for k in w):
        w_cat = np.array([float(w.get(c, 0.0)) for c in present])
        w_in = np.ones(len(cols))
    elif all(k in cols for k in w):
        w_in = np.array([float(w.get(c, 0.0)) for c in cols])
        w_cat = np.array([w_in[[i for i, c in enumerate(cats) if c == cat]].sum() for cat in present])
    else:
        raise ValueError(f"weights must be keyed by category {CATEGORIES} or by the measure labels {cols}")
    if w_cat.sum() == 0:
        raise ValueError("weights must not all be zero")
    return w_in, w_cat


def ei_aggregate(scores: pd.DataFrame, weights: Any = None, *, measures_spec: Any = None,
                 method: str = "arithmetic", skipna: bool = False, by_category: bool = False) -> Any:
    """Combine oriented scores: category score = weighted root-mean-square (``"arithmetic"``) or
    weighted geometric mean (``"geometric"``) of its measures, index = the same over the category
    scores. ``weights``: a dict by category (equal by default; a category not named gets 0) or by
    measure label (a category's weight is then the sum of its measures'). Series by fund, or with
    ``by_category=True`` a DataFrame of category scores (rows) by fund."""
    if method not in ("arithmetic", "geometric"):
        raise ValueError("method must be 'arithmetic' or 'geometric'")
    spec = _lookup(measures_spec, scores.columns)
    cols = list(scores.columns)
    cats = [spec[c].category for c in cols]
    groups = {cat: [i for i, c in enumerate(cats) if c == cat] for cat in CATEGORIES if cat in cats}
    w_in, w_cat = _weights(weights, cols, cats, list(groups))
    S = scores.to_numpy(dtype=float)

    def combine(values: np.ndarray, w: np.ndarray) -> np.ndarray:  # weighted RMS / geometric mean by row
        ww = np.broadcast_to(w, values.shape).astype(float)
        if skipna:
            ww = np.where(np.isnan(values), 0.0, ww)
        with np.errstate(divide="ignore", invalid="ignore"):
            tot = ww.sum(axis=1)
            if method == "arithmetic":
                v = np.where(ww > 0, values, 0.0) ** 2
                return np.sqrt((ww * v).sum(axis=1) / tot)
            v = np.log(np.where(ww > 0, values, 1.0))
            return np.exp((ww * v).sum(axis=1) / tot)

    C = np.column_stack([combine(S[:, idx], w_in[idx]) for idx in groups.values()])
    if by_category:
        return pd.DataFrame(C.T, index=pd.Index(list(groups), name="category"), columns=scores.index)
    return pd.Series(combine(C, w_cat), index=scores.index, name="EI")


# --------------------------------------------------------------------------- headline statistics
def _score(specs: tuple[Measure, ...], frames: list[pd.DataFrame], bounds: Any, gamma: Any, alpha: float,
           best: int) -> pd.DataFrame:
    """Scores of the concatenated measure frames; pool bounds from the first frame when none given."""
    if bounds is None and gamma is None:
        if len(frames[0]) < 2:
            raise ValueError("pool scaling needs at least two funds; pass bounds= (see ei_bounds) or gamma=")
        bounds = ei_bounds(frames[0], alpha)
    return ei_scores(pd.concat(frames), bounds, gamma=gamma, measures_spec=specs, best=best)


def explainability_index(returns: Any, benchmark: Any = None, rf: Any = 0.0, periods_per_year: int | None = None, *,
                         bounds: pd.DataFrame | None = None, gamma: float | None = None, weights: Any = None,
                         measures: Any = None, method: str = "arithmetic", best: int = 0, skipna: bool = False,
                         by_category: bool = False, alpha: float = 0.1) -> Any:
    """Explainability index of each fund: ``ei_measures`` -> ``ei_scores`` -> ``ei_aggregate``.
    Without ``bounds`` or ``gamma`` the reference quantiles come from the frame passed (pool
    scaling, at least two funds), so a fund's score then depends on its companions; pass ``bounds``
    to fix the reference. Series -> scalar, DataFrame -> Series by fund; ``by_category=True`` gives
    the category scores instead (Series by category, or DataFrame categories x funds)."""
    p = prepare(returns, benchmark=benchmark, rf=rf, periods_per_year=periods_per_year)
    specs = _specs(measures, p.benchmark is not None)
    m = _measure_frame(p.returns, p.benchmark, p.rf, p.ppy, specs)
    sc = _score(specs, [m], bounds, gamma, alpha, best)
    out = ei_aggregate(sc, weights, measures_spec=specs, method=method, skipna=skipna, by_category=by_category)
    return _unwrap(out, p.multi, by_category)


def _with_target(p: Any, specs: tuple[Measure, ...]) -> tuple[list[pd.DataFrame], tuple[Measure, ...]]:
    """Measure frames of the funds and of the target (an asset against itself), on the measures defined for it."""
    mf = _measure_frame(p.returns, p.benchmark, p.rf, p.ppy, specs)
    mb = _measure_frame(p.benchmark.to_frame(name=p.benchmark.name or "benchmark"), p.benchmark, p.rf, p.ppy, specs)
    drop = list(mb.columns[mb.isna().any()])
    specs = tuple(s for s in specs if s.label not in drop)
    return [mf.drop(columns=drop), mb.drop(columns=drop)], specs


def risk_of_target(returns: Any, benchmark: Any, rf: Any = 0.0, periods_per_year: int | None = None, *,
                   relative: bool = False, by_category: bool = False, bounds: pd.DataFrame | None = None,
                   gamma: float | None = None, weights: Any = None, measures: Any = None,
                   method: str = "arithmetic", best: int = 0, skipna: bool = False, alpha: float = 0.1) -> Any:
    """Risk of target ``EI(fund) - EI(benchmark)`` (``relative=True``: divided by ``EI(benchmark)``),
    the benchmark scored as an asset against itself with the same bounds, weights and measures;
    positive when the fund is worse than the target. A measure undefined for the target (the
    information ratio against itself) is dropped from both sides. ``by_category=True``
    decomposes it by category. Shapes as :func:`explainability_index`."""
    if benchmark is None:
        raise ValueError("risk_of_target needs a benchmark (the target)")
    p = prepare(returns, benchmark=benchmark, rf=rf, periods_per_year=periods_per_year)
    frames, specs = _with_target(p, _specs(measures, True))
    sc = _score(specs, frames, bounds, gamma, alpha, best)
    agg = ei_aggregate(sc, weights, measures_spec=specs, method=method, skipna=skipna, by_category=by_category)
    target = agg.iloc[:, -1] if by_category else agg.iloc[-1]
    out = (agg.iloc[:, :-1] if by_category else agg.iloc[:-1]).sub(target, axis=0)
    return _unwrap(out.div(target, axis=0) if relative else out, p.multi, by_category)


def ei_table(returns: Any, benchmark: Any = None, rf: Any = 0.0, periods_per_year: int | None = None, *,
             alpha: float = 0.1, universe: Any = None, gamma: float | None = None, weights: Any = None,
             measures: Any = None, best: int = 0, skipna: bool = False) -> pd.DataFrame:
    """Summary table: rows ``EI``, ``gEI``, one ``EI <category>`` per category and, with a benchmark,
    ``RoT`` and ``RoT <category>``; columns = funds, benchmark last. Bounds are the pool quantiles of
    ``universe`` (a frame of returns) when given, else of the funds themselves; ``gamma`` selects the
    one-step transform instead. With a benchmark every row uses the measures defined for it (see
    :func:`risk_of_target`)."""
    p = prepare(returns, benchmark=benchmark, rf=rf, periods_per_year=periods_per_year)
    specs = _specs(measures, p.benchmark is not None)
    if p.benchmark is None:
        frames = [_measure_frame(p.returns, None, p.rf, p.ppy, specs)]
    else:
        frames, specs = _with_target(p, specs)
    bounds = None
    if gamma is None and universe is not None:
        pu = prepare(universe, benchmark=benchmark, rf=rf, periods_per_year=periods_per_year)
        bounds = ei_bounds(_measure_frame(pu.returns, pu.benchmark, pu.rf, pu.ppy, specs), alpha)
    sc = _score(specs, frames, bounds, gamma, alpha, best)
    kw = {"measures_spec": specs, "skipna": skipna}
    rows = {"EI": ei_aggregate(sc, weights, method="arithmetic", **kw),
            "gEI": ei_aggregate(sc, weights, method="geometric", **kw)}
    cat = ei_aggregate(sc, weights, method="arithmetic", by_category=True, **kw)
    rows.update({f"EI {c}": cat.loc[c] for c in cat.index})
    if p.benchmark is not None:
        t = sc.index[-1]
        rows["RoT"] = rows["EI"] - rows["EI"][t]
        rows.update({f"RoT {c}": cat.loc[c] - cat.loc[c, t] for c in cat.index})
    out = pd.DataFrame(rows).T
    out.index.name = "metric"
    return out
