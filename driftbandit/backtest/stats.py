"""Statistical validation of backtest results.

A single backtest is one draw from a very noisy distribution, so the thesis
never quotes a Sharpe ratio without saying how sure we are of it.  This module
collects the four tools used for that:

* :func:`bootstrap_sharpe` / :func:`bootstrap_sharpe_difference` - stationary
  block bootstrap (Politis & Romano, 1994) confidence intervals for the Sharpe
  ratio of a series and for the *paired* difference between two series.
* :func:`deflated_sharpe_ratio` - Bailey & Lopez de Prado (2014): the
  probability that a Sharpe ratio is genuinely positive once we account for
  how many configurations were tried before picking the best one.
* :func:`permute_arm_labels` / :func:`placebo_test` - a permutation test of
  the null hypothesis "the identity of an arm carries no persistent
  information": arm labels are shuffled inside each calendar block, the
  allocator is re-run, and the real result is compared with the distribution
  of shuffled results.
* :func:`walk_forward_select` - an out-of-sample protocol for choosing a
  hyper-parameter (the forgetting factor, say): every year the candidate with
  the best *past* performance is used for the *next* year.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from .engine import ArmPanel, run_bandit
from .metrics import TRADING_DAYS, probabilistic_sharpe_ratio, sharpe

__all__ = [
    "stationary_bootstrap_indices",
    "bootstrap_sharpe",
    "bootstrap_sharpe_difference",
    "deflated_sharpe_ratio",
    "permute_arm_labels",
    "PlaceboResult",
    "placebo_test",
    "WalkForwardResult",
    "walk_forward_select",
    "sharpe_by_period",
]


# --------------------------------------------------------------------------- #
# Stationary block bootstrap
# --------------------------------------------------------------------------- #
def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of one stationary-bootstrap resample of length ``n``.

    Blocks start at uniformly random positions and have geometric lengths with
    mean ``mean_block``; the series is treated as circular.  Blocks preserve
    the autocorrelation and volatility clustering of daily returns that an
    i.i.d. bootstrap would destroy.
    """
    if mean_block < 1:
        raise ValueError("mean_block must be >= 1")
    p = 1.0 / mean_block
    out = np.empty(n, dtype=int)
    i = 0
    while i < n:
        start = int(rng.integers(n))
        length = int(rng.geometric(p))
        length = min(length, n - i)
        out[i : i + length] = (start + np.arange(length)) % n
        i += length
    return out


def bootstrap_sharpe(
    returns: pd.DataFrame | pd.Series,
    n_boot: int = 2000,
    mean_block: float = 21.0,
    level: float = 0.95,
    seed: int | None = 0,
    periods: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Percentile confidence intervals for the annualised Sharpe ratio of every column.

    All columns are resampled with the *same* block indices, so the intervals
    of different policies are comparable (paired resampling).
    """
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    X = df.to_numpy(dtype=float)
    n, k = X.shape
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, k))
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        sample = X[idx]
        sd = sample.std(axis=0, ddof=1)
        boot[b] = np.where(sd > 0, sample.mean(axis=0) / np.where(sd > 0, sd, 1.0) * np.sqrt(periods), np.nan)
    lo = (1.0 - level) / 2.0
    out = pd.DataFrame(
        {
            "Sharpe": sharpe(df, periods),
            "CI low": np.nanquantile(boot, lo, axis=0),
            "CI high": np.nanquantile(boot, 1.0 - lo, axis=0),
            "Bootstrap sd": np.nanstd(boot, axis=0, ddof=1),
        },
        index=df.columns,
    )
    out.attrs["samples"] = boot
    return out


def bootstrap_sharpe_difference(
    a: pd.Series,
    b: pd.Series,
    n_boot: int = 2000,
    mean_block: float = 21.0,
    level: float = 0.95,
    seed: int | None = 0,
    periods: int = TRADING_DAYS,
) -> dict[str, float]:
    """Paired block-bootstrap of ``Sharpe(a) - Sharpe(b)``.

    Returns the point estimate, the percentile interval, the bootstrap
    standard error and a one-sided p-value for ``H0: Sharpe(a) <= Sharpe(b)``
    (the share of resamples in which the difference is not positive).
    """
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    X = joined.to_numpy(dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        s = X[idx]
        sd = s.std(axis=0, ddof=1)
        sr = s.mean(axis=0) / np.where(sd > 0, sd, np.nan) * np.sqrt(periods)
        diffs[i] = sr[0] - sr[1]
    lo = (1.0 - level) / 2.0
    point = float(sharpe(joined["a"], periods) - sharpe(joined["b"], periods))
    return {
        "difference": point,
        "CI low": float(np.nanquantile(diffs, lo)),
        "CI high": float(np.nanquantile(diffs, 1.0 - lo)),
        "se": float(np.nanstd(diffs, ddof=1)),
        "p_value": float(np.mean(diffs <= 0.0)),
        "n_boot": int(n_boot),
        "mean_block": float(mean_block),
    }


# --------------------------------------------------------------------------- #
# Deflated Sharpe ratio
# --------------------------------------------------------------------------- #
EULER_GAMMA = 0.5772156649015329


def deflated_sharpe_ratio(
    returns: pd.Series,
    trial_sharpes: Sequence[float],
    periods: int = TRADING_DAYS,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014).

    ``trial_sharpes`` are the annualised Sharpe ratios of *all* configurations
    that were tried (the selected one included).  The expected maximum Sharpe
    ratio of ``N`` zero-skill trials with that dispersion is

        SR* = sd(trials) * [ (1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e)) ],

    with ``g`` the Euler-Mascheroni constant, and the deflated Sharpe ratio is
    the probabilistic Sharpe ratio of the selected series against ``SR*``.
    Everything is computed in per-period units and reported annualised.
    """
    trials = np.asarray(trial_sharpes, dtype=float) / np.sqrt(periods)
    N = trials.size
    if N < 2:
        raise ValueError("need at least two trials")
    sd = float(trials.std(ddof=1))
    sr_star = sd * ((1.0 - EULER_GAMMA) * sps.norm.ppf(1.0 - 1.0 / N) + EULER_GAMMA * sps.norm.ppf(1.0 - 1.0 / (N * np.e)))
    sr_star_annual = sr_star * np.sqrt(periods)
    dsr = probabilistic_sharpe_ratio(returns, benchmark_sharpe=sr_star_annual, periods=periods)
    return {
        "n_trials": int(N),
        "trial_sd_annual": float(sd * np.sqrt(periods)),
        "expected_max_sharpe_annual": float(sr_star_annual),
        "observed_sharpe_annual": float(sharpe(returns, periods)),
        "deflated_sharpe_ratio": float(dsr),
    }


# --------------------------------------------------------------------------- #
# Placebo (arm-label permutation) test
# --------------------------------------------------------------------------- #
def permute_arm_labels(panel: ArmPanel, rng: np.random.Generator, freq: str = "YE") -> ArmPanel:
    """A copy of ``panel`` in which the arm labels are randomly permuted inside
    every calendar block of frequency ``freq`` (``"YE"`` = year, ``"QE"`` =
    quarter, ``"ME"`` = month).

    Within a block every arm keeps its own return path, so the cross-section
    of returns, their volatility, costs and correlations are untouched; what is
    destroyed is the *persistence of an arm's identity across blocks*, which is
    the only thing a bandit with memory can exploit.  Positions are permuted
    with the returns so that asset-level costs stay consistent.
    """
    names = panel.names
    K = len(names)
    idx = panel.returns.index
    blocks = idx.to_period(freq[0] if freq in ("YE", "QE", "ME") else freq)
    rets = panel.returns.to_numpy().copy()
    gross = panel.gross_returns.to_numpy().copy()
    turn = panel.turnover.to_numpy().copy()
    pos = {n: panel.positions[n].to_numpy().copy() for n in names}
    new_pos = {n: panel.positions[n].to_numpy().copy() for n in names}
    for _, rows in pd.Series(np.arange(len(idx)), index=idx).groupby(blocks):
        r = rows.to_numpy()
        perm = rng.permutation(K)
        rets[r] = panel.returns.to_numpy()[np.ix_(r, perm)]
        gross[r] = panel.gross_returns.to_numpy()[np.ix_(r, perm)]
        turn[r] = panel.turnover.to_numpy()[np.ix_(r, perm)]
        for j, name in enumerate(names):
            new_pos[name][r] = pos[names[perm[j]]][r]
    out = copy.copy(panel)
    out.returns = pd.DataFrame(rets, index=idx, columns=names)
    out.gross_returns = pd.DataFrame(gross, index=idx, columns=names)
    out.turnover = pd.DataFrame(turn, index=idx, columns=names)
    out.positions = {n: pd.DataFrame(new_pos[n], index=idx, columns=panel.positions[n].columns) for n in names}
    out.config = {**panel.config, "placebo_freq": freq}
    return out


@dataclass
class PlaceboResult:
    observed: float
    placebo: np.ndarray
    benchmark: float
    freq: str
    p_value: float = field(init=False)

    def __post_init__(self) -> None:
        self.p_value = float(np.mean(self.placebo >= self.observed))

    @property
    def summary(self) -> dict[str, float]:
        return {
            "observed_sharpe": self.observed,
            "benchmark_sharpe": self.benchmark,
            "placebo_mean": float(self.placebo.mean()),
            "placebo_sd": float(self.placebo.std(ddof=1)),
            "placebo_q95": float(np.quantile(self.placebo, 0.95)),
            "p_value": self.p_value,
            "n_permutations": int(self.placebo.size),
            "block": self.freq,
        }


def placebo_test(
    panel: ArmPanel,
    policy_factory: Callable[[int], object],
    observed_returns: pd.Series,
    benchmark_returns: pd.Series,
    n_permutations: int = 50,
    freq: str = "YE",
    rebalance_every: int = 5,
    seed: int = 0,
    **run_kwargs,
) -> PlaceboResult:
    """Re-run ``policy_factory(seed)`` on ``n_permutations`` label-permuted
    panels and compare the real Sharpe ratio with the placebo distribution.

    The p-value is the share of permutations whose Sharpe ratio is at least
    the observed one.  Equal weight is invariant under the permutation, so
    its Sharpe ratio is the natural reference point for the placebo spread.
    """
    rng = np.random.default_rng(seed)
    placebo = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = permute_arm_labels(panel, rng, freq=freq)
        run = run_bandit(shuffled, policy_factory(i), rebalance_every=rebalance_every, keep_snapshots=False, **run_kwargs)
        placebo[i] = sharpe(run.returns)
    return PlaceboResult(observed=float(sharpe(observed_returns)), placebo=placebo,
                         benchmark=float(sharpe(benchmark_returns)), freq=freq)


# --------------------------------------------------------------------------- #
# Walk-forward (out-of-sample) hyper-parameter selection
# --------------------------------------------------------------------------- #
@dataclass
class WalkForwardResult:
    returns: pd.Series  # the out-of-sample composite
    choices: pd.Series  # which candidate was in use in each selection block
    candidate_returns: pd.DataFrame  # every candidate's full-sample returns
    lookback: str

    @property
    def choice_counts(self) -> pd.Series:
        return self.choices.value_counts()


def walk_forward_select(
    candidate_returns: pd.DataFrame,
    select_freq: str = "YE",
    min_history_years: float = 3.0,
    lookback_years: float | None = None,
    criterion: Callable[[pd.Series], float] = sharpe,
    name: str = "walk-forward",
) -> WalkForwardResult:
    """Out-of-sample composite of several candidate policies.

    ``candidate_returns`` holds the daily returns of each candidate (one
    column each), produced by ordinary walk-forward runs that never look
    ahead.  At the start of every block (year by default) the candidate with
    the best ``criterion`` over the *previous* data - all of it, or the last
    ``lookback_years`` - is selected and its returns are used for the block.
    Until ``min_history_years`` of history exist the candidates are
    equal-weighted.  The composite therefore uses only information available
    at each selection date.
    """
    R = candidate_returns.dropna(how="all")
    idx = R.index
    blocks = idx.to_period(select_freq[0])
    out = pd.Series(np.nan, index=idx, name=name)
    choices = {}
    start = idx[0]
    for block, rows in pd.Series(np.arange(len(idx)), index=idx).groupby(blocks):
        r = rows.to_numpy()
        block_start = idx[r[0]]
        history_years = (block_start - start).days / 365.25
        if history_years < min_history_years:
            out.iloc[r] = R.iloc[r].mean(axis=1).to_numpy()
            choices[block] = "equal weight (warm-up)"
            continue
        past = R.loc[:block_start].iloc[:-1]
        if lookback_years is not None:
            past = past.loc[block_start - pd.DateOffset(days=int(lookback_years * 365.25)) :]
        scores = past.apply(criterion)
        best = scores.idxmax()
        out.iloc[r] = R[best].iloc[r].to_numpy()
        choices[block] = str(best)
    return WalkForwardResult(
        returns=out,
        choices=pd.Series(choices),
        candidate_returns=R,
        lookback="all history" if lookback_years is None else f"{lookback_years:g} years",
    )


# --------------------------------------------------------------------------- #
# Sub-period table
# --------------------------------------------------------------------------- #
def sharpe_by_period(returns: pd.DataFrame, years: int = 5, min_days: int = 200) -> pd.DataFrame:
    """Annualised Sharpe ratio of every column by calendar block of ``years`` years."""
    yrs = returns.index.year
    edges = list(range((yrs.min() // years) * years, yrs.max() + years, years))
    cols = {}
    for a, b in zip(edges[:-1], edges[1:]):
        chunk = returns[(yrs >= a) & (yrs < b)]
        if len(chunk) > min_days:
            cols[f"{max(a, yrs.min())}-{min(b - 1, yrs.max())}"] = sharpe(chunk)
    return pd.DataFrame(cols)
