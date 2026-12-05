"""Synthetic reward environments for the simulation study.

Simulations are where we know the truth, so regret can be measured exactly.
An environment exposes

``means(t)``  - the true expected reward of every arm in round ``t``;
``draw(t, rng)`` - one realised reward for **every** arm (the caller decides
which of them the policy is allowed to see).

Three families cover what matters for markets:

* :class:`GaussianEnv` - the textbook stationary case.
* :class:`StudentTEnv` - fat-tailed rewards (crashes and squeezes).
* :class:`RegimeSwitchingEnv` - the best arm changes over time.

:func:`market_like_means` converts annualised Sharpe ratios into per-period
means so that the "low signal-to-noise" experiments use realistic numbers.

:func:`simulate_market` is different in kind: it generates a whole synthetic
*price panel* (many assets, many years) driven by a hidden Markov chain of
market regimes, so that the entire pipeline - strategies, arms, allocator -
can be run on worlds whose regime structure is known and where the best arm
genuinely rotates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = [
    "BanditEnv",
    "GaussianEnv",
    "StudentTEnv",
    "RegimeSwitchingEnv",
    "CorrelatedGaussianEnv",
    "market_like_means",
    "student_t_noise",
    "MarketRegime",
    "DEFAULT_REGIMES",
    "simulate_market",
]


def market_like_means(annual_sharpes, periods_per_year: int = 252, vol: float = 0.01) -> np.ndarray:
    """Per-period expected rewards implied by annual Sharpe ratios.

    With per-period volatility ``vol`` and ``P`` periods per year an annual
    Sharpe ratio ``S`` corresponds to a per-period mean ``S * vol / sqrt(P)``.
    For daily data (P = 252) and ``vol = 1%`` a Sharpe of 1 is a mean daily
    return of about 0.063% - *tiny* next to the 1% noise.
    """
    s = np.asarray(annual_sharpes, dtype=float)
    return s * vol / np.sqrt(periods_per_year)


def student_t_noise(rng: np.random.Generator, df: float, size) -> np.ndarray:
    """Student-t noise rescaled to unit variance (requires df > 2)."""
    if df <= 2:
        raise ValueError("df must exceed 2 for the variance to exist")
    return rng.standard_t(df, size=size) * np.sqrt((df - 2.0) / df)


class BanditEnv(ABC):
    n_arms: int

    @abstractmethod
    def means(self, t: int) -> np.ndarray:
        """True expected reward of each arm in round ``t``."""

    @abstractmethod
    def draw(self, t: int, rng: np.random.Generator) -> np.ndarray:
        """Realised reward of each arm in round ``t``."""

    def best(self, t: int) -> int:
        return int(np.argmax(self.means(t)))

    def gap(self, t: int) -> np.ndarray:
        m = self.means(t)
        return m.max() - m


class GaussianEnv(BanditEnv):
    """Stationary Gaussian arms: reward_k ~ N(mu_k, sigma_k^2)."""

    def __init__(self, means, sigma=1.0):
        self._means = np.asarray(means, dtype=float)
        self.n_arms = self._means.size
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (self.n_arms,)).copy()

    def means(self, t: int) -> np.ndarray:
        return self._means

    def draw(self, t: int, rng: np.random.Generator) -> np.ndarray:
        return self._means + self.sigma * rng.standard_normal(self.n_arms)


class CorrelatedGaussianEnv(BanditEnv):
    """Stationary arms whose rewards are drawn *jointly* from N(means, cov).

    Used to study what happens when two arms are (almost) the same bet: the
    independent-posterior policies see two chances of being best where there
    is really one.
    """

    def __init__(self, means, cov):
        self._means = np.asarray(means, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self.n_arms = self._means.size
        if self.cov.shape != (self.n_arms, self.n_arms):
            raise ValueError("cov must be K x K")
        self._chol = np.linalg.cholesky(self.cov)

    def means(self, t: int) -> np.ndarray:
        return self._means

    def draw(self, t: int, rng: np.random.Generator) -> np.ndarray:
        return self._means + self._chol @ rng.standard_normal(self.n_arms)


class StudentTEnv(BanditEnv):
    """Stationary arms with fat-tailed noise of unit-variance-scaled Student-t."""

    def __init__(self, means, sigma=1.0, df: float = 3.0):
        self._means = np.asarray(means, dtype=float)
        self.n_arms = self._means.size
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (self.n_arms,)).copy()
        self.df = float(df)

    def means(self, t: int) -> np.ndarray:
        return self._means

    def draw(self, t: int, rng: np.random.Generator) -> np.ndarray:
        return self._means + self.sigma * student_t_noise(rng, self.df, self.n_arms)


class RegimeSwitchingEnv(BanditEnv):
    """Piecewise-stationary arms.

    Parameters
    ----------
    regimes:
        Array of shape ``(n_regimes, n_arms)`` with the mean of each arm in
        each regime.  Regimes are visited in order and cycle.
    change_every:
        Rounds between regime changes (deterministic schedule), or ``None`` to
        use ``change_times``.
    change_times:
        Explicit list of rounds at which a new regime starts.
    sigma:
        Noise standard deviation.
    df:
        If given, noise is Student-t with this many degrees of freedom.
    """

    def __init__(
        self,
        regimes,
        change_every: int | None = 500,
        change_times: list[int] | None = None,
        sigma: float = 1.0,
        df: float | None = None,
    ):
        self.regimes = np.asarray(regimes, dtype=float)
        if self.regimes.ndim != 2:
            raise ValueError("regimes must be 2-D (n_regimes, n_arms)")
        self.n_regimes, self.n_arms = self.regimes.shape
        if change_times is None:
            if change_every is None or change_every < 1:
                raise ValueError("provide change_every or change_times")
            self.change_every = int(change_every)
            self.change_times = None
        else:
            self.change_every = None
            self.change_times = np.asarray(sorted(change_times), dtype=int)
        self.sigma = float(sigma)
        self.df = df

    def regime_at(self, t: int) -> int:
        if self.change_times is None:
            return (t // self.change_every) % self.n_regimes
        return int(np.searchsorted(self.change_times, t, side="right")) % self.n_regimes

    def means(self, t: int) -> np.ndarray:
        return self.regimes[self.regime_at(t)]

    def draw(self, t: int, rng: np.random.Generator) -> np.ndarray:
        if self.df is None:
            noise = rng.standard_normal(self.n_arms)
        else:
            noise = student_t_noise(rng, self.df, self.n_arms)
        return self.means(t) + self.sigma * noise

    def change_points(self, T: int) -> list[int]:
        """Rounds in [1, T) at which the regime changes."""
        if self.change_times is None:
            return list(range(self.change_every, T, self.change_every))
        return [int(c) for c in self.change_times if 0 < c < T]


# --------------------------------------------------------------------------- #
# A regime-switching multi-asset market simulator
# --------------------------------------------------------------------------- #
from dataclasses import dataclass  # noqa: E402

import pandas as pd  # noqa: E402


@dataclass(frozen=True)
class MarketRegime:
    """Parameters of one hidden market regime (all annualised except ``ar``).

    ``drift``: common expected return of every asset.  ``idio_drift``: size of
    a persistent asset-specific drift whose sign is redrawn for each asset
    every time the regime is entered (this is what makes trend following pay
    in "trend" regimes).  ``vol``: volatility of each asset.  ``corr``:
    pairwise correlation (a one-factor structure).  ``ar``: first-order
    autocorrelation of the idiosyncratic daily shock.  ``phi``: persistence of
    a mean-reverting idiosyncratic *level* (``0`` = none); with ``phi = 0.85``
    an asset that rose last week tends to give it back this week, which is
    what makes short-term reversal pay in "meanrev" regimes.
    ``mean_duration``: expected length of a visit in days.
    """

    name: str
    drift: float
    idio_drift: float
    vol: float
    corr: float
    ar: float
    mean_duration: float
    phi: float = 0.0


DEFAULT_REGIMES: tuple[MarketRegime, ...] = (
    MarketRegime("bull", drift=0.10, idio_drift=0.0, vol=0.15, corr=0.35, ar=0.0, mean_duration=500),
    MarketRegime("trend", drift=0.0, idio_drift=0.15, vol=0.20, corr=0.15, ar=0.0, mean_duration=400),
    MarketRegime("meanrev", drift=0.0, idio_drift=0.0, vol=0.18, corr=0.30, ar=0.0, mean_duration=400, phi=0.9),
    MarketRegime("crash", drift=-0.35, idio_drift=0.0, vol=0.35, corr=0.75, ar=0.0, mean_duration=120),
)

# where to go when a regime ends (rows: from, columns: to; diagonal unused)
_DEFAULT_TRANSITIONS = np.array(
    [
        [0.0, 0.4, 0.4, 0.2],
        [0.4, 0.0, 0.4, 0.2],
        [0.5, 0.4, 0.0, 0.1],
        [0.5, 0.3, 0.2, 0.0],
    ]
)


def simulate_market(
    n_assets: int = 20,
    n_days: int = 252 * 20,
    seed: int | None = 0,
    regimes: tuple[MarketRegime, ...] = DEFAULT_REGIMES,
    transitions: np.ndarray | None = None,
    df: float = 4.0,
    fixed_regime: str | None = None,
    start: str = "2000-01-03",
    initial_price: float = 100.0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate daily prices of ``n_assets`` assets under hidden market regimes.

    Each day the regime either persists (probability ``1 - 1/mean_duration``)
    or switches according to ``transitions``.  Daily returns are
    ``mu/252 + sigma/sqrt(252) * (sqrt(corr) * f + sqrt(1 - corr) * e_i)`` with
    a common factor ``f`` and idiosyncratic shocks ``e_i`` that are
    unit-variance Student-t with ``df`` degrees of freedom and, in regimes with
    ``ar != 0``, an AR(1) dependence on the previous day's idiosyncratic shock.
    In regimes with ``phi > 0`` the idiosyncratic shock is the increment of a
    mean-reverting AR(1) level, so recent idiosyncratic gains tend to reverse.
    ``fixed_regime`` pins the chain to one regime (used to check which arm
    each regime favours).

    Returns the price panel (business-day index) and the regime label series.
    """
    rng = np.random.default_rng(seed)
    R = len(regimes)
    names = [r.name for r in regimes]
    P = _DEFAULT_TRANSITIONS if transitions is None else np.asarray(transitions, dtype=float)
    if P.shape != (R, R):
        raise ValueError("transitions must be R x R")
    if fixed_regime is not None and fixed_regime not in names:
        raise ValueError(f"unknown regime {fixed_regime!r}")

    rets = np.empty((n_days, n_assets))
    labels = np.empty(n_days, dtype=object)
    state = names.index(fixed_regime) if fixed_regime else int(rng.integers(R))
    prev_idio = np.zeros(n_assets)
    level = np.zeros(n_assets)  # mean-reverting idiosyncratic level (in units of daily vol)
    idio_sign = np.zeros(n_assets)

    def enter(state_idx: int) -> None:
        nonlocal idio_sign
        reg = regimes[state_idx]
        idio_sign = rng.choice([-1.0, 1.0], size=n_assets) * reg.idio_drift if reg.idio_drift else np.zeros(n_assets)

    enter(state)
    for t in range(n_days):
        reg = regimes[state]
        if fixed_regime is None and rng.random() < 1.0 / reg.mean_duration:
            probs = P[state] / P[state].sum()
            state = int(rng.choice(R, p=probs))
            reg = regimes[state]
            enter(state)
        f = student_t_noise(rng, df, 1)[0]
        e = student_t_noise(rng, df, n_assets)
        if reg.ar != 0.0:
            e = reg.ar * prev_idio + np.sqrt(1.0 - reg.ar**2) * e
        prev_idio = e
        if reg.phi > 0.0:
            # idiosyncratic return = increment of an AR(1) level with unit-variance increments
            new_level = reg.phi * level + np.sqrt((1.0 + reg.phi) / 2.0) * e
            e = new_level - level
            level = new_level
        else:
            level = np.zeros(n_assets)
        shock = np.sqrt(reg.corr) * f + np.sqrt(1.0 - reg.corr) * e
        mu = (reg.drift + idio_sign) / 252.0
        rets[t] = mu + reg.vol / np.sqrt(252.0) * shock
        labels[t] = reg.name
    idx = pd.bdate_range(start, periods=n_days)
    prices = pd.DataFrame(initial_price * np.exp(np.cumsum(rets, axis=0)), index=idx,
                          columns=[f"A{i:02d}" for i in range(n_assets)])
    return prices, pd.Series(labels, index=idx, name="regime")
