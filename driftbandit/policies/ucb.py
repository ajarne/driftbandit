"""Upper-confidence-bound policies (frequentist and Bayesian).

UCB algorithms are *optimistic*: each arm gets an index equal to its
estimated mean plus a bonus that shrinks with the number of times it has been
played, and the arm with the largest index is pulled.  Arms that have rarely
been tried keep a large bonus, which is how exploration happens.

* :class:`UCB1` - Auer, Cesa-Bianchi & Fischer (2002).
* :class:`DiscountedUCB` and :class:`SlidingWindowUCB` - Garivier & Moulines
  (2011); the same idea with forgetting, for non-stationary rewards.
* :class:`BayesUCB` - Kaufmann, Cappe & Garivier (2012); the index is a high
  quantile of the Bayesian posterior instead of a Hoeffding-style bonus.  It
  reuses the Normal-Inverse-Gamma posterior, so it inherits discounting,
  sliding windows and robust updates.

Rewards are not assumed to live in [0, 1]: the ``scale`` parameter multiplies
the exploration bonus and should be set to roughly the reward standard
deviation (or range).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..posteriors import NIGPrior, NormalInverseGamma, _SufficientStats
from .base import Policy

__all__ = ["UCB1", "DiscountedUCB", "SlidingWindowUCB", "BayesUCB"]


class _IndexPolicy(Policy):
    """Policies that pull ``argmax`` of a deterministic index, trying every
    arm once first."""

    def __init__(
        self,
        n_arms: int,
        discount: float = 1.0,
        window: int | None = None,
        xi: float = 2.0,
        scale: float = 1.0,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        self.xi = float(xi)
        self.scale = float(scale)
        self.stats = [_SufficientStats(discount=discount, window=window) for _ in range(n_arms)]

    def _begin_round(self) -> None:
        super()._begin_round()
        for s in self.stats:
            s.begin_round()

    def _observe(self, arm: int, reward: float) -> None:
        self.stats[arm].observe(reward)

    def reset(self) -> None:
        super().reset()
        for s in self.stats:
            s.reset()

    def indices(self) -> np.ndarray:
        counts = np.array([s.n for s in self.stats])
        means = np.array([s.mean for s in self.stats])
        total = counts.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = self.scale * np.sqrt(self.xi * math.log(max(total, 1.0)) / counts)
        bonus[counts <= 0] = np.inf  # untried arms first
        return means + bonus

    def select(self) -> int:
        idx = np.nan_to_num(self.indices(), nan=-np.inf)
        best = np.flatnonzero(idx == idx.max())
        if best.size == 0:
            return int(self.rng.integers(self.n_arms))
        return int(self.rng.choice(best))  # random tie-breaking

    def snapshot(self) -> dict[str, Any]:
        means = np.array([s.mean for s in self.stats])
        idx = self.indices()
        return {"t": self.t, "mean": means, "lower": means, "upper": idx,
                "n_eff": np.array([s.n for s in self.stats])}


class UCB1(_IndexPolicy):
    """Classic UCB1: index = mean + scale * sqrt(xi * ln(t) / n_k)."""

    name = "UCB1"

    def __init__(self, n_arms: int, xi: float = 2.0, scale: float = 1.0, seed: int | None = None):
        super().__init__(n_arms, discount=1.0, window=None, xi=xi, scale=scale, seed=seed)


class DiscountedUCB(_IndexPolicy):
    """UCB with exponentially discounted counts and means (D-UCB)."""

    name = "D-UCB"

    def __init__(
        self, n_arms: int, discount: float = 0.99, xi: float = 2.0, scale: float = 1.0, seed: int | None = None
    ):
        super().__init__(n_arms, discount=discount, window=None, xi=xi, scale=scale, seed=seed)
        self.name = f"D-UCB({discount})"


class SlidingWindowUCB(_IndexPolicy):
    """UCB computed on the last ``window`` rounds only (SW-UCB)."""

    name = "SW-UCB"

    def __init__(self, n_arms: int, window: int = 100, xi: float = 2.0, scale: float = 1.0, seed: int | None = None):
        super().__init__(n_arms, discount=1.0, window=window, xi=xi, scale=scale, seed=seed)
        self.name = f"SW-UCB({window})"


class BayesUCB(Policy):
    """Bayes-UCB with Normal-Inverse-Gamma posteriors.

    The index of arm k at round t is the ``1 - 1/(t+2)`` quantile of the
    marginal posterior of its mean (a Student-t distribution).  (The ``+2``
    keeps the quantile strictly inside (0, 1) in the very first round, where
    the textbook ``1 - 1/t`` is undefined.)
    """

    name = "Bayes-UCB"

    def __init__(
        self,
        n_arms: int,
        prior: NIGPrior | None = None,
        discount: float = 1.0,
        window: int | None = None,
        robust_df: float | None = None,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        self.posteriors = [
            NormalInverseGamma(prior, discount=discount, window=window, robust_df=robust_df)
            for _ in range(n_arms)
        ]

    def _begin_round(self) -> None:
        super()._begin_round()
        for p in self.posteriors:
            p.begin_round()

    def _observe(self, arm: int, reward: float) -> None:
        self.posteriors[arm].observe(reward)

    def reset(self) -> None:
        super().reset()
        for p in self.posteriors:
            p.reset()

    def indices(self) -> np.ndarray:
        q = 1.0 - 1.0 / (self.t + 2.0)
        return np.array([p.mu_quantile(q) for p in self.posteriors])

    def select(self) -> int:
        idx = np.nan_to_num(self.indices(), nan=-np.inf)
        best = np.flatnonzero(idx == idx.max())
        if best.size == 0:  # all indices non-finite: nothing to go on, pick at random
            return int(self.rng.integers(self.n_arms))
        return int(self.rng.choice(best))

    def snapshot(self, level: float = 0.9) -> dict[str, Any]:
        means = np.array([p.mean for p in self.posteriors])
        ci = np.array([p.credible_interval(level) for p in self.posteriors])
        return {"t": self.t, "mean": means, "lower": ci[:, 0], "upper": ci[:, 1],
                "n_eff": np.array([p.n_eff for p in self.posteriors])}
