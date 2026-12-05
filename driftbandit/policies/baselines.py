"""Simple reference policies used as baselines and sanity checks."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np

from ..allocation import mean_variance_weights
from ..posteriors import _SufficientStats
from .base import Policy, one_hot

__all__ = [
    "RandomPolicy",
    "FixedArm",
    "EqualWeight",
    "EpsilonGreedy",
    "FollowTheLeader",
    "Oracle",
    "PlugInMeanVariance",
]


class RandomPolicy(Policy):
    """Pull a uniformly random arm every round."""

    name = "Random"

    def select(self) -> int:
        return int(self.rng.integers(self.n_arms))

    def _observe(self, arm: int, reward: float) -> None:
        pass


class FixedArm(Policy):
    """Always pull the same arm (e.g. the best arm in hindsight)."""

    name = "Fixed"

    def __init__(self, n_arms: int, arm: int, name: str | None = None, seed: int | None = None):
        super().__init__(n_arms, seed=seed)
        if not 0 <= arm < n_arms:
            raise ValueError("arm out of range")
        self.arm = int(arm)
        if name:
            self.name = name

    def select(self) -> int:
        return self.arm

    def _observe(self, arm: int, reward: float) -> None:
        pass


class EqualWeight(Policy):
    """Spread capital evenly; ``select`` cycles through the arms."""

    name = "Equal weight"

    def select(self) -> int:
        return int(self.t % self.n_arms)

    def weights(self) -> np.ndarray:
        return np.full(self.n_arms, 1.0 / self.n_arms)

    def _observe(self, arm: int, reward: float) -> None:
        pass


class EpsilonGreedy(Policy):
    """With probability ``epsilon`` explore (random arm), otherwise exploit the
    arm with the highest (optionally discounted / windowed) sample mean."""

    name = "eps-greedy"

    def __init__(
        self,
        n_arms: int,
        epsilon: float = 0.1,
        discount: float = 1.0,
        window: int | None = None,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.epsilon = float(epsilon)
        self.stats = [_SufficientStats(discount=discount, window=window) for _ in range(n_arms)]
        self.name = f"eps-greedy({epsilon})"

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

    def select(self) -> int:
        counts = np.array([s.n for s in self.stats])
        untried = np.flatnonzero(counts <= 0)
        if untried.size:
            return int(self.rng.choice(untried))
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        means = np.array([s.mean for s in self.stats])
        best = np.flatnonzero(means == means.max())
        return int(self.rng.choice(best))

    def snapshot(self) -> dict[str, Any]:
        means = np.array([s.mean for s in self.stats])
        return {"t": self.t, "mean": means, "lower": means, "upper": means,
                "n_eff": np.array([s.n for s in self.stats])}


class FollowTheLeader(Policy):
    """Pick the arm with the best trailing performance - the heuristic most
    practitioners actually use ("allocate to what worked recently").

    ``criterion`` is ``"mean"`` (trailing average reward) or ``"sharpe"``
    (trailing mean / trailing standard deviation).  Rewards are remembered for
    the last ``window`` rounds (``None`` = all history).
    """

    name = "Follow-the-leader"

    def __init__(
        self,
        n_arms: int,
        window: int | None = 52,
        criterion: str = "sharpe",
        min_obs: int = 4,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        if criterion not in ("mean", "sharpe"):
            raise ValueError("criterion must be 'mean' or 'sharpe'")
        self.criterion = criterion
        self.min_obs = int(min_obs)
        self.stats = [_SufficientStats(discount=1.0, window=window) for _ in range(n_arms)]
        self.name = f"FTL({window},{criterion})"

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

    def scores(self) -> np.ndarray:
        out = np.full(self.n_arms, -np.inf)
        for k, s in enumerate(self.stats):
            if s.n < self.min_obs:
                continue
            if self.criterion == "mean":
                out[k] = s.mean
            else:
                var = s.sum_sq_dev / max(s.n - 1.0, 1.0)
                if var > 0:
                    out[k] = s.mean / np.sqrt(var)
                else:  # a constant reward stream: infinitely good, bad or (if zero) neutral
                    out[k] = 0.0 if s.mean == 0 else np.sign(s.mean) * np.inf
        return out

    def select(self) -> int:
        sc = np.nan_to_num(self.scores(), nan=-np.inf)
        if not np.isfinite(sc).any() and not (sc == np.inf).any():
            return int(self.rng.integers(self.n_arms))
        best = np.flatnonzero(sc == sc.max())
        if best.size == 0:
            return int(self.rng.integers(self.n_arms))
        return int(self.rng.choice(best))

    def weights(self) -> np.ndarray:
        sc = self.scores()
        if not np.isfinite(sc).any():
            return np.full(self.n_arms, 1.0 / self.n_arms)
        return one_hot(self.select(), self.n_arms)

    def snapshot(self) -> dict[str, Any]:
        means = np.array([s.mean for s in self.stats])
        return {"t": self.t, "mean": means, "lower": means, "upper": means,
                "n_eff": np.array([s.n for s in self.stats])}


class Oracle(Policy):
    """Cheating baseline for simulations: knows the true expected rewards.

    ``true_means`` is a callable ``t -> array of shape (n_arms,)`` giving the
    expected reward of each arm in round ``t`` (0-based).
    """

    name = "Oracle"

    def __init__(self, n_arms: int, true_means: Callable[[int], np.ndarray], seed: int | None = None):
        super().__init__(n_arms, seed=seed)
        self.true_means = true_means

    def select(self) -> int:
        return int(np.argmax(self.true_means(self.t)))

    def _observe(self, arm: int, reward: float) -> None:
        pass


class PlugInMeanVariance(Policy):
    """The classical allocator: sample mean and covariance of the last
    ``window`` reward vectors plugged into a long-only mean-variance
    optimisation (Markowitz, 1952).  Needs full-information feedback.

    It is the natural frequentist counterpart of the Bayesian policies: same
    optimisation, but moments estimated by plug-in with no shrinkage and no
    account of estimation error - which is exactly why it is known to be
    unstable (Michaud, 1989; DeMiguel, Garlappi & Uppal, 2009).
    """

    name = "Plug-in MV"

    def __init__(self, n_arms: int, window: int = 104, risk_aversion: float = 1.0, min_obs: int | None = None,
                 seed: int | None = None):
        super().__init__(n_arms, seed=seed)
        self.window = int(window)
        self.risk_aversion = float(risk_aversion)
        self.min_obs = int(min_obs) if min_obs is not None else max(n_arms + 2, 12)
        self._buf: deque = deque(maxlen=self.window)
        self._pending: np.ndarray | None = None
        self.name = f"Plug-in MV({window}w)"

    def _begin_round(self) -> None:
        super()._begin_round()
        self._pending = np.full(self.n_arms, np.nan)

    def _observe(self, arm: int, reward: float) -> None:
        self._pending[arm] = reward
        if not np.isnan(self._pending).any():
            self._buf.append(self._pending.copy())
            self._pending = np.full(self.n_arms, np.nan)

    def reset(self) -> None:
        super().reset()
        self._buf.clear()

    def weights(self) -> np.ndarray:
        if len(self._buf) < self.min_obs:
            return np.full(self.n_arms, 1.0 / self.n_arms)
        X = np.vstack(self._buf)
        mu = X.mean(axis=0)
        sigma = np.cov(X, rowvar=False, ddof=1)
        sigma = 0.5 * (sigma + sigma.T) + 1e-12 * np.eye(self.n_arms)
        return mean_variance_weights(mu, sigma, self.risk_aversion)

    def select(self) -> int:
        return int(np.argmax(self.weights()))

    def snapshot(self) -> dict[str, Any]:
        if len(self._buf) == 0:
            z = np.zeros(self.n_arms)
            return {"t": self.t, "mean": z, "lower": z, "upper": z, "n_eff": z}
        X = np.vstack(self._buf)
        m = X.mean(axis=0)
        return {"t": self.t, "mean": m, "lower": m, "upper": m, "n_eff": np.full(self.n_arms, float(len(self._buf)))}
