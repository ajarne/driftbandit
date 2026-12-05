"""Online-learning baselines from the "prediction with expert advice" and
adversarial-bandit literature.

* :class:`Hedge` (Freund & Schapire, 1997; also "exponential weights" or the
  multiplicative-weights portfolio): with full information, give each arm a
  weight proportional to ``exp(eta * cumulative reward)``.  Optionally the
  cumulative rewards are discounted so the algorithm can track a changing
  leader (a cheap stand-in for the fixed-share variant).
* :class:`Exp3` (Auer, Cesa-Bianchi, Freund & Schapire, 2002): the bandit
  version, with importance-weighted reward estimates and ``gamma``
  exploration.  Rewards are mapped to [0, 1] with ``scale`` before use, as
  the algorithm assumes bounded rewards.

Neither keeps a posterior; they are included as the classical non-Bayesian
comparators for the thesis.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Policy

__all__ = ["Hedge", "Exp3"]


class Hedge(Policy):
    """Exponential weights over cumulative (optionally discounted) rewards.

    Parameters
    ----------
    learning_rate:
        ``eta`` in ``w_k ~ exp(eta * G_k)``.  Rewards are divided by
        ``scale`` first, so ``eta`` is in units of "reward standard deviations".
        The textbook choice for a horizon ``T`` is ``sqrt(8 ln K / T)``.
    scale:
        Typical reward size (e.g. the period volatility of the arms).
    discount:
        Forgetting factor applied to the cumulative rewards each round.
    """

    name = "Hedge"

    def __init__(self, n_arms: int, learning_rate: float = 0.1, scale: float = 1.0, discount: float = 1.0,
                 seed: int | None = None):
        super().__init__(n_arms, seed=seed)
        if learning_rate <= 0 or scale <= 0 or not 0 < discount <= 1:
            raise ValueError("learning_rate and scale must be positive, discount in (0, 1]")
        self.eta = float(learning_rate)
        self.scale = float(scale)
        self.discount = float(discount)
        self.G = np.zeros(n_arms)
        self.name = f"Hedge(eta={learning_rate}{', g=' + str(discount) if discount < 1 else ''})"

    def _begin_round(self) -> None:
        super()._begin_round()
        if self.discount < 1.0:
            self.G *= self.discount

    def _observe(self, arm: int, reward: float) -> None:
        self.G[arm] += reward / self.scale

    def reset(self) -> None:
        super().reset()
        self.G = np.zeros(self.n_arms)

    def weights(self) -> np.ndarray:
        z = self.eta * (self.G - self.G.max())
        w = np.exp(z)
        return w / w.sum()

    def select(self) -> int:
        return int(self.rng.choice(self.n_arms, p=self.weights()))

    def snapshot(self) -> dict[str, Any]:
        w = self.weights()
        return {"t": self.t, "mean": self.G.copy(), "lower": self.G.copy(), "upper": self.G.copy(),
                "n_eff": np.full(self.n_arms, float(self.t)), "weights": w}


class Exp3(Policy):
    """EXP3 for bandit feedback with bounded rewards.

    Rewards are mapped to [0, 1] by ``clip(r / (2 * scale) + 0.5, 0, 1)``:
    a reward of ``+scale`` is 1, ``-scale`` is 0.  ``gamma`` is the
    exploration rate (uniform mixing); the textbook value for a horizon ``T``
    is ``min(1, sqrt(K ln K / ((e - 1) T)))``.
    """

    name = "EXP3"

    def __init__(self, n_arms: int, gamma: float = 0.1, scale: float = 1.0, seed: int | None = None):
        super().__init__(n_arms, seed=seed)
        if not 0 < gamma <= 1 or scale <= 0:
            raise ValueError("gamma must be in (0, 1] and scale positive")
        self.gamma = float(gamma)
        self.scale = float(scale)
        self.logw = np.zeros(n_arms)
        self._last_probs = np.full(n_arms, 1.0 / n_arms)
        self.name = f"EXP3(gamma={gamma})"

    def reset(self) -> None:
        super().reset()
        self.logw = np.zeros(self.n_arms)
        self._last_probs = np.full(self.n_arms, 1.0 / self.n_arms)

    def probabilities(self) -> np.ndarray:
        w = np.exp(self.logw - self.logw.max())
        p = (1.0 - self.gamma) * w / w.sum() + self.gamma / self.n_arms
        self._last_probs = p
        return p

    def weights(self) -> np.ndarray:
        return self.probabilities()

    def select(self) -> int:
        return int(self.rng.choice(self.n_arms, p=self.probabilities()))

    def _observe(self, arm: int, reward: float) -> None:
        x = float(np.clip(reward / (2.0 * self.scale) + 0.5, 0.0, 1.0))
        xhat = x / self._last_probs[arm]  # importance-weighted estimate
        self.logw[arm] += self.gamma * xhat / self.n_arms
        self.logw -= self.logw.max()  # keep the exponent bounded

    def snapshot(self) -> dict[str, Any]:
        p = self.probabilities()
        return {"t": self.t, "mean": self.logw.copy(), "lower": self.logw.copy(), "upper": self.logw.copy(),
                "n_eff": np.full(self.n_arms, float(self.t)), "weights": p}
