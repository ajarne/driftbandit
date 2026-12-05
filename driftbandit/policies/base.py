"""Common interface for every bandit policy.

A *round* is one decision period (a day, a week ... whatever the caller
decides).  In each round the caller asks the policy what to do, acts, observes
rewards, and then tells the policy about them.  Policies support three
feedback modes, all of which count as **one** round:

``update(arm, reward)``
    Classic bandit feedback: only the pulled arm is observed.
``update_many(arms, rewards)``
    Several arms observed (e.g. every arm that received capital).
``update_all(rewards)``
    Full-information feedback: every arm's reward is observed.  This is the
    natural mode for *paper* strategies, whose returns can be computed whether
    or not we invested in them.

Two ways of acting are supported:

``select()``
    Return the index of a single arm to pull.
``weights()``
    Return a probability vector over arms - the fraction of capital to give
    each one.  For Thompson-sampling policies this is *probability matching*:
    the posterior probability that each arm is the best one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np

__all__ = ["Policy", "one_hot"]


def one_hot(index: int, n: int) -> np.ndarray:
    w = np.zeros(n)
    w[index] = 1.0
    return w


class Policy(ABC):
    """Abstract base class for bandit policies."""

    #: short human-readable name used in tables and legends
    name: str = "policy"

    def __init__(self, n_arms: int, seed: int | None = None):
        if n_arms < 1:
            raise ValueError("n_arms must be >= 1")
        self.n_arms = int(n_arms)
        self.rng = np.random.default_rng(seed)
        self.t = 0  # number of completed rounds

    # ---- acting ------------------------------------------------------------ #
    @abstractmethod
    def select(self) -> int:
        """Index of the arm to pull in the coming round."""

    def weights(self) -> np.ndarray:
        """Allocation over arms for the coming round (defaults to one-hot of
        :meth:`select`)."""
        return one_hot(self.select(), self.n_arms)

    # ---- learning ---------------------------------------------------------- #
    def _begin_round(self) -> None:
        """Hook called exactly once per round before observations are added."""
        self.t += 1

    @abstractmethod
    def _observe(self, arm: int, reward: float) -> None:
        """Incorporate a single observation (no round bookkeeping)."""

    def update(self, arm: int, reward: float) -> None:
        self._begin_round()
        self._observe(int(arm), float(reward))

    def update_many(self, arms: Sequence[int], rewards: Sequence[float]) -> None:
        if len(arms) != len(rewards):
            raise ValueError("arms and rewards must have the same length")
        self._begin_round()
        for a, r in zip(arms, rewards):
            self._observe(int(a), float(r))

    def update_all(self, rewards: Sequence[float]) -> None:
        rewards = np.asarray(rewards, dtype=float)
        if rewards.shape != (self.n_arms,):
            raise ValueError(f"expected {self.n_arms} rewards, got shape {rewards.shape}")
        self._begin_round()
        for a in range(self.n_arms):
            self._observe(a, float(rewards[a]))

    # ---- introspection ----------------------------------------------------- #
    def reset(self) -> None:
        self.t = 0

    def snapshot(self) -> dict[str, Any]:
        """A picture of the policy's beliefs, for plotting.  Policies that keep
        posteriors return at least ``mean``, ``lower`` and ``upper`` arrays."""
        return {}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.__class__.__name__}(name={self.name!r}, n_arms={self.n_arms})"
