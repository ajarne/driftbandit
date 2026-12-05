"""Thompson sampling policies.

Thompson sampling (Thompson, 1933) is the simplest Bayesian bandit algorithm:

1. keep a posterior distribution over each arm's expected reward;
2. draw **one** sample from every posterior;
3. pull the arm whose sample is largest;
4. observe the reward and update that arm's posterior.

Arms whose posterior is wide (uncertain) sometimes produce large samples and
get explored; arms whose posterior is narrow and low get ignored.  Exploration
therefore fades exactly as fast as uncertainty does - no tuning knob needed.

Three variants are provided, differing only in the posterior they keep:

* :class:`BetaBernoulliThompson` - rewards are 0/1 (the textbook example).
* :class:`GaussianThompson` - Gaussian rewards with *known* noise level.
* :class:`NIGThompson` - Gaussian rewards with unknown mean and variance, with
  optional forgetting (``discount`` / ``window``), robustness to fat tails
  (``robust_df``) and risk-adjusted utilities.  This is the policy used for
  the strategy-allocation backtests.
* :class:`NIWThompson` - one *joint* Normal-Inverse-Wishart posterior over the
  vector of arm means and their covariance.  Thompson samples are drawn
  jointly, so two arms that make the same bet are not counted as two
  independent chances of being best.  It also offers a posterior-predictive
  mean-variance allocation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..allocation import mean_variance_weights, mix_with_uniform, probability_matching, utility
from ..posteriors import (
    BetaPosterior,
    GaussianKnownVariance,
    NIGPrior,
    NIWPrior,
    NormalInverseGamma,
    NormalInverseWishart,
)
from .base import Policy

__all__ = ["BetaBernoulliThompson", "GaussianThompson", "NIGThompson", "NIWThompson"]


class _PosteriorPolicy(Policy):
    """Shared plumbing for policies that keep one posterior per arm."""

    def __init__(
        self,
        n_arms: int,
        posteriors: list,
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        if len(posteriors) != n_arms:
            raise ValueError("need exactly one posterior per arm")
        self.posteriors = posteriors
        self.n_samples = int(n_samples)
        self.floor = float(floor)

    # -- learning ------------------------------------------------------------ #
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

    # -- acting -------------------------------------------------------------- #
    def _sample_scores(self, size: int) -> np.ndarray:
        """Return an array of shape (size, n_arms) of posterior utility draws."""
        raise NotImplementedError

    def select(self) -> int:
        scores = self._sample_scores(1)[0]
        return int(np.argmax(scores))

    def weights(self) -> np.ndarray:
        scores = self._sample_scores(self.n_samples)
        w = probability_matching(scores, rng=self.rng)
        if self.floor > 0:
            w = mix_with_uniform(w, self.floor)
        return w

    def best_arm_probabilities(self) -> np.ndarray:
        """Posterior probability that each arm is the best (no floor applied)."""
        return probability_matching(self._sample_scores(self.n_samples), rng=self.rng)

    # -- introspection ------------------------------------------------------- #
    def snapshot(self, level: float = 0.9) -> dict[str, Any]:
        means = np.array([p.mean for p in self.posteriors])
        ci = np.array([p.credible_interval(level) for p in self.posteriors])
        return {
            "t": self.t,
            "mean": means,
            "lower": ci[:, 0],
            "upper": ci[:, 1],
            "n_eff": np.array([p.n_eff for p in self.posteriors]),
        }


class BetaBernoulliThompson(_PosteriorPolicy):
    """Thompson sampling for 0/1 rewards with Beta(a, b) priors."""

    name = "TS-Beta"

    def __init__(
        self,
        n_arms: int,
        a: float = 1.0,
        b: float = 1.0,
        discount: float = 1.0,
        window: int | None = None,
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        posteriors = [BetaPosterior(a, b, discount=discount, window=window) for _ in range(n_arms)]
        super().__init__(n_arms, posteriors, n_samples=n_samples, floor=floor, seed=seed)

    def _sample_scores(self, size: int) -> np.ndarray:
        return np.column_stack([p.sample(self.rng, size=size) for p in self.posteriors])


class GaussianThompson(_PosteriorPolicy):
    """Thompson sampling for Gaussian rewards with known noise ``sigma``."""

    name = "TS-Gauss"

    def __init__(
        self,
        n_arms: int,
        sigma: float,
        prior_mean: float = 0.0,
        prior_sd: float = 1.0,
        discount: float = 1.0,
        window: int | None = None,
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        posteriors = [
            GaussianKnownVariance(sigma, prior_mean, prior_sd, discount=discount, window=window)
            for _ in range(n_arms)
        ]
        super().__init__(n_arms, posteriors, n_samples=n_samples, floor=floor, seed=seed)

    def _sample_scores(self, size: int) -> np.ndarray:
        return np.column_stack([p.sample(self.rng, size=size) for p in self.posteriors])


class NIGThompson(_PosteriorPolicy):
    """Thompson sampling with Normal-Inverse-Gamma posteriors.

    Parameters
    ----------
    prior:
        :class:`~driftbandit.posteriors.NIGPrior` shared by all arms.  Use
        ``NIGPrior.from_scale(sigma)`` with ``sigma`` = a rough guess of the
        reward standard deviation.
    discount:
        Forgetting factor gamma in (0, 1].  The effective memory is about
        ``1 / (1 - gamma)`` rounds.
    window:
        Sliding window length in rounds (alternative to discounting).
    robust_df:
        Degrees of freedom of a Student-t likelihood approximation; ``None``
        keeps the plain Gaussian update.
    utility:
        ``"mean"``, ``"mean_variance"`` or ``"sharpe"`` - what the sampled
        (mu, sigma2) pairs are scored with before taking the argmax.
    risk_aversion:
        The lambda in ``mu - lambda * sigma2`` (only for ``"mean_variance"``).
    n_samples:
        Monte-Carlo draws used by :meth:`weights` (probability matching).
    floor:
        Minimum weight per arm in :meth:`weights` (exploration capital).
    """

    name = "TS-NIG"

    def __init__(
        self,
        n_arms: int,
        prior: NIGPrior | None = None,
        discount: float = 1.0,
        window: int | None = None,
        robust_df: float | None = None,
        utility: str = "mean",
        risk_aversion: float = 0.0,
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        posteriors = [
            NormalInverseGamma(prior, discount=discount, window=window, robust_df=robust_df)
            for _ in range(n_arms)
        ]
        super().__init__(n_arms, posteriors, n_samples=n_samples, floor=floor, seed=seed)
        self.utility_kind = utility
        self.risk_aversion = float(risk_aversion)
        # validate early
        utility_fn_check = utility_fn(self.utility_kind)
        del utility_fn_check

    def _sample_scores(self, size: int) -> np.ndarray:
        mus = np.empty((size, self.n_arms))
        sig2 = np.empty((size, self.n_arms))
        for k, p in enumerate(self.posteriors):
            mu_k, s2_k = p.sample(self.rng, size=size)
            mus[:, k] = mu_k
            sig2[:, k] = s2_k
        return utility(mus, sig2, kind=self.utility_kind, risk_aversion=self.risk_aversion)

    def snapshot(self, level: float = 0.9) -> dict[str, Any]:
        snap = super().snapshot(level)
        snap["sigma"] = np.array([np.sqrt(p.mean_variance) for p in self.posteriors])
        snap["params"] = np.array([p.params for p in self.posteriors])  # (K, 4): m, kappa, alpha, beta
        return snap


def utility_fn(kind: str):
    """Validate a utility name (raises ValueError for unknown kinds)."""
    utility(np.zeros(1), np.ones(1), kind=kind)
    return kind


class NIWThompson(Policy):
    """Thompson sampling with a joint Normal-Inverse-Wishart posterior.

    Parameters
    ----------
    prior:
        :class:`~driftbandit.posteriors.NIWPrior`; use ``NIWPrior.from_scale``.
    discount, window, robust_df:
        Forgetting and robust-update options, as for :class:`NIGThompson`
        (the robust weight uses the Mahalanobis distance of the whole vector).
    utility, risk_aversion:
        Scoring of each joint draw: ``"mean"`` (mu_k), ``"mean_variance"``
        (mu_k - lambda Sigma_kk) or ``"sharpe"`` (mu_k / sqrt(Sigma_kk)).
    allocation:
        ``"probability_matching"`` (default): the share of joint draws in which
        each arm has the best utility.  ``"mean_variance"``: the long-only
        mean-variance portfolio of the posterior-*predictive* moments
        (parameter uncertainty inflates the covariance by ``1 + 1/kappa``), the
        Bayesian counterpart of the classical plug-in allocator.
    n_samples, floor:
        Monte-Carlo draws for probability matching; minimum weight per arm.

    This policy needs the full reward vector each round (``update_all``);
    arms observed individually are not supported because the joint posterior
    is updated with whole vectors.
    """

    name = "TS-NIW"

    def __init__(
        self,
        n_arms: int,
        prior: NIWPrior | None = None,
        discount: float = 1.0,
        window: int | None = None,
        robust_df: float | None = None,
        utility: str = "mean",
        risk_aversion: float = 0.0,
        allocation: str = "probability_matching",
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        prior = prior if prior is not None else NIWPrior.from_scale(n_arms, 1.0)
        if prior.dim != n_arms:
            raise ValueError("prior dimension must equal n_arms")
        if allocation not in ("probability_matching", "mean_variance"):
            raise ValueError("allocation must be 'probability_matching' or 'mean_variance'")
        self.posterior = NormalInverseWishart(prior, discount=discount, window=window, robust_df=robust_df)
        self.utility_kind = utility_fn(utility)
        self.risk_aversion = float(risk_aversion)
        self.allocation = allocation
        self.n_samples = int(n_samples)
        self.floor = float(floor)
        self._pending: np.ndarray | None = None

    # -- learning: whole vectors only -------------------------------------------- #
    def _begin_round(self) -> None:
        super()._begin_round()
        self.posterior.begin_round()
        self._pending = np.full(self.n_arms, np.nan)

    def _observe(self, arm: int, reward: float) -> None:
        self._pending[arm] = reward
        if not np.isnan(self._pending).any():
            self.posterior.observe(self._pending)
            self._pending = np.full(self.n_arms, np.nan)

    def update(self, arm: int, reward: float) -> None:  # pragma: no cover - guarded
        raise NotImplementedError("NIWThompson needs the whole reward vector: use update_all")

    def update_many(self, arms, rewards) -> None:  # pragma: no cover - guarded
        if len(arms) != self.n_arms:
            raise NotImplementedError("NIWThompson needs the whole reward vector: use update_all")
        super().update_many(arms, rewards)

    def reset(self) -> None:
        super().reset()
        self.posterior.reset()

    # -- acting ------------------------------------------------------------------ #
    def _sample_scores(self, size: int) -> np.ndarray:
        mu, sigma = self.posterior.sample(self.rng, size=size)
        var = np.einsum("skk->sk", sigma)
        return utility(mu, var, kind=self.utility_kind, risk_aversion=self.risk_aversion)

    def select(self) -> int:
        return int(np.argmax(self._sample_scores(1)[0]))

    def weights(self) -> np.ndarray:
        if self.allocation == "mean_variance":
            lam = self.risk_aversion if self.risk_aversion > 0 else 1.0
            w = mean_variance_weights(self.posterior.mean, self.posterior.predictive_covariance, lam)
        else:
            w = probability_matching(self._sample_scores(self.n_samples), rng=self.rng)
        if self.floor > 0:
            w = mix_with_uniform(w, self.floor)
        return w

    def snapshot(self, level: float = 0.9) -> dict[str, Any]:
        ci = self.posterior.credible_interval(level)
        return {
            "t": self.t,
            "mean": self.posterior.mean,
            "lower": ci[:, 0],
            "upper": ci[:, 1],
            "n_eff": np.full(self.n_arms, self.posterior.n_eff),
            "sigma": np.sqrt(np.diag(self.posterior.mean_covariance)),
            "correlation": _to_correlation(self.posterior.mean_covariance),
        }


def _to_correlation(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(d, d)
    return np.nan_to_num(corr)
