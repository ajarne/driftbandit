"""Thompson sampling with Bayesian online change-point detection (BOCPD).

Discounting and sliding windows forget the past at a *constant* rate.  A
change-point model forgets *when the data say a change happened*: it keeps a
posterior over the "run length" r_t = number of observations since the last
regime change, and the reward model is re-estimated from scratch after a
suspected change.

Adams & MacKay (2007) give the recursion.  With a constant hazard H (the
prior probability that any given round starts a new regime) and ``pi_t^(r)``
the predictive probability of the new observation under run length r:

    P(r_t = r + 1, x_1:t) = P(r_{t-1} = r, x_1:t-1) * pi_t^(r) * (1 - H)   # growth
    P(r_t = 0,     x_1:t) = sum_r P(r_{t-1} = r, x_1:t-1) * pi_t^(r) * H   # change-point

Because the Normal-Inverse-Gamma model is conjugate, the predictive under
each run length is a Student-t whose parameters come from the sufficient
statistics of the last r observations, and everything stays O(R) per update.

To act, Thompson sampling draws a run length from its posterior and then a
(mu, sigma^2) pair from the matching NIG posterior - a sample from the full
change-point mixture.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import gammaln, logsumexp

from ..allocation import mix_with_uniform, probability_matching, utility
from ..posteriors import NIGPrior
from .base import Policy

__all__ = ["BOCPDThompson", "RunLengthNIG"]


class RunLengthNIG:
    """Run-length posterior with NIG sufficient statistics for one arm."""

    def __init__(self, prior: NIGPrior, hazard: float, max_run_length: int):
        if not 0.0 < hazard < 1.0:
            raise ValueError("hazard must be in (0, 1)")
        if max_run_length < 2:
            raise ValueError("max_run_length must be >= 2")
        self.prior = prior
        self.hazard = float(hazard)
        self.R = int(max_run_length)
        self.reset()

    def reset(self) -> None:
        R = self.R
        self.logp = np.full(R + 1, -np.inf)
        self.logp[0] = 0.0  # we start right after a change-point
        self.n = np.zeros(R + 1)
        self.s1 = np.zeros(R + 1)
        self.s2 = np.zeros(R + 1)
        self.t = 0
        self.history_cp: list[float] = []  # P(r_t = 0) after each observation

    # -- NIG parameters for every run length ---------------------------------- #
    def params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.prior
        n = self.n
        with np.errstate(divide="ignore", invalid="ignore"):
            xbar = np.where(n > 0, self.s1 / np.where(n > 0, n, 1.0), 0.0)
            S = np.where(n > 0, self.s2 - self.s1 * xbar, 0.0)
        S = np.maximum(S, 0.0)
        kappa = p.kappa + n
        m = (p.kappa * p.mean + n * xbar) / kappa
        alpha = p.alpha + 0.5 * n
        beta = p.beta + 0.5 * S + 0.5 * p.kappa * n * (xbar - p.mean) ** 2 / kappa
        return m, kappa, alpha, beta

    def _log_predictive(self, x: float) -> np.ndarray:
        """log Student-t predictive density of ``x`` under each run length."""
        m, kappa, alpha, beta = self.params()
        nu = 2.0 * alpha
        scale2 = beta * (kappa + 1.0) / (alpha * kappa)
        z2 = (x - m) ** 2 / scale2
        return (
            gammaln((nu + 1.0) / 2.0)
            - gammaln(nu / 2.0)
            - 0.5 * np.log(nu * math.pi * scale2)
            - (nu + 1.0) / 2.0 * np.log1p(z2 / nu)
        )

    # -- the BOCPD step --------------------------------------------------------- #
    def observe(self, x: float) -> None:
        x = float(x)
        R = self.R
        log_pred = self._log_predictive(x)
        joint = self.logp + log_pred  # log P(r_{t-1}, x_1:t)
        new_logp = np.full(R + 1, -np.inf)
        # growth: r -> r + 1 (the last bin absorbs everything beyond R)
        growth = joint + math.log1p(-self.hazard)
        new_logp[1:R] = growth[0 : R - 1]
        new_logp[R] = np.logaddexp(growth[R - 1], growth[R])
        # change-point: all mass flows to r = 0
        new_logp[0] = logsumexp(joint) + math.log(self.hazard)
        # normalise
        new_logp -= logsumexp(new_logp)
        self.logp = new_logp
        # shift sufficient statistics: stats[r+1] = stats[r] + x ; stats[0] = empty
        n_new = np.empty_like(self.n)
        s1_new = np.empty_like(self.s1)
        s2_new = np.empty_like(self.s2)
        n_new[1:] = self.n[:-1] + 1.0
        s1_new[1:] = self.s1[:-1] + x
        s2_new[1:] = self.s2[:-1] + x * x
        # the capped bin keeps accumulating
        n_new[R] = max(self.n[R - 1], self.n[R]) + 1.0
        if self.n[R] > self.n[R - 1]:
            s1_new[R] = self.s1[R] + x
            s2_new[R] = self.s2[R] + x * x
        n_new[0], s1_new[0], s2_new[0] = 0.0, 0.0, 0.0
        self.n, self.s1, self.s2 = n_new, s1_new, s2_new
        self.t += 1
        self.history_cp.append(float(np.exp(self.logp[0])))

    # -- queries -------------------------------------------------------------- #
    @property
    def run_length_probs(self) -> np.ndarray:
        return np.exp(self.logp)

    @property
    def map_run_length(self) -> int:
        return int(np.argmax(self.logp))

    @property
    def changepoint_probability(self) -> float:
        return float(np.exp(self.logp[0]))

    @property
    def mean(self) -> float:
        m = self.params()[0]
        return float(np.sum(self.run_length_probs * m))

    @property
    def n_eff(self) -> float:
        return float(np.sum(self.run_length_probs * self.n))

    def sample(self, rng: np.random.Generator, size: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``size`` samples of (mu, sigma2) from the change-point mixture."""
        probs = self.run_length_probs
        probs = probs / probs.sum()
        r = rng.choice(self.R + 1, size=size, p=probs)
        m, kappa, alpha, beta = self.params()
        precision = rng.gamma(shape=alpha[r], scale=1.0 / beta[r])
        sigma2 = 1.0 / precision
        mu = rng.normal(loc=m[r], scale=np.sqrt(sigma2 / kappa[r]))
        return mu, sigma2

    def credible_interval(self, rng: np.random.Generator, level: float = 0.9, size: int = 2000):
        mu, _ = self.sample(rng, size=size)
        lo = (1.0 - level) / 2.0
        return float(np.quantile(mu, lo)), float(np.quantile(mu, 1.0 - lo))


class BOCPDThompson(Policy):
    """Thompson sampling whose per-arm posteriors are BOCPD mixtures.

    Parameters
    ----------
    hazard:
        Prior probability of a regime change per observation, e.g. ``1/250``
        for "about one change a year" with daily rewards.
    max_run_length:
        Truncation of the run-length distribution (memory and compute are
        linear in it).
    utility, risk_aversion, n_samples, floor:
        As in :class:`~driftbandit.policies.NIGThompson`.
    """

    name = "TS-BOCPD"

    def __init__(
        self,
        n_arms: int,
        prior: NIGPrior | None = None,
        hazard: float = 1.0 / 250.0,
        max_run_length: int = 500,
        utility: str = "mean",
        risk_aversion: float = 0.0,
        n_samples: int = 1000,
        floor: float = 0.0,
        seed: int | None = None,
    ):
        super().__init__(n_arms, seed=seed)
        prior = prior if prior is not None else NIGPrior()
        self.arms = [RunLengthNIG(prior, hazard, max_run_length) for _ in range(n_arms)]
        self.utility_kind = utility
        self.risk_aversion = float(risk_aversion)
        self.n_samples = int(n_samples)
        self.floor = float(floor)
        self.name = f"TS-BOCPD(h=1/{int(round(1 / hazard))})"

    def _observe(self, arm: int, reward: float) -> None:
        self.arms[arm].observe(reward)

    def reset(self) -> None:
        super().reset()
        for a in self.arms:
            a.reset()

    def _sample_scores(self, size: int) -> np.ndarray:
        mus = np.empty((size, self.n_arms))
        sig2 = np.empty((size, self.n_arms))
        for k, a in enumerate(self.arms):
            mu_k, s2_k = a.sample(self.rng, size=size)
            mus[:, k] = mu_k
            sig2[:, k] = s2_k
        return utility(mus, sig2, kind=self.utility_kind, risk_aversion=self.risk_aversion)

    def select(self) -> int:
        return int(np.argmax(self._sample_scores(1)[0]))

    def weights(self) -> np.ndarray:
        w = probability_matching(self._sample_scores(self.n_samples), rng=self.rng)
        if self.floor > 0:
            w = mix_with_uniform(w, self.floor)
        return w

    def snapshot(self, level: float = 0.9) -> dict[str, Any]:
        ci = np.array([a.credible_interval(self.rng, level) for a in self.arms])
        return {
            "t": self.t,
            "mean": np.array([a.mean for a in self.arms]),
            "lower": ci[:, 0],
            "upper": ci[:, 1],
            "n_eff": np.array([a.n_eff for a in self.arms]),
            "map_run_length": np.array([a.map_run_length for a in self.arms]),
            "p_changepoint": np.array([a.changepoint_probability for a in self.arms]),
        }
