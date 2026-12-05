"""Conjugate posteriors used by the Bayesian bandit policies.

Every policy in :mod:`driftbandit.policies` keeps one posterior object per arm.
A posterior is a small state machine with two operations:

``begin_round()``
    Called once per decision round *for every arm*, whether or not the arm is
    observed in that round.  This is where forgetting happens: discounted
    posteriors multiply their sufficient statistics by ``discount`` and
    sliding-window posteriors evict observations that fell out of the window.

``observe(x, weight=1.0)``
    Incorporate one reward.  ``weight`` lets the policy down-weight an
    observation (robust updates use this to tame outliers).

The three posteriors implemented here are the textbook conjugate families:

* :class:`BetaPosterior` - Bernoulli rewards (win / lose).
* :class:`GaussianKnownVariance` - Gaussian rewards whose noise level is known.
* :class:`NormalInverseGamma` - Gaussian rewards with unknown mean **and**
  unknown variance.  This is the workhorse for financial returns because the
  noise level of a strategy is never known in advance and a lucky arm must not
  be trusted just because its *mean* looks good.
* :class:`NormalInverseWishart` - the multivariate version: one posterior over
  the *vector* of all arms' means and their full covariance matrix, so that
  correlated arms are treated as the (partly) redundant bets they are.

All support exponential forgetting (``discount < 1``) and a time-based
sliding window (``window``), implemented on the sufficient statistics so that
updates stay O(1) (O(K^2) for the multivariate one).  See the thesis for the
derivations.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps
from scipy.special import ndtri, stdtrit

__all__ = [
    "NIGPrior",
    "NormalInverseGamma",
    "GaussianKnownVariance",
    "BetaPosterior",
    "NIWPrior",
    "NormalInverseWishart",
    "sample_inverse_wishart",
]


# --------------------------------------------------------------------------- #
# Shared machinery for discounting / sliding windows
# --------------------------------------------------------------------------- #
class _SufficientStats:
    """Weighted sufficient statistics (n, sum x, sum x^2) with forgetting.

    Two forgetting mechanisms are supported and can be combined:

    * ``discount`` (gamma in the guide): every statistic is multiplied by
      ``gamma`` at the start of each round.  The effective sample size
      converges to ``1 / (1 - gamma)``.
    * ``window``: only observations made in the last ``window`` rounds count.
    """

    __slots__ = ("discount", "window", "n", "s1", "s2", "_buf", "_t")

    def __init__(self, discount: float = 1.0, window: int | None = None):
        if not 0.0 < discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if window is not None and window < 1:
            raise ValueError("window must be a positive integer or None")
        self.discount = float(discount)
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.n = 0.0
        self.s1 = 0.0
        self.s2 = 0.0
        self._t = 0
        # buffer of (round, x, weight) for the sliding window
        self._buf: deque | None = deque() if self.window is not None else None

    def begin_round(self) -> None:
        self._t += 1
        if self.discount < 1.0:
            self.n *= self.discount
            self.s1 *= self.discount
            self.s2 *= self.discount
            if self._buf is not None:
                # keep the buffer consistent with the discounted sums
                self._buf = deque(
                    (t, x, w * self.discount) for (t, x, w) in self._buf
                )
        if self._buf is not None:
            cutoff = self._t - self.window
            while self._buf and self._buf[0][0] <= cutoff:
                _, x, w = self._buf.popleft()
                self.n -= w
                self.s1 -= w * x
                self.s2 -= w * x * x
            if self.n < 1e-12:  # numerical hygiene when the buffer empties
                self.n, self.s1, self.s2 = 0.0, 0.0, 0.0

    def observe(self, x: float, weight: float = 1.0) -> None:
        x = float(x)
        w = float(weight)
        self.n += w
        self.s1 += w * x
        self.s2 += w * x * x
        if self._buf is not None:
            self._buf.append((self._t, x, w))

    @property
    def mean(self) -> float:
        return self.s1 / self.n if self.n > 0 else 0.0

    @property
    def sum_sq_dev(self) -> float:
        """Weighted sum of squared deviations from the weighted mean (>= 0)."""
        if self.n <= 0:
            return 0.0
        return max(self.s2 - self.s1 * self.s1 / self.n, 0.0)


# --------------------------------------------------------------------------- #
# Normal-Inverse-Gamma: unknown mean and unknown variance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NIGPrior:
    """Hyper-parameters of a Normal-Inverse-Gamma prior.

    The model is  x ~ N(mu, sigma^2)  with the conjugate prior

        sigma^2 ~ InvGamma(alpha, beta),     mu | sigma^2 ~ N(mean, sigma^2 / kappa).

    ``kappa`` plays the role of "how many pseudo-observations my prior mean is
    worth"; ``2 * alpha`` is the number of pseudo-observations behind the
    prior variance; ``beta / alpha`` is the prior guess of the variance.
    """

    mean: float = 0.0
    kappa: float = 1.0
    alpha: float = 2.0
    beta: float = 2.0

    def __post_init__(self) -> None:
        if self.kappa <= 0 or self.alpha <= 0 or self.beta <= 0:
            raise ValueError("kappa, alpha and beta must be positive")

    @classmethod
    def from_scale(
        cls, sigma: float, mean: float = 0.0, kappa: float = 1.0, alpha: float = 2.0
    ) -> NIGPrior:
        """Weakly-informative prior centred on a reward scale ``sigma``.

        ``beta`` is chosen so that the prior *mean* of the variance,
        ``beta / (alpha - 1)``, equals ``sigma**2`` (requires alpha > 1).
        """
        if alpha <= 1:
            raise ValueError("alpha must exceed 1 for the prior variance to have a mean")
        return cls(mean=mean, kappa=kappa, alpha=alpha, beta=sigma**2 * (alpha - 1.0))

    @property
    def prior_sigma(self) -> float:
        """Square root of the prior mean of sigma^2 (if it exists)."""
        if self.alpha <= 1:
            return math.sqrt(self.beta / self.alpha)
        return math.sqrt(self.beta / (self.alpha - 1.0))


class NormalInverseGamma:
    """Normal-Inverse-Gamma posterior for Gaussian rewards (unknown mean & variance).

    Parameters
    ----------
    prior:
        The :class:`NIGPrior` hyper-parameters.
    discount:
        Exponential forgetting factor in (0, 1].  1.0 = never forget.
    window:
        If given, only observations from the last ``window`` rounds are used.
    robust_df:
        If given, incoming observations are down-weighted with the Student-t
        weight ``(nu + 1) / (nu + z^2)`` where ``z`` is the standardised
        surprise under the current posterior predictive.  This is one EM step
        of a Student-t likelihood with ``nu = robust_df`` degrees of freedom
        and it stops a single crash day from wrecking the estimate.

    Notes
    -----
    Closed-form posterior given n observations with mean ``xbar`` and sum of
    squared deviations ``S`` (``kappa0, m0, alpha0, beta0`` are the prior):

        kappa_n = kappa0 + n
        m_n     = (kappa0 * m0 + n * xbar) / kappa_n
        alpha_n = alpha0 + n / 2
        beta_n  = beta0 + S / 2 + kappa0 * n * (xbar - m0)^2 / (2 * kappa_n)

    With forgetting, ``n``, ``xbar`` and ``S`` are the *weighted* versions.
    """

    def __init__(
        self,
        prior: NIGPrior | None = None,
        discount: float = 1.0,
        window: int | None = None,
        robust_df: float | None = None,
    ):
        self.prior = prior if prior is not None else NIGPrior()
        if robust_df is not None and robust_df <= 0:
            raise ValueError("robust_df must be positive")
        self.robust_df = robust_df
        self._stats = _SufficientStats(discount=discount, window=window)

    # -- state management -------------------------------------------------- #
    def reset(self) -> None:
        self._stats.reset()

    def begin_round(self) -> None:
        self._stats.begin_round()

    def observe(self, x: float, weight: float = 1.0) -> float:
        """Add one observation; returns the weight actually used."""
        if self.robust_df is not None:
            weight *= self.robust_weight(x)
        self._stats.observe(x, weight)
        return weight

    def robust_weight(self, x: float) -> float:
        nu = self.robust_df
        m, kappa, alpha, beta = self.params
        scale2 = beta * (kappa + 1.0) / (alpha * kappa)
        z2 = (float(x) - m) ** 2 / scale2
        return (nu + 1.0) / (nu + z2)

    # -- posterior parameters ---------------------------------------------- #
    @property
    def n_eff(self) -> float:
        """Effective number of observations currently informing the posterior."""
        return self._stats.n

    @property
    def params(self) -> tuple[float, float, float, float]:
        """Posterior ``(m, kappa, alpha, beta)``."""
        p = self.prior
        n = self._stats.n
        if n <= 0:
            return p.mean, p.kappa, p.alpha, p.beta
        xbar = self._stats.mean
        S = self._stats.sum_sq_dev
        kappa = p.kappa + n
        m = (p.kappa * p.mean + n * xbar) / kappa
        alpha = p.alpha + 0.5 * n
        beta = p.beta + 0.5 * S + 0.5 * p.kappa * n * (xbar - p.mean) ** 2 / kappa
        return m, kappa, alpha, beta

    @property
    def mean(self) -> float:
        """Posterior mean of mu."""
        return self.params[0]

    @property
    def var_mean(self) -> float:
        """Posterior variance of mu (exists for alpha > 1)."""
        m, kappa, alpha, beta = self.params
        if alpha <= 1.0:
            return math.inf
        return beta / ((alpha - 1.0) * kappa)

    @property
    def mean_variance(self) -> float:
        """Posterior mean of sigma^2 (exists for alpha > 1)."""
        _, _, alpha, beta = self.params
        if alpha <= 1.0:
            return math.inf
        return beta / (alpha - 1.0)

    def mu_marginal(self) -> sps.rv_continuous:
        """Marginal posterior of mu: Student-t(2 alpha, m, sqrt(beta / (alpha kappa)))."""
        m, kappa, alpha, beta = self.params
        return sps.t(df=2.0 * alpha, loc=m, scale=math.sqrt(beta / (alpha * kappa)))

    def predictive(self) -> sps.rv_continuous:
        """Posterior predictive of the next reward:
        Student-t(2 alpha, m, sqrt(beta (kappa + 1) / (alpha kappa)))."""
        m, kappa, alpha, beta = self.params
        return sps.t(
            df=2.0 * alpha, loc=m, scale=math.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        )

    def mu_quantile(self, q: float) -> float:
        # fast path: Student-t quantile via scipy.special (no frozen rv object)
        m, kappa, alpha, beta = self.params
        return float(m + math.sqrt(beta / (alpha * kappa)) * stdtrit(2.0 * alpha, q))

    def credible_interval(self, level: float = 0.9) -> tuple[float, float]:
        lo = (1.0 - level) / 2.0
        m, kappa, alpha, beta = self.params
        half = math.sqrt(beta / (alpha * kappa)) * float(stdtrit(2.0 * alpha, 1.0 - lo))
        return m - half, m + half

    # -- sampling ----------------------------------------------------------- #
    def sample(
        self, rng: np.random.Generator, size: int | None = None
    ) -> tuple[np.ndarray, np.ndarray] | tuple[float, float]:
        """Draw ``(mu, sigma2)`` from the joint posterior.

        sigma2 ~ InvGamma(alpha, beta)  <=>  1 / sigma2 ~ Gamma(alpha, rate=beta)
        mu | sigma2 ~ N(m, sigma2 / kappa)
        """
        m, kappa, alpha, beta = self.params
        precision = rng.gamma(shape=alpha, scale=1.0 / beta, size=size)
        sigma2 = 1.0 / precision
        mu = rng.normal(loc=m, scale=np.sqrt(sigma2 / kappa))
        return mu, sigma2

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        m, kappa, alpha, beta = self.params
        return (
            f"NormalInverseGamma(m={m:.4g}, kappa={kappa:.3g}, alpha={alpha:.3g}, "
            f"beta={beta:.4g}, n_eff={self.n_eff:.2f})"
        )


# --------------------------------------------------------------------------- #
# Gaussian with known variance: the simplest Gaussian bandit
# --------------------------------------------------------------------------- #
class GaussianKnownVariance:
    """Normal-Normal conjugate posterior for the mean when the noise is known.

        x ~ N(mu, sigma^2),   mu ~ N(m0, tau0^2)

    Posterior precision  1/tau_n^2 = 1/tau0^2 + n/sigma^2  and
    posterior mean       m_n = tau_n^2 * (m0/tau0^2 + sum(x)/sigma^2).
    """

    def __init__(
        self,
        sigma: float,
        prior_mean: float = 0.0,
        prior_sd: float = 1.0,
        discount: float = 1.0,
        window: int | None = None,
    ):
        if sigma <= 0 or prior_sd <= 0:
            raise ValueError("sigma and prior_sd must be positive")
        self.sigma = float(sigma)
        self.prior_mean = float(prior_mean)
        self.prior_sd = float(prior_sd)
        self._stats = _SufficientStats(discount=discount, window=window)

    def reset(self) -> None:
        self._stats.reset()

    def begin_round(self) -> None:
        self._stats.begin_round()

    def observe(self, x: float, weight: float = 1.0) -> float:
        self._stats.observe(x, weight)
        return weight

    @property
    def n_eff(self) -> float:
        return self._stats.n

    @property
    def params(self) -> tuple[float, float]:
        """Posterior ``(mean, sd)`` of mu."""
        precision = 1.0 / self.prior_sd**2 + self._stats.n / self.sigma**2
        mean = (self.prior_mean / self.prior_sd**2 + self._stats.s1 / self.sigma**2) / precision
        return mean, math.sqrt(1.0 / precision)

    @property
    def mean(self) -> float:
        return self.params[0]

    @property
    def var_mean(self) -> float:
        return self.params[1] ** 2

    def mu_quantile(self, q: float) -> float:
        mean, sd = self.params
        return float(mean + sd * ndtri(q))

    def credible_interval(self, level: float = 0.9) -> tuple[float, float]:
        lo = (1.0 - level) / 2.0
        return self.mu_quantile(lo), self.mu_quantile(1.0 - lo)

    def sample(self, rng: np.random.Generator, size: int | None = None):
        mean, sd = self.params
        return rng.normal(mean, sd, size=size)


# --------------------------------------------------------------------------- #
# Beta-Bernoulli: the classic "coin" bandit
# --------------------------------------------------------------------------- #
class BetaPosterior:
    """Beta posterior for a Bernoulli success probability.

        p ~ Beta(a, b);  after s successes and f failures: Beta(a + s, b + f).

    Discounting multiplies the accumulated successes and failures by
    ``discount`` each round, so old evidence fades.
    """

    def __init__(
        self, a: float = 1.0, b: float = 1.0, discount: float = 1.0, window: int | None = None
    ):
        if a <= 0 or b <= 0:
            raise ValueError("a and b must be positive")
        self.a0, self.b0 = float(a), float(b)
        # we store successes in s1 and total observations in n
        self._stats = _SufficientStats(discount=discount, window=window)

    def reset(self) -> None:
        self._stats.reset()

    def begin_round(self) -> None:
        self._stats.begin_round()

    def observe(self, x: float, weight: float = 1.0) -> float:
        if x not in (0, 1, 0.0, 1.0, True, False):
            raise ValueError("Bernoulli rewards must be 0 or 1")
        self._stats.observe(float(x), weight)
        return weight

    @property
    def n_eff(self) -> float:
        return self._stats.n

    @property
    def params(self) -> tuple[float, float]:
        successes = self._stats.s1
        failures = self._stats.n - successes
        return self.a0 + successes, self.b0 + failures

    @property
    def mean(self) -> float:
        a, b = self.params
        return a / (a + b)

    @property
    def var_mean(self) -> float:
        a, b = self.params
        return a * b / ((a + b) ** 2 * (a + b + 1.0))

    def mu_quantile(self, q: float) -> float:
        a, b = self.params
        return float(sps.beta.ppf(q, a, b))

    def credible_interval(self, level: float = 0.9) -> tuple[float, float]:
        lo = (1.0 - level) / 2.0
        return self.mu_quantile(lo), self.mu_quantile(1.0 - lo)

    def sample(self, rng: np.random.Generator, size: int | None = None):
        a, b = self.params
        return rng.beta(a, b, size=size)


# --------------------------------------------------------------------------- #
# Normal-Inverse-Wishart: a joint posterior over all arms (mean vector + covariance)
# --------------------------------------------------------------------------- #
class _MultivariateStats:
    """Weighted sufficient statistics (n, sum x, sum x x^T) for vectors, with the
    same forgetting mechanisms as :class:`_SufficientStats`."""

    __slots__ = ("dim", "discount", "window", "n", "s1", "s2", "_buf", "_t")

    def __init__(self, dim: int, discount: float = 1.0, window: int | None = None):
        if not 0.0 < discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if window is not None and window < 1:
            raise ValueError("window must be a positive integer or None")
        self.dim = int(dim)
        self.discount = float(discount)
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.n = 0.0
        self.s1 = np.zeros(self.dim)
        self.s2 = np.zeros((self.dim, self.dim))
        self._t = 0
        self._buf: deque | None = deque() if self.window is not None else None

    def begin_round(self) -> None:
        self._t += 1
        if self.discount < 1.0:
            self.n *= self.discount
            self.s1 *= self.discount
            self.s2 *= self.discount
            if self._buf is not None:
                self._buf = deque((t, x, w * self.discount) for (t, x, w) in self._buf)
        if self._buf is not None:
            cutoff = self._t - self.window
            while self._buf and self._buf[0][0] <= cutoff:
                _, x, w = self._buf.popleft()
                self.n -= w
                self.s1 -= w * x
                self.s2 -= w * np.outer(x, x)
            if self.n < 1e-12:
                self.n, self.s1, self.s2 = 0.0, np.zeros(self.dim), np.zeros((self.dim, self.dim))

    def observe(self, x: np.ndarray, weight: float = 1.0) -> None:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dim,):
            raise ValueError(f"expected a vector of length {self.dim}")
        w = float(weight)
        self.n += w
        self.s1 += w * x
        self.s2 += w * np.outer(x, x)
        if self._buf is not None:
            self._buf.append((self._t, x.copy(), w))

    @property
    def mean(self) -> np.ndarray:
        return self.s1 / self.n if self.n > 0 else np.zeros(self.dim)

    @property
    def scatter(self) -> np.ndarray:
        """Weighted scatter matrix sum_i w_i (x_i - xbar)(x_i - xbar)^T (symmetric PSD)."""
        if self.n <= 0:
            return np.zeros((self.dim, self.dim))
        S = self.s2 - np.outer(self.s1, self.s1) / self.n
        return 0.5 * (S + S.T)


def sample_inverse_wishart(rng: np.random.Generator, psi: np.ndarray, nu: float, size: int = 1) -> np.ndarray:
    """Vectorised inverse-Wishart sampler (Bartlett decomposition).

    If ``Sigma ~ InvWishart(Psi, nu)`` then ``Sigma^-1 ~ Wishart(Psi^-1, nu)``,
    and a Wishart draw is ``L A A^T L^T`` with ``L = chol(Psi^-1)`` and ``A``
    lower-triangular with ``A_ii^2 ~ chi^2(nu - i)`` (``i = 0..K-1``) and
    ``A_ij ~ N(0, 1)`` below the diagonal.  Returns an array of shape
    ``(size, K, K)``.  About thirty times faster than ``scipy.stats.invwishart``
    for the thousand small draws a probability-matching step needs.
    """
    psi = np.asarray(psi, dtype=float)
    K = psi.shape[0]
    L = np.linalg.cholesky(np.linalg.inv(psi))
    A = np.zeros((size, K, K))
    idx = np.tril_indices(K, k=-1)
    A[:, idx[0], idx[1]] = rng.standard_normal((size, idx[0].size))
    for i in range(K):
        A[:, i, i] = np.sqrt(rng.chisquare(nu - i, size=size))
    LA = L @ A  # (size, K, K) via broadcasting
    W = LA @ np.transpose(LA, (0, 2, 1))
    sigma = np.linalg.inv(W)
    return 0.5 * (sigma + np.transpose(sigma, (0, 2, 1)))


@dataclass(frozen=True)
class NIWPrior:
    """Hyper-parameters of a Normal-Inverse-Wishart prior for K arms.

        Sigma ~ InvWishart(Psi, nu),     mu | Sigma ~ N(mean, Sigma / kappa).

    ``kappa`` is the number of pseudo-observations behind the prior mean,
    ``nu`` the number behind the prior covariance (``nu > K + 1`` for the
    prior mean of Sigma, ``Psi / (nu - K - 1)``, to exist).
    """

    mean: np.ndarray
    kappa: float
    nu: float
    psi: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=float)
        psi = np.asarray(self.psi, dtype=float)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "psi", psi)
        K = mean.size
        if psi.shape != (K, K):
            raise ValueError("psi must be a K x K matrix")
        if self.kappa <= 0 or self.nu <= K - 1:
            raise ValueError("kappa must be positive and nu > K - 1")

    @property
    def dim(self) -> int:
        return int(self.mean.size)

    @classmethod
    def from_scale(cls, n_arms: int, sigma: float, mean: float = 0.0, kappa: float = 1.0,
                   nu: float | None = None, correlation: float = 0.0) -> NIWPrior:
        """Weakly-informative prior whose prior *mean* covariance is
        ``sigma^2 * ((1 - rho) I + rho 11^T)`` (``rho = correlation``).

        ``nu`` defaults to ``K + 2``, the smallest value for which that prior
        mean exists; the prior is then worth ``K + 2`` observations of the
        covariance and ``kappa`` observations of the mean.
        """
        K = int(n_arms)
        nu = float(K + 2) if nu is None else float(nu)
        if nu <= K + 1:
            raise ValueError("nu must exceed K + 1 for the prior mean of Sigma to exist")
        corr = (1.0 - correlation) * np.eye(K) + correlation * np.ones((K, K))
        psi = (nu - K - 1.0) * sigma**2 * corr
        return cls(mean=np.full(K, float(mean)), kappa=float(kappa), nu=nu, psi=psi)


class NormalInverseWishart:
    """Normal-Inverse-Wishart posterior for a vector of Gaussian rewards.

    Given n observations with mean vector ``xbar`` and scatter matrix ``S``:

        kappa_n = kappa_0 + n
        m_n     = (kappa_0 m_0 + n xbar) / kappa_n
        nu_n    = nu_0 + n
        Psi_n   = Psi_0 + S + kappa_0 n / kappa_n (xbar - m_0)(xbar - m_0)^T

    The marginal posterior of ``mu`` is multivariate Student-t with
    ``nu_n - K + 1`` degrees of freedom, location ``m_n`` and scale matrix
    ``Psi_n / (kappa_n (nu_n - K + 1))``; the posterior predictive of the next
    reward vector has the same degrees of freedom and scale matrix
    ``Psi_n (kappa_n + 1) / (kappa_n (nu_n - K + 1))``.

    ``robust_df`` enables the multivariate analogue of the Student-t weight,
    ``(nu + K) / (nu + d^2)`` with ``d^2`` the Mahalanobis distance of the new
    observation under the current predictive.
    """

    def __init__(self, prior: NIWPrior, discount: float = 1.0, window: int | None = None,
                 robust_df: float | None = None):
        self.prior = prior
        if robust_df is not None and robust_df <= 0:
            raise ValueError("robust_df must be positive")
        self.robust_df = robust_df
        self._stats = _MultivariateStats(prior.dim, discount=discount, window=window)

    @property
    def dim(self) -> int:
        return self.prior.dim

    def reset(self) -> None:
        self._stats.reset()

    def begin_round(self) -> None:
        self._stats.begin_round()

    def observe(self, x: np.ndarray, weight: float = 1.0) -> float:
        if self.robust_df is not None:
            weight *= self.robust_weight(x)
        self._stats.observe(x, weight)
        return weight

    def robust_weight(self, x: np.ndarray) -> float:
        nu = self.robust_df
        m, kappa, nu_n, psi = self.params
        K = self.dim
        dof = nu_n - K + 1.0
        scale = psi * (kappa + 1.0) / (kappa * dof)
        diff = np.asarray(x, dtype=float) - m
        d2 = float(diff @ np.linalg.solve(scale, diff))
        return (nu + K) / (nu + d2)

    @property
    def n_eff(self) -> float:
        return self._stats.n

    @property
    def params(self) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Posterior ``(m, kappa, nu, Psi)``."""
        p = self.prior
        n = self._stats.n
        if n <= 0:
            return p.mean.copy(), p.kappa, p.nu, p.psi.copy()
        xbar = self._stats.mean
        S = self._stats.scatter
        kappa = p.kappa + n
        m = (p.kappa * p.mean + n * xbar) / kappa
        nu = p.nu + n
        diff = xbar - p.mean
        psi = p.psi + S + (p.kappa * n / kappa) * np.outer(diff, diff)
        return m, kappa, nu, 0.5 * (psi + psi.T)

    @property
    def mean(self) -> np.ndarray:
        """Posterior mean of the mean vector."""
        return self.params[0]

    @property
    def mean_covariance(self) -> np.ndarray:
        """Posterior mean of Sigma (exists for nu > K + 1)."""
        _, _, nu, psi = self.params
        K = self.dim
        if nu <= K + 1:
            return np.full((K, K), np.inf)
        return psi / (nu - K - 1.0)

    @property
    def cov_mean(self) -> np.ndarray:
        """Posterior covariance of the mean vector, Psi / (kappa (nu - K - 1))."""
        m, kappa, nu, psi = self.params
        K = self.dim
        if nu <= K + 1:
            return np.full((K, K), np.inf)
        return psi / (kappa * (nu - K - 1.0))

    @property
    def predictive_covariance(self) -> np.ndarray:
        """Covariance of the next reward vector under the posterior predictive,
        E[Sigma] (1 + 1 / kappa)."""
        _, kappa, _, _ = self.params
        return self.mean_covariance * (1.0 + 1.0 / kappa)

    @property
    def var_mean(self) -> np.ndarray:
        """Diagonal of :attr:`cov_mean` (per-arm posterior variance of the mean)."""
        return np.diag(self.cov_mean)

    def credible_interval(self, level: float = 0.9) -> np.ndarray:
        """Per-arm marginal credible intervals (K x 2) from the Student-t marginals."""
        m, kappa, nu, psi = self.params
        K = self.dim
        dof = nu - K + 1.0
        scale = np.sqrt(np.diag(psi) / (kappa * dof))
        lo = (1.0 - level) / 2.0
        half = scale * float(stdtrit(dof, 1.0 - lo))
        return np.column_stack([m - half, m + half])

    def sample(self, rng: np.random.Generator, size: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``size`` joint samples ``(mu, Sigma)``: ``mu`` has shape (size, K)
        and ``Sigma`` shape (size, K, K).

        Sigma ~ InvWishart(Psi_n, nu_n), then mu | Sigma ~ N(m_n, Sigma / kappa_n).
        """
        m, kappa, nu, psi = self.params
        sigma = sample_inverse_wishart(rng, psi, nu, size)
        L = np.linalg.cholesky(sigma / kappa)
        z = rng.standard_normal((size, self.dim))
        mu = m + np.einsum("sij,sj->si", L, z)
        return mu, sigma

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"NormalInverseWishart(K={self.dim}, n_eff={self.n_eff:.2f})"
