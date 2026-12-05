"""Turning posterior samples into capital allocations.

Thompson sampling in its purest form pulls *one* arm per round: draw one
sample from every arm's posterior and go with the arm whose sample is largest.
When the arms are trading strategies we can do better than all-or-nothing:
split capital across arms in proportion to the posterior probability that each
one is the best.  That probability is estimated by Monte-Carlo - draw ``S``
joint samples and count how often each arm wins - which is why it is called
*probability matching*.

The functions here are deliberately tiny and pure so that they can be tested
in isolation.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "utility",
    "probability_matching",
    "mix_with_uniform",
    "keep_top_k",
    "mean_variance_weights",
]


def utility(mu: np.ndarray, sigma2: np.ndarray, kind: str = "mean", risk_aversion: float = 0.0) -> np.ndarray:
    """Score posterior draws ``(mu, sigma2)`` with a utility function.

    * ``"mean"``:          mu
    * ``"mean_variance"``: mu - risk_aversion * sigma2
    * ``"sharpe"``:        mu / sqrt(sigma2)

    Because the scoring is applied to *samples* from the joint posterior of
    (mu, sigma2), the result is a sample from the posterior of the utility
    itself - uncertainty about the variance is carried through for free.
    """
    mu = np.asarray(mu, dtype=float)
    sigma2 = np.asarray(sigma2, dtype=float)
    if kind == "mean":
        return mu
    if kind == "mean_variance":
        return mu - float(risk_aversion) * sigma2
    if kind == "sharpe":
        return mu / np.sqrt(sigma2)
    raise ValueError(f"unknown utility kind: {kind!r}")


def probability_matching(scores: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Fraction of sample rows in which each column is the maximum.

    Parameters
    ----------
    scores:
        Array of shape ``(n_samples, n_arms)``.  Each row is one joint draw
        of the arms' utilities.
    rng:
        Used only to break exact ties at random (rare with continuous draws).
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must be 2-D (n_samples, n_arms)")
    n_samples, n_arms = scores.shape
    if rng is None:
        winners = scores.argmax(axis=1)
    else:
        # random tie-breaking: add a tiny random jitter smaller than any gap
        jitter = rng.random(scores.shape) * 1e-12
        winners = (scores + jitter).argmax(axis=1)
    counts = np.bincount(winners, minlength=n_arms).astype(float)
    return counts / n_samples


def mix_with_uniform(weights: np.ndarray, floor: float) -> np.ndarray:
    """Guarantee every arm at least ``floor`` weight by mixing with uniform.

    ``w' = (1 - K * floor) * w + floor``  for K arms, so that ``sum(w') == 1``.
    This keeps a little exploration capital in every arm.
    """
    w = np.asarray(weights, dtype=float)
    k = w.size
    if floor < 0 or floor * k > 1.0 + 1e-12:
        raise ValueError("floor must satisfy 0 <= floor <= 1 / n_arms")
    return (1.0 - k * floor) * w + floor


def keep_top_k(weights: np.ndarray, k: int) -> np.ndarray:
    """Zero out all but the ``k`` largest weights and renormalise."""
    w = np.asarray(weights, dtype=float).copy()
    if k < 1 or k > w.size:
        raise ValueError("k must be between 1 and n_arms")
    if k == w.size:
        return w / w.sum() if w.sum() > 0 else np.full(w.size, 1.0 / w.size)
    cutoff = np.sort(w)[-k]
    w[w < cutoff] = 0.0
    total = w.sum()
    return w / total if total > 0 else np.full(w.size, 1.0 / w.size)


def mean_variance_weights(mu: np.ndarray, sigma: np.ndarray, risk_aversion: float = 1.0,
                          long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Weights maximising ``mu^T w - (risk_aversion / 2) w^T Sigma w`` subject to
    ``sum(w) = 1`` and, if ``long_only``, ``0 <= w_k <= max_weight``.

    A small quadratic programme solved with SLSQP from an equal-weight start;
    with six to ten arms it takes about a millisecond.  Used by the classical
    plug-in allocator (sample moments) and by the Bayesian predictive allocator
    (posterior-predictive moments) so that the two differ *only* in where the
    moments come from.
    """
    from scipy.optimize import minimize

    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    K = mu.size
    if sigma.shape != (K, K):
        raise ValueError("sigma must be K x K")
    lam = float(risk_aversion)
    if lam <= 0:
        raise ValueError("risk_aversion must be positive")

    def objective(w):
        return -(mu @ w) + 0.5 * lam * (w @ sigma @ w)

    def gradient(w):
        return -mu + lam * (sigma @ w)

    w0 = np.full(K, 1.0 / K)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(K)}]
    bounds = [(0.0, max_weight)] * K if long_only else None
    res = minimize(objective, w0, jac=gradient, bounds=bounds, constraints=constraints, method="SLSQP",
                   options={"maxiter": 200, "ftol": 1e-12})
    w = res.x if res.success else w0
    if long_only:
        w = np.clip(w, 0.0, max_weight)
    total = w.sum()
    return w / total if total > 0 else w0
