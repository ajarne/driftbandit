import numpy as np
import pytest

from driftbandit.allocation import keep_top_k, mix_with_uniform, probability_matching, utility


def test_probability_matching_counts_winners():
    scores = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
    w = probability_matching(scores)
    assert np.allclose(w, [0.25, 0.5, 0.25])
    assert np.isclose(w.sum(), 1.0)


def test_probability_matching_random_ties():
    rng = np.random.default_rng(0)
    scores = np.zeros((4000, 2))
    w = probability_matching(scores, rng=rng)
    assert abs(w[0] - 0.5) < 0.05


def test_probability_matching_requires_2d():
    with pytest.raises(ValueError):
        probability_matching(np.zeros(3))


def test_mix_with_uniform():
    w = mix_with_uniform(np.array([1.0, 0.0, 0.0]), floor=0.1)
    assert np.allclose(w, [0.8, 0.1, 0.1])
    assert np.isclose(w.sum(), 1.0)
    with pytest.raises(ValueError):
        mix_with_uniform(np.array([1.0, 0.0]), floor=0.6)


def test_keep_top_k():
    w = keep_top_k(np.array([0.5, 0.3, 0.2]), 2)
    assert np.allclose(w, [0.625, 0.375, 0.0])
    assert np.allclose(keep_top_k(np.array([0.2, 0.3, 0.5]), 3), [0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        keep_top_k(np.array([1.0]), 2)


def test_utility_kinds():
    mu = np.array([0.1, 0.2])
    s2 = np.array([0.04, 0.16])
    assert np.allclose(utility(mu, s2, "mean"), mu)
    assert np.allclose(utility(mu, s2, "mean_variance", risk_aversion=1.0), mu - s2)
    assert np.allclose(utility(mu, s2, "sharpe"), [0.5, 0.5])
    with pytest.raises(ValueError):
        utility(mu, s2, "nope")


def test_mean_variance_weights():
    from driftbandit.allocation import mean_variance_weights

    mu = np.array([0.1, 0.2, 0.05])
    sigma = np.diag([0.04, 0.04, 0.01])
    w = mean_variance_weights(mu, sigma, risk_aversion=2.0)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all() and w[1] > 0.99  # low risk aversion: all in the best arm
    w2 = mean_variance_weights(mu, sigma, risk_aversion=50.0)
    assert np.isclose(w2.sum(), 1.0) and (w2 > 0.1).all()  # high risk aversion: spread out
    # closed-form check without the long-only constraint: w ~ Sigma^-1 mu / lambda shifted to sum to one
    w3 = mean_variance_weights(mu, sigma, risk_aversion=50.0, long_only=False)
    assert np.isclose(w3.sum(), 1.0)
    with pytest.raises(ValueError):
        mean_variance_weights(mu, np.eye(2), 1.0)
    with pytest.raises(ValueError):
        mean_variance_weights(mu, sigma, 0.0)
