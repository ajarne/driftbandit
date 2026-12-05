import math

import numpy as np
import pytest
from scipy import stats as sps

from driftbandit.posteriors import (
    BetaPosterior,
    GaussianKnownVariance,
    NIGPrior,
    NIWPrior,
    NormalInverseGamma,
    NormalInverseWishart,
    sample_inverse_wishart,
)


def _feed(post, xs):
    for x in xs:
        post.begin_round()
        post.observe(x)
    return post


def closed_form(prior: NIGPrior, x: np.ndarray):
    n = x.size
    xbar = x.mean()
    S = ((x - xbar) ** 2).sum()
    kappa = prior.kappa + n
    m = (prior.kappa * prior.mean + n * xbar) / kappa
    alpha = prior.alpha + n / 2
    beta = prior.beta + S / 2 + prior.kappa * n * (xbar - prior.mean) ** 2 / (2 * kappa)
    return m, kappa, alpha, beta


class TestNIGPrior:
    def test_from_scale_sets_prior_sigma(self):
        p = NIGPrior.from_scale(0.02, alpha=3.0)
        assert math.isclose(p.prior_sigma, 0.02)

    def test_invalid_parameters_raise(self):
        with pytest.raises(ValueError):
            NIGPrior(kappa=0)
        with pytest.raises(ValueError):
            NIGPrior.from_scale(1.0, alpha=1.0)


class TestNormalInverseGamma:
    def test_sequential_updates_match_closed_form(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0.3, 2.0, size=40)
        prior = NIGPrior(mean=0.1, kappa=2.0, alpha=3.0, beta=4.0)
        post = _feed(NormalInverseGamma(prior), x)
        assert np.allclose(post.params, closed_form(prior, x))
        assert math.isclose(post.n_eff, 40.0)

    def test_prior_returned_before_any_observation(self):
        prior = NIGPrior(mean=0.5, kappa=2.0, alpha=3.0, beta=4.0)
        post = NormalInverseGamma(prior)
        assert post.params == (0.5, 2.0, 3.0, 4.0)
        assert post.n_eff == 0.0

    def test_discount_effective_sample_size(self):
        post = _feed(NormalInverseGamma(NIGPrior(), discount=0.9), np.zeros(1000))
        assert math.isclose(post.n_eff, 10.0, rel_tol=1e-6)

    def test_window_equals_batch_posterior_on_recent_data(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=120)
        prior = NIGPrior()
        post = _feed(NormalInverseGamma(prior, window=30), x)
        assert math.isclose(post.n_eff, 30.0)
        assert np.allclose(post.params, closed_form(prior, x[-30:]))

    def test_window_evicts_unobserved_rounds(self):
        # observations only in the first 5 rounds, then 10 empty rounds with window 8
        post = NormalInverseGamma(NIGPrior(), window=8)
        for _ in range(5):
            post.begin_round()
            post.observe(1.0)
        for _ in range(10):
            post.begin_round()
        assert post.n_eff == 0.0
        assert np.allclose(post.params, (0.0, 1.0, 2.0, 2.0))

    def test_posterior_concentrates_on_truth(self):
        rng = np.random.default_rng(2)
        mu, sigma = 0.02, 0.5
        post = _feed(NormalInverseGamma(NIGPrior.from_scale(1.0)), rng.normal(mu, sigma, size=20000))
        assert abs(post.mean - mu) < 0.02
        assert abs(math.sqrt(post.mean_variance) - sigma) < 0.02
        lo, hi = post.credible_interval(0.9)
        assert lo < mu < hi and (hi - lo) < 0.03

    def test_samples_match_marginal(self):
        rng = np.random.default_rng(3)
        post = _feed(NormalInverseGamma(NIGPrior()), rng.normal(1.0, 2.0, size=50))
        mu, s2 = post.sample(rng, size=200000)
        assert mu.shape == (200000,)
        assert abs(mu.mean() - post.mean) < 0.02
        assert abs(mu.var() - post.var_mean) < 0.02
        assert abs(s2.mean() - post.mean_variance) < 0.1

    def test_quantiles_match_scipy(self):
        rng = np.random.default_rng(4)
        post = _feed(NormalInverseGamma(NIGPrior()), rng.normal(size=25))
        m, kappa, alpha, beta = post.params
        t = sps.t(df=2 * alpha, loc=m, scale=math.sqrt(beta / (alpha * kappa)))
        assert math.isclose(post.mu_quantile(0.95), t.ppf(0.95), rel_tol=1e-9)
        lo, hi = post.credible_interval(0.8)
        assert math.isclose(lo, t.ppf(0.1), rel_tol=1e-9) and math.isclose(hi, t.ppf(0.9), rel_tol=1e-9)
        pred = post.predictive()
        assert math.isclose(pred.mean(), m)

    def test_robust_weight_downweights_outliers(self):
        rng = np.random.default_rng(5)
        post = _feed(NormalInverseGamma(NIGPrior.from_scale(1.0), robust_df=4.0), rng.normal(size=100))
        w_in = post.robust_weight(post.mean)
        w_out = post.robust_weight(post.mean + 20.0)
        assert w_in > 1.0 > w_out
        assert w_out < 0.05

    def test_robust_update_resists_single_outlier(self):
        rng = np.random.default_rng(6)
        base = rng.normal(0.0, 1.0, size=200)
        plain = _feed(NormalInverseGamma(NIGPrior.from_scale(1.0)), base)
        robust = _feed(NormalInverseGamma(NIGPrior.from_scale(1.0), robust_df=4.0), base)
        for p in (plain, robust):
            p.begin_round()
            p.observe(50.0)
        assert abs(robust.mean) < abs(plain.mean)
        assert robust.mean_variance < plain.mean_variance

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            NormalInverseGamma(NIGPrior(), discount=0.0)
        with pytest.raises(ValueError):
            NormalInverseGamma(NIGPrior(), window=0)
        with pytest.raises(ValueError):
            NormalInverseGamma(NIGPrior(), robust_df=-1)

    def test_reset(self):
        post = _feed(NormalInverseGamma(NIGPrior()), [1.0, 2.0, 3.0])
        post.reset()
        assert post.n_eff == 0.0 and post.params == (0.0, 1.0, 2.0, 2.0)


class TestGaussianKnownVariance:
    def test_closed_form(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0.5, 2.0, size=30)
        post = _feed(GaussianKnownVariance(sigma=2.0, prior_mean=0.0, prior_sd=1.0), x)
        prec = 1.0 + x.size / 4.0
        mean = (x.sum() / 4.0) / prec
        assert np.allclose(post.params, (mean, math.sqrt(1 / prec)))
        assert math.isclose(post.mu_quantile(0.975), sps.norm.ppf(0.975, mean, math.sqrt(1 / prec)))

    def test_discount(self):
        post = _feed(GaussianKnownVariance(1.0, discount=0.5), np.ones(100))
        assert math.isclose(post.n_eff, 2.0, rel_tol=1e-6)


class TestBetaPosterior:
    def test_counts(self):
        post = _feed(BetaPosterior(1.0, 1.0), [1, 1, 1, 0])
        assert post.params == (4.0, 2.0)
        assert math.isclose(post.mean, 4 / 6)
        with pytest.raises(ValueError):
            post.observe(0.5)

    def test_sampling_range(self):
        post = _feed(BetaPosterior(), [1, 0, 1])
        s = post.sample(np.random.default_rng(0), size=1000)
        assert ((s >= 0) & (s <= 1)).all()


class TestNormalInverseWishart:
    def _data(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        mu = np.array([0.1, 0.2, 0.3])
        cov = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]])
        return rng.multivariate_normal(mu, cov, size=n), mu, cov

    def test_prior_from_scale(self):
        p = NIWPrior.from_scale(3, 0.5, correlation=0.2)
        assert p.dim == 3 and p.nu == 5.0
        expected = 0.25 * (0.8 * np.eye(3) + 0.2 * np.ones((3, 3)))
        assert np.allclose(p.psi / (p.nu - 3 - 1), expected)
        with pytest.raises(ValueError):
            NIWPrior.from_scale(3, 1.0, nu=3.0)
        with pytest.raises(ValueError):
            NIWPrior(mean=np.zeros(2), kappa=1.0, nu=3.0, psi=np.eye(3))

    def test_sequential_updates_match_closed_form(self):
        X, _, _ = self._data()
        prior = NIWPrior.from_scale(3, 1.0)
        post = NormalInverseWishart(prior)
        for x in X:
            post.begin_round()
            post.observe(x)
        n = X.shape[0]
        xbar = X.mean(axis=0)
        S = (X - xbar).T @ (X - xbar)
        kappa = prior.kappa + n
        m = (prior.kappa * prior.mean + n * xbar) / kappa
        nu = prior.nu + n
        d = xbar - prior.mean
        psi = prior.psi + S + prior.kappa * n / kappa * np.outer(d, d)
        pm, pk, pn, pp = post.params
        assert np.allclose(pm, m) and pk == kappa and pn == nu and np.allclose(pp, psi)

    def test_posterior_recovers_mean_and_correlation(self):
        X, mu, cov = self._data(n=5000, seed=1)
        post = NormalInverseWishart(NIWPrior.from_scale(3, 1.0))
        for x in X:
            post.begin_round()
            post.observe(x)
        assert np.allclose(post.mean, mu, atol=0.06)
        assert np.allclose(post.mean_covariance, cov, atol=0.1)
        ci = post.credible_interval(0.9)
        assert ci.shape == (3, 2) and (ci[:, 0] < mu).all() and (mu < ci[:, 1]).all()

    def test_joint_samples_are_correlated(self):
        X, _, _ = self._data(n=300, seed=2)
        post = NormalInverseWishart(NIWPrior.from_scale(3, 1.0))
        for x in X:
            post.begin_round()
            post.observe(x)
        rng = np.random.default_rng(0)
        mu, sigma = post.sample(rng, size=20000)
        assert mu.shape == (20000, 3) and sigma.shape == (20000, 3, 3)
        corr = np.corrcoef(mu.T)
        assert corr[0, 1] > 0.6 and abs(corr[0, 2]) < 0.15  # arms 0 and 1 move together, 2 does not
        assert np.allclose(mu.mean(axis=0), post.mean, atol=0.03)
        assert np.allclose(sigma.mean(axis=0), post.mean_covariance, atol=0.1)

    def test_inverse_wishart_sampler_moments(self):
        rng = np.random.default_rng(0)
        psi = np.array([[2.0, 0.5], [0.5, 1.0]])
        S = sample_inverse_wishart(rng, psi, nu=7.0, size=100000)
        assert np.allclose(S.mean(axis=0), psi / (7.0 - 2 - 1), atol=0.03)
        assert np.allclose(S, np.transpose(S, (0, 2, 1)))

    def test_discount_window_and_robust(self):
        X, _, _ = self._data(n=300, seed=3)
        disc = NormalInverseWishart(NIWPrior.from_scale(3, 1.0), discount=0.9)
        win = NormalInverseWishart(NIWPrior.from_scale(3, 1.0), window=25)
        rob = NormalInverseWishart(NIWPrior.from_scale(3, 1.0), robust_df=4.0)
        for x in X:
            for p in (disc, win, rob):
                p.begin_round()
                p.observe(x)
        assert math.isclose(disc.n_eff, 10.0, rel_tol=1e-6)
        assert math.isclose(win.n_eff, 25.0)
        assert rob.robust_weight(rob.mean) > 1.0 > rob.robust_weight(rob.mean + 30.0)
        with pytest.raises(ValueError):
            disc.observe(np.zeros(2))
