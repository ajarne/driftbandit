import numpy as np
import pytest

from driftbandit.policies import (
    UCB1,
    BayesUCB,
    BetaBernoulliThompson,
    BOCPDThompson,
    DiscountedUCB,
    EpsilonGreedy,
    EqualWeight,
    FixedArm,
    FollowTheLeader,
    GaussianThompson,
    NIGThompson,
    Oracle,
    RandomPolicy,
    SlidingWindowUCB,
)
from driftbandit.posteriors import NIGPrior
from driftbandit.simulation import run_policy, trace_policy
from driftbandit.synthetic import GaussianEnv, RegimeSwitchingEnv

K = 4
PRIOR = NIGPrior.from_scale(1.0)


def all_policies(seed=0):
    return [
        BetaBernoulliThompson(K, seed=seed),
        GaussianThompson(K, sigma=1.0, seed=seed),
        NIGThompson(K, PRIOR, seed=seed),
        NIGThompson(K, PRIOR, discount=0.95, utility="sharpe", floor=0.02, seed=seed),
        NIGThompson(K, PRIOR, window=20, robust_df=4.0, utility="mean_variance", risk_aversion=0.5, seed=seed),
        BOCPDThompson(K, PRIOR, hazard=1 / 50, max_run_length=60, seed=seed),
        UCB1(K, seed=seed),
        DiscountedUCB(K, discount=0.9, seed=seed),
        SlidingWindowUCB(K, window=10, seed=seed),
        BayesUCB(K, PRIOR, seed=seed),
        EpsilonGreedy(K, 0.2, seed=seed),
        FollowTheLeader(K, window=10, criterion="mean", min_obs=1, seed=seed),
        FollowTheLeader(K, window=10, criterion="sharpe", min_obs=2, seed=seed),
        EqualWeight(K, seed=seed),
        RandomPolicy(K, seed=seed),
        FixedArm(K, 2),
        Oracle(K, lambda t: np.array([0.0, 1.0, 0.0, 0.0])),
    ]


@pytest.mark.parametrize("policy", all_policies(), ids=lambda p: p.__class__.__name__ + ":" + p.name)
def test_policy_interface(policy):
    rng = np.random.default_rng(0)
    bernoulli = isinstance(policy, BetaBernoulliThompson)
    for t in range(30):
        arm = policy.select()
        assert isinstance(arm, int) and 0 <= arm < K
        w = policy.weights()
        assert w.shape == (K,) and np.isclose(w.sum(), 1.0) and (w >= -1e-12).all()
        r = rng.integers(0, 2, size=K).astype(float) if bernoulli else rng.normal(size=K)
        if t % 3 == 0:
            policy.update_all(r)
        elif t % 3 == 1:
            policy.update(arm, r[arm])
        else:
            policy.update_many([0, arm], [r[0], r[arm]])
        assert policy.t == t + 1
    snap = policy.snapshot()
    assert isinstance(snap, dict)
    policy.reset()
    assert policy.t == 0


def test_update_all_rejects_wrong_length():
    p = NIGThompson(K, PRIOR)
    with pytest.raises(ValueError):
        p.update_all([1.0, 2.0])
    with pytest.raises(ValueError):
        p.update_many([0, 1], [1.0])


def test_weights_match_best_arm_probability():
    p = NIGThompson(2, PRIOR, n_samples=20000, seed=0)
    for _ in range(200):
        p.update_all([1.0, -1.0])
    w = p.weights()
    assert w[0] > 0.99


def test_thompson_learns_best_arm_stationary():
    env = GaussianEnv([0.0, 0.2, 0.4, 1.0], sigma=1.0)
    res = run_policy(env, lambda s: NIGThompson(K, PRIOR, seed=s), T=1500, n_seeds=8, feedback="bandit", mode="select")
    assert res.best_arm_rate()[-200:].mean() > 0.85
    # regret grows sub-linearly: second half adds less than the first half
    m = res.mean_regret()
    assert m[-1] - m[750] < m[750]


def test_full_information_learns_faster_than_bandit_feedback():
    env = GaussianEnv([0.0, 0.1, 0.2, 0.5], sigma=1.0)
    full = run_policy(env, lambda s: NIGThompson(K, PRIOR, seed=s), T=400, n_seeds=10, feedback="full")
    bandit = run_policy(env, lambda s: NIGThompson(K, PRIOR, seed=s), T=400, n_seeds=10, feedback="bandit")
    assert full.final_regret()[0] < bandit.final_regret()[0]


def test_discounting_recovers_after_regime_change():
    regimes = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    env = RegimeSwitchingEnv(regimes, change_every=400, sigma=1.0)
    stationary = run_policy(env, lambda s: NIGThompson(K, PRIOR, seed=s), T=800, n_seeds=6, feedback="full")
    discounted = run_policy(env, lambda s: NIGThompson(K, PRIOR, discount=0.95, seed=s), T=800, n_seeds=6, feedback="full")
    assert discounted.best_arm_rate()[-100:].mean() > 0.8
    assert stationary.best_arm_rate()[-100:].mean() < discounted.best_arm_rate()[-100:].mean()


def test_bocpd_detects_change_and_recovers():
    regimes = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    env = RegimeSwitchingEnv(regimes, change_every=300, sigma=0.5)
    pol = BOCPDThompson(K, NIGPrior.from_scale(0.5), hazard=1 / 100, max_run_length=400, seed=0)
    trace = trace_policy(env, pol, T=600, feedback="full", mode="select", snapshot_every=10)
    # once the regime flips, the MAP run length of the arms must reset to a small number
    rl = np.vstack([s["map_run_length"] for s in trace["snapshots"]])
    rounds = trace["snapshot_rounds"]
    just_after = rl[(rounds > 300) & (rounds <= 330)]
    assert (just_after.min(axis=1) < 40).all()
    # and the policy ends up on the new best arm
    assert (trace["chosen"][-100:] == 3).mean() > 0.8


def test_ucb_tries_every_arm_first():
    p = UCB1(K, seed=0)
    seen = set()
    for _ in range(K):
        a = p.select()
        seen.add(a)
        p.update(a, 0.0)
    assert seen == set(range(K))


def test_ucb_learns():
    env = GaussianEnv([0.0, 0.0, 0.0, 1.0], sigma=1.0)
    res = run_policy(env, lambda s: UCB1(K, seed=s), T=1500, n_seeds=5)
    assert res.best_arm_rate()[-200:].mean() > 0.8
    res = run_policy(env, lambda s: BayesUCB(K, PRIOR, seed=s), T=1500, n_seeds=5)
    assert res.best_arm_rate()[-200:].mean() > 0.8


def test_follow_the_leader_and_simple_baselines():
    ftl = FollowTheLeader(3, window=None, criterion="mean", min_obs=1)
    for _ in range(5):
        ftl.update_all([0.0, 1.0, -1.0])
    assert ftl.select() == 1 and np.allclose(ftl.weights(), [0, 1, 0])
    assert np.allclose(EqualWeight(3).weights(), [1 / 3] * 3)
    assert FixedArm(3, 2).select() == 2
    assert Oracle(3, lambda t: np.array([0.0, 0.0, 5.0])).select() == 2
    with pytest.raises(ValueError):
        FixedArm(3, 5)
    with pytest.raises(ValueError):
        EpsilonGreedy(3, 1.5)


def test_bayes_ucb_first_round_is_well_defined():
    """Regression: the first-round quantile must stay inside (0, 1) so the index is finite."""
    p = BayesUCB(3, PRIOR, seed=0)
    assert np.isfinite(p.indices()).all()
    assert 0 <= p.select() < 3


# --------------------------------------------------------------------------- #
# Joint posterior, online-learning and classical baselines
# --------------------------------------------------------------------------- #
from driftbandit.policies import Exp3, Hedge, NIWThompson, PlugInMeanVariance  # noqa: E402
from driftbandit.posteriors import NIWPrior  # noqa: E402


@pytest.mark.parametrize(
    "policy",
    [
        NIWThompson(K, NIWPrior.from_scale(K, 1.0), seed=0),
        NIWThompson(K, NIWPrior.from_scale(K, 1.0), discount=0.95, utility="sharpe", floor=0.01, seed=0),
        NIWThompson(K, NIWPrior.from_scale(K, 1.0), allocation="mean_variance", risk_aversion=2.0, seed=0),
        Hedge(K, learning_rate=0.1, scale=1.0, seed=0),
        Hedge(K, learning_rate=0.1, scale=1.0, discount=0.98, seed=0),
        Exp3(K, gamma=0.2, scale=2.0, seed=0),
        PlugInMeanVariance(K, window=20, risk_aversion=2.0, min_obs=6, seed=0),
    ],
    ids=lambda p: p.__class__.__name__ + ":" + p.name,
)
def test_full_information_policy_interface(policy):
    rng = np.random.default_rng(1)
    for t in range(40):
        arm = policy.select()
        assert 0 <= arm < K
        w = policy.weights()
        assert w.shape == (K,) and np.isclose(w.sum(), 1.0) and (w >= -1e-12).all()
        policy.update_all(rng.normal(size=K))
        assert policy.t == t + 1
    assert isinstance(policy.snapshot(), dict)
    policy.reset()
    assert policy.t == 0


def test_niw_requires_whole_vectors():
    p = NIWThompson(K, NIWPrior.from_scale(K, 1.0), seed=0)
    with pytest.raises(NotImplementedError):
        p.update(0, 1.0)
    with pytest.raises(NotImplementedError):
        p.update_many([0, 1], [1.0, 2.0])
    with pytest.raises(ValueError):
        NIWThompson(K, NIWPrior.from_scale(K + 1, 1.0))


def test_niw_learns_and_accounts_for_correlation():
    """Two identical arms and one independent, equally good arm: the joint posterior
    must not give the duplicated bet twice the capital of the lone one."""
    rng = np.random.default_rng(0)
    T = 600
    base = rng.normal(0.3, 1.0, size=T)
    other = rng.permutation(base)  # identical sample mean and variance, but uncorrelated
    worst = rng.normal(-0.3, 1.0, size=T)
    R = np.column_stack([base, base + 1e-3 * rng.normal(size=T), other, worst])
    niw = NIWThompson(4, NIWPrior.from_scale(4, 1.0), n_samples=8000, seed=0)
    nig = NIGThompson(4, PRIOR, n_samples=8000, seed=0)
    for t in range(T):
        niw.update_all(R[t])
        nig.update_all(R[t])
    w_niw, w_nig = niw.weights(), nig.weights()
    assert w_niw[3] < 0.05 and w_nig[3] < 0.05  # both drop the bad arm
    # independent posteriors treat the twins as two separate chances of being best: about 2/3 of
    # the capital between them against 1/3 for the lone arm
    assert (w_nig[0] + w_nig[1]) > 1.6 * w_nig[2]
    # the joint posterior knows the twins move together: one bet against one bet, about 1/2 each
    assert (w_niw[0] + w_niw[1]) < 1.3 * w_niw[2]


def test_hedge_tracks_leader_and_exp3_learns():
    env = GaussianEnv([0.0, 0.0, 0.0, 1.0], sigma=1.0)
    hedge = run_policy(env, lambda s: Hedge(K, learning_rate=0.05, seed=s), T=800, n_seeds=5, feedback="full", mode="allocate")
    assert hedge.best_arm_rate()[-100:].mean() > 0.9
    exp3 = run_policy(env, lambda s: Exp3(K, gamma=0.1, scale=3.0, seed=s), T=3000, n_seeds=5, feedback="bandit", mode="select")
    assert exp3.best_arm_rate()[-300:].mean() > 0.5
    with pytest.raises(ValueError):
        Hedge(K, learning_rate=-1.0)
    with pytest.raises(ValueError):
        Exp3(K, gamma=0.0)


def test_plug_in_mean_variance_prefers_better_arm():
    p = PlugInMeanVariance(3, window=50, risk_aversion=1.0, min_obs=10)
    rng = np.random.default_rng(0)
    assert np.allclose(p.weights(), 1 / 3)  # equal weight until enough data
    for _ in range(50):
        p.update_all(rng.normal([0.5, 0.0, -0.5], 0.5))
    w = p.weights()
    assert w[0] > 0.9 and w[2] < 1e-6 and np.isclose(w.sum(), 1.0)
