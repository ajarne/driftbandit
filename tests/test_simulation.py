import numpy as np
import pytest

from driftbandit.policies import NIGThompson, Oracle, RandomPolicy
from driftbandit.posteriors import NIGPrior
from driftbandit.simulation import compare_policies, run_policy, trace_policy
from driftbandit.synthetic import GaussianEnv, RegimeSwitchingEnv, StudentTEnv, market_like_means, student_t_noise


def test_market_like_means():
    m = market_like_means([1.0, 0.5], periods_per_year=252, vol=0.01)
    assert np.allclose(m, [0.01 / np.sqrt(252), 0.005 / np.sqrt(252)])


def test_student_t_noise_unit_variance():
    rng = np.random.default_rng(0)
    x = student_t_noise(rng, df=4.0, size=400000)
    assert abs(x.std() - 1.0) < 0.03
    with pytest.raises(ValueError):
        student_t_noise(rng, df=2.0, size=10)


def test_regime_switching_schedule():
    env = RegimeSwitchingEnv([[1, 0], [0, 1], [2, 0]], change_every=10)
    assert env.regime_at(0) == 0 and env.regime_at(10) == 1 and env.regime_at(25) == 2 and env.regime_at(30) == 0
    assert env.change_points(35) == [10, 20, 30]
    env2 = RegimeSwitchingEnv([[1, 0], [0, 1]], change_times=[5, 12])
    assert env2.regime_at(4) == 0 and env2.regime_at(5) == 1 and env2.regime_at(12) == 0
    assert env2.best(5) == 1


def test_run_policy_shapes_and_oracle_zero_regret():
    env = GaussianEnv([0.0, 1.0, 0.5], sigma=1.0)
    res = run_policy(env, lambda s: Oracle(3, env.means, seed=s), T=50, n_seeds=3)
    assert res.regret.shape == (3, 50) and res.weight_on_best.shape == (3, 50)
    assert np.allclose(res.regret, 0.0) and np.allclose(res.weight_on_best, 1.0)
    rnd = run_policy(env, lambda s: RandomPolicy(3, seed=s), T=300, n_seeds=5)
    m = rnd.mean_regret()
    assert np.all(np.diff(m) >= -1e-12)
    # random policy: regret per round = mean gap = (1 + 0 + 0.5)/3
    assert abs(m[-1] / 300 - 0.5) < 0.1


def _ts_factory(seed):  # module-level so that it can be pickled for worker processes
    return NIGThompson(2, NIGPrior.from_scale(1.0), seed=seed)


def test_run_policy_parallel_matches_serial():
    env = StudentTEnv([0.0, 0.3], sigma=1.0, df=3.0)
    a = run_policy(env, _ts_factory, T=100, n_seeds=4, n_jobs=1)
    b = run_policy(env, _ts_factory, T=100, n_seeds=4, n_jobs=2)
    assert np.allclose(a.regret, b.regret)


def test_compare_and_trace():
    env = GaussianEnv([0.0, 0.5], sigma=1.0)
    out = compare_policies(env, {"ts": lambda s: NIGThompson(2, NIGPrior.from_scale(1.0), seed=s)}, T=30, n_seeds=2, verbose=False)
    assert set(out) == {"ts"} and out["ts"].name == "ts"
    tr = trace_policy(env, NIGThompson(2, NIGPrior.from_scale(1.0), seed=0), T=40, snapshot_every=10)
    assert tr["chosen"].shape == (40,) and tr["weights"].shape == (40, 2)
    assert len(tr["snapshots"]) == 4 and tr["true_means"].shape == (40, 2)
    tr2 = trace_policy(env, NIGThompson(2, NIGPrior.from_scale(1.0), seed=0), T=10, feedback="bandit", mode="allocate")
    assert np.allclose(tr2["weights"].sum(axis=1), 1.0)


# --------------------------------------------------------------------------- #
# Synthetic regime-switching markets
# --------------------------------------------------------------------------- #
from driftbandit.synthetic import DEFAULT_REGIMES, MarketRegime, simulate_market  # noqa: E402


def test_simulate_market_shapes_and_regimes():
    prices, regimes = simulate_market(n_assets=6, n_days=800, seed=0)
    assert prices.shape == (800, 6) and (prices > 0).all().all()
    assert regimes.index.equals(prices.index)
    assert set(regimes.unique()) <= {r.name for r in DEFAULT_REGIMES}
    assert regimes.nunique() >= 2  # the chain actually switches in 800 days
    # reproducible
    p2, r2 = simulate_market(n_assets=6, n_days=800, seed=0)
    assert np.allclose(prices.to_numpy(), p2.to_numpy()) and r2.equals(regimes)
    with pytest.raises(ValueError):
        simulate_market(5, 100, fixed_regime="sideways")


def test_fixed_regimes_have_the_intended_character():
    def ann(prices):
        r = np.log(prices).diff().dropna()
        return r.mean().mean() * 252, r.std().mean() * np.sqrt(252), r.corr().to_numpy()[np.triu_indices(5, 1)].mean()

    bull, _ = simulate_market(5, 252 * 6, seed=1, fixed_regime="bull")
    crash, _ = simulate_market(5, 252 * 6, seed=1, fixed_regime="crash")
    mu_b, vol_b, corr_b = ann(bull)
    mu_c, vol_c, corr_c = ann(crash)
    assert mu_b > 0 > mu_c
    assert vol_c > vol_b and corr_c > corr_b
    # mean reversion: weekly returns negatively autocorrelated in the "meanrev" regime, not in "bull"
    mr, _ = simulate_market(5, 252 * 6, seed=2, fixed_regime="meanrev")
    weekly = np.log(mr).diff(5).iloc[::5].dropna()
    ac = np.mean([weekly[c].autocorr(1) for c in weekly.columns])
    weekly_b = np.log(bull).diff(5).iloc[::5].dropna()
    ac_b = np.mean([weekly_b[c].autocorr(1) for c in weekly_b.columns])
    assert ac < -0.1 and ac > -1.0 and abs(ac_b) < 0.1


def test_custom_regimes_and_transitions():
    regs = (MarketRegime("a", 0.05, 0.0, 0.1, 0.2, 0.0, 50), MarketRegime("b", -0.05, 0.0, 0.3, 0.6, 0.0, 50))
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    prices, regimes = simulate_market(3, 600, seed=0, regimes=regs, transitions=P)
    assert set(regimes.unique()) == {"a", "b"}
    with pytest.raises(ValueError):
        simulate_market(3, 100, regimes=regs, transitions=np.eye(3))
