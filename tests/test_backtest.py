import numpy as np
import pandas as pd
import pytest

from driftbandit.backtest import (
    build_arms,
    max_drawdown,
    position_returns,
    probabilistic_sharpe_ratio,
    realised_regret,
    run_bandit,
    sharpe,
    summary,
    vol_target,
)
from driftbandit.backtest.engine import period_reward
from driftbandit.policies import EqualWeight, FixedArm, NIGThompson
from driftbandit.posteriors import NIGPrior
from driftbandit.strategies import BuyAndHold, MovingAverageTrend, RiskParity, TimeSeriesMomentum


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(7)
    n, k = 1500, 6
    rets = 0.0003 + 0.012 * rng.standard_normal((n, k))
    idx = pd.bdate_range("2012-01-02", periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=list("ABCDEF"))


@pytest.fixture(scope="module")
def panel(prices):
    return build_arms(prices, [BuyAndHold(), TimeSeriesMomentum(126, 5), MovingAverageTrend(20, 60), RiskParity(40, 10)],
                      target_vol=0.10, vol_lookback=40, cost_bps=10.0)


def test_position_returns_hand_example():
    idx = pd.bdate_range("2020-01-01", periods=4)
    pos = pd.DataFrame({"x": [0.0, 1.0, 1.0, 0.5], "y": [0.0, 0.0, 0.5, 0.5]}, index=idx)
    r = pd.DataFrame({"x": [0.0, 0.01, 0.02, -0.01], "y": [0.0, 0.03, -0.02, 0.04]}, index=idx)
    gross, turnover, net = position_returns(pos, r, cost_bps=100.0)  # 1% per unit traded
    # day 2 earns day-1 positions: 1.0*0.02 + 0*(-0.02) = 0.02 ; turnover day 2 = |1-1| + |0.5-0| = 0.5
    assert np.isclose(gross.iloc[2], 0.02) and np.isclose(turnover.iloc[2], 0.5)
    assert np.isclose(net.iloc[2], 0.02 - 0.01 * 0.5)
    # day 3 earns 1.0*(-0.01) + 0.5*0.04 = 0.01 ; turnover = |0.5-1| + |0.5-0.5| = 0.5
    assert np.isclose(gross.iloc[3], 0.01) and np.isclose(net.iloc[3], 0.01 - 0.005)
    assert gross.iloc[0] == 0.0 and turnover.iloc[0] == 0.0


def test_vol_target_hits_target(prices):
    rets = prices.pct_change().fillna(0.0)
    raw = BuyAndHold().positions(prices)
    scaled, scale = vol_target(raw, rets, target_vol=0.10, lookback=60, max_leverage=5.0)
    assert (scale.iloc[:59] == 0).all()
    gross, _, _ = position_returns(scaled, rets, 0.0)
    realised = gross.iloc[100:].std() * np.sqrt(252)
    assert 0.07 < realised < 0.13


def test_build_arms_layout(panel):
    assert panel.n_arms == 4
    assert panel.returns.shape[1] == 4 and not panel.returns.isna().any().any()
    first = panel.first_active_date()
    assert set(panel.positions) == set(panel.names)
    for name in panel.names:
        active = panel.positions[name].abs().sum(axis=1) > 0
        own_first = active.idxmax()
        assert own_first <= first
        # nothing is earned (or paid) before the arm holds its first position
        assert panel.returns[name].loc[:own_first].iloc[:-1].abs().sum() == 0.0
        assert panel.returns[name].loc[own_first] <= 0.0  # the first day only pays the entry cost


def test_period_reward_kinds():
    df = pd.DataFrame({"a": [0.01, 0.02], "b": [-0.01, 0.0]})
    assert np.allclose(period_reward(df, "compound"), [1.01 * 1.02 - 1, -0.01])
    assert np.allclose(period_reward(df, "sum"), [0.03, -0.01])
    assert np.allclose(period_reward(df, "mean"), [0.015, -0.005])
    with pytest.raises(ValueError):
        period_reward(df, "median")


def test_fixed_arm_reproduces_arm_returns(panel):
    run = run_bandit(panel, FixedArm(4, 1), rebalance_every=5)
    arm = panel.returns.loc[run.returns.index, panel.names[1]]
    pd.testing.assert_series_equal(run.returns.iloc[1:], arm.iloc[1:], check_names=False)
    assert np.allclose(run.weights.to_numpy(), np.eye(4)[1])


def test_equal_weight_gross_is_average_of_arms(panel):
    run = run_bandit(panel, EqualWeight(4), rebalance_every=21)
    avg = panel.gross_returns.loc[run.returns.index].mean(axis=1)
    assert np.allclose(run.gross_returns.iloc[1:], avg.iloc[1:])


def test_weights_and_rewards_shapes(panel):
    pol = NIGThompson(4, NIGPrior.from_scale(0.015), n_samples=200, seed=1)
    run = run_bandit(panel, pol, rebalance_every=10, feedback="full", mode="allocate")
    assert np.allclose(run.weights.sum(axis=1), 1.0)
    T = len(run.returns)
    assert run.rewards.shape == (int(np.ceil(T / 10)), 4)
    assert run.period_dates.is_monotonic_increasing
    assert len(run.snapshots) == run.rewards.shape[0]
    # the weights change only at period boundaries
    changes = (run.weights.diff().abs().sum(axis=1) > 1e-12).to_numpy()
    assert not changes[np.arange(T) % 10 != 0].any()


def test_bandit_feedback_and_select_mode(panel):
    pol = NIGThompson(4, NIGPrior.from_scale(0.015), seed=3)
    run = run_bandit(panel, pol, rebalance_every=10, feedback="bandit", mode="select")
    assert set(np.unique(run.weights.to_numpy())) <= {0.0, 1.0}
    assert np.allclose(run.weights.sum(axis=1), 1.0)


def test_no_look_ahead_in_run_bandit(panel):
    """Perturbing arm returns after a date must not change earlier allocations."""
    cut = panel.returns.index[900]
    pol_a = NIGThompson(4, NIGPrior.from_scale(0.015), n_samples=300, seed=11)
    run_a = run_bandit(panel, pol_a, rebalance_every=5)
    import copy

    tampered = copy.copy(panel)
    rng = np.random.default_rng(5)
    rets = panel.returns.copy()
    rets.loc[cut:] = 0.02 * rng.standard_normal(rets.loc[cut:].shape)
    tampered.returns = rets
    pol_b = NIGThompson(4, NIGPrior.from_scale(0.015), n_samples=300, seed=11)
    run_b = run_bandit(tampered, pol_b, rebalance_every=5)
    before = run_a.weights.loc[:cut].index[:-1]
    pd.testing.assert_frame_equal(run_a.weights.loc[before], run_b.weights.loc[before])


def test_invalid_arguments(panel):
    with pytest.raises(ValueError):
        run_bandit(panel, EqualWeight(3))
    with pytest.raises(ValueError):
        run_bandit(panel, EqualWeight(4), feedback="partial")
    with pytest.raises(ValueError):
        run_bandit(panel, EqualWeight(4), mode="hybrid")


def test_metrics():
    idx = pd.bdate_range("2020-01-01", periods=504)
    r = pd.Series(0.0004 + 0.01 * np.random.default_rng(0).standard_normal(504), index=idx)
    s = sharpe(r)
    assert np.isclose(s, r.mean() / r.std() * np.sqrt(252))
    path = pd.Series([0.1, -0.5, 0.2, 0.0], index=idx[:4])
    assert np.isclose(max_drawdown(path), -0.5)
    psr = probabilistic_sharpe_ratio(r, 0.0)
    assert 0.0 <= psr <= 1.0
    table = summary(pd.DataFrame({"a": r, "b": -r}))
    assert list(table.index) == ["a", "b"] and "Sharpe" in table.columns
    arms = pd.DataFrame({"a": r, "b": r * 0.5})
    reg = realised_regret(r * 0.8, arms)
    assert reg.iloc[-1] > 0
