import numpy as np
import pandas as pd
import pytest

from driftbandit.backtest import (
    bootstrap_sharpe,
    bootstrap_sharpe_difference,
    build_arms,
    deflated_sharpe_ratio,
    permute_arm_labels,
    placebo_test,
    run_bandit,
    sharpe,
    sharpe_by_period,
    walk_forward_select,
)
from driftbandit.backtest.stats import stationary_bootstrap_indices
from driftbandit.policies import EqualWeight, FollowTheLeader
from driftbandit.strategies import BuyAndHold, MovingAverageTrend, RiskParity, TimeSeriesMomentum


@pytest.fixture(scope="module")
def series():
    idx = pd.bdate_range("2010-01-01", periods=2520)
    rng = np.random.default_rng(0)
    good = pd.Series(0.0015 + 0.01 * rng.standard_normal(2520), index=idx, name="good")
    flat = pd.Series(0.0000 + 0.01 * rng.standard_normal(2520), index=idx, name="flat")
    return good, flat


def test_stationary_bootstrap_indices_cover_range_and_keep_blocks():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(1000, mean_block=20.0, rng=rng)
    assert idx.shape == (1000,) and idx.min() >= 0 and idx.max() < 1000
    # consecutive indices inside a block differ by one (mod n)
    steps = (np.diff(idx) % 1000)
    assert (steps == 1).mean() > 0.9
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, 0.5, rng)


def test_bootstrap_sharpe_interval_contains_truth(series):
    good, flat = series
    out = bootstrap_sharpe(pd.concat([good, flat], axis=1), n_boot=300, mean_block=10, seed=1)
    assert list(out.index) == ["good", "flat"]
    true_good = 0.0015 / 0.01 * np.sqrt(252)
    assert out.loc["good", "CI low"] < true_good < out.loc["good", "CI high"]
    assert out.loc["flat", "CI low"] < 0.0 < out.loc["flat", "CI high"]
    assert out.attrs["samples"].shape == (300, 2)


def test_bootstrap_sharpe_difference(series):
    good, flat = series
    d = bootstrap_sharpe_difference(good, flat, n_boot=300, mean_block=10, seed=2)
    assert d["CI low"] < d["difference"] < d["CI high"]
    assert d["difference"] > 0.5 and d["p_value"] < 0.05
    same = bootstrap_sharpe_difference(good, good, n_boot=50, seed=3)
    assert same["difference"] == 0.0 and same["p_value"] == 1.0


def test_deflated_sharpe_ratio(series):
    good, flat = series
    many_trials = list(np.random.default_rng(0).normal(0.0, 1.0, size=200))
    d = deflated_sharpe_ratio(good, many_trials)
    assert d["n_trials"] == 200 and d["expected_max_sharpe_annual"] > 2.0
    assert 0.0 <= d["deflated_sharpe_ratio"] <= 1.0
    few = deflated_sharpe_ratio(good, [0.9, 0.95, 1.0])
    assert few["deflated_sharpe_ratio"] > d["deflated_sharpe_ratio"]
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(good, [1.0])


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    n, k = 1800, 6
    rets = 0.0003 + 0.012 * rng.standard_normal((n, k))
    idx = pd.bdate_range("2011-01-03", periods=n)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=list("ABCDEF"))
    return build_arms(prices, [BuyAndHold(), TimeSeriesMomentum(126, 5), MovingAverageTrend(20, 60), RiskParity(40, 10)],
                      vol_lookback=40)


def test_permute_arm_labels_preserves_cross_section_and_ew(panel):
    rng = np.random.default_rng(0)
    shuffled = permute_arm_labels(panel, rng, freq="YE")
    # every row of returns is a permutation of the original row
    a = np.sort(panel.returns.to_numpy(), axis=1)
    b = np.sort(shuffled.returns.to_numpy(), axis=1)
    assert np.allclose(a, b)
    assert set(shuffled.positions) == set(panel.names)
    # something actually moved
    assert not np.allclose(panel.returns.to_numpy(), shuffled.returns.to_numpy())
    # equal weight is invariant under the permutation (asset-level positions are the average)
    ew_a = run_bandit(panel, EqualWeight(4), rebalance_every=5, keep_snapshots=False)
    ew_b = run_bandit(shuffled, EqualWeight(4), rebalance_every=5, keep_snapshots=False)
    assert np.allclose(ew_a.returns.to_numpy(), ew_b.returns.to_numpy(), atol=1e-12)


def test_placebo_test_runs(panel):
    ftl = run_bandit(panel, FollowTheLeader(4, window=20), rebalance_every=5, keep_snapshots=False)
    ew = run_bandit(panel, EqualWeight(4), rebalance_every=5, keep_snapshots=False)
    res = placebo_test(panel, lambda s: FollowTheLeader(4, window=20, seed=s), ftl.returns, ew.returns,
                       n_permutations=4, freq="QE", rebalance_every=5)
    assert res.placebo.shape == (4,) and 0.0 <= res.p_value <= 1.0
    assert set(res.summary) >= {"observed_sharpe", "placebo_mean", "p_value"}


def test_walk_forward_select_uses_only_the_past():
    idx = pd.bdate_range("2000-01-03", periods=252 * 8)
    rng = np.random.default_rng(0)
    # candidate A is good for the first 4 years, candidate B for the last 4
    a = np.where(np.arange(len(idx)) < 252 * 4, 0.001, -0.001) + 0.01 * rng.standard_normal(len(idx))
    b = -np.where(np.arange(len(idx)) < 252 * 4, 0.001, -0.001) + 0.01 * rng.standard_normal(len(idx))
    cands = pd.DataFrame({"A": a, "B": b}, index=idx)
    wf = walk_forward_select(cands, min_history_years=1.0, lookback_years=1.0)
    assert wf.returns.index.equals(idx) and not wf.returns.isna().any()
    choices = wf.choices
    assert choices.iloc[0] == "equal weight (warm-up)"
    # once B becomes better, the selector follows with a one-year lag (it only sees the past)
    assert choices.iloc[2] == "A" and choices.iloc[-1] == "B" and choices.iloc[4] == "A"
    assert sharpe(wf.returns) > 0


def test_sharpe_by_period(series):
    good, flat = series
    tab = sharpe_by_period(pd.concat([good, flat], axis=1), years=5)
    assert tab.shape[0] == 2 and tab.shape[1] >= 1
