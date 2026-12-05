import numpy as np
import pandas as pd
import pytest

from driftbandit.strategies import (
    BuyAndHold,
    Cash,
    CrossSectionalMomentum,
    MovingAverageTrend,
    RiskParity,
    ShortTermReversal,
    TimeSeriesMomentum,
    default_arms,
    hold_between_rebalances,
)


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    n, k = 700, 8
    drift = np.linspace(-0.0005, 0.001, k)
    rets = drift + 0.01 * rng.standard_normal((n, k))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=[f"A{i}" for i in range(k)])


@pytest.mark.parametrize("strategy", default_arms() + [Cash()], ids=lambda s: s.name)
def test_positions_are_well_formed(strategy, prices):
    pos = strategy.positions(prices)
    assert pos.shape == prices.shape
    assert list(pos.columns) == list(prices.columns)
    assert not pos.isna().any().any()
    assert (pos.abs().sum(axis=1) <= 1.0 + 1e-9).all()


@pytest.mark.parametrize("strategy", default_arms(), ids=lambda s: s.name)
def test_no_look_ahead(strategy, prices):
    """Changing prices after date d must not change positions up to d."""
    cut = 400
    pos_a = strategy.positions(prices)
    tampered = prices.copy()
    rng = np.random.default_rng(99)
    tampered.iloc[cut + 1 :] *= np.exp(0.05 * rng.standard_normal(tampered.iloc[cut + 1 :].shape))
    pos_b = strategy.positions(tampered)
    pd.testing.assert_frame_equal(pos_a.iloc[: cut + 1], pos_b.iloc[: cut + 1])


def test_buy_and_hold_equal_weight(prices):
    pos = BuyAndHold().positions(prices)
    assert np.allclose(pos.to_numpy(), 1.0 / prices.shape[1])


def test_tsmom_signs_follow_trends():
    idx = pd.bdate_range("2015-01-01", periods=400)
    up = pd.Series(np.linspace(100, 200, 400), index=idx)
    down = pd.Series(np.linspace(100, 50, 400), index=idx)
    prices = pd.DataFrame({"up": up, "down": down})
    pos = TimeSeriesMomentum(252, 21).positions(prices)
    assert (pos["up"].iloc[300:] > 0).all() and (pos["down"].iloc[300:] < 0).all()
    assert (pos.iloc[:252] == 0).all().all()  # flat until the look-back exists
    lo = TimeSeriesMomentum(252, 21, long_only=True).positions(prices)
    assert (lo["down"] == 0).all()


def test_cross_sectional_legs(prices):
    pos = CrossSectionalMomentum(252, 21, n_long=2, n_short=2, rebalance_every=1).positions(prices)
    row = pos.iloc[-1]
    assert (row > 0).sum() == 2 and (row < 0).sum() == 2
    assert np.isclose(row.abs().sum(), 1.0) and abs(row.sum()) < 1e-9  # dollar neutral


def test_reversal_is_contrarian():
    idx = pd.bdate_range("2015-01-01", periods=30)
    prices = pd.DataFrame({"a": np.linspace(100, 130, 30), "b": np.linspace(100, 70, 30), "c": 100.0}, index=idx)
    pos = ShortTermReversal(5, n_long=1, n_short=1, rebalance_every=1).positions(prices)
    assert pos["a"].iloc[-1] < 0 < pos["b"].iloc[-1]


def test_moving_average_trend_and_risk_parity(prices):
    ma = MovingAverageTrend(50, 200).positions(prices)
    assert (ma.iloc[:199] == 0).all().all()
    assert set(np.unique(np.round(ma.to_numpy() * prices.shape[1], 9))) <= {0.0, 1.0}
    rp = RiskParity(63, 21).positions(prices)
    active = rp.iloc[100:]
    assert np.allclose(active.sum(axis=1), 1.0) and (active >= 0).all().all()
    with pytest.raises(ValueError):
        MovingAverageTrend(200, 50)


def test_hold_between_rebalances():
    idx = pd.bdate_range("2020-01-01", periods=6)
    w = pd.DataFrame(np.arange(12.0).reshape(6, 2), index=idx, columns=["a", "b"])
    held = hold_between_rebalances(w, 3)
    assert held.iloc[0].tolist() == [0.0, 1.0] and held.iloc[2].tolist() == [0.0, 1.0]
    assert held.iloc[3].tolist() == [6.0, 7.0] and held.iloc[5].tolist() == [6.0, 7.0]
    pd.testing.assert_frame_equal(hold_between_rebalances(w, 1), w)


def test_default_arms_scale_legs_with_universe_size():
    big, small = default_arms(20), default_arms(5)
    assert big[2].n_long == 5 and small[2].n_long == 2 and small[3].n_short == 2
    assert [a.name for a in big] == [a.name for a in small]


def test_bundled_factor_universe_loads_and_trades():
    from driftbandit.backtest import build_arms
    from driftbandit.data import FACTOR_ETFS, load_factor_etfs

    if not FACTOR_ETFS.is_file():
        pytest.skip("Optional historical snapshot is not distributed with the source")

    prices = load_factor_etfs()
    assert prices.shape == (2264, 5) and not prices.isna().any().any()
    panel = build_arms(prices, default_arms(prices.shape[1]))
    assert panel.n_arms == 6 and panel.first_active_date() < prices.index[-1]
