"""The strategy zoo: six classic rules that play the role of bandit arms.

Each one is deliberately simple and well known - the point of the project is
the *allocation* across them, not the strategies themselves.  Where a strategy
needs a look-back of ``L`` days it is flat for the first ``L`` days.

=====================  =========================================================
Arm                    Rule
=====================  =========================================================
BuyAndHold             equal weight, long only
TimeSeriesMomentum     long assets that went up over the past year, short the
                       ones that went down (skipping the most recent month)
CrossSectionalMomentum long the best recent performers, short the worst
                       (dollar neutral), rebalanced monthly
ShortTermReversal      long last week's losers, short last week's winners,
                       rebalanced weekly
MovingAverageTrend     long an asset while its 50-day average is above its
                       200-day average, otherwise flat
RiskParity             long only, weights inversely proportional to volatility
Cash                   does nothing (a useful "safe" arm)
=====================  =========================================================
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, hold_between_rebalances, normalise_gross

__all__ = [
    "BuyAndHold",
    "TimeSeriesMomentum",
    "CrossSectionalMomentum",
    "ShortTermReversal",
    "MovingAverageTrend",
    "RiskParity",
    "Cash",
    "default_arms",
]


class BuyAndHold(Strategy):
    """Equal-weight, long-only, rebalanced daily to equal weights."""

    name = "Buy&Hold"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        n = prices.shape[1]
        w = pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)
        return w.where(prices.notna(), 0.0)


class Cash(Strategy):
    """Hold nothing."""

    name = "Cash"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(0.0, index=prices.index, columns=prices.columns)


class TimeSeriesMomentum(Strategy):
    """Sign of each asset's own past return (Moskowitz, Ooi & Pedersen 2012).

    ``signal_t = sign( P_{t-skip} / P_{t-lookback} - 1 )``; positions are
    ``signal / n_assets`` so the gross exposure is one when every asset has a
    signal.  ``long_only=True`` replaces shorts by cash.
    """

    def __init__(self, lookback: int = 252, skip: int = 21, long_only: bool = False):
        self.lookback, self.skip, self.long_only = int(lookback), int(skip), bool(long_only)
        self.name = f"TSMOM({lookback}{'L' if long_only else ''})"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        past = prices.shift(self.skip) / prices.shift(self.lookback) - 1.0
        sig = np.sign(past)
        if self.long_only:
            sig = sig.clip(lower=0.0)
        w = sig / prices.shape[1]
        return w.fillna(0.0)


class CrossSectionalMomentum(Strategy):
    """Rank assets by past return; long the top ``n_long``, short the bottom
    ``n_short``, equal weight within each leg, gross exposure one.
    Rebalanced every ``rebalance_every`` days."""

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        n_long: int = 5,
        n_short: int = 5,
        rebalance_every: int = 21,
    ):
        self.lookback, self.skip = int(lookback), int(skip)
        self.n_long, self.n_short = int(n_long), int(n_short)
        self.rebalance_every = int(rebalance_every)
        self.name = f"XSMOM({lookback})"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        past = prices.shift(self.skip) / prices.shift(self.lookback) - 1.0
        ranks = past.rank(axis=1, method="first")  # 1 = worst
        n = past.notna().sum(axis=1)
        long_leg = ranks.gt(n.sub(self.n_long), axis=0) & past.notna()
        short_leg = ranks.le(self.n_short) & past.notna()
        w = long_leg.astype(float) - short_leg.astype(float)
        w = normalise_gross(w, 1.0)
        return hold_between_rebalances(w, self.rebalance_every)


class ShortTermReversal(Strategy):
    """Long last ``lookback`` days' losers, short the winners (Jegadeesh 1990).
    Rebalanced every ``rebalance_every`` days (weekly by default)."""

    def __init__(self, lookback: int = 5, n_long: int = 5, n_short: int = 5, rebalance_every: int = 5):
        self.lookback = int(lookback)
        self.n_long, self.n_short = int(n_long), int(n_short)
        self.rebalance_every = int(rebalance_every)
        self.name = f"Reversal({lookback})"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        past = prices / prices.shift(self.lookback) - 1.0
        ranks = past.rank(axis=1, method="first")
        n = past.notna().sum(axis=1)
        losers = ranks.le(self.n_long) & past.notna()
        winners = ranks.gt(n.sub(self.n_short), axis=0) & past.notna()
        w = losers.astype(float) - winners.astype(float)
        w = normalise_gross(w, 1.0)
        return hold_between_rebalances(w, self.rebalance_every)


class MovingAverageTrend(Strategy):
    """Long ``1/n`` in each asset whose fast moving average is above its slow
    one; otherwise flat in that asset."""

    def __init__(self, fast: int = 50, slow: int = 200):
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        self.fast, self.slow = int(fast), int(slow)
        self.name = f"MA({fast}/{slow})"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        ma_fast = prices.rolling(self.fast, min_periods=self.fast).mean()
        ma_slow = prices.rolling(self.slow, min_periods=self.slow).mean()
        on = (ma_fast > ma_slow).astype(float)
        return (on / prices.shape[1]).fillna(0.0)


class RiskParity(Strategy):
    """Long-only inverse-volatility weights (sum to one), rebalanced monthly."""

    def __init__(self, lookback: int = 63, rebalance_every: int = 21):
        self.lookback = int(lookback)
        self.rebalance_every = int(rebalance_every)
        self.name = f"RiskParity({lookback})"

    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        rets = prices.pct_change()
        vol = rets.rolling(self.lookback, min_periods=self.lookback).std()
        inv = 1.0 / vol
        w = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
        return hold_between_rebalances(w, self.rebalance_every)


def default_arms(n_assets: int = 20) -> list[Strategy]:
    """The six arms used throughout the thesis.

    The cross-sectional arms go long/short the top/bottom quarter of the
    universe (5 names of 20; at least 2), so the same recipe works on the
    smaller factor-ETF universe.
    """
    legs = max(2, int(n_assets) // 4)
    return [
        BuyAndHold(),
        TimeSeriesMomentum(252, 21),
        CrossSectionalMomentum(252, 21, legs, legs, 21),
        ShortTermReversal(5, legs, legs, 5),
        MovingAverageTrend(50, 200),
        RiskParity(63, 21),
    ]
