"""Walk-forward backtest engine.

Two stages:

1. :func:`build_arms` turns a list of strategies into a panel of daily
   net returns, one column per arm, all scaled to the same target volatility
   and charged the same transaction costs.  These are the *rewards* the
   bandit will see.

2. :func:`run_bandit` walks a policy through time.  Every ``rebalance_every``
   trading days it asks the policy for an allocation over arms, holds it for
   the period, observes each arm's period return, updates the policy, and
   moves on.  Costs are charged on the **asset-level** trades implied by the
   combined allocation, so switching from one arm to another is paid for
   exactly once.

Timing convention (used consistently for arms and for the bandit):

* ``pos[t]`` is the position decided at the close of day ``t`` using data up
  to ``t``; it earns the return of day ``t + 1``.
* turnover on day ``t`` is ``sum |pos[t] - pos[t-1]|`` and its cost is
  charged on day ``t``.
* the policy decides the allocation for a period at the close of the last day
  of the previous period, after observing that period's rewards.  Nothing in
  the loop can see the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..policies.base import Policy, one_hot
from ..strategies.base import Strategy
from .metrics import TRADING_DAYS

__all__ = ["ArmPanel", "BanditRun", "build_arms", "run_bandit", "vol_target", "position_returns"]


# --------------------------------------------------------------------------- #
# Stage 1: strategies -> arm returns
# --------------------------------------------------------------------------- #
def position_returns(
    positions: pd.DataFrame, asset_returns: pd.DataFrame, cost_bps: float
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Gross return, turnover and net return of a position panel.

    ``positions`` are decided at the close of each day and applied to the next
    day's ``asset_returns``.
    """
    pos = positions.fillna(0.0)
    gross = (pos.shift(1) * asset_returns).sum(axis=1)
    turnover = (pos - pos.shift(1)).abs().sum(axis=1)
    net = gross - cost_bps / 1e4 * turnover
    gross.iloc[0] = net.iloc[0] = 0.0
    turnover.iloc[0] = 0.0
    return gross, turnover, net


def vol_target(
    positions: pd.DataFrame,
    asset_returns: pd.DataFrame,
    target_vol: float = 0.10,
    lookback: int = 63,
    max_leverage: float = 2.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Scale a position panel so the strategy runs at ``target_vol`` a year.

    The scale on day ``t`` uses the realised volatility of the *unscaled*
    strategy over the last ``lookback`` days ending at ``t`` - information
    available at the close of ``t``.  Until ``lookback`` days of history exist
    the strategy stays flat.
    """
    raw, _, _ = position_returns(positions, asset_returns, cost_bps=0.0)
    realised = raw.rolling(lookback, min_periods=lookback).std(ddof=1) * np.sqrt(TRADING_DAYS)
    scale = (target_vol / realised).clip(upper=max_leverage)
    scale = scale.where(realised > 0, 0.0).fillna(0.0)
    return positions.mul(scale, axis=0), scale


@dataclass
class ArmPanel:
    """Daily returns and positions of every arm."""

    returns: pd.DataFrame  # net daily returns (T x K)
    gross_returns: pd.DataFrame
    turnover: pd.DataFrame
    positions: dict[str, pd.DataFrame]  # arm -> (T x assets) positions after vol targeting
    asset_returns: pd.DataFrame
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return list(self.returns.columns)

    @property
    def n_arms(self) -> int:
        return self.returns.shape[1]

    def first_active_date(self) -> pd.Timestamp:
        """First date from which *every* arm holds a position."""
        firsts = []
        for name in self.names:
            active = self.positions[name].abs().sum(axis=1) > 0
            if not active.any():
                raise ValueError(f"arm {name!r} never trades")
            firsts.append(active.idxmax())
        return max(firsts)


def build_arms(
    prices: pd.DataFrame,
    strategies: list[Strategy],
    target_vol: float = 0.10,
    vol_lookback: int = 63,
    max_leverage: float = 2.5,
    cost_bps: float = 10.0,
) -> ArmPanel:
    """Run every strategy on the price panel and collect arm returns."""
    prices = prices.sort_index()
    asset_returns = prices.pct_change().fillna(0.0)
    rets, gross, turns, pos = {}, {}, {}, {}
    for strat in strategies:
        raw = strat.positions(prices).reindex(index=prices.index, columns=prices.columns).fillna(0.0)
        scaled, _ = vol_target(raw, asset_returns, target_vol, vol_lookback, max_leverage)
        g, to, n = position_returns(scaled, asset_returns, cost_bps)
        rets[strat.name], gross[strat.name], turns[strat.name], pos[strat.name] = n, g, to, scaled
    return ArmPanel(
        returns=pd.DataFrame(rets),
        gross_returns=pd.DataFrame(gross),
        turnover=pd.DataFrame(turns),
        positions=pos,
        asset_returns=asset_returns,
        config={
            "target_vol": target_vol,
            "vol_lookback": vol_lookback,
            "max_leverage": max_leverage,
            "cost_bps": cost_bps,
        },
    )


# --------------------------------------------------------------------------- #
# Stage 2: policy -> allocation over arms
# --------------------------------------------------------------------------- #
@dataclass
class BanditRun:
    """Everything produced by one walk-forward run of a policy."""

    name: str
    weights: pd.DataFrame  # weights in force for each day's return (T x K)
    returns: pd.Series  # net daily portfolio returns
    gross_returns: pd.Series
    turnover: pd.Series  # asset-level turnover
    rewards: pd.DataFrame  # period rewards seen by the policy (periods x K)
    period_dates: pd.DatetimeIndex  # last day of each period
    snapshots: list[dict[str, Any]]
    config: dict[str, Any] = field(default_factory=dict)

    def snapshot_frame(self, key: str = "mean") -> pd.DataFrame:
        """Stack one snapshot field across periods into a DataFrame."""
        if not self.snapshots or key not in self.snapshots[0]:
            return pd.DataFrame(index=self.period_dates)
        return pd.DataFrame(
            np.vstack([s[key] for s in self.snapshots]), index=self.period_dates, columns=self.weights.columns
        )


def period_reward(arm_returns: pd.DataFrame, kind: str = "compound") -> np.ndarray:
    """Collapse the daily returns of one period into one reward per arm."""
    if kind == "compound":
        return ((1.0 + arm_returns).prod() - 1.0).to_numpy()
    if kind == "sum":
        return arm_returns.sum().to_numpy()
    if kind == "mean":
        return arm_returns.mean().to_numpy()
    raise ValueError(f"unknown reward kind: {kind!r}")


def run_bandit(
    panel: ArmPanel,
    policy: Policy,
    rebalance_every: int = 5,
    feedback: str = "full",
    mode: str = "allocate",
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
    reward_kind: str = "compound",
    cost_bps: float | None = None,
    keep_snapshots: bool = True,
    name: str | None = None,
) -> BanditRun:
    """Walk ``policy`` forward through the arm panel.

    Parameters
    ----------
    rebalance_every:
        Length of a decision period in trading days.
    feedback:
        ``"full"`` - the policy observes every arm's period reward (paper
        strategies make this possible);  ``"bandit"`` - only the arms that
        received capital are observed.
    mode:
        ``"allocate"`` - use ``policy.weights()``;  ``"select"`` - put all
        capital in ``policy.select()``.
    start, end:
        Evaluation window; defaults to the first date on which every arm is
        active, through the end of the data.
    reward_kind:
        How a period's daily returns are turned into one reward
        (``"compound"``, ``"sum"`` or ``"mean"``).
    cost_bps:
        Transaction cost per unit of asset-level turnover (defaults to the
        panel's cost).
    """
    if policy.n_arms != panel.n_arms:
        raise ValueError("policy and panel disagree on the number of arms")
    cost = panel.config.get("cost_bps", 10.0) if cost_bps is None else cost_bps
    start = panel.first_active_date() if start is None else pd.Timestamp(start)
    idx = panel.returns.loc[start:end].index
    R = panel.returns.loc[idx]
    T, K = R.shape
    L = int(rebalance_every)
    if L < 1:
        raise ValueError("rebalance_every must be >= 1")

    W = np.zeros((T, K))
    rewards, period_dates, snaps = [], [], []
    for p0 in range(0, T, L):
        p1 = min(p0 + L, T)
        if mode == "allocate":
            w = np.asarray(policy.weights(), dtype=float)
        elif mode == "select":
            w = one_hot(policy.select(), K)
        else:
            raise ValueError("mode must be 'allocate' or 'select'")
        if w.shape != (K,) or not np.isfinite(w).all() or w.min() < -1e-12:
            raise ValueError("policy returned an invalid weight vector")
        W[p0:p1] = w
        r = period_reward(R.iloc[p0:p1], reward_kind)
        if feedback == "full":
            policy.update_all(r)
        elif feedback == "bandit":
            observed = np.flatnonzero(w > 1e-9)
            policy.update_many(observed, r[observed])
        else:
            raise ValueError("feedback must be 'full' or 'bandit'")
        rewards.append(r)
        period_dates.append(idx[p1 - 1])
        if keep_snapshots:
            snaps.append(policy.snapshot())

    weights = pd.DataFrame(W, index=idx, columns=R.columns)

    # ---- asset-level accounting ------------------------------------------- #
    # Q[t] = positions held at the close of day t  = sum_k W[t+1, k] * pos_k[t]
    assets = panel.asset_returns.columns
    W_next = weights.shift(-1).ffill()  # weights in force for the *next* day's return
    Q = pd.DataFrame(0.0, index=idx, columns=assets)
    for k, name_k in enumerate(R.columns):
        Q += panel.positions[name_k].loc[idx].mul(W_next.iloc[:, k], axis=0)
    asset_r = panel.asset_returns.loc[idx]
    gross = (Q.shift(1) * asset_r).sum(axis=1)
    turnover = (Q - Q.shift(1)).abs().sum(axis=1)
    # on the first day we must establish the whole book
    turnover.iloc[0] = Q.iloc[0].abs().sum()
    gross.iloc[0] = 0.0
    net = gross - cost / 1e4 * turnover

    return BanditRun(
        name=name or policy.name,
        weights=weights,
        returns=net.rename(name or policy.name),
        gross_returns=gross,
        turnover=turnover,
        rewards=pd.DataFrame(np.vstack(rewards), index=pd.DatetimeIndex(period_dates), columns=R.columns),
        period_dates=pd.DatetimeIndex(period_dates),
        snapshots=snaps,
        config={
            "rebalance_every": L,
            "feedback": feedback,
            "mode": mode,
            "reward_kind": reward_kind,
            "cost_bps": cost,
            "start": str(idx[0].date()),
            "end": str(idx[-1].date()),
        },
    )
