"""Base class and helpers for the trading strategies that act as bandit arms.

A strategy is a function from a price panel (dates x assets) to a panel of
**target positions** of the same shape.  The position decided on date ``t``
may only use prices up to and including ``t``; the backtest engine applies it
to the returns of ``t + 1``.  Strategies never see returns beyond ``t`` by
construction - every signal below is built from ``prices.shift(...)``,
``rolling(...)`` or ``pct_change`` operations that are backward-looking.

Positions are *gross* weights before volatility targeting; the engine scales
them so that every arm runs at the same target volatility (otherwise a bandit
would just learn "the most leveraged arm has the highest mean").
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

__all__ = ["Strategy", "normalise_gross", "hold_between_rebalances"]


def normalise_gross(weights: pd.DataFrame, target: float = 1.0) -> pd.DataFrame:
    """Scale each row so that the sum of absolute weights equals ``target``
    (rows that are all zero stay zero)."""
    gross = weights.abs().sum(axis=1)
    scale = pd.Series(np.where(gross > 0, target / gross.replace(0, np.nan), 0.0), index=weights.index)
    return weights.mul(scale, axis=0).fillna(0.0)


def hold_between_rebalances(weights: pd.DataFrame, every: int) -> pd.DataFrame:
    """Keep the weights decided on every ``every``-th date and hold them in
    between (positions are *not* drifted with prices - we rebalance back to
    the target each day, which is a small simplification)."""
    if every <= 1:
        return weights
    mask = np.zeros(len(weights), dtype=bool)
    mask[::every] = True
    held = weights.where(pd.Series(mask, index=weights.index), axis=0).ffill()
    return held.fillna(0.0)


class Strategy(ABC):
    """A rule that turns prices into target positions."""

    #: short name used as the arm label
    name: str = "strategy"

    @abstractmethod
    def positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Target weights per asset, decided at the close of each date."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.__class__.__name__}({self.name!r})"
