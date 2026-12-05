"""Performance statistics for daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

__all__ = [
    "TRADING_DAYS",
    "annualised_return",
    "annualised_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "drawdown_series",
    "calmar",
    "hit_rate",
    "summary",
    "probabilistic_sharpe_ratio",
    "realised_regret",
    "rolling_sharpe",
]

TRADING_DAYS = 252


def _as_frame(r: pd.Series | pd.DataFrame) -> pd.DataFrame:
    return r.to_frame() if isinstance(r, pd.Series) else r


def annualised_return(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS):
    """Compound annual growth rate."""
    df = _as_frame(r).fillna(0.0)
    growth = (1.0 + df).prod()
    years = len(df) / periods
    out = growth ** (1.0 / years) - 1.0 if years > 0 else growth * np.nan
    return out.iloc[0] if isinstance(r, pd.Series) else out


def annualised_vol(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS):
    df = _as_frame(r)
    out = df.std(ddof=1) * np.sqrt(periods)
    return out.iloc[0] if isinstance(r, pd.Series) else out


def sharpe(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS, rf: float = 0.0):
    """Annualised Sharpe ratio (arithmetic mean / standard deviation)."""
    df = _as_frame(r) - rf / periods
    sd = df.std(ddof=1)
    out = (df.mean() / sd.replace(0, np.nan)) * np.sqrt(periods)
    return out.iloc[0] if isinstance(r, pd.Series) else out


def sortino(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS):
    df = _as_frame(r)
    downside = df.clip(upper=0.0)
    dd = np.sqrt((downside**2).mean())
    out = (df.mean() / dd.replace(0, np.nan)) * np.sqrt(periods)
    return out.iloc[0] if isinstance(r, pd.Series) else out


def drawdown_series(r: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    wealth = (1.0 + _as_frame(r).fillna(0.0)).cumprod()
    dd = wealth / wealth.cummax() - 1.0
    return dd.iloc[:, 0] if isinstance(r, pd.Series) else dd


def max_drawdown(r: pd.Series | pd.DataFrame):
    dd = drawdown_series(r)
    out = _as_frame(dd).min()
    return out.iloc[0] if isinstance(r, pd.Series) else out


def calmar(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS):
    ar = annualised_return(r, periods)
    mdd = max_drawdown(r)
    if isinstance(r, pd.Series):
        return ar / abs(mdd) if mdd < 0 else np.nan
    return ar / mdd.abs().replace(0, np.nan)


def hit_rate(r: pd.Series | pd.DataFrame):
    df = _as_frame(r)
    out = (df > 0).sum() / (df != 0).sum().replace(0, np.nan)
    return out.iloc[0] if isinstance(r, pd.Series) else out


def summary(r: pd.Series | pd.DataFrame, periods: int = TRADING_DAYS, turnover: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per return series with the usual statistics."""
    df = _as_frame(r)
    table = pd.DataFrame(
        {
            "CAGR": annualised_return(df, periods),
            "Vol": annualised_vol(df, periods),
            "Sharpe": sharpe(df, periods),
            "Sortino": sortino(df, periods),
            "MaxDD": max_drawdown(df),
            "Calmar": calmar(df, periods),
            "Hit rate": hit_rate(df),
            "Skew": df.skew(),
            "Kurtosis": df.kurtosis(),
        }
    )
    if turnover is not None:
        to = _as_frame(turnover)
        if to.shape[1] == df.shape[1]:
            to = to.set_axis(df.columns, axis=1)  # align by position (a Series may be unnamed)
        table["Turnover/yr"] = to.mean() * periods
    return table


def probabilistic_sharpe_ratio(r: pd.Series, benchmark_sharpe: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Bailey & Lopez de Prado (2012): probability that the true Sharpe ratio
    exceeds ``benchmark_sharpe``, accounting for sample length, skew and
    kurtosis.  Both Sharpe ratios are in *per-period* (daily) units inside the
    formula; the ``benchmark_sharpe`` argument is annualised for convenience.
    """
    x = r.dropna().to_numpy()
    n = x.size
    if n < 3 or x.std(ddof=1) == 0:
        return np.nan
    sr = x.mean() / x.std(ddof=1)
    sr_star = benchmark_sharpe / np.sqrt(periods)
    g3 = sps.skew(x)
    g4 = sps.kurtosis(x, fisher=False)
    denom = np.sqrt(max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2, 1e-12))
    z = (sr - sr_star) * np.sqrt(n - 1.0) / denom
    return float(sps.norm.cdf(z))


def realised_regret(portfolio: pd.Series, arms: pd.DataFrame) -> pd.Series:
    """Cumulative log-wealth of the best arm in hindsight minus the portfolio's."""
    cum_arms = np.log1p(arms.fillna(0.0)).cumsum()
    best = cum_arms.iloc[-1].idxmax()
    return cum_arms[best] - np.log1p(portfolio.fillna(0.0)).cumsum()


def rolling_sharpe(r: pd.Series | pd.DataFrame, window: int = TRADING_DAYS, periods: int = TRADING_DAYS):
    df = _as_frame(r)
    out = df.rolling(window).mean() / df.rolling(window).std(ddof=1) * np.sqrt(periods)
    return out.iloc[:, 0] if isinstance(r, pd.Series) else out
