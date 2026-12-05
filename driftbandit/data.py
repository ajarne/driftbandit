"""Price data: the bundled snapshot and an optional live download.

The historical study used three local compressed CSV files under ``data/``:

* ``sp500_20stocks.csv.gz`` - daily adjusted closes of 20 large US stocks,
  1990-01-02 to 2022-12-28 (8313 rows).
* ``sp500_index.csv.gz`` - the S&P 500 index over the same period.
* ``factor_etfs.csv.gz`` - five US factor ETFs (MTUM momentum, QUAL quality,
  SIZE, USMV minimum volatility, VLUE value), 2014-01-02 to 2022-12-28 - a
  second, smaller universe used to check that the results are not specific
  to the first one.

They were taken from the `skfolio <https://github.com/skfolio/skfolio>`_
project (BSD-3 licence), which in turn sourced them from Yahoo Finance.  The
universe is **survivorship-biased** (these are companies that were still in
the index in 2022 and have prices back to 1990), which inflates the absolute
returns of any long-only arm.  That matters little for the question studied
here - *which arm to allocate to* - but it must be remembered when reading the
absolute numbers.

:func:`fetch_prices` downloads fresh data with ``yfinance`` when a network
connection is available and writes it in the same format so every script can
run on it unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["DATA_DIR", "load_prices", "load_index", "load_factor_etfs", "fetch_prices", "to_returns"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PRICES = DATA_DIR / "sp500_20stocks.csv.gz"
DEFAULT_INDEX = DATA_DIR / "sp500_index.csv.gz"
FACTOR_ETFS = DATA_DIR / "factor_etfs.csv.gz"


def _read_price_csv(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Date"
    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def load_prices(path: Path | str | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Load a dates x assets panel of prices (defaults to the bundled snapshot)."""
    df = _read_price_csv(path or DEFAULT_PRICES)
    if start is not None:
        df = df.loc[start:]
    if end is not None:
        df = df.loc[:end]
    return df


def load_index(path: Path | str | None = None) -> pd.Series:
    """Load the benchmark index as a Series."""
    df = _read_price_csv(path or DEFAULT_INDEX)
    return df.iloc[:, 0].rename(df.columns[0])


def load_factor_etfs(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Load the five-ETF factor universe (2014-2022)."""
    return load_prices(FACTOR_ETFS, start=start, end=end)


def to_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Simple daily returns with the first row set to zero."""
    return prices.pct_change().fillna(0.0)


def fetch_prices(
    tickers: list[str],
    start: str = "2000-01-01",
    end: str | None = None,
    out: Path | str | None = None,
) -> pd.DataFrame:
    """Download adjusted closes with ``yfinance`` (requires internet access).

    The result has the same layout as the bundled file, so it can be passed
    to every script through ``--data``.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("pip install yfinance to download data") from exc
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.dropna(how="all").sort_index()
    close.index.name = "Date"
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        close.to_csv(out, float_format="%.6f")
    return close
