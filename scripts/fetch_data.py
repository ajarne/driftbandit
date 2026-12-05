#!/usr/bin/env python3
"""Download fresh daily prices with yfinance (needs internet access).

    python scripts/fetch_data.py --tickers SPY QQQ IWM EFA EEM TLT IEF GLD VNQ HYG \
        --start 2005-01-01 --out data/etf_prices.csv
    python scripts/run_backtest.py --data data/etf_prices.csv

The output has the same layout as the bundled ``data/sp500_20stocks.csv.gz``
(one ``Date`` column followed by one column per ticker, adjusted closes), so
every other script accepts it through ``--data``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftbandit.data import fetch_prices  # noqa: E402

DEFAULT_TICKERS = ["AAPL", "AMD", "BAC", "BBY", "CVX", "GE", "HD", "JNJ", "JPM", "KO",
                   "LLY", "MRK", "MSFT", "PEP", "PFE", "PG", "RRC", "UNH", "WMT", "XOM"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="1990-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=str(ROOT / "data" / "prices_fresh.csv"))
    args = ap.parse_args(argv)
    df = fetch_prices(args.tickers, start=args.start, end=args.end, out=args.out)
    print(f"saved {df.shape[0]} rows x {df.shape[1]} tickers to {args.out}")
    print(df.tail(3))


if __name__ == "__main__":
    main()
