# Historical inputs (not redistributed)

| file | content | rows | span |
|---|---|---|---|
| `sp500_20stocks.csv.gz` | daily adjusted closes of 20 large US stocks (AAPL, AMD, BAC, BBY, CVX, GE, HD, JNJ, JPM, KO, LLY, MRK, MSFT, PEP, PFE, PG, RRC, UNH, WMT, XOM) | 8313 | 1990-01-02 to 2022-12-28 |
| `sp500_index.csv.gz` | S&P 500 index level | 8313 | same |
| `factor_etfs.csv.gz` | daily adjusted closes of five US factor ETFs (MTUM momentum, QUAL quality, SIZE size, USMV minimum volatility, VLUE value) — the second universe of the robustness study | 2264 | 2014-01-02 to 2022-12-28 |

Source: the [skfolio](https://github.com/skfolio/skfolio) project's example
datasets (BSD-3-Clause licence), which were built from Yahoo Finance adjusted
closes. This public repository ships the pipeline, not the vendor snapshots.
Supply your own data or run the downloader below.

Three caveats that matter for interpretation:

* **Survivorship bias.** The 20 names are companies that were still in the
  S&P 500 in 2022 *and* have prices back to 1990. Long-only strategies on this
  universe look better than they would have on the universe an investor could
  actually have chosen in 1990.
* **Short.** The factor-ETF history is nine years; its results carry wide error bars.
* **Stale.** Both snapshots end in December 2022. Use
  `python scripts/fetch_data.py` to download fresh data with `yfinance` when
  you have internet access; the backtest script accepts any file with the same
  layout through `--data`.
