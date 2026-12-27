# Stock Couples

Can a model tell when to buy the stock that has fallen behind its partner?

This project finds pairs of US stocks that normally move together, waits for a gap to open between them, and uses LightGBM to decide whether to buy the one left behind. It then tests that idea on years the model never saw.

**Honest result: version 1 doesn't work.** On 2010-2021 the model showed almost no skill (AUC 0.508, where 0.5 is a coin flip). $100,000 became $562,000, against $533,000 in the index and $695,000 from simply buying every gap. It passed 1 of the 4 marks fixed in advance, so the 2022-2026 test set is still locked.

Read the [full report](reports/report.md) or the [design](docs/design.md).

![Account value](reports/walk_growth.png)

## What makes the testing strict

- **Three locked periods.** Settings are chosen on 2002-2009 only. 2010-2021 allows three official runs, 2022-2026 allows one, and the code enforces and logs this. The settings and run log are in [settings.json](reports/settings.json).
- **No future data.** Tests cut the prices at the decision day and check that the price-based inputs stay the same. Another test checks that earnings count only after release.
- **Correction for testing many pairs.** 356,173 pair tests for 2010-2021, with Benjamini-Hochberg applied at each refresh.
- **Real baselines.** Logistic regression, buying every gap, and holding the index, all in the same simulated account with costs.
- **Pass marks set before the results.**
- **Mistakes shown.** The first official run had a ranking bug. The report covers what went wrong, the fix and both results.

## How it works

1. `scripts/01_download.py` gets daily prices (Yahoo) and filings (SEC EDGAR).
2. `scripts/02_dev.py` finds couples and chooses settings on 2002-2009.
3. `scripts/03_official.py` does a locked run: walk-forward training, predictions and backtest.
4. `scripts/04_extras.py` runs the missing-company stress test and the sector test.
5. `scripts/05_charts.py` draws the report charts.

Built on statsmodels, LightGBM, scikit-learn, Optuna, vectorbt, QuantStats, MLflow, DuckDB and yfinance.

## Run it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Create a `.env` file with `SEC_CONTACT=you@example.com`, because the SEC asks automated tools for a contact address. On a Mac, also run `brew install libomp`, which LightGBM needs.

The SEC step downloads about 1.6 GB, and the full run needs about 8 GB of free memory.

```bash
uv sync
mkdir -p data/ref
curl -fL -o data/ref/nasdaqlisted.txt https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt
curl -fL -o data/ref/otherlisted.txt https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt
set -a; . ./.env; set +a
curl -fL --compressed -A "stock-couples $SEC_CONTACT" -o data/ref/sec_tickers.json https://www.sec.gov/files/company_tickers_exchange.json
uv run python scripts/01_download.py sec
uv run python scripts/01_download.py prices
uv run python scripts/02_dev.py couples
uv run python scripts/02_dev.py tune
uv run python scripts/03_official.py walk
uv run python scripts/04_extras.py
uv run python scripts/05_charts.py walk
```

Tests: `uv run pytest -n 6`

Price data isn't included. Running these steps replaces the published charts, but not the written report. Today's stock list changes over time, so a fresh download will give slightly different numbers.

## Main limitation

Free prices only cover companies still listed today. Companies that failed are missing, which flatters any strategy that buys fallen stocks.

*Research only, not financial advice.*
