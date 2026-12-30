# Stock Couples

Can a model tell when to buy the stock that has fallen behind its partner?

This project finds pairs of US stocks that normally move together, and waits for a gap to open between them. Version 1 used LightGBM to decide whether to buy the one left behind. Later versions also short the leader. Each idea is judged by rules written before its results.

**Honest result: it doesn't work.** The best rule made +1.36% per trade in the years it was built on and **-0.11%** in 13 years it had never seen. It passed 1 of 6 marks in a [final test](docs/experiments/06-final-test.md) that was run once.

![Profit per trade by year](reports/final_test.png)

## Version 1: LightGBM, buy only

On 2010-2021 the model showed almost no skill (AUC 0.508, where 0.5 is a coin flip). $100,000 became $562,000, against $533,000 in the index and $695,000 from simply buying every gap. It passed 1 of the 4 marks fixed in advance.

Read the [full report](reports/report.md) or the [design](docs/design.md).

![Account value](reports/walk_growth.png)

## Five experiments and a final test

Each pass rule was written before the experiment ran. Experiments 1-5 used 2002-2009 only. The fifth was the first to pass, which led to the final test.

| Experiment | What happened | Marks passed |
|---|---|---|
| [Steadier supply of couples](docs/experiments/01-steady-supply.md) | The supply problem was fixed, but the couples were no better than other fast-closing pairs | 2 of 4 at best |
| [Hold for up to 60 days](docs/experiments/02-longer-hold.md) | More gaps closed (37% against 17%), mostly by chance, and the model showed no skill (AUC 0.494) | 1 of 4 |
| [Predict the gap, not the stock](docs/experiments/03-predict-the-gap.md) | AUC rose to 0.634, but a one-number volatility formula scored 0.672, and the account earned less than with the old target | 1 of 4 |
| [Trade both sides](docs/experiments/04-two-sided.md) | Shorting the leader as well made +0.30% per trade after costs, too little to rule out luck. A simpler version made +1.00%, but almost nothing in calm years | 1 of 4 |
| [Skip gaps with news](docs/experiments/05-company-filings.md) | With no recent SEC filing from either company, trades made +1.31%, against +0.54% with one | 2 of 2 |
| **[Final test, 2010-2022](docs/experiments/06-final-test.md)** | **That rule, unchanged, lost 0.11% per trade. The profit before costs had shrunk by about three quarters** | **1 of 6** |

Three lessons. A rule can pass every check on the years it was found on and still fail on new ones. A higher AUC can just mean an easier question. And changing only the model's random seeds moved the final value of the same $100,000 account between $108,000 and $210,000. A single backtest result proves very little.

## What makes the testing strict

- **Locked years.** Ideas and settings are chosen on 2002-2009 only. 2010-2021 allowed three official runs, and all are used. 2022 was opened once, for the final test. 2023-2026 was never opened. The code enforces and logs this. The settings and run log are in [settings.json](reports/settings.json).
- **Purged walk-forward, not K-fold.** Each year is predicted by a model trained only on earlier years, with a 20-trading-day gap so no training trade overlaps the test. Standard K-fold would let the model train on future data.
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
6. `scripts/06_steady_supply.py`, `07_longer_hold.py`, `08_seed_luck.py`, `09_predict_the_gap.py`, `10_two_sided.py` and `11_company_filings.py quiet` run the experiments. They need steps 1 and 2 first.
7. `scripts/12_final_test.py` runs the final test (`rehearse`, then `official`), and `13_final_chart.py` draws its chart.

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

Free prices only cover companies still listed today. Companies that failed are missing, which flatters any strategy that buys fallen stocks. No usable free source for them was found.

*Research only, not financial advice.*
