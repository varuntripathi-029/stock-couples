# Stock Couples: Design

**Date:** 2026-12-27
**Status:** Version 1 built and tested 2026-12-27 on free data. It did not pass. See `reports/report.md`.


## 1. Intent

Find pairs of US stocks that normally move together. When one runs ahead and the other falls behind, predict whether the one left behind is worth buying.

The aim is a rigorous, low-cost test of the idea, reported honestly whatever the result.

Terms used throughout:

- **Couple:** two stocks whose price gap has reliably closed in the past.
- **Gap:** the couple has drifted unusually far apart.
- **A:** the stock that is ahead. **B:** the stock that is behind, and the only one we might buy.

## 2. Goals and limits

**Goals**

- Find real couples that still hold in future data.
- When a gap opens, estimate the chance that B beats the index by more than trading costs within 20 trading days.
- Beat three baselines on data the model never saw: buying every gap, logistic regression, and holding the index.
- Train on a laptop at low cost, and report the time and memory used.

**Not in version 1**

- Reading news or earnings calls. This is version 2.
- Betting on prices falling (short selling). Only B is bought.
- Intraday data, options, or other countries.
- Connecting to a broker or placing orders.

**This project has failed if**

- its results depend on information that wasn't available at the time
- the 2022-2026 data influences any decision before the final test
- a weak result is hidden or presented as a success

## 3. Approaches considered

| Model | Trade-off | Decision |
|---|---|---|
| **LightGBM (boosted trees)** | Strong on table data, cheap, explainable. Depends on good input facts. | **Chosen** |
| Sequence network (GRU) | May find unexpected patterns, but learns noise easily and is harder to explain. | Not chosen |
| Graph network (GNN) | Uses links across the market, but is the most complex and costly. | Possible experiment after version 1 |

| What to predict | Trade-off | Decision |
|---|---|---|
| B rises by more than costs | Simple, but looks good whenever the whole market rises. | Not chosen |
| **B beats the index by more than costs** | Isolates the value of the pick. A "win" can still lose money in a falling market, so actual profit is reported too. | **Chosen** |

## 4. Data

### Sources

| Data | Source | Notes |
|---|---|---|
| Daily prices, building stage | Yahoo through `yfinance` | Free but unofficial and rate-limited. Delisted companies are not reliably covered. |
| Daily prices, trusted results | MarketParquet archive, $79 once | From January 2000. The seller says 8,500 of its 16,000+ stocks are delisted. Optional. |
| Filings, earnings dates, industry codes | SEC EDGAR | Free, no key. Field availability must be confirmed (section 10). |
| Index | SPY | Stands in for the S&P 500. |

Raw price files must never be published or committed to Git. MarketParquet's licence allows publishing derived results but not the raw files. Yahoo's terms have not been confirmed.

### Which stocks are included

- Common stocks on NYSE and NASDAQ. No funds, preferred shares or warrants.
- Median daily traded value of at least $5 million over the previous 60 trading days.
- At least 95% of trading days present in the 2-year search window.
- Two share classes of the same company can't form a couple.

The list is rebuilt at every refresh date using only information from before that date. Don't add a minimum share price based on split-adjusted prices: later splits change those old prices, which leaks future information.

### Price rules

- B and the index must use the same return basis: both with dividends, or both without.
- Suspicious one-day jumps that reverse are checked and logged, never silently deleted.
- Missing prices are never invented.

### Delisted companies

A stock stays in the data until its last trading day. If it disappears during a trade:

| Reason | Treatment |
|---|---|
| Bought by another company | Sold at the final price |
| Bankruptcy | -100% from the last price, unless a later traded price exists |
| Removed for poor performance, or reason unknown | -30% from the last price on NYSE, -55% on NASDAQ |

The -30% and -55% figures come from published research (Shumway 1997; Shumway and Warther 1999). The NASDAQ figure is confirmed in the paper's abstract. The NYSE figure has not been checked against the source. Report how many trades used each rule.

**Finding the reason.** Reasons are built from SEC filings: delisting notices, bankruptcy notices and completed-merger notices. This is real work, so the feasibility check tests it first.

- Trades with an unknown reason are left out of training, so buyouts aren't taught as losses. They still count as losses when scoring.
- Results are also shown with unknown cases sold at the final price, to show how much this rule matters.
- If more than 25% of trades ending in a delisting have no known reason, stop and review.
- If A has no price for 3 days in a row while B is held, sell B at the next opening price. A halt and a disappearance look the same on the day, so the rule can't tell them apart.

**If the archive is never bought:** estimate the missing companies from SEC delisting filings, then test whether profit survives when a matching share of trades ends in these losses. Results must be labelled as limited by missing delisted companies.

### Storage

Parquet files, queried with DuckDB.

## 5. Finding couples

Repeat every 6 months, at the start of January and July, using only the previous 2 years.

1. Group stocks by industry. Where no industry code exists, group by how similarly the stocks moved in the 2-year window.
2. Within each group, keep each stock's 20 most correlated partners.
3. Fit the normal relationship between the two log prices, and require it to be positive.
4. Test whether the gap reliably closes, using an Engle-Granger cointegration test.
5. Correct for the number of pairs tested, using Benjamini-Hochberg at 10%.
6. Keep couples whose gap typically halves within 20 trading days.

The relationship is then frozen for the next 6 months. A trade still open at a refresh keeps its original values.

If step 5 leaves too few couples, the only permitted fallback is 20%, decided using 2002-2009 data only.

**Do couples hold?** For each refresh, report the share of opened gaps that closed within 20 trading days over the next 6 months. Compare this with the same number of simply most-correlated pairs. This answers the original question directly, separately from the ML model.

**Stop-or-go check:** in 2002-2009, couples must close their gaps at least 5 percentage points more often than the most-correlated pairs. If not, stop and review before building the model. Results for 2010-2021 are reported only as part of an official run (section 9).

## 6. Gaps and trades

- **Opens:** the gap moves to 2 or more standard deviations from normal, having been below 2 the day before.
- **Decision:** made after that day's close.
- **Buy:** B at the next day's opening price.
- **Sell:** at the opening price after the gap returns to its average (crosses zero), or after 20 trading days, whichever comes first. This definition is fixed and is not tuned.
- **Re-arm:** the same couple can't trigger again until the trade ends and the gap falls below 0.5.
- **Costs:** 0.20% for a full buy and sell. The stress test uses 0.40%.
- **Skipped:** gaps where either stock moved more than about 50% that day (a price error or takeover), and gaps where B has no opening price or volume the next day. Both are counted.
- **Stop-loss:** none in version 1. Report the worst losses so this can be revisited.

**The answer the model learns:** yes if B's return minus the index's return, over the same days, is greater than costs. Otherwise no.

## 7. The model

### Inputs

All must be known at the close on decision day.

| Group | Examples |
|---|---|
| Who moved | A's and B's returns over 1, 5 and 20 days, each compared with its industry |
| Gap | Size, speed, days spent widening |
| Volume | Each stock's volume compared with its own normal level |
| Couple history | Strength of the link, typical closing time, share of past gaps that closed |
| Leader-follower | Whether A's past moves predicted B's over the next 1-5 days |
| Earnings | Days since each company's last report |
| Market | Index trend and volatility, industry trend |

Earnings dates may be missing in the early years. LightGBM can handle missing values, but the report must show how many are missing. Never use an actual future earnings date as an input.

### Training

- LightGBM giving a yes/no probability. Logistic regression gets the same inputs.
- When one stock appears in several overlapping trades, each counts for less.
- Try at most 20 settings. The winner is chosen once, using 2002-2009 only, then frozen. Later years refit the model but don't re-choose settings.
- Average 5 runs with different random seeds.
- Rank and pick by the model's own score. Adjust the probabilities so that 65% means right about 65% of the time, for reading only. The adjustment must never change the ranking. (Added after official run 1, where it did.)
- Buy only the most confident picks. The cut-off (top 5%, 10% or 20%) is also chosen once, using 2002-2009 only, then frozen.

## 8. Time splits

| Years | Use |
|---|---|
| 2000-2001 | Find the first couples |
| 2002-2009 | First training period |
| 2010-2021 | Walk forward, one test year at a time |
| 2022-2026 | **Locked final test, used once** |



For each test year, the two most recent past years are used only to adjust the probabilities. All earlier years are used for fitting. Example: to test 2010, fit on 2002-2007 and adjust on 2008-2009. Two years are used because one may contain too few gaps. If those two years hold fewer than 100 gaps, reach further back until there are 100. (Added after seeing 2002-2009 and before opening any locked year: 2006 and 2007 had only 11 gaps between them.)

**Preventing leaks at the boundaries**

- Leave 20 trading days between periods, and drop any trade that hasn't finished before the boundary.
- Stop taking 2021 trades early enough that none needs a 2022 price.
- Stop taking final-test trades early enough that all of them can finish.

**The lock:** 2022-2026 prices are stored separately, and the normal loader refuses to read them. Opening them requires an explicit command, which is logged. The final test repeats the same yearly retraining method with everything else frozen.

## 9. Scoring

### Comparing fairly

Every strategy runs through the same simulated account:

- Equal slots, with no more than one position per stock. The number (5, 10 or 20) is chosen once using 2002-2009, aiming to keep about half of them filled. With too many slots, the account would be mostly index and the comparison would mean little.
- When there are more picks than free slots, the most confident go first. "Buy every gap" fills slots by largest gap.
- Unused money sits in the index, so results aren't distorted by idle cash.

**Extra profit** means a strategy's profit above what the index made with the same money over the same days.

### Reported results

Hit rate against buying every gap, average profit per trade after costs, actual profit, worst losing stretch, reliability of the probabilities, and a range showing how uncertain each result is.

### Backtest

The same simulated account produces a full backtest for the model and every baseline:

- A log of every trade: couple, dates, prices, probability, costs, exit reason and result
- Account value each day, starting from the same amount
- Yearly returns, yearly growth rate, volatility, Sharpe ratio, worst drop from a peak, share of slots filled, and number of trades
- Results at 0.20% and 0.40% costs
- Charts of account growth and drops from peak, against the index

It covers 2010-2021. It covers 2022-2026 only if the final test is unlocked.

### Pass marks for 2010-2021

1. Higher return after costs than all three baselines overall.
2. Beats each baseline in at least 8 of the 12 years.
3. Average profit per trade, compared with the index, stays above zero at 0.40% costs.
4. No single year or industry provides more than half the extra profit.

**How often this may be run.** All building and tuning uses 2002-2009 only. The 2010-2021 walk-forward is locked in the same way as 2022-2026 and may be run officially at most 3 times. Every run is logged, and the report states how many were used. After three failures, the model is written up as failed.

These are judged on the archive data. If it isn't bought, they are judged on free data plus the missing-company stress test, with the limitation stated.

### Final test on 2022-2026

Opened only if all four marks above pass. It must beat all three baselines overall and in at least 3 of 5 years, and stay above zero at 0.40% costs. There is no second attempt after adjusting the model.

### Fake-result checks

- **Scrambled answers:** train on shuffled answers. Any apparent skill means there is a leak.
- **Cut-off check:** delete all data after a given day and recompute that day's inputs. They must not change.
- **Experiment log:** every run is recorded, including failures.

## 10. Order of work

1. **Feasibility check.** Continue only if these are answered:
   - Does SEC data provide industry codes and earnings dates, and can delisted companies be matched to it?
   - Does the MarketParquet free sample contain opening prices, volume and usable delisting dates? Are dividends included?
   - Can the reason for delisting be found for most of a sample of 100 delisted companies?
   - **Archive decision:** once the free sample is checked, decide whether to buy the archive. Deciding here avoids building on data that is later replaced. If it is bought later, redo everything from step 3, including all choices made on 2002-2009.
2. **Data pipeline** with both locks (2010-2021 and 2022-2026) in place from the first day.
3. **Couple finder** and the "do couples hold?" stop-or-go check. There must also be at least 2,000 gaps in 2002-2009. If not, stop and review before loosening any rule.
4. **Trade simulator** and the three baselines.
5. **LightGBM** and the fake-result checks.
6. **Official 2010-2021 walk-forward.**
7. **Final test,** if the pass marks are met.
8. **Sector couples,** using the same method on US sector funds. There are too few sectors to train a separate model, so this stage uses statistics and the buy-every-gap rule only. It is exploratory, has no pass mark, and runs even if the stock model fails. It uses data up to 2021 only, so it never breaks the lock.
9. **Paper trading** for at least 3 months if the final test passes: a daily list of picks, recorded before the market opens, with no real money.

If the model fails at step 6 or 7, the project still ends with a full write-up of what was tested and why it failed.

## 11. Constraints

- Open-source libraries do the heavy work wherever one exists. Custom code only connects them.
- Runs on a laptop: Apple M1 Pro, 16 GB memory, no GPU needed.
- Total spending: $0, or $79 with the archive.
- Python. The laptop's built-in version is 3.9, so the project needs its own newer one.
- Target: a full 2010-2021 run in under 1 hour, excluding downloads. This is an untested target.
- Time and peak memory are logged for every stage.

## 12. What the project delivers

- Code that reproduces every result from the downloaded data
- A report covering the couples found, results against the baselines, failures and compute cost
- A daily pick list for paper trading, if the model passes

## 13. Implementation details

Code structure, libraries, exact input formulas, the list of LightGBM settings, how correlations are computed quickly, report layout and test tooling.

## 14. Known risks

| Risk | Response |
|---|---|
| Too few real couples or gaps | Stop-or-go check at step 3, before any model is built |
| The effect has faded since it became well known | Yearly results will show it. Report it honestly |
| Occasional one-day price jumps that reverse | A stock with one in the 2-year window is left out for that window, and the jump is logged |
| Industry codes are today's, not those of the time | State it, and test grouping by price movement instead |
| Many trades happen at once in a crash | Reduced weights, slot limits, and worst-stretch reporting |
| Good past results fail in real use | Final test, then paper trading |

This is a research tool, not financial advice. Passing every test would not guarantee future profit.
