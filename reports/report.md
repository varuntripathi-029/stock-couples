# Stock Couples: how well did it do?

**Run on 27 December 2026. Official test years: 2010-2021. Free data only.**

## The short answer

**Version 1 does not work. Don't put real money on it.**

The model can't tell good gaps from bad ones. It finished slightly ahead of the index, but well behind simply buying every gap. It passed only 1 of the 4 marks we fixed in advance, so the final test on 2022-2026 was **not opened**. It's still there for a better version.

| 2010-2021, after costs | LightGBM | Logistic regression | Buy every gap | Hold the index |
|---|---|---|---|---|
| $100,000 became | $562,180 | $593,562 | **$695,050** | $532,898 |
| Yearly growth | 15.5% | 16.0% | **17.6%** | 15.0% |
| Return for the risk taken (Sharpe) | 0.82 | 0.86 | 0.88 | **0.91** |
| Worst drop | -36.4% | -34.5% | -33.8% | **-33.7%** |
| Trades | 264 | 203 | 386 | 0 |
| Trades that beat the index after costs | 51.5% | 49.3% | 50.8% | - |
| Average extra profit per trade | 0.29% | 0.30% | 0.45% | - |

![Account value](walk_growth.png)

"Extra profit" means profit above the index over the same days, after costs. For all three trading methods, the likely range includes zero. For LightGBM it is -0.76% to +1.36% per trade.

**"Buy every gap" isn't a winner either.** Its range is -0.32% to +1.28%, and failed companies are missing from the data, which flatters it.

## Pass marks

| Mark | Result | |
|---|---|---|
| 1. Beats all three baselines overall | Beat the index only | **Fail** |
| 2. Beats each baseline in at least 8 of 12 years | Index 5, buy every gap 5, logistic 7 | **Fail** |
| 3. Still ahead of the index per trade when costs double | +0.09% per trade | **Pass**, barely |
| 4. No year or industry gives over half the extra profit | 2020 gave 96%, one industry gave 158% | **Fail** |

A share above 100% means the other trades did worse than the index overall. At double costs, the whole account finished behind the index ($506,267).

![Difference from the index by year](walk_yearly.png)

## Why it failed

**The model has almost no skill.** A score of 0.50 is a coin flip. It scored **0.508**, with a likely range of 0.485 to 0.530. Its favourite gaps won 54% of the time, but its least favourite won 51% and those in between only 46-47%, so there's no real pattern.

![Win rate by model ranking](walk_ranking.png)

**A few trades decide everything.** Without its 5 best trades of 264, the average extra profit goes from +0.29% to -0.42%. Without the 5 best and the 5 worst, it's +0.02%, which is nothing. The best trade was SVC, bought on 29 October 2020, which rose 76% while the index rose 11%.

**Small changes move the results a lot.** Between the two runs below, "buy every gap" went from $549,525 to $695,050, mostly because 42 stocks were added. Differences of this size between methods can't be trusted.

## Do couples really hold?

**Only a little better than ordinary pairs.** This was the project's original question.

| Gaps that closed within 20 trading days | Our couples | Most correlated pairs | Same, but also fast-closing |
|---|---|---|---|
| 2002-2009 | 13.4% | 6.5% | 10.3% |
| 2010-2021 | 7.2% | 3.8% | 5.8% |

Couples beat the plain correlated pairs clearly. But most of that comes from choosing pairs whose gaps used to close quickly. Against pairs with the same speed limit, the lead is only 1 to 3 points. In 2010-2021, **93% of gaps were still open after 20 days**.

Couples also weren't more profitable. Before costs, their gaps averaged 0.53% extra in 2010-2021, against 0.88% and 0.44% for the two comparison groups. Those differences are within normal luck.

## Two official runs were used

| | Run 1 | Run 2 (this report) |
|---|---|---|
| LightGBM | $664,282 | $562,180 |
| Score (0.50 is a coin flip) | 0.473 | 0.508 |
| Marks passed | 2 of 4 | 1 of 4 |

Independent checking after run 1 found a real mistake. The step that turns scores into percentages had **reversed the model's ranking in 7 of 12 years**, so it often bought the gaps the model liked least. Run 1's better profit was luck, not skill. For run 2, I fixed that, added 42 companies missed by a name filter (such as Visa), corrected the time zone on earnings dates, and chose the settings again on 2002-2009.

These fixes came after seeing run 1's results, so run 2 is slightly less independent than a first look. **One official run is left.**

## What the backtest doesn't include

- **Companies that failed.** Free prices only cover stocks still listed today. SEC records show about 855 companies that left the market in 2010-2021 through bankruptcy, a listing problem or an unknown reason. This count is approximate. At that average rate, extra profit falls from 0.29% to 0.21% per trade. At about 4 times that rate, it's gone, and stocks that have just fallen probably do fail more often than average.
- **Size of those losses.** The stress test assumes a 55% loss for a failed NASDAQ stock, which comes from [published research](https://ideas.repec.org/a/bla/jfinan/v54y1999i6p2361-2379.html), and 30% for NYSE, which I couldn't confirm. Bankruptcies count as a total loss.
- **Real trading problems.** It assumes every order fills at the opening price.
- **Equal bets.** Each of the 5 slots grows separately, so they drift apart in size. With equal bets, buying every gap still wins ($701,070), but LightGBM ($572,047) moves ahead of logistic regression ($556,674).

## Sectors

Exploratory only. 27 sector couples gave 28 gaps in 2002-2021 and trailed the index by 0.26% per trade after costs. A looser rule gave 105 gaps and trailed by 0.17%. That's too few to learn from.

## How it was run

- **Data:** 4,739 US stocks downloaded from Yahoo, plus SEC filings for industries and earnings dates. The results use 12.3 million daily prices up to 2021. About 2,100 stocks traded enough to be tested.
- **Search:** 356,173 pair tests for 2010-2021 gave 4,873 couples (3,855 different pairs) and 4,238 gaps.
- **Cost:** $0. The full 2010-2021 run took under 1.5 minutes on a laptop, reusing saved pair tests for 2002-2009 and not counting downloads or tuning. It used 7.7 GB of memory at its peak.
- **Tools:** statsmodels, LightGBM, scikit-learn, Optuna, vectorbt, QuantStats, MLflow, DuckDB and yfinance.
- **Missing inputs:** earnings dates were missing for 10-12% of gaps.
- **Skipped gaps (2002-2021):** 42 opened too late in 2021 to finish, 8 had a stock that rose over about 65% or fell over about 39% in a day, and 2 had no opening price.
- **Checking:** separate reviewers rebuilt run 1's backtest from raw prices and matched it to the cent. They found no use of future data in the model or the backtest. Run 2's final account values were also rebuilt and matched to the cent.

**Changes from the plan:**
- Couples used the looser 20% setting, because 10% gave only 816 gaps in 2002-2009.
- The percentage step needs at least 100 past gaps. Both of these were decided on 2002-2009 data before any official run.
- Picks now follow the model's own score. This was changed after run 1.
- Settings were tried 56 times in three rounds (16 stopped early, then 20, then 20 more after run 1), over the planned limit of 20. All of them used 2002-2009 data.

![Drops from peak](walk_drops.png)

Full statistics: [backtest_walk.html](backtest_walk.html) (download and open it in a browser)

## What to try next, in order

Test ideas on 2002-2009 first and save the last official run for something that clearly works there.

1. **Fix the uneven supply of gaps.** 2011 had 1,776 and 2012 had 2, because most refreshes find either hundreds of couples or almost none. Taking a fixed number of the best couples each time would give the model steadier examples.
2. **Change the target.** With 93% of gaps still open after 20 days, that window looks too short. Try 60 days, or predict whether the gap closes.
3. **Bet on the gap itself.** Buying B and shorting A removes market and sector swings. That's how professional pairs trading works, but it needs short selling.
4. **Buy the $79 archive** before trusting any good result, so failed companies are included.
5. **Read news and earnings text** (version 2), to separate hype from real bad news.

A more complex model isn't on this list. The current inputs showed no signal for this target, so a bigger model would mostly memorise noise.

*Research only, not financial advice.*
