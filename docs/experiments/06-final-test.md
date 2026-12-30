# Final test: the no-news pairs rule on 2010-2022

Written 2026-12-30 14:18 IST, before any two-sided trade was computed after 2009. **One run, no changes afterwards.**

## The rule being tested

Nothing here is new or tuned; it is the *simple* version of experiment 4 with the filter of experiment 5.

1. Every January and July, take the 300 pairs with the lowest cointegration p-value (same industry, positive link, half-life up to 20 days,
   two years of prices).
2. When a gap reaches 2 standard deviations, and **neither company filed an 8-K in the last 5 trading days**, buy the laggard and short the
   leader for equal dollars at the next open.
3. Close both at the open after the gap reaches zero, or after 20 trading days.

No model is used. Costs are 0.2% per stock per round trip and a 3% yearly fee on the shorted shares. Profit is a percentage of one side.

## Data

- **Test years: 2010-2022.** The owner chose to open 2022 for this test. 2023-2026 stays locked.
- 2010-2021 is not fully fresh: version 1, a buy-only strategy using some of the same pairs, was run on it twice. No two-sided trade and no
  news filter has been looked at there. 2022 has never been opened. Results are also shown separately for both parts.
- This uses the third and last official run.
- **Failed companies are still missing,** so a fail is informative, but a pass is not proof.

## Details fixed before the run

Two reviewers checked the code before any locked year was opened. These points were settled then, by what the rule means and not by which
gives a better number. The rehearsal on 2002-2009 passes all six marks with and without them.

- **A trade counts only if both companies already had an 8-K or 6-K on record before the signal day.** Some companies, such as Disney,
  changed their SEC number, so their older filings are not found. "No news" would then only mean "not found".
- Foreign companies file Form 6-K instead of 8-K, so they always look quiet. They stay in, as in experiment 5. The result is also shown for
  trades where both companies filed an 8-K in the past year.
- Account values for mark 6 are built from the profit of each trade. A slot that loses everything stays at zero. The daily simulation cannot
  close a short that more than triples.
- As in the earlier experiments: a pair must return below 0.5 before it can trade again; trades are skipped after a one-day move above 50% or
  without an open the next day; signals too late in 2022 for a full 20-day hold are dropped; trades signalled in 2009 do not count.
- The one-day-later check leaves out trades that would already have closed.
- If the run stops for a technical reason before giving any result, it may be fixed and started again, and the reason is logged.

**How strict this is,** from the reviewers' simulations on the rehearsal trades: a rule with no real profit passed in 0 of 1,000 tries, but a
rule exactly as good as the rehearsal would still fail about 47% of the time. Mark 3 is close to a coin flip if calm-day profit is near
zero. Mark 5 needs a real profit of about 1% per trade.

## It passes only if all six hold

1. **Steady:** at least 100 trades in every year from 2010 to 2022.
2. **Real profit:** average profit after costs has a 95% range above zero, and is positive in at least 9 of the 13 years.
3. **Works in calm markets:** average profit is above zero for signals on calm days, meaning the index moved less than 16% a year over the
   previous 60 days.
4. **The two ideas matter:** no-news gaps earn more than news gaps inside the same quarter, and more than no-news gaps of fast-closing
   pairs. Both differences have a 95% range above zero.
5. **Survives harsher conditions:** average profit is above zero when entering one day later, paying 0.3% per stock and a 10% yearly
   borrowing fee.
6. **Good account:** with 5, 10 and 20 slots, $100,000 ends above $113,800, which is what 1% a year would give. Each trade puts half its slot
   long and half short, the largest gap goes first, and unused cash earns nothing.

Ranges resample three-month blocks.

## Expected result, written in advance

The owner's view: public news is priced in quickly, so any profit must be payment for a risk others avoid. That predicts little or no profit
in calm markets, some in stormy ones, and occasional large losses. 2010-2021 was mostly calm, so a fail is more likely than a pass.

## What happens next

If it fails, the project ends here. If it passes, the unchanged rule is followed on live prices with pretend money.

---

# Result

**It failed: 1 of 6 marks.** Run once, on 30 December 2026. The project ends here. 2023-2026 was never opened.

![Average profit per trade by year](../../reports/final_test.png)

| Percentage of one side | Practice, 2002-2009 | Final test, 2010-2022 |
|---|---|---|
| Trades | 2,776 | 4,135 |
| **Average profit after costs** | +1.36% (+0.70 to +2.06) | **-0.11%** (-0.60 to +0.45) |
| Average before costs | +1.98% | +0.52% |
| Calm days | +0.06% | -0.15% (-0.56 to +0.32) |
| Stormy days | +2.21% | -0.04% (-1.24 to +1.41) |
| No-news minus news gaps, same quarter (points) | +0.88 (+0.30 to +1.49) | +0.30 (-0.23 to +0.84) |
| Lead over fast-closing pairs (points) | +0.82 (+0.21 to +1.44) | +0.17 (-0.22 to +0.54) |
| One day later, higher costs | +0.38% | -0.88% (-1.37 to -0.32) |
| Years with a profit | 8 of 8 | 4 of 13 |
| $100,000 became: 5 / 10 / 20 slots | $139,596 / $213,219 / $150,316 | $62,066 / $85,612 / $71,849 |

2010-2021 alone averaged +0.02% (-0.49 to +0.60). 2022 averaged -1.38% (-2.43 to -0.59). The index had a Sharpe of 0.73 over the test
years; the three accounts were all below zero.

| Mark | Result |
|---|---|
| 1. Steady | **pass**: at least 186 trades a year |
| 2. Real profit | **fail** |
| 3. Works in calm markets | **fail** |
| 4. The two ideas matter | **fail**: both differences are above zero, but both ranges include it |
| 5. Survives harsher conditions | **fail** |
| 6. Good account | **fail**: all three lost money |

## Why it failed

Measured after the result, so these are explanations. None of them justifies a new version of the rule.

- **The profit before costs fell by about three quarters,** from 1.98% to 0.52% per trade. Trading costs and the borrowing fee take about 0.63%.
- **Bad luck alone does not explain it.** Even allowing for how uncertain the practice result was, the drop is about 3 standard errors.
- Gaps shrank by 13% of their size on average within 20 days in the practice years, and by only 3% in the test years.
- Most of the drop is on the laggard's side: its lead over the index fell from 1.6% to 0.4%.

**Was the profit payment for risk?** Partly supported at best. Calm markets paid nothing in either period, as predicted. The 2020 crash paid well
(+1.47% for the year), but 2022 was about as volatile and lost 1.38%, and stormy days as a group paid nothing in the test years.

**What this cannot tell:** why the profit shrank. More competition, faster pricing, a lucky early period, and having found the rule on 2002-2009
all fit these numbers. The effect of the missing failed companies is still unknown.

## Checks

- One reviewer rebuilt all 20,334 trades of the three groups from prices and filings, without using this project's trading code. There were no
  differences, and all six marks and account values came out the same.
- No price or split error was found behind the loss. Leaving out every suspicious-looking trade makes the average slightly worse. Prices were
  not compared with a second source.
- After the run, the reviewers opened the same 2010-2022 prices for these checks. Each opening is in the lock log.
