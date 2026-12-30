# Experiment 5: do company filings tell a real reason from "left behind"?

Rule written 2026-12-30 14:06 IST, before any profit was compared with any filing. Data: 2000-2009 only.

## Idea

If the laggard fell behind for a real reason, such as bad results, the gap may never close. If nothing happened, it may just be left
behind. US companies report important events to the SEC on Form 8-K, with a code for each kind of event. This is free and already
downloaded.

Known before writing this rule: only how common filings are. In 22% (2002) to 55% (2005) of gaps, at least one of the two companies filed
an 8-K in the 7 days before.

**2002-2009 has been used many times.** A pass here is a reason to follow the rule on live prices, not proof. The last official run is not
used either way without the owner's decision.

## Set-up

- **Trades:** the *simple* two-sided version of experiment 4 (enter at once, close at zero or after 20 days), 300 couples per half-year,
  5,525 trades. Profit is a percentage of one side after 0.2% per stock and a 3% yearly borrowing fee.
- **When a filing counts as known:** accepted by the SEC before 16:00 New York time on the signal day. Later ones, and those with only a
  date and no time, count from the next trading day.
- **Codes:** the numbering changed on 23 August 2004; old codes are mapped to the new ones where one exists. Before 2003 there was no code
  for earnings.

New inputs, 16 in all. For the leader and the laggard separately:

| Input | Window (trading days, signal day included) |
|---|---|
| any 8-K | 5 |
| earnings (2.02; old 12) | 5 |
| trouble: bankruptcy, debt called early, closures, write-offs, delisting warning, auditor change, restatement (1.03, 2.04-2.06, 3.01, 4.01, 4.02; old 3, 4) | 20 |
| director or executive change (5.02; old 6) | 20 |
| big contract or acquisition (1.01, 2.01; old 2) | 20 |
| late annual or quarterly report (NT 10-K, NT 10-Q) | 60 |
| number of 8-Ks | 20 |

Plus: only the leader had news, and only the laggard had news (5 days).

## Test A, no model: do quiet gaps earn more?

*Quiet* means neither company filed an 8-K in the 5 trading days up to the signal. News is more common in some years, so quiet and news gaps
are compared inside the same quarter. It passes only if:

1. quiet gaps earn more than news gaps, with a 95% range above zero (resampling quarters); and
2. they earn more in at least 5 of the 8 years.

## Test B: does LightGBM get better with filings? (2006-2009)

The model now predicts **how much** a trade makes, not just yes or no, so a big loss counts more than a small win. Profits beyond +/-50% are
treated as 50% while training. The old yes/no target is reported too, but only the profit version can pass. Settings are frozen; training is
purged walk-forward with a 20-day embargo and the longest-hold rule; 20 sets of random seeds. Ranking scores are averaged over the 20 sets.
It passes only if all four hold for the version with filings:

1. **Ranks trades:** the rank correlation between score and profit, ranked within each year, has a range above zero.
2. **Filings help:** that correlation is higher than without filings, and the difference has a range above zero.
3. **Picks earn more:** trades above the top-20% cut-off (set on past trades) earn more than all trades, with a range above zero.
4. **Account:** the middle account of the 20 sets, averaged over 5, 10 and 20 slots, beats both taking every trade and the same model without
   filings.

Ranges resample three-month blocks. Tests A and B are judged separately.

---

# Results

**Test A passed. Test B was not run:** the owner asked to check first whether filings are worth it, without training a model. The code for Test
B is in the script but has never been run.

## Test A: quiet gaps earn more

Average profit per trade after costs, as a percentage of one side. Run with `scripts/11_company_filings.py quiet`.

| | Trades | Average profit | 95% range |
|---|---|---|---|
| Quiet: neither company filed an 8-K in the last 5 trading days | 3,266 | **+1.31%** | +0.73 to +1.92 |
| News: at least one did | 2,259 | +0.54% | -0.12 to +1.23 |
| **Difference inside the same quarter** | | **+0.82 points** | +0.30 to +1.37 |

Quiet gaps earned more in 7 of 8 years (all but 2007).

## Attempts to break it (made after seeing the result)

| Check | Difference, quiet minus news (points) |
|---|---|
| Filings in the last 3 days only | +1.25 (+0.71 to +1.85) |
| Filings in the last 10 days | +0.32 (-0.48 to +1.02) |
| Only filings 5-9 days old | -0.20 (-0.77 to +0.34) |
| Only filings 60-64 days old | +0.05 (-0.62 to +0.73) |
| Entering one day later | +0.81 (+0.26 to +1.38) |
| Comparing companies of equal size and volatility | +0.90 (+0.36 to +1.47) |
| Without 2002 | +0.60 (+0.08 to +1.10) |
| Without July 2008 to June 2009 | +0.74 (+0.18 to +1.35) |
| Only 2003-2007 | +0.48 (-0.05 to +1.04) |
| Same test on fast-closing pairs | +0.35 (-0.43 to +1.13) |
| Same test on most-correlated pairs | -0.06 (-0.72 to +0.65) |

Shuffling the quiet and news labels inside each quarter gave a difference this large in 0.8% of 2,000 tries. The quiet labels were recounted
by a second method with no mismatches.

**The effect is in fresh news and fades within about a week,** which is what a real cause would look like. It is not explained by company size,
volatility or the quarter.

## Limits

- **Calm years are still thin.** Quiet gaps made +0.35% per trade in 2003-2007 (-0.06 to +0.78), and +0.13% entering a day later (-0.31 to
  +0.58).
- With 0.4% per stock and a 10% borrowing fee, quiet gaps made +0.41% (-0.19 to +1.02).
- Quiet gaps did not close fully more often (16.9% against 16.5%). The extra profit comes from how far the two stocks moved.
- The kind of news did not matter clearly. Trouble filings appeared in only about 2% of trades, too few to judge. When all inputs were checked
  one by one, two stood out: news at the laggard (-0.89 points) and a deal at the leader (+1.07). With that many looks, one can be luck.
- Failed companies are still missing, and these years have been used many times. These checks were not reviewed independently.

## Decision

Keep one plain rule, **skip gaps where either company filed an 8-K in the last 5 trading days**, and do not train a model on filings now. The
useful part is a single yes/no fact, which needs no model. The window stays at the 5 days chosen in advance, although 3 days looked better
afterwards. The next fair test is live prices.
