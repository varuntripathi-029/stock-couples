# Experiment 4: buy the laggard and short the leader

Rule written 2026-12-30 13:44 IST, before this version was run. Data: 2000-2009 only.

## Problem

Nearly half of a closing gap is the leader falling, which a buyer of the laggard never earns. Trading both sides earns the gap itself
and removes most market moves. The original design ruled out short selling; the owner has now approved testing it.

**Already known, so 2002-2009 is not a clean test here:** while checking experiment 2, a reviewer measured a simpler two-sided trade on
these same years. It made 1.21% of one side per trade after 0.4% trading costs, with no borrowing fee, against 0.60% for ordinary
fast-closing pairs. 35% of that profit came from July 2008 to June 2009. A pass here only earns the right to ask for the last official
2010-2021 run.

## Trading rules

Couples: the 300 lowest-p pairs per half-year, as before. Each trade shorts the leader and buys the laggard for equal dollars, at the
same open, and closes both at the same open.

1. **Watch:** the gap reaches 2 standard deviations.
2. **Enter once it turns:** the first close within 10 trading days where the gap is at least 10% below its peak since it opened and still
   at least 1.5. If that never happens, there is no trade.
3. **Take profit:** the gap reaches the size an Ornstein-Uhlenbeck model expects after 20 days: entry gap x 0.5^(20 / half-life). The
   half-life comes from the two years before the refresh.
4. **Stop:** the gap grows 2 standard deviations beyond its peak before entry, so the couple looks broken.
5. **Time limit:** 20 trading days.

**Costs:** 0.2% per stock per round trip, plus a 3% yearly fee on the shorted shares. Stress: double trading costs and a 10% fee.
Profit is measured as a percentage of one side.

**Account:** $100,000 in 5, 10 or 20 equal slots. Each trade puts half its slot long and half short. Unused cash earns nothing. A stock
can be in only one open trade at a time.

To show which rule helps, three simpler versions are reported. They cannot be chosen: *simple* (enter at once, close at zero or 20
days), *plus turn*, and *plus target*. The full version is the one being tested.

## The full version passes only if all four hold

1. **Steady:** at least 100 trades in every year from 2002 to 2009.
2. **Real couples:** average profit after all costs is above both the most-correlated and the fast-closing pairs traded with the same
   rules, and each difference has a 95% range above zero.
3. **Real profit:** average profit after all costs has a 95% range above zero, is still positive without July 2008 to June 2009, and is
   positive in at least 6 of 8 years.
4. **Good account (2002-2009):** with 5, 10 and 20 slots, the account ends above $100,000 with a higher Sharpe than the index. Average
   profit per trade stays positive under the stress costs.

Ranges resample three-month blocks.

## Separate question: does LightGBM add anything? (2006-2009)

It predicts whether a trade ends in profit after costs, with frozen settings, purged walk-forward and the top-20% cut-off. It adds
something only if all three hold: its AUC range is above 0.5; its picks earn more per trade than all trades, with a range above zero;
and its middle account over 20 seed sets, averaged over 5, 10 and 20 slots, beats both taking every trade and ranking trades by the
Ornstein-Uhlenbeck expected profit.

---

# Results

**The full version passed 1 of 4 marks, so it fails and the last official run stays unused.** Run with `scripts/10_two_sided.py`.

Profit is a percentage of one side, after trading costs and the borrowing fee. Ranges are 95%.

| 2002-2009 | full (tested) | plus target | plus turn | simple |
|---|---|---|---|---|
| Trades | 4,954 | 4,951 | 4,780 | 5,525 |
| **Average profit per trade** | **+0.30%** (-0.15 to +0.77) | +0.50% (+0.01 to +1.01) | +0.33% (-0.13 to +0.85) | +1.00% (+0.45 to +1.58) |
| Lead over most-correlated pairs (points) | +0.34 (-0.20 to +0.86) | +0.43 (-0.16 to +1.00) | +0.46 (-0.09 to +1.00) | +0.83 (+0.29 to +1.37) |
| Lead over fast-closing pairs (points) | +0.25 (-0.14 to +0.68) | +0.38 (-0.07 to +0.83) | +0.28 (-0.14 to +0.73) | +0.61 (+0.21 to +0.99) |
| Without July 2008 to June 2009 | +0.22% | +0.33% | +0.21% | +0.79% |
| Years with a profit | 4 of 8 | 6 of 8 | 6 of 8 | 7 of 8 |
| Under stress costs | -0.56% | -0.38% | -0.58% | +0.09% |
| $100,000 became: 5 / 10 / 20 slots | $107,976 / $99,266 / $94,660 | $114,159 / $131,747 / $108,562 | $82,658 / $77,750 / $88,409 | $102,016 / $144,076 / $157,549 |
| Sharpe: 5 / 10 / 20 slots (index 0.18) | 0.14 / 0.04 / -0.11 | 0.21 / 0.45 / 0.22 | -0.17 / -0.35 / -0.26 | 0.08 / 0.60 / 1.01 |

| Mark, full version | Result |
|---|---|
| 1. Steady | **pass**: at least 407 trades a year |
| 2. Real couples | **fail**: both leads have ranges that include zero |
| 3. Real profit | **fail**: the range includes zero, and only 4 of 8 years made money |
| 4. Good account | **fail** |

**LightGBM added nothing.** AUC 0.483 (range 0.481-0.518, ranked within each year). Its picks earned 0.35% per trade against 0.38% for all
trades.

## Correction made after the first run

The first run gave up on a gap once it dipped below 1.5 while waiting. The rule above allows it to qualify later within the 10 days. A
reviewer caught this. The tables show the corrected run. The first run gave the full version +0.28% per trade and failed the same three marks.

## Why the extra rules hurt

- **The turn is the profit.** On the same gaps, waiting for the gap to shrink gave up 0.8% before entry, over about 3 days. (Measured on the
  first run.)
- Skipping gaps that never turned did not help on balance: some closed too fast to enter (+4.6% each) and others kept growing (-6.8% each).
- The stop-loss lowered the average, from +0.50% to +0.30%. It did cut the worst trade from -225% to -111% of one side.

## The simple version is a lead, not a result

It cannot be chosen here, because its good result on these years was known in advance. It would also have failed mark 4, with 5 slots.

**For it**
- The profit builds over all 20 days, so it is not only a one- or two-day bounce. Entering one day later still leaves about +0.7%.
- Its lead over fast-closing pairs is above zero, which no buy-only version since version 1 managed.
- The poor 5-slot account was mostly bad luck in which trades got a slot. In random order the middle result is about +44%.

**Against it**
- **Calm years made almost nothing:** +0.14% per trade in 2003-2007 (-0.25 to +0.52), and slightly below zero entering a day later.
- 61-64% of the profit came from the most volatile fifth of trades, and 58% from financial companies.
- Trading costs of 0.5% per stock, or a borrowing fee of about 8-10% a year, leave no clear profit.
- **No company in the 2000-2009 data ever fails.** Lehman and Bear Stearns are absent. Laggards that had already halved gave 31% of the profit,
  and those are the trades where missing failures flatter most. The size of this effect cannot be measured with the free data.

A fair test needs data nobody has looked at: following the simple rule, unchanged, on live prices from now on. Adjusting it further on
2002-2009 would prove nothing.

## Checks

- Two reviewers rebuilt the full and simple versions trade by trade from prices with no differences, and their accounts matched. No use of
  future prices was found. One also ran the rule exactly as written and got the same 4,954 trades and +0.30%.
- The most-correlated pairs often have very long half-lives, which gives them an easier profit target. Equalising that raises the couples'
  lead over them, but mark 2 still fails against fast-closing pairs.
