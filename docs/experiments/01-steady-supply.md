# Experiment 1: a steadier supply of couples

Rule written 2026-12-27 20:37 IST, before any option was run. Data: 2000-2009 only.

## Problem

The false-discovery rule is all-or-nothing. Across the 16 half-years of 2002-2009 it kept between 0 and 755 couples,
and 2006-2007 produced 14 gaps in total. The model learns from a few crowded periods.

## Options

All use the same tested pairs, and all still require a positive link and a half-life of 20 days or less.

| Option | Couples kept at each half-yearly refresh |
|---|---|
| current | false-discovery rule at 20% (version 1) |
| top150 | the 150 pairs with the lowest p-value |
| top300 | the 300 pairs with the lowest p-value |
| p01 | every pair with p below 0.01 |

The model settings, cut-off (top 20%) and 5 slots stay as frozen for version 1. Nothing is re-tuned for an option.

## An option passes only if all four hold

1. **Steady:** at least 100 gaps in every year from 2002 to 2009.
2. **Real couples:** the share of gaps closed in 20 days is at least 5 points above the most-correlated pairs, and above
   the fast-closing pairs with a 95% range that stays above zero.
3. **Model has skill (tested on 2006-2009):** the 95% range of AUC stays above 0.5, and AUC is above 0.5 in at least 3 of 4 years.
4. **Makes money (2006-2009):** LightGBM ends above logistic regression, buy every gap and the index, and its average
   extra profit per trade is positive at double cost.

If several pass, take the one with the highest lower end of the AUC range. If none passes, the last official run is not used.

---

# Results

**No option passed all four marks, so the last official run stays unused.** Run with `scripts/06_steady_supply.py`.

| | current | top150 | top300 | p01 |
|---|---|---|---|---|
| Gaps, 2002-2009 | 2,145 | 2,878 | 5,525 | 3,744 |
| Fewest gaps in a year | 5 | 250 | 463 | 211 |
| Gaps closed in 20 days | 13.4% | 18.1% | 16.7% | 17.5% |
| Lead over most-correlated pairs (points) | +6.9 | +7.0 | +6.0 | +7.1 |
| Lead over fast-closing pairs (points) | +3.1 | -0.4 | -0.6 | +0.1 |
| LightGBM AUC, 2006-2009 | 0.534 | 0.512 | 0.538 | 0.521 |
| 95% range (ranked within each year) | 0.472-0.582 | 0.490-0.542 | **0.512-0.571** | 0.491-0.547 |
| **1. Steady** | fail | pass | pass | pass |
| **2. Real couples** | pass | fail | fail | fail |
| **3. Model has skill** | fail | fail | pass | fail |
| **4. Makes money** | fail | pass | fail | pass |

$100,000 at the start of 2006 became, by the end of 2009, after costs (holding the index: $96,747):

| | current | top150 | top300 | p01 |
|---|---|---|---|---|
| LightGBM | $103,333 | $143,879 | $144,383 | $209,450 |
| Logistic regression | $110,787 | $96,091 | $146,130 | $133,810 |
| Buy every gap | $157,853 | $109,215 | $118,533 | $88,677 |

## What this says

- **The supply problem is solved.** The worst year goes from 5 gaps to at least 211.
- **More examples helped the model a little.** top300 is the first setup whose AUC range stays above chance. It still does after
  allowing for three new options being tried (0.505-0.577). The edge is small.
- **The closing test is not what makes these pairs close.** Against same-industry pairs that also close fast, the new couples
  have no lead.

## Checks made after seeing the results (they do not change the marks)

- The `current` option reproduces version 1's 2,145 gaps and 0.534 AUC.
- Against unused pairs with a similar half-life, top300 couples close 3.4 points more often (range 1.7 to 5.1), top150 2.0 points
  (range -0.8 to 4.7). The match was loose (typical half-life 11.5 against 14.0 days for top300), which flatters the couples.
- p01's $209,450 is not proof: its AUC range includes chance, and it was the best of several tries.
- Money results move a lot with the number of slots. For top300, LightGBM made 44%, 42% and 18% with 5, 10 and 20 slots; buying
  every gap made 19%, 24% and 58%.
- **None of the gaps in any option ended in a delisting.** Failed companies are missing from the free data. Even the gaps the model
  rejected beat the index by 1.0% to 1.7% each, so every profit figure here is probably too high.
- Added after experiment 2: changing only the model's random seeds moves the final account by tens of thousands of dollars, so the
  money differences between these options are mostly luck. See `02-longer-hold.md`.
