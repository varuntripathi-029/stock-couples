# Experiment 2: hold for up to 60 days

Rule written 2026-12-27 21:18 IST, before anything was run. Data: 2000-2009 only.

## Problem

With 300 couples per half-year (experiment 1), 17% of gaps close within 20 trading days. Most trades end on the time limit,
before the idea has had time to work.

## Options

Every option keeps the 300 lowest-p couples per half-year. A trade still ends as soon as the gap closes; only the limit changes.

| Option | Longest hold | Role |
|---|---|---|
| hold20 | 20 trading days | reference |
| hold40 | 40 trading days | shows the trend only; cannot be chosen |
| hold60 | 60 trading days | the version being tested |

Model settings, cut-off (top 20%) and 5 slots stay as frozen for version 1.

Handled the same way for all three, so the comparison is fair:

- Only signals early enough in 2009 for a 60-day trade to finish are used.
- A trade is used for training only if its longest possible hold ended 20 days before the next block. Otherwise trades close to
  the cut-off would be kept only when they closed early.
- Error ranges resample three-month blocks, because 60-day trades overlap across months.

## hold60 passes only if all four hold

1. **Steady:** at least 100 gaps in every year from 2002 to 2009.
2. **Real couples:** the share of gaps closed within the limit is at least 5 points above the most-correlated pairs, and above the
   fast-closing pairs with a 95% range that stays above zero.
3. **Model has skill (2006-2009):** the 95% range of AUC stays above 0.5, and AUC is above 0.5 in at least 3 of 4 years.
4. **Makes money (2006-2009):** LightGBM ends above logistic regression, buy every gap and the index with 5 slots, and also on the
   average of 5, 10 and 20 slots. Its average extra profit per trade is positive at double cost.

Mark 4 is stricter than in experiment 1, because that test showed the 5-slot result alone moves a lot by luck.
If hold60 fails, the last official run is not used.

---

# Results

**hold60 passed 1 of 4 marks, so it fails and the last official run stays unused.** Run with `scripts/07_longer_hold.py`.

| | hold20 (reference) | hold40 (trend only) | hold60 |
|---|---|---|---|
| Gaps, 2002-2009 | 5,467 | 5,284 | 5,140 |
| Fewest gaps in a year | 463 | 453 | 444 |
| Gaps closed within the limit | 16.8% | 27.9% | 37.1% |
| Lead over most-correlated pairs (points) | +6.0 | +8.5 | +11.0 |
| Lead over fast-closing pairs (points) | -0.5 | -0.2 | +1.0 (range -1.1 to +3.8) |
| LightGBM AUC, 2006-2009 | 0.537 | 0.509 | 0.494 |
| 95% range (ranked within each year) | 0.508-0.574 | 0.480-0.541 | 0.477-0.533 |
| **1. Steady** | pass | pass | pass |
| **2. Real couples** | fail | fail | **fail** |
| **3. Model has skill** | pass | fail | **fail** |
| **4. Makes money** | fail | fail | **fail** |

$100,000 at the start of 2006 became, by the end of 2009, after costs with 5 slots (holding the index: $96,747):

| | hold20 | hold40 | hold60 |
|---|---|---|---|
| LightGBM | $122,090 | $102,808 | $84,606 |
| Logistic regression | $170,365 | $94,567 | $148,729 |
| Buy every gap | $104,677 | $118,477 | $133,848 |

## Correction made after the first run

The first run also changed how much each trade counts in training, which the rule above does not mention. A reviewer caught it.
It was fixed and rerun, and the tables show the corrected run. The first run gave LightGBM $201,315 (hold20), $97,474 (hold40) and
$119,058 (hold60). hold60 failed the same three marks both times. hold20 passed mark 4 only in the first run.

## Why more closed gaps did not mean more profit

Worked out after the results, on all gaps, so these are explanations and not proof.

- **Most of the extra closures are what random movement gives.** With no pull at all, about 35% of these gaps would touch zero
  within 60 days. The real figure is 37%.
- **The pull is mostly over after 20 days.** The laggard gains 1.6% on the leader in days 1-20, then 0.3% and 0.1% in the next two
  20-day stretches; both later figures could be zero.
- **About half of a closing gap is the leader falling.** Buying only the laggard does not earn that part. In 29% of closed gaps the
  laggard lost money.
- **Trades that stay open get worse:** from +0.2% to -0.7% against the index, because the leader keeps running.
- Per gap, 60 days earned more against the index than 20 (2.3% against 1.2% after cost), but not more per day held. About 78% of that
  rise is ordinary stocks beating the index in those years.

## How much is luck

`scripts/08_seed_luck.py` changes nothing but LightGBM's random seeds (20 sets). The final account ranges from $108,000 to $210,000
for hold20 and from $74,000 to $191,000 for hold60. **No single account figure in these experiments should be trusted by itself,**
including experiment 1's.

## Checks

- Two reviewers separately rebuilt every trade in all three options from prices, with no differences, and their account values matched
  the first run. The reviewer who found the training mistake got about $122,000 (hold20) and $85,000 (hold60) without it, matching
  the corrected run. The rest of the corrected run has not been independently re-checked.
- No use of future prices was found for hold60.
- "No skill shown" is the right wording for hold60, not "no skill exists": with 16 quarters of data, a true AUC of 0.53 would pass
  the range test only about half the time.
- hold20's skill is weak evidence too. The settings were tuned on 20-day trades in the same years, and most other sensible settings
  the reviewers tried put chance back inside its range.
- No failed company appears in the 2000-2009 prices. If just 2-3% of all trades were missing ones that lost half their value,
  average profit per trade would drop by 1 to 1.5 percentage points.
