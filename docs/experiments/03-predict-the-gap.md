# Experiment 3: predict whether the gap shrinks, not whether the stock wins

Rule written 2026-12-30 13:09 IST, before any model was run. Data: 2000-2009 only.

## Problem

So far the model predicts whether the laggard beats the index after costs. That is mostly noise. Whether the gap itself shrinks may be
easier to predict.

Known before writing this rule: with full closing as the target, only 4.1% of the 300-couple gaps closed within 5 days (222 of 5,467)
and 16.8% within 20. That is why the target is half closing within 20 days. The share that halves had not been looked at.

## Set-up

- **Couples:** the 300 lowest-p pairs per half-year, as in experiments 1 and 2.
- **Target:** the gap is at most half its signal-day size at any close within the 20-day hold.
- **Trade:** buy the laggard at the next open; sell at the open after the gap has halved, or after 20 trading days.
- **Inputs:** the same 45, plus three: the industry's 20-day volatility, the gap's own 60-day volatility, and the random-walk chance (below).
- Settings, top-20% cut-off and slots stay frozen. Training uses purged walk-forward with a 20-day embargo and the longest-hold rule.

Compared on exactly the same gaps:

| Name | What it is |
|---|---|
| new target | LightGBM predicting that the gap halves |
| old target | LightGBM predicting that the laggard beats the index |
| simple rule | logistic regression on one number: the chance that a random walk as jumpy as this gap would halve it in 20 days |
| logistic | logistic regression on all inputs, new target |
| every gap, index | as before |

The simple rule matters because a jumpy gap crosses any line more often, with no real pull. A high AUC alone proves nothing.

## It passes only if all four hold

1. **Steady:** at least 100 gaps in every year from 2002 to 2009.
2. **Real couples:** the share of gaps that halve is at least 5 points above the most-correlated pairs, and above the fast-closing pairs
   with a 95% range that stays above zero.
3. **Model has skill (2006-2009):** the AUC range of the new target stays above 0.5; its lead over the simple rule has a 95% range above
   zero; and it beats the simple rule in at least 3 of 4 years. Ranges resample three-month blocks.
4. **Makes money (2006-2009):** taking the middle result of 20 sets of random seeds, the new target ends above the old target, the simple
   rule, logistic, every gap and the index, both with 5 slots and on the average of 5, 10 and 20 slots. Its middle extra profit per
   trade is positive at double cost.

If it fails, the last official run is not used. If it passes, nothing else runs without the owner's decision.

---

# Results

**It passed 1 of 4 marks, so it fails and the last official run stays unused.** Run with `scripts/09_predict_the_gap.py`.

There were 5,814 gaps, at least 470 in every year, and 43.4% halved within 20 days.

| 2006-2009 | AUC: does the gap halve? | $100,000 became, 5 slots | Average return, 5/10/20 slots |
|---|---|---|---|
| **LightGBM, new target** | **0.634** | $124,023 | +28% |
| LightGBM, old target | 0.525 | $146,009 | +40% |
| Simple rule (one number) | 0.672 | $250,589 | +86% |
| Logistic, all inputs | 0.648 | $134,252 | +47% |
| Buy every gap | - | $158,749 | +68% |
| Index | - | $96,747 | -3% |

LightGBM rows show the middle account of 20 seed sets. Across those sets, the new target ended between $86,000 and $195,000.

| Mark | Result |
|---|---|
| 1. Steady | **pass** |
| 2. Real couples | **fail**: 11.0 points above the most-correlated pairs, but only 1.4 above fast-closing pairs (range -0.1 to +3.8) |
| 3. Skill | **fail**: AUC is above chance (range 0.564-0.616, ranked within each year), but behind the simple rule in all 4 years (lead -0.030, range -0.071 to +0.003) |
| 4. Makes money | **fail**: below the old target, the simple rule, logistic and buying every gap |

## What this says

- **An easier question gives a higher AUC, not a better strategy.** AUC rose from 0.525 to 0.634 on the same gaps, and the account got smaller.
- **Much of what can be predicted is how jumpy the gap is.** One formula with no market knowledge beat LightGBM. LightGBM does keep a
  small skill once known volatility is held fixed (AUC about 0.55), but adding it to a volatility-only forecast gained nothing clear.
- **A halved gap is not a winning trade.** The leader's fall supplied about 47% of the closing, which a buyer of the laggard never earns.
  About a quarter of halved gaps still failed to beat the index after costs. Gaps that did not halve lost 2.2% on average.
- **Jumpier gaps are no bargain.** From the least to the most jumpy fifth, halving rises from 33% to 64%, but average profit falls from
  1.2% to 0.4%, because winners shrink and losers grow.

## The simple rule's $250,589 is not a discovery

- Its AUC for picking laggards that beat the index is 0.488, no better than chance.
- The same picks, taken in random order when slots are full, give a middle result near +70%, with a range from about +9% to +168%.
- The gaps it picked earned 0.9% each after costs. The gaps it rejected earned 1.3%.

## Checks

- Two reviewers rebuilt every gap, label and account from prices with no differences. No use of future prices was found.
- Experiment 2 gives identical results after the code change.
- There is some real pull: 43% of gaps halve, against 38-39% for simulated random walks of the same volatility. The comparison pairs show
  nearly the same pull, so it is not special to the chosen couples.
- The random-walk formula assumes constant watching, so it overstates the chance slightly (46% on average). It is used only for ranking.
- The "top 20%" cut-off is set on past scores. Volatility rose, so the simple rule picked 51% of test gaps and the new target 35%.
- Other LightGBM settings were tried afterwards as a diagnosis. None clearly beat the simple rule.
- Failed companies are still missing, so all profit figures are probably too high.
