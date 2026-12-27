"""Experiment 2: hold for up to 60 days, on 2000-2009 only. Rule: docs/experiments/02-longer-hold.md"""
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed

from couples.config import Config
from couples.experiments import OUT, load, lowest_p, report, run

HOLDS = (20, 40, 60)

if __name__ == "__main__":
    data = load()
    last = len(data[0].dates) - 1 - max(HOLDS) - 1  # the latest signal whose 60-day trade can finish
    res = Parallel(n_jobs=3)(delayed(run)(f"hold{h}", lowest_p(300), replace(Config(), max_hold=h), data, "longer_hold", "Q", last, True) for h in HOLDS)
    for r in res:  # mark 4 also needs the average of 5, 10 and 20 slots
        avg = {k: float(np.mean([v[k] for v in r["return_by_slots"].values()])) for k in r["total_return"]}
        r["average_return_over_slots"] = avg
        r["marks"]["4_money"] = r["marks"]["4_money"] and all(avg["model"] > avg[o] for o in ("logistic", "every", "index"))
    report(res, OUT / "longer_hold.json")
