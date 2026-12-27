"""How much of experiment 2's account result is luck: refit LightGBM with 20 other sets of random seeds. Run after 07_longer_hold.py."""
import warnings
from dataclasses import replace

import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier

from couples.backtest import run_backtest
from couples.config import Config
from couples.evaluate import picks
from couples.experiments import OUT, YEARS, load
from couples.model import DEFAULT, walk_forward


def account(hold: int, k: int, panel, frozen: dict) -> tuple:
    """Final value of $100,000 with 5 slots. k = 0 gives the seeds used in the experiment."""
    warnings.filterwarnings("ignore")
    ev, X = (pd.read_parquet(OUT / "longer_hold" / f"hold{hold}_{n}.parquet") for n in ("events", "inputs"))
    p = {**DEFAULT, **frozen["settings"], "subsample": .8, "subsample_freq": 1, "n_jobs": 1, "verbosity": -1}
    make = lambda *_: VotingClassifier([(f"s{i}", LGBMClassifier(random_state=100 * k + i, **p)) for i in range(5)], voting="soft")
    cfg = replace(Config(), max_hold=hold)
    probs = walk_forward(ev.assign(longest_exit=ev.e + hold), X, panel.dates, YEARS, make, None, cfg)
    r = run_backtest(picks(ev, probs, frozen["cut"]), panel, "2006-01-01", "2009-12-31", frozen["slots"], cfg.cost)
    return hold, k, 1e5 * (1 + r.stats["total_return"])


if __name__ == "__main__":
    panel, *_, frozen = load()
    t = pd.DataFrame(Parallel(n_jobs=4)(delayed(account)(h, k, panel, frozen) for h in (20, 60) for k in range(20)), columns=["hold", "seeds", "end"])
    t.to_parquet(OUT / "longer_hold" / "seed_luck.parquet")
    print(t[t.seeds == 0].round(0).to_string(index=False))
    print(t.groupby("hold").end.quantile([0, .05, .5, .95, 1]).unstack().round(0).to_string())
