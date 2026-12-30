"""Experiment 3: predict whether the gap halves, on 2000-2009 only. Rule: docs/experiments/03-predict-the-gap.md"""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier

from couples.backtest import run_backtest
from couples.config import Config
from couples.evaluate import picks, skill
from couples.experiments import OUT, YEARS, auc_range, choose, gap_inputs, lead_range, load, lowest_p
from couples.features import build_features
from couples.gaps import find_gaps
from couples.model import DEFAULT, logistic, walk_forward
from couples.pipeline import hold_check

TARGET, SEEDS, SLOTS, FOLDER = 0.5, 20, (5, 10, 20), OUT / "predict_the_gap"
cfg = Config()


def prepare(panel, cands, groups, tick, exchange, frozen):
    """Couples and both comparison groups, their gaps, and the inputs."""
    rows = sorted(cands.row.unique())
    end = dict(zip(rows, [*rows[1:], len(panel.dates)]))
    sets = [pd.concat(p, ignore_index=True) for p in zip(*(choose(g, lowest_p(300), cfg, frozen["fdr"]) for _, g in cands.groupby("row")))]
    found = [find_gaps(panel, d.assign(end=d.row.map(end)), exchange, cfg, TARGET) for d in sets]
    for d in found:
        d.attrs = {}
    ev, ctl, fast = found
    ev["beats_index"] = ev.label
    ev["label"] = ev.reason.eq("closed").astype(int)
    ev["longest_exit"] = ev.e + cfg.max_hold
    X = build_features(panel, ev, tick, groups, cfg)[frozen["inputs"]].join(gap_inputs(panel, ev, groups, cfg, TARGET))
    return ev, ctl, fast, X


def lightgbm_seeds(k: int, settings: dict):
    """The frozen LightGBM with the k-th set of random seeds; k = 0 is the set used everywhere else."""
    p = {**DEFAULT, **settings, "subsample": .8, "subsample_freq": 1, "n_jobs": 1, "verbosity": -1}
    return lambda *_: VotingClassifier([(f"s{i}", LGBMClassifier(random_state=100 * k + i, **p)) for i in range(cfg.seeds)], voting="soft")


def account(ev, probs, panel, frozen) -> dict:
    sig = probs if "score" in probs and "entry" in probs else picks(ev, probs, frozen["cut"])
    r = {n: run_backtest(sig, panel, "2006-01-01", "2009-12-31", n, cfg.cost) for n in SLOTS}
    s = r[SLOTS[0]].stats
    return {"five": r[5].stats["total_return"], "average": float(np.mean([v.stats["total_return"] for v in r.values()])),
            "extra_double_cost": s["avg_extra_per_trade"] - (cfg.cost_stress - cfg.cost), "trades": s["trades"]}


def fit(name: str, k: int, ev, X, panel, frozen):
    """One model, one set of seeds: (name, k, predictions, account)."""
    warnings.filterwarnings("ignore")
    e = ev.assign(label=ev.beats_index) if name == "old target" else ev
    make = {"simple rule": logistic, "logistic": logistic}.get(name) or lightgbm_seeds(k, frozen["settings"])
    p = walk_forward(e, X[["random_chance"]] if name == "simple rule" else X, panel.dates, YEARS, make, None, cfg)
    return name, k, p, account(ev, p, panel, frozen)


if __name__ == "__main__":
    data = load()
    panel, frozen = data[0], data[5]
    ev, ctl, fast, X = prepare(*data)
    FOLDER.mkdir(exist_ok=True)
    for n, d in {"events": ev, "correlated": ctl, "fast": fast, "inputs": X}.items():
        d.to_parquet(FOLDER / f"{n}.parquet")
    jobs = [("simple rule", 0), ("logistic", 0), *((n, k) for n in ("new target", "old target") for k in range(SEEDS))]
    done = Parallel(n_jobs=4)(delayed(fit)(n, k, ev, X, panel, frozen) for n, k in jobs)
    probs = {n: p for n, k, p, _ in done if k == 0}
    pd.concat(probs).to_parquet(FOLDER / "probs.parquet")
    test = ev.loc[probs["new target"].index]
    runs = pd.DataFrame([{"name": n, "k": k, **a} for n, k, _, a in done]
                        + [{"name": "every gap", "k": 0, **account(ev, test.assign(score=test.z.abs()), panel, frozen)},
                           {"name": "index", "k": 0, **account(ev, test.iloc[:0].assign(score=[]), panel, frozen)}])
    runs.to_parquet(FOLDER / "accounts.parquet")
    middle = runs.groupby("name")[["five", "average", "extra_double_cost"]].median()

    real = {"correlated": hold_check(ev, ctl), "fast": hold_check(ev, fast)}
    sk = {n: skill(ev, p) | auc_range(ev, p, "Q") for n, p in probs.items()}
    money = ev.assign(label=ev.beats_index)
    lead = lead_range(ev, probs["new target"], probs["simple rule"])
    by_year = ev.groupby(ev.signal.dt.year).size().reindex(range(2002, 2010), fill_value=0)
    new, others = middle.loc["new target"], middle.drop("new target")
    won = sum(sk["new target"]["auc_by_year"][y] > sk["simple rule"]["auc_by_year"][y] for y in YEARS)
    marks = {"1_steady": bool(by_year.min() >= 100),
             "2_real": real["correlated"]["difference"] >= .05 and real["fast"]["range_95"][0] > 0,
             "3_skill": sk["new target"]["range_95"][0] > .5 and lead["range_95"][0] > 0 and won >= 3,
             "4_money": bool((new.five > others.five).all() and (new.average > others.average).all() and new.extra_double_cost > 0)}
    r = {"gaps": len(ev), "gaps_by_year": by_year.to_dict(), "halved": float(ev.label.mean()), "halved_by_year": ev.groupby(ev.signal.dt.year).label.mean().to_dict(),
         "laggard_beat_index_when_halved": float(ev.beats_index[ev.label.eq(1)].mean()), "against": real, "skill": sk, "lead_over_simple_rule": lead,
         "years_ahead_of_simple_rule": won, "same_scores_judged_on_beating_the_index": {n: auc_range(money, p, "Q") for n, p in probs.items()},
         "auc_over_seeds": {n: np.quantile([auc_range(ev, p, "Q", 1)["auc_within_year"] for m, _, p, _ in done if m == n], [0, .5, 1]).tolist() for n in ("new target",)},
         "accounts_middle": middle.to_dict("index"), "accounts_spread_five": runs.groupby("name").five.agg(["min", "max"]).to_dict("index"), "marks": marks, "passed": all(marks.values())}
    json.dump(r, open(OUT / "predict_the_gap.json", "w"), indent=1, default=float)
    for v in r["against"].values():
        v.pop("by_refresh")
    for v in r["skill"].values():
        v.pop("calibration")
    print(json.dumps(r, indent=1, default=float))
