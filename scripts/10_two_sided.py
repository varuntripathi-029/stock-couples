"""Experiment 4: buy the laggard and short the leader, on 2000-2009 only. Rule: docs/experiments/04-two-sided.md"""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier

from couples.config import INDEX, Config
from couples.evaluate import skill
from couples.experiments import OUT, YEARS, auc_range, choose, gap_inputs, load, lowest_p
from couples.features import build_features
from couples.model import DEFAULT, walk_forward
from couples.twosided import Rules, find_trades, profit, run_account

BORROW, BORROW_STRESS, SLOTS, SEEDS, FOLDER = .03, .10, (5, 10, 20), 20, OUT / "two_sided"
VERSIONS = {"simple": Rules(turn=False, ou_target=False, stop=False), "plus turn": Rules(ou_target=False, stop=False),
            "plus target": Rules(stop=False), "full": Rules()}
cfg = Config()


def blocks_range(ev: pd.DataFrame, values: pd.Series, other: tuple | None = None, boots: int = 5000) -> dict:
    """Average with a 95% range, resampling three-month blocks; or the difference from another (trades, values) set in the same blocks."""
    total = lambda e, v: v.groupby(e.signal.dt.to_period("Q")).agg(["sum", "size"])
    x = total(ev, values)
    y = total(*other) if other else None
    q = x.index if y is None else x.index.union(y.index)
    pick = np.random.default_rng(0).integers(0, len(q), (boots, len(q)))
    mean = lambda d: (lambda s: s[..., 0] / np.maximum(s[..., 1], 1))(d.reindex(q, fill_value=0).to_numpy()[pick].sum(1))
    draws = mean(x) - (mean(y) if y is not None else 0)
    return {"average": float(values.mean() - (other[1].mean() if other else 0)), "range_95": np.quantile(draws, [.025, .975]).tolist()}


def trades(version: str, group: int, sets, panel, exchange):
    ev, skipped = find_trades(panel, sets[group], exchange, cfg, VERSIONS[version])
    return version, group, ev, skipped


def accounts(ev, panel, start, cost=cfg.cost, borrow=BORROW) -> dict:
    return {n: run_account(ev, panel, start, "2009-12-31", n, cost, borrow)[2] for n in SLOTS}


def model(k: int, ev, X, panel, frozen):
    """LightGBM with the k-th set of seeds: its predictions and accounts."""
    warnings.filterwarnings("ignore")
    p = {**DEFAULT, **frozen["settings"], "subsample": .8, "subsample_freq": 1, "n_jobs": 1, "verbosity": -1}
    make = lambda *_: VotingClassifier([(f"s{i}", LGBMClassifier(random_state=100 * k + i, **p)) for i in range(cfg.seeds)], voting="soft")
    probs = walk_forward(ev, X, panel.dates, YEARS, make, None, cfg)
    q = probs[probs.score >= probs[f"cut_{frozen['cut']:.2f}"]]
    return k, probs, accounts(ev.loc[q.index].assign(score=q.score), panel, "2006-01-01")


def expected_picks(ev, dates) -> pd.DataFrame:
    """Top 20% by Ornstein-Uhlenbeck expected profit; the cut-off comes from trades finished before the year, over the last two years."""
    out = []
    for y in YEARS:
        start, back = (int(np.searchsorted(dates.values, np.datetime64(f"{v}-01-01"))) for v in (y, y - 2))
        past = ev[(ev.t >= back) & (ev.longest_exit + cfg.embargo_days < start)]
        now = ev[ev.signal.dt.year == y]
        out.append(now[now.expected >= past.expected.quantile(.8)])
    d = pd.concat(out)
    return d.assign(score=d.expected)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    panel, cands, groups, tick, exchange, frozen = load()
    FOLDER.mkdir(exist_ok=True)
    rows = sorted(cands.row.unique())
    end = dict(zip(rows, [*rows[1:], len(panel.dates)]))
    sets = [pd.concat(p, ignore_index=True) for p in zip(*(choose(g, lowest_p(300), cfg, frozen["fdr"]) for _, g in cands.groupby("row")))]
    sets = [d.assign(end=d.row.map(end)) for d in sets]
    found = Parallel(n_jobs=4)(delayed(trades)(v, g, sets, panel, exchange) for v in VERSIONS for g in range(3))
    spy = panel.close[INDEX]
    index = spy[spy.index >= "2002-01-01"].pct_change().dropna()
    index_sharpe = float(index.mean() / index.std() * np.sqrt(252))

    versions = {}
    for v in VERSIONS:
        (ev, sk), (ctl, _), (fast, _) = [(e, s) for name, _, e, s in found if name == v]
        for n, d in {"couples": ev, "correlated": ctl, "fast": fast}.items():
            d.to_parquet(FOLDER / f"{v.replace(' ', '_')}_{n}.parquet")
        p, pc, pf = (profit(d, cfg.cost, BORROW) for d in (ev, ctl, fast))
        calm = ~ev.signal.between("2008-07-01", "2009-06-30")
        ranked = ev.assign(score=ev.z.abs())
        versions[v] = {
            "trades": len(ev), "by_year": ev.groupby(ev.signal.dt.year).size().reindex(range(2002, 2010), fill_value=0).to_dict(), "skipped": sk,
            "reasons": ev.reason.value_counts(normalize=True).round(4).to_dict(), "days_held": float((ev.x - ev.e).mean()), "win_rate": float((p > 0).mean()),
            "profit": blocks_range(ev, p), "before_costs": float((ev.ret_b - ev.ret_a).mean()), "laggard": float(ev.ret_b.mean()), "leader": float(ev.ret_a.mean()),
            "stress": float(profit(ev, cfg.cost_stress, BORROW_STRESS).mean()), "without_crisis": blocks_range(ev[calm], p[calm]),
            "profit_by_year": p.groupby(ev.signal.dt.year).mean().to_dict(), "worst": float(p.min()),
            "correlated": blocks_range(ctl, pc), "fast": blocks_range(fast, pf),
            "over_correlated": blocks_range(ev, p, (ctl, pc)), "over_fast": blocks_range(ev, p, (fast, pf)), "accounts": accounts(ranked, panel, "2002-01-01")}
    f = versions["full"]
    marks = {"1_steady": min(f["by_year"].values()) >= 100,
             "2_real_couples": f["over_correlated"]["range_95"][0] > 0 and f["over_fast"]["range_95"][0] > 0,
             "3_real_profit": f["profit"]["range_95"][0] > 0 and f["without_crisis"]["average"] > 0 and sum(v > 0 for v in f["profit_by_year"].values()) >= 6,
             "4_good_account": all(a["total_return"] > 0 and a["sharpe"] > index_sharpe for a in f["accounts"].values()) and f["stress"] > 0}

    ev = next(e for n, g, e, _ in found if n == "full" and g == 0)
    ev["label"] = (profit(ev, cfg.cost, BORROW) > 0).astype(int)
    ev["longest_exit"] = ev.e + cfg.max_hold
    X = build_features(panel, ev, tick, groups, cfg)[frozen["inputs"]].join(gap_inputs(panel, ev, groups, cfg, .5)).join(
        ev[["waited", "peak", "target_gap", "expected"]].astype(float))
    X.to_parquet(FOLDER / "inputs.parquet")
    fits = Parallel(n_jobs=4)(delayed(model)(k, ev, X, panel, frozen) for k in range(SEEDS))
    probs = fits[0][1]
    probs.to_parquet(FOLDER / "probs.parquet")
    test = ev.loc[probs.index]
    p = profit(test, cfg.cost, BORROW)
    chosen = probs.score >= probs[f"cut_{frozen['cut']:.2f}"]
    average = lambda a: float(np.mean([v["total_return"] for v in a.values()]))
    every = accounts(test.assign(score=test.z.abs()), panel, "2006-01-01")
    ou = expected_picks(ev, panel.dates)
    ou_account = accounts(ou, panel, "2006-01-01")
    spread = [average(a) for _, _, a in fits]
    ml = {"skill": skill(ev, probs) | auc_range(ev, probs, "Q"), "picked": int(chosen.sum()), "of": len(test), "all_trades": blocks_range(test, p),
          "picks": blocks_range(test[chosen], p[chosen]), "picks_over_all": blocks_range(test[chosen], p[chosen], (test, p)),
          "expected_rule_picks": blocks_range(ou, profit(ou, cfg.cost, BORROW)), "auc_expected_rule": float(auc_range(ev, probs.assign(score=test.expected), "Q")["auc_within_year"]),
          "account_average": {"model_middle": float(np.median(spread)), "model_min": min(spread), "model_max": max(spread), "every": average(every), "expected_rule": average(ou_account)}}
    a = ml["account_average"]
    ml["adds_something"] = bool(ml["skill"]["range_95"][0] > .5 and ml["picks_over_all"]["range_95"][0] > 0 and a["model_middle"] > max(a["every"], a["expected_rule"]))
    ml["skill"].pop("calibration")
    r = {"index_sharpe": index_sharpe, "versions": versions, "marks": marks, "passed": all(marks.values()), "lightgbm": ml}
    json.dump(r, open(OUT / "two_sided.json", "w"), indent=1, default=float)
    print(json.dumps(r, default=float))
