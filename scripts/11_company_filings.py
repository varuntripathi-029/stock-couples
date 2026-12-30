"""Experiment 5: company filings as inputs, on 2000-2009 only. Rule: docs/experiments/05-company-filings.md
Usage: 11_company_filings.py quiet | model   (run 10_two_sided.py first)"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier, LGBMRegressor

from couples.config import Config
from couples.experiments import OUT, YEARS, gap_inputs, load
from couples.features import build_features
from couples.model import DEFAULT, overlap_weights, split
from couples.news import news_inputs, read_news
from couples.twosided import profit, run_account

BORROW, SLOTS, SEEDS, CAP, BOOTS, FOLDER = .03, (5, 10, 20), 20, .5, 5000, OUT / "company_filings"
VERSIONS = [("profit", True), ("profit", False), ("yes/no", True), ("yes/no", False)]
cfg = Config()


def get_trades(panel, tick):
    """The simple two-sided trades with their profit, and the filing inputs."""
    ev = pd.read_parquet(OUT / "two_sided" / "simple_couples.parquet")
    ev["profit"], ev["longest_exit"] = profit(ev, cfg.cost, BORROW), ev.e + cfg.max_hold
    path = FOLDER / "news.parquet"
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        ciks = tick.set_index("ticker").cik.dropna().astype(int)
        read_news(ciks[sorted(set(ev.a) | set(ev.b))], "2009-12-31").to_parquet(path)
    return ev, news_inputs(ev, pd.read_parquet(path), panel.dates)


def draws(ev, seed=0):
    """Trade quarter numbers and 5,000 resamples of the quarters."""
    q = ev.signal.dt.to_period("Q")
    code, names = pd.factorize(q, sort=True)
    return code, len(names), np.random.default_rng(seed).integers(0, len(names), (BOOTS, len(names)))


def same_quarter_gap(ev, group: pd.Series) -> dict:
    """Average profit where `group` is true minus where it is false, compared inside each quarter."""
    t = ev.profit.groupby([ev.signal.dt.to_period("Q"), group.to_numpy()]).agg(["mean", "size"]).unstack()
    t = t.dropna()
    diff, n1, n0 = t["mean"][True] - t["mean"][False], t["size"][True], t["size"][False]
    w = n1 * n0 / (n1 + n0)
    pick = np.random.default_rng(0).integers(0, len(t), (BOOTS, len(t)))
    d, v = (diff * w).to_numpy(), w.to_numpy()
    year = t.index.year
    return {"difference": float(d.sum() / v.sum()), "range_95": np.quantile(d[pick].sum(1) / v[pick].sum(1), [.025, .975]).tolist(),
            "by_year": {int(y): float(d[year == y].sum() / v[year == y].sum()) for y in sorted(set(year))}}


def mean_range(ev, mask=None, minus_all=False) -> dict:
    code, n, pick = draws(ev)
    p, m = ev.profit.to_numpy(), np.ones(len(ev), bool) if mask is None else np.asarray(mask)
    total = lambda k: (np.bincount(code[k], p[k], n), np.bincount(code[k], minlength=n))
    s, c = total(m)
    out, avg = s[pick].sum(1) / np.maximum(c[pick].sum(1), 1), p[m].mean()
    if minus_all:
        s, c = total(np.ones(len(ev), bool))
        out, avg = out - s[pick].sum(1) / c[pick].sum(1), avg - p.mean()
    return {"average": float(avg), "range_95": np.quantile(out, [.025, .975]).tolist()}


def quiet(panel, ev, F):
    is_quiet = (F.a_news5 == 0) & (F.b_news5 == 0)
    r = {"trades": len(ev), "quiet_share": float(is_quiet.mean()), "share_by_year": is_quiet.groupby(ev.signal.dt.year).mean().to_dict(),
         "quiet": mean_range(ev, is_quiet), "news": mean_range(ev, ~is_quiet), "same_quarter": same_quarter_gap(ev, is_quiet),
         "plain_difference": float(ev.profit[is_quiet].mean() - ev.profit[~is_quiet].mean())}
    s = r["same_quarter"]
    r["marks"] = {"1_quiet_earns_more": s["range_95"][0] > 0, "2_years": sum(v > 0 for v in s["by_year"].values()) >= 5}
    r["passed"] = all(r["marks"].values())
    # Extra looks, not part of the pass rule: each input on its own.
    r["each_input"] = {c: {"share": float((F[c] > 0).mean()), **{k: v for k, v in same_quarter_gap(ev, F[c] > 0).items() if k != "by_year"}}
                       for c in F if (F[c] > 0).sum() >= 100}
    json.dump(r, open(OUT / "company_filings_quiet.json", "w"), indent=1, default=float)
    print(json.dumps(r, indent=1, default=float))


def fit(target: str, k: int, ev, X, dates, settings) -> pd.DataFrame:
    """Purged yearly walk-forward with the k-th set of seeds: score and top-20% cut-off for every 2006-2009 trade."""
    warnings.filterwarnings("ignore")
    p = {**DEFAULT, **settings, "subsample": .8, "subsample_freq": 1, "n_jobs": 1, "verbosity": -1}
    w, out = overlap_weights(ev), []
    for year in YEARS:
        train, adjust, test = (np.asarray(m) for m in split(ev, dates, year, cfg))
        now, past = np.zeros(test.sum()), np.zeros(adjust.sum())
        for i in range(cfg.seeds):
            if target == "profit":
                m = LGBMRegressor(random_state=100 * k + i, **p).fit(X[train], ev.profit[train].clip(-CAP, CAP), sample_weight=w[train])
                f = m.predict
            else:
                m = LGBMClassifier(random_state=100 * k + i, **p).fit(X[train], ev.profit[train] > 0, sample_weight=w[train])
                f = lambda d, m=m: m.predict_proba(d)[:, 1]
            now, past = now + f(X[test]) / cfg.seeds, past + f(X[adjust]) / cfg.seeds
        out.append(pd.DataFrame({"score": now, "cut": np.quantile(past, .8)}, index=ev.index[test]))
    return pd.concat(out)


def account(ev, panel) -> dict:
    return {n: run_account(ev, panel, "2006-01-01", "2009-12-31", n, cfg.cost, BORROW)[2]["total_return"] for n in SLOTS}


def one(version, k, ev, X, F, panel, settings):
    target, filings = version
    s = fit(target, k, ev, X.join(F) if filings else X, panel.dates, settings)
    q = s[s.score >= s.cut]
    return version, k, s, account(ev.loc[q.index].assign(score=q.score), panel)


def rank_link(ev, score, other=None) -> dict:
    """Correlation of score and profit, both ranked within each year; or its lead over another score."""
    year = ev.signal.dt.year
    rank = lambda v: v.groupby(year).rank(pct=True).to_numpy() - .5
    code, n, pick = draws(ev)
    y = rank(ev.profit)

    def link(s):
        x = rank(s)
        part = np.stack([np.bincount(code, v, n) for v in (x * y, x * x, y * y, x, y, np.ones(len(x)))], 1)
        corr = lambda t: (t[..., 0] - t[..., 3] * t[..., 4] / t[..., 5]) / np.sqrt((t[..., 1] - t[..., 3] ** 2 / t[..., 5]) * (t[..., 2] - t[..., 4] ** 2 / t[..., 5]))
        return corr(part.sum(0)), corr(part[pick].sum(1))

    a, d = link(score)
    if other is not None:
        b, e = link(other)
        a, d = a - b, d - e
    return {"value": float(a), "range_95": np.quantile(d, [.025, .975]).tolist()}


def model(panel, ev, F, tick, groups, frozen):
    ev["same_b_today"], ev["gaps_today"] = ev.same_b_today.astype(float), ev.gaps_today.astype(float)
    X = build_features(panel, ev, tick, groups, cfg)[frozen["inputs"]].join(gap_inputs(panel, ev, groups, cfg, 0.0))
    done = Parallel(n_jobs=5)(delayed(one)(v, k, ev, X, F, panel, frozen["settings"]) for v in VERSIONS for k in range(SEEDS))
    test = ev[ev.signal.dt.year.isin(YEARS)]
    r, scores = {"trades": len(test), "every_trade": mean_range(test), "every_account": float(np.mean(list(account(test.assign(score=test.z.abs()), panel).values())))}, {}
    for v in VERSIONS:
        mine = [(s, a) for name, _, s, a in done if name == v]
        s = sum(m for m, _ in mine) / SEEDS
        scores[v] = s.reindex(test.index)
        ends = [float(np.mean(list(a.values()))) for _, a in mine]
        chosen = scores[v].score >= scores[v].cut
        by_year = {y: rank_link(g, scores[v].score[g.index])["value"] for y, g in test.groupby(test.signal.dt.year)}
        r[f"{v[0]}, {'with' if v[1] else 'without'} filings"] = {
            "rank_link": rank_link(test, scores[v].score), "by_year": by_year, "picked": int(chosen.sum()), "picks": mean_range(test, chosen),
            "picks_over_all": mean_range(test, chosen, True), "account_middle": float(np.median(ends)), "account_range": [min(ends), max(ends)]}
    r["filings_lead"] = {t: rank_link(test, scores[(t, True)].score, scores[(t, False)].score) for t in ("profit", "yes/no")}
    a, b = r["profit, with filings"], r["profit, without filings"]
    r["marks"] = {"1_ranks_trades": a["rank_link"]["range_95"][0] > 0, "2_filings_help": r["filings_lead"]["profit"]["range_95"][0] > 0,
                  "3_picks_earn_more": a["picks_over_all"]["range_95"][0] > 0, "4_account": a["account_middle"] > max(r["every_account"], b["account_middle"])}
    r["passed"] = all(r["marks"].values())
    F.to_parquet(FOLDER / "filing_inputs.parquet")
    X.to_parquet(FOLDER / "other_inputs.parquet")
    pd.concat({f"{t}|{f}": s for (t, f), s in scores.items()}).to_parquet(FOLDER / "scores.parquet")
    json.dump(r, open(OUT / "company_filings_model.json", "w"), indent=1, default=float)
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    panel, _, groups, tick, _, frozen = load()
    ev, F = get_trades(panel, tick)
    quiet(panel, ev, F) if sys.argv[1] == "quiet" else model(panel, ev, F, tick, groups, frozen)
