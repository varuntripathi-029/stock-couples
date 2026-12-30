"""Shared code for experiments on 2000-2009. Each experiment's rule is written in docs/experiments before it runs."""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .config import DATA, Config
from .evaluate import compare, skill
from .features import build_features
from .gaps import find_gaps
from .model import lightgbm, logistic, walk_forward
from .pairs import assign_groups, eligible, select
from .panel import Panel
from .pipeline import hold_check, reference
from .store import load_prices

OUT, YEARS = DATA / "stage" / "dev", [2006, 2007, 2008, 2009]


def lowest_p(n: int):
    return lambda c: c.nsmallest(n, "p")


def load():
    """(prices, tested pairs, industry groups by refresh, tickers, exchange, frozen settings), all from 2000-2009."""
    cfg, panel = Config(), Panel.from_long(load_prices("dev"))
    tick, industry, _, exchange = reference()
    cands, groups = pd.read_parquet(OUT / "cands.parquet"), {}
    for row in sorted(cands.row.unique()):
        px = panel.close[eligible(panel, row, cfg)].iloc[row - cfg.formation_days:row]
        groups[row] = assign_groups(np.log(px.ffill().bfill()).diff().iloc[1:], industry)
    return panel, cands, groups, tick, exchange, json.load(open(DATA / "frozen.json"))


def choose(cands: pd.DataFrame, rule, cfg: Config, fdr: float):
    """(couples, most-correlated pairs, fast-closing pairs) at one refresh, equal in number."""
    if rule is None:
        return select(cands, cfg, fdr)
    good = cands[cands.beta.gt(0) & cands.sigma.gt(1e-4)]
    fast = good[good.half_life.le(cfg.max_half_life)]
    k = rule(fast)
    return k, good.nlargest(len(k), "corr"), fast.nlargest(len(k), "corr")


def auc_range(ev: pd.DataFrame, p: pd.DataFrame, block: str = "M", boots: int = 2000) -> dict:
    """95% range of AUC (scores ranked within each year), resampling whole months or quarters."""
    y, s = ev.label[p.index].to_numpy(), p.score.groupby(p.year).rank(pct=True).to_numpy()
    where = list(pd.Series(range(len(p))).groupby(ev.signal[p.index].dt.to_period(block).to_numpy()).apply(np.array))
    rng, out = np.random.default_rng(0), []
    for _ in range(boots):
        i = np.concatenate([where[j] for j in rng.integers(0, len(where), len(where))])
        if 0 < y[i].mean() < 1:
            out.append(roc_auc_score(y[i], s[i]))
    return {"auc_within_year": float(roc_auc_score(y, s)), "range_95": np.quantile(out, [.025, .975]).tolist()}


def lead_range(ev: pd.DataFrame, p: pd.DataFrame, q: pd.DataFrame, block: str = "Q", boots: int = 2000) -> dict:
    """AUC of p minus AUC of q on the same gaps, with a 95% range from the same resampled blocks for both."""
    y = ev.label[p.index].to_numpy()
    a, b = (d.score.groupby(d.year).rank(pct=True).reindex(p.index).to_numpy() for d in (p, q))
    where = list(pd.Series(range(len(p))).groupby(ev.signal[p.index].dt.to_period(block).to_numpy()).apply(np.array))
    rng, out = np.random.default_rng(0), []
    for _ in range(boots):
        i = np.concatenate([where[j] for j in rng.integers(0, len(where), len(where))])
        if 0 < y[i].mean() < 1:
            out.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {"lead": float(roc_auc_score(y, a) - roc_auc_score(y, b)), "range_95": np.quantile(out, [.025, .975]).tolist()}


def gap_inputs(panel: Panel, ev: pd.DataFrame, groups: dict, cfg: Config, target: float) -> pd.DataFrame:
    """Industry volatility, the gap's own volatility, and the chance that a random walk that jumpy reaches the target in time.
    All known at the close of the signal day."""
    logc = np.log(panel.close.ffill())
    L, ret, col = logc.to_numpy(), logc.diff(), {t: i for i, t in enumerate(panel.close.columns)}
    industry = {row: {k: ret[list(m.index)].iloc[row - 30:].mean(axis=1).rolling(20).std() for k, m in g.groupby(g)} for row, g in groups.items()}
    rows = []
    for e in ev.itertuples(index=False):
        y, x = (e.a, e.b) if e.z > 0 else (e.b, e.a)
        w = slice(e.t - 60, e.t + 1)
        z = (L[w, col[y]] - e.alpha - e.beta * L[w, col[x]]) / e.sigma
        vol = np.diff(z).std()
        rows.append((industry[e.row][e.group].loc[panel.dates[e.t]], vol, 2 * norm.sf((1 - target) * abs(e.z) / (vol * np.sqrt(cfg.max_hold)))))
    return pd.DataFrame(rows, index=ev.index, columns=["group_vol20", "gap_vol60", "random_chance"]).astype(float)


def run(name: str, rule, cfg: Config, data, folder: str, block: str = "M", last_signal: int | None = None, full_hold: bool = False) -> dict:
    """Couples, gaps, model and backtest for one option. `last_signal` drops later signals;
    `full_hold` trains only on trades whose longest possible hold had ended."""
    warnings.filterwarnings("ignore")
    panel, cands, groups, tick, exchange, frozen = data
    rows = sorted(cands.row.unique())
    end = dict(zip(rows, [*rows[1:], len(panel.dates)]))
    sets = [pd.concat(p, ignore_index=True) for p in zip(*(choose(g, rule, cfg, frozen["fdr"]) for _, g in cands.groupby("row")))]
    found = []
    for d in sets:
        e = find_gaps(panel, d.assign(end=d.row.map(end)), exchange, cfg)
        e.attrs = {}
        found.append(e if last_signal is None else e[e.t <= last_signal].reset_index(drop=True))
    ev, ctl, fast = found
    X = build_features(panel, ev, tick, groups, cfg)[frozen["inputs"]]
    train = ev.assign(longest_exit=ev.e + cfg.max_hold) if full_hold else ev  # weights still use the real exit
    fit = lambda f, **k: walk_forward(train, X, panel.dates, YEARS, f, frozen["settings"], cfg, **k)
    probs = {"model": fit(lightgbm), "logistic": fit(logistic)}
    account = lambda slots, cost: compare(ev, probs, panel, "2006-01-01", "2009-12-31", slots, frozen["cut"], cost)
    base, stress = account(frozen["slots"], cfg.cost), account(frozen["slots"], cfg.cost_stress)
    by_year = ev.groupby(ev.signal.dt.year).size().reindex(range(2002, 2010), fill_value=0)
    corr, quick = hold_check(ev, ctl), hold_check(ev, fast)
    sk = {k: skill(ev, p) | auc_range(ev, p, block) for k, p in probs.items()}
    ret = {k: r.stats["total_return"] for k, r in base.items()}
    r = {"option": name, "max_hold": cfg.max_hold, "couples": sets[0].groupby("row").size().reindex(rows, fill_value=0).tolist(), "gaps": len(ev),
         "gaps_by_year": by_year.to_dict(), "against_correlated": corr, "against_fast": quick, "skill": sk,
         "shuffled_auc": [skill(ev, fit(lightgbm, shuffle=s))["auc"] for s in range(5)],
         "total_return": ret, "return_by_slots": {n: {k: v.stats["total_return"] for k, v in account(n, cfg.cost).items()} for n in (5, 10, 20)},
         "extra_per_trade": {k: v.stats["avg_extra_per_trade"] for k, v in base.items() if k != "index"},
         "extra_double_cost": stress["model"].stats["avg_extra_per_trade"],
         "days_held": float((ev.x - ev.e).mean()), "stats": {k: v.stats for k, v in base.items()}, "trades": base["model"].stats["trades"]}
    m = sk["model"]
    r["marks"] = {"1_steady": bool(by_year.min() >= 100),
                  "2_real": corr["difference"] >= .05 and quick["range_95"][0] > 0,
                  "3_skill": m["range_95"][0] > .5 and sum(v > .5 for v in m["auc_by_year"].values()) >= 3,
                  "4_money": all(ret["model"] > ret[o] for o in ("logistic", "every", "index")) and r["extra_double_cost"] > 0}
    out = OUT / folder
    out.mkdir(exist_ok=True)
    ev.to_parquet(out / f"{name}_events.parquet")
    ctl.to_parquet(out / f"{name}_correlated.parquet")
    fast.to_parquet(out / f"{name}_fast.parquet")
    X.to_parquet(out / f"{name}_inputs.parquet")
    pd.concat(probs).to_parquet(out / f"{name}_probs.parquet")
    return r


def report(results: list[dict], path):
    """Save everything; print it without the long tables."""
    json.dump(results, open(path, "w"), indent=1, default=float)
    for r in json.loads(json.dumps(results, default=float)):
        for k in ("against_correlated", "against_fast"):
            r[k].pop("by_refresh")
        for v in r["skill"].values():
            v.pop("calibration")
        print(json.dumps(r), "\n")
