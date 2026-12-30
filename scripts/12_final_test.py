"""Final test of the no-news pairs rule. Rule: docs/experiments/06-final-test.md
Usage: 12_final_test.py rehearse   2002-2009, any number of times
       12_final_test.py official   2010-2022, once. Only if it stopped before giving a result: official "what went wrong" """
import hashlib
import json
import sys
import warnings
import zipfile
from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from couples.config import DATA, INDEX, REF, ROOT, Config
from couples.experiments import choose, lowest_p
from couples.news import known_row, news_inputs, on_record, read_news
from couples.panel import Panel
from couples.pipeline import all_candidates, reference
from couples.store import load_prices
from couples.twosided import Rules, compound, find_trades, profit, run_account

cfg, SIMPLE = Config(), Rules(turn=False, ou_target=False, stop=False)
BORROW, HARSH_COST, HARSH_BORROW, CALM, SLOTS, BOOTS = .03, .003, .10, .16, (5, 10, 20), 5000
MODE = {"rehearse": dict(through="dev", start="2002-01-01", end="2009-12-31", years=range(2002, 2010), need=6),
        "official": dict(through="y2022", start="2010-01-01", end="2022-12-31", years=range(2010, 2023), need=9)}
CODE = ["docs/experiments/06-final-test.md", "scripts/12_final_test.py", *(f"src/couples/{n}.py" for n in ("config", "store", "panel", "pairs", "pipeline", "experiments", "news", "twosided", "gaps", "evaluate", "features", "model"))]


def quarter_sums(ev, value):
    return value.groupby(ev.signal.dt.to_period("Q")).agg(["sum", "size"])


def mean_range(ev, value, other=None) -> dict:
    """Average, or its lead over another (trades, values) set, with a 95% range from resampled quarters."""
    if not len(ev):
        return {"average": np.nan, "range_95": [np.nan, np.nan], "trades": 0}
    x = quarter_sums(ev, value)
    y = quarter_sums(*other) if other else None
    q = x.index if y is None else x.index.union(y.index)
    pick = np.random.default_rng(0).integers(0, len(q), (BOOTS, len(q)))
    mean = lambda d: (lambda s: s[..., 0] / np.maximum(s[..., 1], 1))(d.reindex(q, fill_value=0).to_numpy()[pick].sum(1))
    d = mean(x) - (mean(y) if y is not None else 0)
    return {"average": float(value.mean() - (other[1].mean() if other else 0)), "range_95": np.quantile(d, [.025, .975]).tolist(), "trades": len(ev)}


def same_quarter(ev, group) -> dict:
    """Average profit where `group` holds minus where it doesn't, compared inside each quarter."""
    t = ev.profit.groupby([ev.signal.dt.to_period("Q"), group.to_numpy()]).agg(["mean", "size"]).unstack().dropna()
    n1, n0 = t["size"][True], t["size"][False]
    w = (n1 * n0 / (n1 + n0)).to_numpy()
    d = (t["mean"][True] - t["mean"][False]).to_numpy() * w
    pick = np.random.default_rng(0).integers(0, len(t), (BOOTS, len(t)))
    return {"average": float(d.sum() / w.sum()), "range_95": np.quantile(d[pick].sum(1) / w[pick].sum(1), [.025, .975]).tolist()}


def later(ev, panel) -> pd.DataFrame:
    """The same trades entered one trading day later. Trades already over by then are left out."""
    e = ev[ev.x > ev.e + 1].copy()
    O, C = panel.open.to_numpy(), panel.close.ffill().to_numpy()
    col = {t: i for i, t in enumerate(panel.close.columns)}
    price = lambda names: np.array([O[r + 1, col[n]] if np.isfinite(O[r + 1, col[n]]) else C[r, col[n]] for n, r in zip(names, e.e)])
    e["ret_a"], e["ret_b"] = e.a_out / price(e.a) - 1, e.b_out / price(e.b) - 1
    e["days"] = (e.exit - panel.dates[e.e + 1]).dt.days
    return e


def main(mode: str):
    m, name = MODE[mode], {"rehearse": "rehearsal", "official": "official"}[mode]
    runs, out = DATA / "official_runs.jsonl", DATA / "stage" / f"final_test_{name}"
    code = hashlib.sha256(b"".join((ROOT / f).read_bytes() for f in CODE)).hexdigest()[:12]

    def record(event, **more):
        if mode == "official":
            with open(runs, "a") as f:
                f.write(json.dumps({"event": event, "which": "two_sided", "run": 3, "time": datetime.now(timezone.utc).isoformat(), "code": code} | more) + "\n")

    if mode == "official":
        past = [json.loads(x) for x in open(runs) if json.loads(x)["which"] == "two_sided"]
        if any(x["event"] == "finished" for x in past) or (out / "result.json").exists() or (out / "couples.parquet").exists():
            sys.exit("The final test has already been run. It can only run once.")
        if past and len(sys.argv) < 3:
            sys.exit("An earlier start stopped before any result. Say what went wrong to start again; it is logged.")
        lo, hi, days = duckdb.connect().execute(f"SELECT min(date), max(date), count(*) FROM read_parquet('{DATA / 'prices' / 'y2022.parquet'}') WHERE ticker = '{INDEX}'").fetchone()
        assert str(lo)[:10] == "2022-01-03" and str(hi)[:10] == "2022-12-30" and days == 251, "2022 prices are incomplete"
        if not (DATA / "stage" / "final_test_rehearsal" / "result.json").exists() or json.load(open(DATA / "stage" / "final_test_rehearsal" / "result.json"))["code"] != code:
            sys.exit("Rehearse this exact code first.")
    out.mkdir(parents=True, exist_ok=True)
    record("started", **({"after": sys.argv[2]} if len(sys.argv) > 2 else {}))  # counted before any locked price is read

    panel = Panel.from_long(load_prices(m["through"], unlock_reason=None if mode == "rehearse" else "final test of the no-news pairs rule, 2010-2022, approved by the owner"))
    assert panel.dates[-1] <= pd.Timestamp(m["end"])
    tick, industry, company, exchange = reference()
    cands, _ = all_candidates(panel, out.name, industry, company, cfg)
    rows = sorted(cands.row.unique())
    end = dict(zip(rows, [*rows[1:], len(panel.dates)]))
    sets = [pd.concat(p, ignore_index=True) for p in zip(*(choose(g, lowest_p(300), cfg, .2) for _, g in cands.groupby("row")))]
    found = Parallel(n_jobs=3)(delayed(find_trades)(panel, d.assign(end=d.row.map(end)), exchange, cfg, SIMPLE) for d in sets)

    with zipfile.ZipFile(REF / "submissions.zip") as z:
        files = set(z.namelist())
    ciks = tick.set_index("ticker").cik.dropna().astype(int)
    ciks = ciks[[f"CIK{c:010d}.json" in files for c in ciks]]
    names = sorted({n for e, _ in found for n in (*e.a, *e.b)} & set(ciks.index))
    news = read_news(ciks[names], m["end"])
    spy = np.log(panel.close[INDEX])
    wild = spy.diff().rolling(60).std() * np.sqrt(252)

    eights = news[news.kind == "news"]
    none, filed = np.array([], int), {k: g.to_numpy() for k, g in pd.Series(known_row(eights, panel.dates)).groupby(eights.ticker.to_numpy())}
    groups, left_out = {}, {}
    for label, (e, skipped) in zip(("couples", "correlated", "fast"), found):
        e = e[e.signal >= m["start"]].reset_index(drop=True)
        ok = pd.Series(on_record(e, news, panel.dates), e.index)  # without earlier filings we can't tell quiet from news
        left_out[label] = {"no_filing_on_record": int((~ok).sum())} | {k: int(v) for k, v in skipped.items()}
        e = e[ok].reset_index(drop=True)
        F = news_inputs(e, news, panel.dates)
        e["quiet"] = (F.a_news5 == 0) & (F.b_news5 == 0)
        e["both_8k_past_year"] = [all(((filed.get(n, none) <= t) & (filed.get(n, none) > t - 252)).any() for n in (a, b)) for a, b, t in zip(e.a, e.b, e.t)]
        e["calm"] = wild.to_numpy()[e.t] < CALM
        e["profit"] = profit(e, cfg.cost, BORROW)
        e.to_parquet(out / f"{label}.parquet")
        groups[label] = e
    news.to_parquet(out / "news.parquet")
    ev, fast, corr = groups["couples"], groups["fast"], groups["correlated"]
    q, fq, cq = ev[ev.quiet], fast[fast.quiet], corr[corr.quiet]
    late = later(q, panel)
    harsh = profit(late, HARSH_COST, HARSH_BORROW)
    count = q.groupby(q.signal.dt.year).size().reindex(m["years"], fill_value=0)
    by_year = q.profit.groupby(q.signal.dt.year).mean().reindex(m["years"])
    ranked = q.assign(score=q.z.abs())
    account = {n: run_account(ranked, panel, m["start"], m["end"], n, cfg.cost, BORROW)[2] for n in SLOTS}
    final = {n: compound(ranked, n, cfg.cost, BORROW)[0] for n in SLOTS}
    floor = 1.01 ** len(m["years"])
    index = panel.close[INDEX][m["start"]:].pct_change().dropna()
    index_year = (1 + index).groupby(index.index.year).prod() - 1

    r = {"mode": mode, "code": code, "time": datetime.now(timezone.utc).isoformat(), "refreshes": len(rows), "left_out": left_out,
         "quiet": mean_range(q, q.profit), "news": mean_range(ev[~ev.quiet], ev.profit[~ev.quiet]), "all_gaps": mean_range(ev, ev.profit),
         "trades_by_year": count.to_dict(), "profit_by_year": by_year.to_dict(), "years_positive": int((by_year > 0).sum()),
         "calm": mean_range(q[q.calm], q.profit[q.calm]), "stormy": mean_range(q[~q.calm], q.profit[~q.calm]),
         "quiet_over_news": same_quarter(ev, ev.quiet), "over_fast": mean_range(q, q.profit, (fq, fq.profit)), "over_correlated": mean_range(q, q.profit, (cq, cq.profit)),
         "fast_quiet": mean_range(fq, fq.profit), "one_day_later": mean_range(late, profit(late, cfg.cost, BORROW)), "harsh": mean_range(late, harsh),
         "before_costs": float((q.ret_b - q.ret_a).mean()), "laggard": float(q.ret_b.mean()), "leader": float(q.ret_a.mean()), "median": float(q.profit.median()),
         "win_rate": float((q.profit > 0).mean()), "worst": float(q.profit.min()), "best": float(q.profit.max()), "closed": float(q.reason.eq("target").mean()),
         "both_filed_8k_in_past_year": mean_range(q[q.both_8k_past_year], q.profit[q.both_8k_past_year]), "shorts_that_tripled": int((q.ret_a > 2).sum()),
         "final_value": final, "daily_accounts": account, "account_floor": floor, "index": {"sharpe": float(index.mean() / index.std() * np.sqrt(252)), "total_return": float((1 + index).prod() - 1),
                                                              "by_year": index_year.to_dict()}}
    if mode == "official":
        for label, part in {"2010-2021": q[q.signal < "2022-01-01"], "2022": q[q.signal >= "2022-01-01"]}.items():
            r[label] = mean_range(part, part.profit)
    r["marks"] = {"1_steady": bool(count.min() >= 100),
                  "2_real_profit": r["quiet"]["range_95"][0] > 0 and r["years_positive"] >= m["need"],
                  "3_calm_markets": r["calm"]["average"] > 0,
                  "4_ideas_matter": r["quiet_over_news"]["range_95"][0] > 0 and r["over_fast"]["range_95"][0] > 0,
                  "5_harsher": r["harsh"]["average"] > 0,
                  "6_account": all(v > 100_000 * floor for v in final.values())}
    r["passed"] = all(r["marks"].values())
    json.dump(r, open(out / "result.json", "w"), indent=1, default=float)
    record("finished", passed=r["passed"])
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(sys.argv[1])
