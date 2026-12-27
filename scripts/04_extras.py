"""After an official walk run: missing-company stress test and the exploratory sector stage. Uses data up to 2021 only."""
import itertools
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from couples.config import DATA, REF, SECTORS, Config
from couples.gaps import find_gaps
from couples.pairs import _test, fit_line
from couples.panel import Panel, refresh_rows
from couples.store import load_prices

cfg = Config()
OUT = sorted((DATA / "stage" / "walk").glob("run_*"))[-1]
listed = set(pd.read_parquet(REF / "tickers.parquet").cik.dropna().astype(int))
f = pd.read_parquet(REF / "filings.parquet").fillna("")
f = f[f.earnings != ""]  # operating companies that report results
first = pd.to_datetime(f.earnings.str.split(",").str[0].str[:10])
last = pd.to_datetime(f.earnings.str.split(",").str[-1].str[:10])
gone = pd.read_parquet(REF / "delistings.parquet").assign(date=lambda d: pd.to_datetime(d.date)).groupby("cik").date.max()
f = f.assign(first=first, gone=f.cik.map(gone).where(~f.cik.isin(listed)))
# Still reporting results a year later: only a bond or preferred share was delisted, or the stock moved to over-the-counter trading.
still = last > f.gone + pd.Timedelta(days=365)
f["gone"] = f.gone.where(~(still & (f.listing_notice == "")))


def near(row, col, back, ahead=60):
    v = pd.to_datetime([x for x in row[col].split(",") if x])
    return bool(len(v) and ((v >= row.gone - pd.Timedelta(days=back)) & (v <= row.gone + pd.Timedelta(days=ahead))).any())


d = f[f.gone.notna()].copy()
d["reason"] = [("bankrupt" if near(r, "bankruptcy", 730) else "bought" if near(r, "merger_form", 500) or near(r, "acquired", 60)
                else "removed" if near(r, "listing_notice", 365) else "unknown") for _, r in d.iterrows()]
rows = []
for y in range(2005, 2022):
    a = pd.Timestamp(f"{y}-01-01")
    alive = int(((f["first"] < a) & (f.gone.isna() | (f.gone >= a))).sum())
    rows.append({"year": y, "alive": alive, **d[d.gone.dt.year == y].reason.value_counts().to_dict()})
t = pd.DataFrame(rows).fillna(0).set_index("year")
w = t.loc[2010:2021]
bad = w[[c for c in ("bankrupt", "removed", "unknown") if c in w]].sum().sum()
yearly = bad / w.alive.sum()
tr = pd.read_parquet(OUT / "trades_model.parquet")
hold = (tr.x - tr.e).mean()
share = yearly * hold / 252
loss = np.where(tr.b.map(pd.read_parquet(REF / "tickers.parquet").set_index("ticker").exchange).eq("NASDAQ"), -cfg.loss_nasdaq, -cfg.loss_nyse).mean()
p_bankrupt = w.bankrupt.sum() / bad
loss = p_bankrupt + (1 - p_bankrupt) * loss  # bankruptcies lose everything
avg = tr.extra.mean()
stress = {"yearly_bad_delisting_rate": yearly, "share_of_trades_expected": share, "bankrupt_share": p_bankrupt, "average_loss_used": loss, "average_extra": avg,
          **{f"average_extra_if_{m}x_expected": (1 - m * share) * avg - m * share * loss for m in (1, 3, 5, 10)},
          "break_even_share": avg / (avg + loss) if avg > 0 else None,
          "delisted_operating_companies_2010_2021": {c: int(w[c].sum()) for c in w if c != "alive"}, "by_year": t.astype(int).reset_index().to_dict("records")}

panel = Panel.from_long(load_prices("walk", "exploratory sector stage and stress test, after official run"))
L, rr = np.log(panel.close[SECTORS]), refresh_rows(panel.dates, cfg.formation_days)
ks = []
for row, stop in zip(rr, [*rr[1:], len(panel.dates)]):
    v = L.iloc[row - cfg.formation_days:row]
    p = [(a, b, _test(v[a].to_numpy(), v[b].to_numpy()), *fit_line(v[a].to_numpy(), v[b].to_numpy())) for a, b in itertools.combinations(SECTORS, 2)]
    q = pd.DataFrame(p, columns=["y", "x", "p", "alpha", "beta", "sigma", "half_life"]).assign(row=row, end=stop)
    ok = multipletests(q.p, alpha=.10, method="fdr_bh")[0]
    ks.append(q.assign(strict=ok, loose=q.p < .05)[(q.beta > 0) & (q.half_life <= cfg.max_half_life)])
ks = pd.concat(ks, ignore_index=True)
sector = {"tests": 36 * len(rr)}
for name in ("strict", "loose"):
    k = ks[ks[name]].reset_index(drop=True)
    e = find_gaps(panel, k, pd.Series(dtype=object), cfg)
    sector[name] = {"couples": len(k), "gaps": len(e), "closed": float(e.reason.eq("closed").mean()) if len(e) else None,
                    "hit_rate": float((e.excess > cfg.cost).mean()) if len(e) else None, "avg_extra": float((e.excess - cfg.cost).mean()) if len(e) else None}
res = json.load(open(OUT / "result.json"))
spy, D, price = panel.open["SPY"].to_numpy(), panel.dates, panel.open.fillna(panel.close.ffill())


def equal_stakes(name, cost, slots):
    """Same trades, but each stake is one slot of the whole account at entry instead of compounding in its own slot."""
    g = pd.read_parquet(OUT / f"trades_{name}.parquet").sort_values("e")
    lo, units, open_ = D.searchsorted(pd.Timestamp("2010-01-01")), 0.0, []
    units = 100_000 / spy[lo]
    for e, day in g.groupby("e"):
        for x, money, *_ in sorted(o for o in open_ if o[0] <= e):
            units += money / spy[x]
        open_ = [o for o in open_ if o[0] > e]
        worth = units * spy[e] + sum(n * price.at[D[e], b] for _, _, b, n in open_)  # today's price, not the final sale
        for s in day.itertuples():
            stake = min(worth / slots, units * spy[e])
            units -= stake / spy[e]
            open_.append((s.x, stake * (1 + s.ret_b) * (1 - cost / 2) / (1 + cost / 2), s.b, stake / (1 + cost / 2) / s.entry_px))
    units += sum(m0 / spy[x] for x, m0, *_ in open_)
    return units * float(panel.close["SPY"].iloc[-1])


equal = {n: {str(c): equal_stakes(n, c, res["frozen"]["slots"]) for c in (cfg.cost, cfg.cost_stress)} for n in ("model", "logistic", "every")}
s = tr.extra.sort_values()
lucky = {"median": s.median(), "without_best_5": s.iloc[:-5].mean(), "without_best_and_worst_5": s.iloc[5:-5].mean(),
         "best": tr.nlargest(5, "extra")[["a", "b", "entry", "ret_b", "ret_index", "extra"]].astype({"entry": str}).to_dict("records")}
json.dump({"stress": stress, "equal_stakes": equal, "lucky": lucky, "sectors": sector}, open(OUT / "extras.json", "w"), indent=1, default=float)
print(json.dumps({"stress": {k: v for k, v in stress.items() if k != "by_year"}, "equal_stakes": equal, "lucky": lucky, "sectors": sector}, indent=1, default=float))
