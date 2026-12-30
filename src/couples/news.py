"""Company filings (SEC Form 8-K and late-report notices) as model inputs. Rule: docs/experiments/05-company-filings.md"""
import json
import zipfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import REF

RENUMBERED = "2004-08-23"
NEW = {"earnings": {"2.02"}, "trouble": {"1.03", "2.04", "2.05", "2.06", "3.01", "4.01", "4.02"}, "people": {"5.02"}, "deal": {"1.01", "2.01"}}
OLD = {"earnings": {"12"}, "trouble": {"3", "4"}, "people": {"6"}, "deal": {"2"}}
WINDOWS = {"news": 5, "earnings": 5, "trouble": 20, "people": 20, "deal": 20, "late": 60}


def kinds(form: str, date: str, items: str) -> list[str]:
    """What one filing counts as; [] if it isn't used."""
    if form.startswith("NT 10"):
        return ["late"]
    if form.startswith("6-K"):
        return ["foreign"]  # what foreign companies file instead; used only to know that a company's reports are on record
    if not form.startswith("8-K"):
        return []
    codes = {i.strip() for i in str(items).split(",")}
    return ["news", *(k for k, v in (OLD if date < RENUMBERED else NEW).items() if codes & v)]


def _read(ciks: dict[str, int], through: str) -> list[tuple]:
    out = []
    with zipfile.ZipFile(REF / "submissions.zip") as z:
        for ticker, cik in ciks.items():
            d = json.loads(z.read(f"CIK{cik:010d}.json"))
            parts = [d["filings"]["recent"], *(json.loads(z.read(f["name"])) for f in d["filings"]["files"] if f["filingFrom"] <= through)]
            for p in parts:
                for form, date, stamp, items in zip(p["form"], p["filingDate"], p["acceptanceDateTime"], p["items"]):
                    if "1996-01-01" <= date <= through:
                        out += [(ticker, k, date, stamp) for k in kinds(form, date, items)]
    return out


def read_news(ciks: pd.Series, through: str) -> pd.DataFrame:
    """One row per filing and kind: ticker, kind, filing date, acceptance time. Nothing filed after `through` is kept."""
    c = {t: int(v) for t, v in ciks.items()}
    names = list(c)
    parts = Parallel(n_jobs=4)(delayed(_read)({n: c[n] for n in names[i::8]}, through) for i in range(8))
    return pd.DataFrame([r for p in parts for r in p], columns=["ticker", "kind", "date", "stamp"])


def known_row(news: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """First trading row at whose close the filing is public. No clock time (midnight) counts as after the close."""
    ts = pd.to_datetime(news.stamp, utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
    late = (ts.dt.hour >= 16) | (ts == ts.dt.normalize())
    day = np.maximum(ts.dt.normalize() + pd.to_timedelta(late.astype(int), unit="D"), pd.to_datetime(news.date))
    return np.searchsorted(dates.values, day.values.astype(dates.values.dtype))


def on_record(ev: pd.DataFrame, news: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """True where both companies already had an 8-K or 6-K on record before the signal day. A company that changed its SEC number
    has no older filings under the new one, so "no news" would only mean "not found"."""
    seen = news.kind.isin(["news", "foreign"])
    first = pd.Series(known_row(news[seen], dates)).groupby(news.ticker[seen].to_numpy()).min()
    return ((ev.a.map(first) < ev.t) & (ev.b.map(first) < ev.t)).to_numpy()


def news_inputs(ev: pd.DataFrame, news: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """16 inputs known at the close of each signal day (`t`)."""
    rows = {k: np.sort(g.to_numpy()) for k, g in pd.Series(known_row(news, dates)).groupby([news.ticker.to_numpy(), news.kind.to_numpy()])}
    none = np.array([], int)

    def count(names, kind, days):
        return np.array([np.searchsorted(r := rows.get((n, kind), none), t, "right") - np.searchsorted(r, t - days, "right") for n, t in zip(names, ev.t)])

    f = {}
    for side in "ab":
        for kind, days in WINDOWS.items():
            f[f"{side}_{kind}{days}"] = count(ev[side], kind, days) > 0
        f[f"{side}_news_count20"] = count(ev[side], "news", 20)
    out = pd.DataFrame(f, index=ev.index).astype(float)
    out["only_a_news"] = ((out.a_news5 == 1) & (out.b_news5 == 0)).astype(float)
    out["only_b_news"] = ((out.b_news5 == 1) & (out.a_news5 == 0)).astype(float)
    return out
