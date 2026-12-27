"""Free data: Yahoo prices through yfinance, company data and delisting notices from SEC EDGAR."""
import gzip
import json
import logging
import os
import re
import time
import zipfile
from threading import Lock

import pandas as pd
import requests
import yfinance as yf
from joblib import Parallel, delayed

from .config import DATA, INDEX, REF, SECTORS

NOT_COMMON = (r"warrant|\bunits?\b|\brights?\b|preferred|preference|deposit[ao]ry|\bADRs?\b|\bADSs?\b|\bnotes?\b|"
              r"debenture|\bfund\b|acquisition corp|% |\bbonds?\b|subordinated|\betn\b|contingent")
COMMON = r"common stock|common shares?|ordinary shares?|class [a-c]\b|capital stock|shares of beneficial"


def listed_common_stocks() -> pd.DataFrame:
    n = pd.read_csv(REF / "nasdaqlisted.txt", sep="|").rename(columns={"Symbol": "ticker", "Security Name": "name"})
    n = n[(n.ETF == "N") & (n["Test Issue"] == "N") & (n.NextShares == "N")].assign(exchange="NASDAQ")
    o = pd.read_csv(REF / "otherlisted.txt", sep="|").rename(columns={"ACT Symbol": "ticker", "Security Name": "name"})
    o = o[(o.ETF == "N") & (o["Test Issue"] == "N") & (o.Exchange == "N")].assign(exchange="NYSE")
    u = pd.concat([n, o])[["ticker", "name", "exchange"]].dropna()
    u = u[~u.name.str.contains(NOT_COMMON, case=False) & u.name.str.contains(COMMON, case=False)]
    u["ticker"] = u.ticker.str.replace(".", "-", regex=False)
    return u.drop_duplicates("ticker").reset_index(drop=True)


def unclear_names() -> pd.DataFrame:
    """Listings whose name says neither 'common stock' nor anything else, such as Visa. Kept only if the SEC shows an operating company."""
    keep, frames = set(listed_common_stocks().ticker), []
    for file, sym, name, ex in (("nasdaqlisted", "Symbol", "Security Name", "NASDAQ"), ("otherlisted", "ACT Symbol", "Security Name", "NYSE")):
        d = pd.read_csv(REF / f"{file}.txt", sep="|")
        d = d[(d.ETF == "N") & (d["Test Issue"] == "N") & ((d.Exchange == "N") if ex == "NYSE" else True)]
        frames.append(d[[sym, name]].set_axis(["ticker", "name"], axis=1).assign(exchange=ex))
    u = pd.concat(frames).dropna()
    u = u[~u.name.str.contains(NOT_COMMON, case=False)]
    u["ticker"] = u.ticker.str.replace(".", "-", regex=False)
    return u[~u.ticker.isin(keep)].drop_duplicates("ticker").reset_index(drop=True)


def download_prices(tickers: list[str], batch: int = 40, prefix: str = "") -> None:
    """Resumable. One Parquet file per batch under data/raw; failures go to data/ref/price_failures.json."""
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def fetch(names):
        d = yf.download(names, start="2000-01-01", auto_adjust=False, progress=False, threads=4, group_by="column")
        if d is None or d.empty:
            return pd.DataFrame()
        d = d.stack(level=1, future_stack=True).reset_index()
        d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
        d = d.dropna(subset=["close", "adj_close"])
        k = d.adj_close / d.close
        return pd.DataFrame({"date": pd.to_datetime(d.date), "ticker": d.ticker.astype(str), "open": d.open * k,
                             "high": d.high * k, "low": d.low * k, "close": d.adj_close,
                             "raw_close": d.close, "volume": d.volume.astype(float)})

    batches = [tickers[i:i + batch] for i in range(0, len(tickers), batch)]
    for i, names in enumerate(batches):
        path = raw / f"{prefix}{i:04d}.parquet"
        if path.exists():
            continue
        got, todo = [], names
        for attempt in range(5):
            try:
                df = fetch(todo)
            except Exception as e:  # network or rate limit: wait and retry
                print("retry", i, repr(e)[:100], flush=True)
                df = pd.DataFrame()
            if len(df):
                got.append(df)
                todo = [t for t in todo if t not in set(df.ticker)]
            if not todo:
                break
            time.sleep(2 if len(df) else 30 * (attempt + 1))
        if got:
            pd.concat(got).to_parquet(path)
        if i % 10 == 0:
            print(f"prices {i + 1}/{len(batches)} missing_in_batch={len(todo)}", flush=True)
        time.sleep(1)


class Sec:
    """Polite SEC client: identifies itself and stays under the 10 requests/second limit."""

    def __init__(self, rate: float = 7.0):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = f"stock-couples-research {os.environ['SEC_CONTACT']}"
        self.gap, self.next, self.lock = 1 / rate, 0.0, Lock()

    def get(self, url: str) -> bytes | None:
        for attempt in range(5):
            with self.lock:
                now = time.monotonic()
                wait = max(0.0, self.next - now)
                self.next = max(now, self.next) + self.gap
            time.sleep(wait)
            try:
                r = self.s.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            time.sleep(60 if r.status_code in (403, 429) else 5 * (attempt + 1))
        print("failed", url, flush=True)
        return None


def delisting_notices(sec: Sec) -> pd.DataFrame:
    """Every Form 25 / 25-NSE in the EDGAR index. Electronic notices are sparse before about 2005."""
    rows = []
    for y in range(2000, 2027):
        for q in range(1, 5):
            b = sec.get(f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.gz")
            if b is None:
                continue
            for line in gzip.decompress(b).decode("latin-1").splitlines():
                if line.startswith("25"):
                    m = re.match(r"(25\S*)\s+(.*?)\s+(\d+)\s+(\d{4}-\d\d-\d\d)\s", line)
                    if m:
                        rows.append(m.groups())
    return pd.DataFrame(rows, columns=["form", "company", "cik", "date"]).astype({"cik": int})


def fetch_bulk_filings(sec: Sec):
    """SEC's nightly file with every company's filing history (about 1.6 GB)."""
    path = REF / "submissions.zip"
    if not path.exists():
        url = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
        with sec.s.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(path.with_suffix(".part"), "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
        path.with_suffix(".part").rename(path)
    return path


MERGER_FORMS = {"DEFM14A", "PREM14A", "SC 14D9", "SC TO-T", "SC 13E3", "DEFM14C"}


def _company(z: zipfile.ZipFile, cik: int) -> dict:
    """Industry code, tickers, and the dates of the events we use."""
    try:
        d = json.loads(z.read(f"CIK{cik:010d}.json"))
    except KeyError:
        return {"cik": cik}
    parts = [d["filings"]["recent"]]
    for f in d["filings"]["files"]:
        if f["filingTo"] >= "2000-01-01":
            try:
                parts.append(json.loads(z.read(f["name"])))
            except KeyError:
                pass
    ev = {"earnings": [], "bankruptcy": [], "acquired": [], "listing_notice": [], "merger_form": []}
    for p in parts:
        for form, date, acc, items in zip(p["form"], p["filingDate"], p["acceptanceDateTime"], p["items"]):
            its = set(str(items).split(","))
            if form.startswith("8-K"):
                # item numbering changed on 2004-08-23: 12 became 2.02 and 3 became 1.03
                old = date < "2004-08-23"
                if "2.02" in its or (old and "12" in its):
                    ev["earnings"].append(acc or date)
                if "1.03" in its or (old and "3" in its):
                    ev["bankruptcy"].append(date)
                if "2.01" in its or (old and "2" in its):
                    ev["acquired"].append(date)
                if "3.01" in its:
                    ev["listing_notice"].append(date)
            elif form in MERGER_FORMS:
                ev["merger_form"].append(date)
    return {"cik": cik, "sec_name": d.get("name"), "sic": d.get("sic"), "sic_name": d.get("sicDescription"),
            "sec_tickers": ",".join(d.get("tickers") or []),
            "last_filing": max((max(p["filingDate"], default="") for p in parts), default=""),
            **{k: ",".join(sorted(v)) for k, v in ev.items()}}


def _chunk(path, ciks):
    with zipfile.ZipFile(path) as z:
        return [_company(z, c) for c in ciks]


def read_filings(path, ciks: list[int]) -> pd.DataFrame:
    ciks = [int(c) for c in dict.fromkeys(ciks)]
    parts = Parallel(n_jobs=5)(delayed(_chunk)(path, ciks[i:i + 200]) for i in range(0, len(ciks), 200))
    return pd.DataFrame([r for p in parts for r in p])


def price_list(u: pd.DataFrame) -> list[str]:
    return [INDEX, *SECTORS, *u.ticker]
