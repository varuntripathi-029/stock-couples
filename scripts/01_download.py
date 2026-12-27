"""Usage: 01_download.py sec, then 01_download.py prices"""
import json
import sys

import pandas as pd

from couples.config import DATA, REF
from couples.download import Sec, delisting_notices, download_prices, fetch_bulk_filings, listed_common_stocks, price_list, read_filings, unclear_names
from couples.store import save_prices

u = listed_common_stocks()
if sys.argv[1] == "prices":
    want = price_list(u)
    download_prices(want)
    more = REF / "unclear_kept.parquet"
    if more.exists():
        extra = pd.read_parquet(more).ticker.tolist()
        download_prices(extra, prefix="x")
        want += extra
    else:
        print("Run '01_download.py sec' first, or companies such as Visa will be left out.")
    df = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "raw").glob("*.parquet"))]).drop_duplicates(["ticker", "date"])
    save_prices(df)
    miss = sorted(set(want) - set(df.ticker))
    json.dump(miss, open(REF / "price_failures.json", "w"))
    print("DONE prices: wanted", len(want), "got", df.ticker.nunique(), "rows", len(df), "missing", len(miss))
else:
    sec = Sec()
    d = json.load(open(REF / "sec_tickers.json"))
    m = pd.DataFrame(d["data"], columns=d["fields"]).drop_duplicates("ticker").set_index("ticker").cik
    x = unclear_names()
    u = pd.concat([u, x.assign(unclear=True)], ignore_index=True)
    u["cik"] = u.ticker.map(m)
    p = REF / "delistings.parquet"
    if not p.exists():
        delisting_notices(sec).to_parquet(p)
    dl = pd.read_parquet(p)
    print("delisting notices", len(dl), "companies", dl.cik.nunique(), flush=True)
    f = read_filings(fetch_bulk_filings(sec), [*u.cik.dropna().astype(int), *dl.cik.unique()])
    f.to_parquet(REF / "filings.parquet")
    u = u.merge(f[["cik", "sic", "sic_name", "earnings"]].drop_duplicates("cik"), on="cik", how="left")
    # An unclear name stays only if it is the company's first listing, reports earnings, and is not a fund.
    first = m.reset_index().drop_duplicates("cik").ticker
    good = u.earnings.fillna("").ne("") & u.sic.fillna("").ne("") & ~u.sic.isin(["6221", "6726"]) & u.ticker.isin(first)
    u["unclear"] = u.unclear.eq(True)
    u[u.unclear & ~good][["ticker", "name"]].to_csv(REF / "names_left_out.csv", index=False)
    u[u.unclear & good].to_parquet(REF / "unclear_kept.parquet")
    u = u[~u.unclear | good].drop(columns="unclear")
    print("unclear names kept", len(pd.read_parquet(REF / "unclear_kept.parquet")), "- see names_left_out.csv for the rest")
    u.to_parquet(REF / "tickers.parquet")
    print("DONE sec: listed", len(u), "with sic", int(u.sic.replace("", None).notna().sum()), "with earnings", int(u.earnings.replace("", None).notna().sum()))
