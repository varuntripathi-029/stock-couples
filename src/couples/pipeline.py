"""Stages shared by development and official runs. Each stage is cached under data/stage/<period>/."""
import hashlib
import json
import threading
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import psutil

from .config import DATA, REF, Config
from .features import build_features
from .gaps import find_gaps
from .pairs import assign_groups, candidates, eligible, select
from .panel import Panel, refresh_rows, reversed_spikes


@contextmanager
def timed(name: str, log: dict):
    """Seconds and peak memory, including parallel workers, sampled twice a second."""
    t, peak, stop, me = time.time(), [0], threading.Event(), psutil.Process()

    def watch():
        while True:
            total = 0
            for p in [me, *me.children(recursive=True)]:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
            peak[0] = max(peak[0], total)
            if stop.wait(.5):
                return

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    yield
    stop.set()
    th.join()
    log[name] = {"seconds": round(time.time() - t, 1), "peak_memory_gb": round(peak[0] / 1e9, 2)}
    print(f"[{name}] {log[name]}", flush=True)


def reference():
    t = pd.read_parquet(REF / "tickers.parquet")
    sic = t.set_index("ticker").sic.replace("", None)
    industry = sic.dropna().astype(str).str.zfill(4).str[:2]
    company = t.set_index("ticker").cik.dropna().astype(int).astype(str)
    return t, industry, company, t.set_index("ticker").exchange


CODE_VERSION = "2"  # raise when pairs.py changes


def fingerprint(panel: Panel, row: int, names, industry, company, cfg: Config) -> str:
    """Changes whenever the prices, industries or companies behind a cached refresh change."""
    w = slice(row - cfg.formation_days, row)
    h = hashlib.sha256((CODE_VERSION + cfg.hash()).encode())
    for d in (panel.close[names].iloc[w], panel.dollar[names].iloc[w]):
        h.update(np.ascontiguousarray(d.to_numpy()).tobytes())
    h.update(repr([(t, industry.get(t), company.get(t)) for t in names]).encode())
    return h.hexdigest()[:12]


def all_candidates(panel: Panel, period: str, industry, company, cfg: Config) -> tuple[pd.DataFrame, dict]:
    out = DATA / "stage" / period
    out.mkdir(parents=True, exist_ok=True)
    parts, groups = [], {}
    for row in refresh_rows(panel.dates, cfg.formation_days):
        names = eligible(panel, row, cfg)
        path = DATA / "stage" / f"cands_{panel.dates[row].date()}_{fingerprint(panel, row, names, industry, company, cfg)}.parquet"
        ret = np.log(panel.close[names].iloc[row - cfg.formation_days:row].ffill().bfill()).diff().iloc[1:]
        groups[row] = assign_groups(ret, industry)
        if not path.exists():
            candidates(panel, row, industry, company, cfg).to_parquet(path)
        parts.append(pd.read_parquet(path))
        print(panel.dates[row].date(), "stocks", len(names), "pairs", len(parts[-1]), flush=True)
    s = reversed_spikes(panel.close).stack()
    s[s].reset_index().iloc[:, :2].set_axis(["date", "ticker"], axis=1).to_parquet(out / "spikes.parquet")
    return pd.concat(parts, ignore_index=True), groups


def pick(cands: pd.DataFrame, panel: Panel, cfg: Config, fdr: float):
    rows = sorted(cands.row.unique())
    end = dict(zip(rows, [*rows[1:], len(panel.dates)]))
    parts = zip(*(select(g, cfg, fdr) for _, g in cands.groupby("row")))
    return [d.assign(end=d.row.map(end)) for d in (pd.concat(p, ignore_index=True) for p in parts)]


def hold_check(ev: pd.DataFrame, ctl: pd.DataFrame, boots: int = 2000) -> dict:
    """Share of gaps that closed within 20 days: couples against most-correlated pairs. Range by resampling refreshes."""
    x, y = ev.assign(c=ev.reason.eq("closed")), ctl.assign(c=ctl.reason.eq("closed"))
    X, Y = x.groupby("row").c.agg(["sum", "size"]), y.groupby("row").c.agg(["sum", "size"])
    rows = X.index.union(Y.index)
    X, Y = X.reindex(rows, fill_value=0).to_numpy(), Y.reindex(rows, fill_value=0).to_numpy()
    by = [{"row": int(r), "couple_gaps": int(a[1]), "couples_closed": a[0] / a[1] if a[1] else None, "control_gaps": int(b[1]),
           "control_closed": b[0] / b[1] if b[1] else None} for r, a, b in zip(rows, X, Y)]
    pick_ = np.random.default_rng(0).integers(0, len(rows), (boots, len(rows)))
    sx, sy = X[pick_].sum(1), Y[pick_].sum(1)
    diff = sx[:, 0] / np.maximum(sx[:, 1], 1) - sy[:, 0] / np.maximum(sy[:, 1], 1)
    return {"couple_gaps": len(ev), "control_gaps": len(ctl), "couples_closed": float(x.c.mean()), "control_closed": float(y.c.mean()),
            "difference": float(x.c.mean() - y.c.mean()), "range_95": np.quantile(diff, [.025, .975]).round(4).tolist(), "by_refresh": by}


def build(panel: Panel, period: str, cfg: Config, fdr: float, log: dict):
    tick, industry, company, exchange = reference()
    with timed("find candidate pairs", log):
        cands, groups = all_candidates(panel, period, industry, company, cfg)
    with timed("select couples and find gaps", log):
        couples, control, fast = pick(cands, panel, cfg, fdr)
        find_gaps(panel, fast, exchange, cfg).to_parquet(DATA / "stage" / period / "fast_control_events.parquet")
        ev, ctl = find_gaps(panel, couples, exchange, cfg), find_gaps(panel, control, exchange, cfg)
    with timed("build inputs", log):
        X = build_features(panel, ev, tick, groups, cfg)
    out = DATA / "stage" / period
    skipped = ev.attrs["skipped"]
    ev.attrs = {}
    for n, d in {"cands": cands, "couples": couples, "events": ev, "inputs": X}.items():
        d.to_parquet(out / f"{n}.parquet")
    ctl.attrs = {}
    ctl.to_parquet(out / "control_events.parquet")
    json.dump({str(k): v for k, v in skipped.items()}, open(out / "skipped.json", "w"))
    return cands, couples, ev, ctl, X, skipped
