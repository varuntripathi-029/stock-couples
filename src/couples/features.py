"""Model inputs. Every value is known at the close of the signal day."""
import numpy as np
import pandas as pd

from .config import INDEX, Config
from .panel import Panel


def earnings_age(dates: pd.DatetimeIndex, stamps: str | None) -> np.ndarray:
    """Trading days since the last earnings release accepted by that day's close (capped at 130)."""
    out = np.full(len(dates), np.nan)
    if not isinstance(stamps, str) or not stamps:
        return out
    ts = pd.to_datetime(pd.Series(stamps.split(",")), utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
    day = ts.dt.normalize() + pd.to_timedelta((ts.dt.hour >= 16).astype(int), unit="D")
    pos = np.unique(np.searchsorted(dates.values, day.values.astype(dates.values.dtype)))
    pos = pos[pos < len(dates)]
    if len(pos):
        k = np.searchsorted(pos, np.arange(len(dates)), side="right") - 1
        out = np.where(k >= 0, np.arange(len(dates)) - pos[np.maximum(k, 0)], np.nan)
    return np.where(out <= 130, out, np.nan)


def build_features(panel: Panel, events: pd.DataFrame, tickers: pd.DataFrame, groups: dict[int, pd.Series], cfg: Config) -> pd.DataFrame:
    """events from find_gaps; groups[row] = industry group of each eligible stock at that refresh."""
    col = {t: i for i, t in enumerate(panel.close.columns)}
    logc = np.log(panel.close.ffill())
    L, ret = logc.to_numpy(), logc.diff()
    R = ret.to_numpy()
    vol20 = ret.rolling(20, min_periods=15).std().to_numpy()
    vol_avg = panel.volume.rolling(60, min_periods=40).median().shift(1)
    rel = (panel.volume / vol_avg.where(vol_avg > 0)).to_numpy()
    rel5 = (panel.volume.rolling(5).mean() / vol_avg.where(vol_avg > 0)).to_numpy()
    dv = np.log(panel.dollar.rolling(60, min_periods=40).median().clip(lower=1)).to_numpy()
    spy = L[:, col[INDEX]]
    svol = pd.Series(spy).diff().rolling(20).std().to_numpy()
    speak = pd.Series(spy).rolling(252, min_periods=60).max().to_numpy()
    grp = {}
    for row, g in groups.items():
        m = ret[g.index].iloc[max(row - 30, 0):]
        grp[row] = (max(row - 30, 0), {k: m[list(v.index)].mean(axis=1).cumsum().to_numpy() for k, v in g.groupby(g)})
    stamps = tickers.set_index("ticker").earnings if "earnings" in tickers else pd.Series(dtype=object)
    age = {t: earnings_age(panel.dates, stamps.get(t)) for t in set(events.a) | set(events.b)}

    rows = []
    for ev in events.itertuples(index=False):
        t, ia, ib = ev.t, col[ev.a], col[ev.b]
        s = np.sign(ev.z)
        y, x = (ia, ib) if s > 0 else (ib, ia)
        lo = ev.row - cfg.formation_days
        z = (L[lo:t + 1, y] - ev.alpha - ev.beta * L[lo:t + 1, x]) / ev.sigma * s
        base, cum = grp[ev.row]
        G = cum[ev.group]
        f = {"z": z[-1], "z_chg1": z[-1] - z[-2], "z_chg5": z[-1] - z[-6], "z_chg20": z[-1] - z[-21]}
        small = np.flatnonzero(z < cfg.z_rearm)
        f["days_widening"] = len(z) - 1 - small[-1] if len(small) else np.nan
        for n in (1, 5, 20):
            g = G[t - base] - G[t - base - n]
            f[f"a_ret{n}"], f[f"b_ret{n}"], f[f"group_ret{n}"] = L[t, ia] - L[t - n, ia], L[t, ib] - L[t - n, ib], g
            f[f"a_vs_group{n}"], f[f"b_vs_group{n}"] = f[f"a_ret{n}"] - g, f[f"b_ret{n}"] - g
        moved = abs(f["a_vs_group5"]) + abs(f["b_vs_group5"])
        f["b_share"] = abs(f["b_vs_group5"]) / moved if moved > 0 else 0.5
        f |= {"a_volume": rel[t, ia], "b_volume": rel[t, ib], "a_volume5": rel5[t, ia], "b_volume5": rel5[t, ib],
              "a_vol20": vol20[t, ia], "b_vol20": vol20[t, ib], "b_size": dv[t, ib], "size_gap": dv[t, ia] - dv[t, ib]}
        f |= {"corr": ev.corr, "log_p": np.log10(max(ev.p, 1e-12)), "half_life": ev.half_life, "beta": ev.beta, "sigma": ev.sigma}
        zf = z[: cfg.formation_days]
        opens = np.flatnonzero((np.abs(zf[1:]) >= cfg.z_open) & (np.abs(zf[:-1]) < cfg.z_open)) + 1
        opens = opens[opens < cfg.formation_days - cfg.max_hold]
        f["past_gaps"] = len(opens)
        f["past_closed"] = np.mean([np.any(zf[o:o + cfg.max_hold + 1] * np.sign(zf[o]) <= 0) for o in opens]) if len(opens) else np.nan
        ra, rb = R[lo + 1:ev.row, ia], R[lo + 1:ev.row, ib]
        ra, rb = np.nan_to_num(ra), np.nan_to_num(rb)
        f["lead1"] = np.corrcoef(ra[:-1], rb[1:])[0, 1]
        f["lead_1to5"] = np.corrcoef(np.convolve(ra, np.ones(5), "valid")[:-1], rb[5:])[0, 1]
        f |= {"a_earnings_age": age[ev.a][t], "b_earnings_age": age[ev.b][t]}
        f |= {"index_ret20": spy[t] - spy[t - 20], "index_vol20": svol[t], "index_drop": spy[t] - speak[t],
              "same_b_today": ev.same_b_today, "gaps_today": ev.gaps_today}
        rows.append(f)
    return pd.DataFrame(rows, index=events.index).astype(float)
