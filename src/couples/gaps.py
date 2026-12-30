"""Turn couples into gap events with entry, exit and the answer the model learns."""
import numpy as np
import pandas as pd

from .config import INDEX, Config
from .panel import Panel

MAX_DAY_MOVE = 0.5  # bigger one-day moves are price errors or takeovers; can't tell which on the day


def find_gaps(panel: Panel, couples: pd.DataFrame, exchange: pd.Series, cfg: Config, target: float = 0.0) -> pd.DataFrame:
    """couples must have `row` (refresh row) and `end` (first row of the next refresh).
    A trade ends once the gap is at most `target` times its signal-day size: 0 = fully closed, 0.5 = halved."""
    dates, last = panel.dates, len(panel.dates) - 1
    col = {t: i for i, t in enumerate(panel.close.columns)}
    C, O, V = panel.close.to_numpy(), panel.open.to_numpy(), panel.volume.to_numpy()
    L = np.log(panel.close.ffill()).to_numpy()
    move = np.abs(np.diff(L, axis=0, prepend=np.nan))
    missing = pd.DataFrame(~np.isfinite(C)).rolling(cfg.partner_missing_days).sum().to_numpy() >= cfg.partner_missing_days
    final_row = {t: int(np.flatnonzero(np.isfinite(C[:, i]))[-1]) if np.isfinite(C[:, i]).any() else -1 for t, i in col.items()}
    spy, out, skipped = col[INDEX], [], {"no_open": 0, "big_move": 0, "period_end": 0, "stale": 0}
    opened, state = [], {}  # state: pair -> (row its last trade ended, re-armed since?)

    for cid, c in enumerate(couples.itertuples(index=False)):
        iy, ix = col[c.y], col[c.x]
        stop = min(c.end + cfg.max_hold + 2, last + 1)
        lo = c.row - 1
        z = (L[lo:stop, iy] - c.alpha - c.beta * L[lo:stop, ix]) / c.sigma
        t, armed, pair = c.row, True, frozenset((c.y, c.x))
        if pair in state and not state[pair][1]:
            ended = state[pair][0]
            t = max(c.row, ended)
            since = L[ended:c.row, iy] - c.alpha - c.beta * L[ended:c.row, ix]
            armed = bool((np.abs(since / c.sigma) < cfg.z_rearm).any())
        ended = state.get(pair, (0, True))[0]
        while t < min(c.end, last + 1):
            zt, zp = z[t - lo], z[t - 1 - lo]
            if not armed:
                armed = bool(abs(zt) < cfg.z_rearm)
                t += 1
                continue
            if not (abs(zt) >= cfg.z_open and abs(zp) < cfg.z_open):
                t += 1
                continue
            if t + 1 + cfg.max_hold > last:
                skipped["period_end"] += 1
                break
            b, a = (c.x, c.y) if zt > 0 else (c.y, c.x)
            ib, ia = col[b], col[a]
            if not (np.isfinite(C[t, ib]) and np.isfinite(C[t, ia])):
                skipped["stale"] += 1
                t += 1
                continue
            if max(move[t, ib], move[t, ia]) > MAX_DAY_MOVE:
                skipped["big_move"] += 1
                armed, ended = False, t
                t += 1
                continue
            opened.append((t, b))
            e = t + 1
            if not (np.isfinite(O[e, ib]) and V[e, ib] > 0):
                skipped["no_open"] += 1
                armed, ended = False, t
                t += 1
                continue
            x, reason = e + cfg.max_hold, "time"
            for u in range(e, e + cfg.max_hold):
                if z[u - lo] * np.sign(zt) <= target * abs(zt):
                    x, reason = u + 1, "closed"
                    break
                if missing[u, ia]:
                    x, reason = u + 1, "partner_gone"
                    break
            if final_row[b] < x and final_row[b] < last:
                x, reason = min(final_row[b] + 1, last), "delisted"
                loss = cfg.loss_nasdaq if exchange.get(b) == "NASDAQ" else cfg.loss_nyse
                px = C[final_row[b], ib] * (1 + loss)
            else:
                while x < last and not np.isfinite(O[x, ib]):
                    x += 1
                px = O[x, ib] if np.isfinite(O[x, ib]) else C[:x + 1, ib][np.isfinite(C[:x + 1, ib])][-1]
            rb, ri = px / O[e, ib] - 1, O[x, spy] / O[e, spy] - 1
            out.append((cid, a, b, t, e, x, dates[t], dates[e], dates[x], zt, reason, O[e, ib], px, rb, ri))
            armed, t = False, max(x - 1, t + 1)
            ended = t
        state[pair] = (ended, armed)
    ev = pd.DataFrame(out, columns=["cid", "a", "b", "t", "e", "x", "signal", "entry", "exit", "z", "reason",
                                    "entry_px", "exit_px", "ret_b", "ret_index"])
    ev["excess"] = ev.ret_b - ev.ret_index
    ev["label"] = (ev.excess > cfg.cost).astype(int)
    n = pd.DataFrame(opened, columns=["t", "b"])  # counted before next-day filters, so known at the close
    ev["same_b_today"] = pd.MultiIndex.from_frame(ev[["t", "b"]]).map(n.groupby(["t", "b"]).size()) if len(ev) else 0
    ev["gaps_today"] = ev.t.map(n.groupby("t").size()) if len(ev) else 0
    keep = [k for k in ["group", "corr", "p", "beta", "alpha", "sigma", "half_life", "row"] if k in couples]
    ev = ev.join(couples[keep], on="cid").sort_values(["t", "cid"]).reset_index(drop=True)
    ev.attrs["skipped"] = {k: int(v) for k, v in skipped.items()}
    return ev
