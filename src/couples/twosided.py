"""Two-sided trades: buy the laggard, short the leader, close both together. Rules: docs/experiments/04-two-sided.md"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import quantstats.stats as qs
import vectorbt as vbt

from .config import Config
from .gaps import MAX_DAY_MOVE
from .panel import Panel


@dataclass(frozen=True)
class Rules:
    turn: bool = True  # wait until the gap has started to shrink
    ou_target: bool = True  # take profit where an Ornstein-Uhlenbeck model expects the gap to be at the time limit; else at zero
    stop: bool = True
    watch_days: int = 10
    turn_share: float = 0.9  # at least 10% below its peak
    min_entry: float = 1.5
    stop_extra: float = 2.0


def find_trades(panel: Panel, couples: pd.DataFrame, exchange: pd.Series, cfg: Config, rules: Rules = Rules()) -> pd.DataFrame:
    """couples must have `row` (refresh row) and `end` (first row of the next refresh). `t` is the signal row, at whose close all is known."""
    dates, last = panel.dates, len(panel.dates) - 1
    col = {n: i for i, n in enumerate(panel.close.columns)}
    C, O, V = panel.close.to_numpy(), panel.open.to_numpy(), panel.volume.to_numpy()
    L = np.log(panel.close.ffill()).to_numpy()
    move = np.abs(np.diff(L, axis=0, prepend=np.nan))
    missing = pd.DataFrame(~np.isfinite(C)).rolling(cfg.partner_missing_days).sum().to_numpy() >= cfg.partner_missing_days
    has = np.isfinite(C)
    final = np.where(has.any(0), len(C) - 1 - has[::-1].argmax(0), -1)
    skipped = dict.fromkeys(["never_turned", "big_move", "stale", "no_open", "period_end"], 0)
    out, signals, state = [], [], {}

    def price(row, i, loss=0.0):
        """Open at `row`; if the stock never trades again, its last close less the delisting loss."""
        if final[i] < row:
            return C[final[i], i] * (1 + loss)
        return O[row, i] if np.isfinite(O[row, i]) else C[:row, i][np.isfinite(C[:row, i])][-1]

    for cid, c in enumerate(couples.itertuples(index=False)):
        iy, ix, pair = col[c.y], col[c.x], frozenset((c.y, c.x))
        lo, stop_row = c.row - 1, min(c.end + cfg.max_hold + 2, last + 1)
        z = (L[lo:stop_row, iy] - c.alpha - c.beta * L[lo:stop_row, ix]) / c.sigma
        keep = 0.5 ** (cfg.max_hold / c.half_life) if rules.ou_target else 0.0
        ended, armed = state.get(pair, (0, True))
        t = c.row
        if not armed:
            t = max(c.row, ended)
            since = (L[ended:c.row, iy] - c.alpha - c.beta * L[ended:c.row, ix]) / c.sigma
            armed = bool((np.abs(since) < cfg.z_rearm).any())
        end = min(c.end, last + 1)
        while t < end:
            if not armed:
                armed = bool(abs(z[t - lo]) < cfg.z_rearm)
                t += 1
                continue
            if not (abs(z[t - lo]) >= cfg.z_open and abs(z[t - 1 - lo]) < cfg.z_open):
                t += 1
                continue
            opened, sign, peak, s = t, np.sign(z[t - lo]), abs(z[t - lo]), t
            if rules.turn:
                found = False
                for s in range(t + 1, min(t + rules.watch_days, end - 1) + 1):
                    g = z[s - lo] * sign
                    peak = max(peak, g)
                    if rules.min_entry <= g <= rules.turn_share * peak:
                        found = True
                        break
                if not found:
                    skipped["never_turned"] += 1
                    armed, ended = False, s
                    t = s if s > t else t + 1
                    continue
            if s + 1 + cfg.max_hold > last:
                skipped["period_end"] += 1
                armed, ended = False, s
                break
            b, a = (c.x, c.y) if sign > 0 else (c.y, c.x)
            ib, ia = col[b], col[a]
            bad = ("stale" if not (has[s, ib] and has[s, ia]) else
                   "big_move" if max(move[opened:s + 1, ib].max(), move[opened:s + 1, ia].max()) > MAX_DAY_MOVE else None)
            if not bad:
                signals.append((s, b))
            e = s + 1
            if not bad and not (np.isfinite(O[e, [ia, ib]]).all() and (V[e, [ia, ib]] > 0).all()):
                bad = "no_open"
            if bad:
                skipped[bad] += 1
                armed, ended, t = False, s, s + 1
                continue
            g0 = abs(z[s - lo])
            x, reason = e + cfg.max_hold, "time"
            for u in range(e, e + cfg.max_hold):
                g = z[u - lo] * sign
                hit = ("target" if g <= keep * g0 else "stop" if rules.stop and g >= peak + rules.stop_extra else
                       "partner_gone" if missing[u, ia] or missing[u, ib] else None)
                if hit:
                    x, reason = u + 1, hit
                    break
            pb = price(x, ib, cfg.loss_nasdaq if exchange.get(b) == "NASDAQ" else cfg.loss_nyse)
            pa = price(x, ia)  # a vanished short is closed at its last price, never credited with a fall
            out.append((cid, a, b, s, e, x, dates[s], dates[e], dates[x], z[s - lo], reason, s - opened, peak, keep * g0,
                        g0 * (1 - keep) * c.sigma, O[e, ia], O[e, ib], pa, pb, pa / O[e, ia] - 1, pb / O[e, ib] - 1, (dates[x] - dates[e]).days))
            armed, ended = False, max(x - 1, s + 1)
            t = ended
        state[pair] = (ended, armed)
    ev = pd.DataFrame(out, columns=["cid", "a", "b", "t", "e", "x", "signal", "entry", "exit", "z", "reason", "waited", "peak", "target_gap",
                                    "expected", "a_in", "b_in", "a_out", "b_out", "ret_a", "ret_b", "days"])
    n = pd.DataFrame(signals, columns=["t", "b"])
    ev["same_b_today"] = pd.MultiIndex.from_frame(ev[["t", "b"]]).map(n.groupby(["t", "b"]).size()) if len(ev) else 0
    ev["gaps_today"] = ev.t.map(n.groupby("t").size()) if len(ev) else 0
    names = [k for k in ["group", "corr", "p", "beta", "alpha", "sigma", "half_life", "row"] if k in couples]
    ev = ev.join(couples[names], on="cid").sort_values(["t", "cid"]).reset_index(drop=True)
    return ev, skipped


def profit(ev: pd.DataFrame, cost: float, borrow: float) -> pd.Series:
    """Per dollar on one side: long return minus short return, minus trading costs on both stocks and the yearly borrowing fee."""
    return ev.ret_b - ev.ret_a - 2 * cost - borrow * ev.days / 365


def fill(ev: pd.DataFrame, slots: int) -> pd.DataFrame:
    """Best score first. A stock can be in one open trade at a time, on either side, and is not reused on its exit day."""
    free, busy, taken = np.zeros(slots, int), {}, []
    for e, day in ev.sort_values(["e", "score"], ascending=[True, False], kind="stable").groupby("e", sort=True):
        for s in day.itertuples():
            k = int(np.argmin(free))
            if free[k] > e:
                break
            if max(busy.get(s.a, -1), busy.get(s.b, -1)) >= e:
                continue
            free[k] = busy[s.a] = busy[s.b] = s.x
            taken.append((s.Index, k))
    return ev.loc[[i for i, _ in taken]].assign(slot=[k for _, k in taken])


def compound(ev: pd.DataFrame, slots: int, cost: float, borrow: float, cash: float = 100_000.0) -> tuple[float, int]:
    """(final value, trades) with the same slots as run_account, from trade profits alone. A slot that loses everything stays at zero, so a
    short that more than triples is still closed on its exit day, which the daily simulation cannot do."""
    tr = fill(ev, slots)
    growth = (1 + profit(tr, cost, borrow) / 2).clip(lower=0).groupby(tr.slot).prod()
    return float(cash / slots * (growth.sum() + slots - len(growth))), len(tr)


def run_account(ev: pd.DataFrame, panel: Panel, start: str, end: str, slots: int, cost: float, borrow: float, cash: float = 100_000.0):
    """(daily value, trades taken, stats). Each slot puts half its value long and half short; unused cash earns nothing."""
    d = panel.dates
    lo, hi = np.searchsorted(d.values, np.datetime64(start)), np.searchsorted(d.values, np.datetime64(end), side="right")
    tr = fill(ev[(ev.e >= lo) & (ev.x < hi)], slots)
    idx, total = d[lo:hi], pd.Series(0.0, index=d[lo:hi])
    for k in range(slots):
        mine = tr[tr.slot == k]
        if mine.empty:
            total += cash / slots
            continue
        cols = list(dict.fromkeys([*mine.a, *mine.b]))
        close = panel.close[cols].iloc[lo:hi].ffill().bfill()
        price = panel.open[cols].iloc[lo:hi].fillna(close)
        size = pd.DataFrame(np.nan, index=idx, columns=cols)
        fees = pd.DataFrame(cost / 2, index=idx, columns=cols)
        for t in mine.itertuples():
            e, x, a, b = t.e - lo, t.x - lo, cols.index(t.a), cols.index(t.b)
            size.iloc[e, b], size.iloc[e, a] = .5, -.5
            size.iloc[x, [a, b]] = 0.0
            price.iloc[x, a], price.iloc[x, b] = t.a_out, t.b_out
            fees.iloc[x, a] += borrow * t.days / 365 * t.a_in / t.a_out  # charged on the amount first shorted
        total += vbt.Portfolio.from_orders(close, size=size, size_type="targetpercent", price=price, val_price=price, fees=fees, cash_sharing=True,
                                           group_by=True, call_seq="auto", init_cash=cash / slots, freq="1D").value()
    r = total.pct_change().fillna(total.iloc[0] / cash - 1)
    p = profit(tr, cost, borrow)
    stats = {"total_return": total.iloc[-1] / cash - 1, "sharpe": float(qs.sharpe(r)) if r.std() > 0 else 0.0,
             "max_drawdown": float((total / np.maximum(total.cummax(), cash) - 1).min()), "trades": len(tr),
             "avg_profit": float(p.mean()) if len(tr) else np.nan}
    return total, tr.assign(profit=p), stats
