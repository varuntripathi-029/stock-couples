"""Full account backtest on vectorbt. The account is split into equal sleeves; each holds one stock or the index."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import quantstats.stats as qs
import vectorbt as vbt

from .config import INDEX
from .panel import Panel


@dataclass
class Result:
    value: pd.Series
    trades: pd.DataFrame
    stats: dict
    yearly: pd.Series


def fill_slots(signals: pd.DataFrame, slots: int) -> pd.DataFrame:
    """Best score first; one position per stock; a slot freed at an open can be reused at that open."""
    free_at, held, taken = np.zeros(slots, int), {}, []
    for e, day in signals.sort_values(["e", "score"], ascending=[True, False], kind="stable").groupby("e", sort=True):
        for s in day.itertuples():
            k = int(np.argmin(free_at))
            if free_at[k] > e:
                break
            if held.get(s.b, -1) >= e:
                continue
            free_at[k], held[s.b] = s.x, s.x
            taken.append((s.Index, k))
    out = signals.loc[[i for i, _ in taken]].copy()
    out["slot"] = [k for _, k in taken]
    return out


def run_backtest(signals: pd.DataFrame, panel: Panel, start: str, end: str, slots: int, cost: float, cash: float = 100_000.0) -> Result:
    d = panel.dates
    lo, hi = np.searchsorted(d.values, np.datetime64(start)), np.searchsorted(d.values, np.datetime64(end), side="right")
    idx = d[lo:hi]
    tr = fill_slots(signals, slots) if len(signals) else signals.assign(slot=pd.Series(dtype=int))
    tr = tr[(tr.e >= lo) & (tr.x < hi)]
    total = pd.Series(0.0, index=idx)
    stake = pd.Series(0.0, index=tr.index)
    for k in range(slots):
        mine = tr[tr.slot == k]
        cols = [INDEX, *dict.fromkeys(mine.b)]
        close = panel.close[cols].iloc[lo:hi].ffill()
        price = panel.open[cols].iloc[lo:hi].fillna(close)
        size = pd.DataFrame(np.nan, index=idx, columns=cols)
        size.iloc[0, 0] = 1.0
        for t in mine.sort_values("e").itertuples():
            e, x, c = t.e - lo, t.x - lo, cols.index(t.b)
            size.iloc[x] = np.nan
            size.iloc[x, 0], size.iloc[x, c] = 1.0, 0.0
            price.iloc[x, c] = t.exit_px
            size.iloc[e, 0] = 0.0
            size.iloc[e, c] = 1.0
        fees = pd.DataFrame(cost / 2, index=idx, columns=cols)
        fees[INDEX] = 0.0
        pf = vbt.Portfolio.from_orders(close, size=size, size_type="targetpercent", price=price, val_price=price, fees=fees,
                                       cash_sharing=True, group_by=True, call_seq="auto", init_cash=cash / slots, freq="1D")
        v = pf.value()
        total += v
        for i, e in zip(mine.index, mine.e - lo):
            stake[i] = v.iloc[e - 1] if e > 0 else cash / slots
    r = total.pct_change().fillna(total.iloc[0] / cash - 1)
    spy = panel.close[INDEX].iloc[lo:hi]
    per_trade = tr.excess - cost
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    stats = {
        "total_return": total.iloc[-1] / cash - 1, "cagr": (total.iloc[-1] / cash) ** (252 / len(r)) - 1,
        "volatility": float(qs.volatility(r)), "sharpe": float(qs.sharpe(r)), "max_drawdown": float((total / np.maximum(total.cummax(), cash) - 1).min()),
        "trades": len(tr), "hit_rate": float((per_trade > 0).mean()) if len(tr) else np.nan,
        "avg_extra_per_trade": float(per_trade.mean()) if len(tr) else np.nan,
        "avg_profit_per_trade": float((tr.ret_b - cost).mean()) if len(tr) else np.nan,
        "worst_trade": float((tr.ret_b - cost).min()) if len(tr) else np.nan,
        "slots_filled": float((tr.x - tr.e).sum() / (slots * len(idx))) if len(tr) else 0.0,
        "index_total_return": spy.iloc[-1] / panel.open[INDEX].iloc[lo] - 1,
    }
    return Result(total, tr.assign(net=tr.ret_b - cost, extra=per_trade, extra_money=per_trade * stake), stats, yearly)
