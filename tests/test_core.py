import numpy as np
import pandas as pd
import pytest

from couples.config import Config
from couples.gaps import find_gaps
from couples.pairs import candidates, select
from couples.panel import Panel, refresh_rows

CFG = Config()


def panel(close: dict, volume=1e6, start="2000-01-03"):
    c = pd.DataFrame(close)
    c.index = pd.bdate_range(start, periods=len(c))
    c = c.astype(float)
    return Panel(open=c.copy(), close=c, dollar=c * volume, volume=c.notna() * float(volume))


def one_couple(z, n=60, **over):
    """Stock Y sits at exp(z*0.1) while X and the index are flat, so z is exactly the gap."""
    z = np.r_[np.zeros(5), z, np.zeros(n)]
    p = panel({"Y": 10 * np.exp(0.1 * np.array(z)), "X": np.full(len(z), 10.0), "SPY": np.full(len(z), 100.0)})
    k = pd.DataFrame([{"y": "Y", "x": "X", "alpha": np.log(10) - np.log(10), "beta": 1.0, "sigma": 0.1, "row": 5, "end": 40, **over}])
    return p, k


EX = pd.Series({"X": "NYSE", "Y": "NASDAQ"})


def test_entry_next_open_and_exit_after_zero_cross():
    p, k = one_couple([1, 2.5, 2, 1, -0.1])  # opens at row 6, crosses zero at row 9
    e = find_gaps(p, k, EX, CFG).iloc[0]
    assert (e.a, e.b, e.t, e.e, e.x, e.reason) == ("Y", "X", 6, 7, 10, "closed")


def test_buys_the_cheap_side():
    p, k = one_couple([-1, -2.5, -1, 0.1])
    e = find_gaps(p, k, EX, CFG).iloc[0]
    assert e.b == "Y" and e.ret_b == pytest.approx(np.exp(0.1 * 1.0) - 1)  # -1.0 at entry, 0 at exit


def test_time_exit_and_no_rearm_until_small():
    p, k = one_couple([1, 2.5] + [1.5] * 25 + [2.5, 1, 0.4, 2.5], n=60)
    ev = find_gaps(p, k, EX, CFG)
    assert ev.iloc[0].reason == "time" and ev.iloc[0].x == ev.iloc[0].e + 20
    assert len(ev) == 2 and ev.iloc[1].t == 5 + 30


def test_delisted_mid_trade_is_kept_as_a_loss():
    p, k = one_couple([1, 2.5] + [1.5] * 30)
    p.close.iloc[12:, p.close.columns.get_loc("X")] = np.nan
    p.open.iloc[12:, p.open.columns.get_loc("X")] = np.nan
    e = find_gaps(p, k, EX, CFG).iloc[0]
    assert e.reason == "delisted" and e.ret_b == pytest.approx(-0.30) and e.label == 0


def test_partner_gone_sells_next_open():
    p, k = one_couple([1, 2.5] + [1.5] * 30)
    p.close.iloc[12:, p.close.columns.get_loc("Y")] = np.nan
    e = find_gaps(p, k, EX, CFG).iloc[0]
    assert e.reason == "partner_gone" and e.x == 15


def test_missing_entry_open_is_skipped_and_counted():
    p, k = one_couple([1, 2.5, 2, 1, -0.1])
    p.open.iloc[7, p.open.columns.get_loc("X")] = np.nan
    ev = find_gaps(p, k, EX, CFG)
    assert len(ev) == 0 and ev.attrs["skipped"]["no_open"] == 1


def test_price_error_cannot_open_a_gap():
    p, k = one_couple([1, 9, 0])
    ev = find_gaps(p, k, EX, CFG)
    assert len(ev) == 0 and ev.attrs["skipped"]["big_move"] == 1


def test_period_end_signal_excluded():
    p, k = one_couple([1, 2.5, 2, 1, -0.1], n=10)
    ev = find_gaps(p, k, EX, CFG)
    assert len(ev) == 0 and ev.attrs["skipped"]["period_end"] == 1


def market(n=700, seed=0, planted=5, noise=60):
    r = np.random.default_rng(seed)
    d = {"SPY": 100 * np.exp(r.normal(0, .01, n).cumsum())}
    for i in range(planted):
        x = r.normal(0, .02, n).cumsum()
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = .7 * s[t - 1] + r.normal(0, .015)
        d[f"P{i}"], d[f"Q{i}"] = 50 * np.exp(x), 50 * np.exp(x + s)
    for i in range(noise):
        d[f"N{i}"] = 50 * np.exp(r.normal(0, .02, n).cumsum())
    return panel(d)


def test_planted_couples_found_and_noise_rejected():
    p = market()
    row = refresh_rows(p.dates, CFG.formation_days)[0]
    ind = pd.Series("1", index=p.close.columns)
    couples, control, _ = select(candidates(p, row, ind, pd.Series(dtype=object), CFG, jobs=1), CFG)
    found = {frozenset((c.y, c.x)) for c in couples.itertuples()}
    planted = {frozenset((f"P{i}", f"Q{i}")) for i in range(5)}
    assert planted <= found and len(found - planted) <= 2 and len(control) == len(couples)


def test_couples_ignore_the_future():
    p = market()
    row = refresh_rows(p.dates, CFG.formation_days)[0]
    ind = pd.Series("1", index=p.close.columns)
    a = candidates(p, row, ind, pd.Series(dtype=object), CFG, jobs=1)
    b = candidates(p.until(row - 1), row, ind, pd.Series(dtype=object), CFG, jobs=1)
    pd.testing.assert_frame_equal(a, b)


def test_january_2002_refresh_is_included():
    d = pd.bdate_range("2000-01-03", "2002-12-31")
    d = d[~d.isin(d[:len(d[d < "2002-01-01"]) - 500])]  # exactly 500 trading days before 2002
    assert d[refresh_rows(d, CFG.formation_days)[0]] == pd.Timestamp("2002-01-01")


def test_couple_cannot_retrigger_across_a_refresh():
    z = [0] * 20 + [2.5] * 6 + [1.9] + [2.6] * 30
    p, k = one_couple(z)
    row = 5 + 27
    two = pd.concat([k.assign(end=row), k.assign(row=row, end=80)], ignore_index=True)
    ev = find_gaps(p, two, EX, CFG)
    assert len(ev) == 1


def test_same_day_counts_ignore_next_day_filter():
    p, k = one_couple([1, 2.5, 2, 1, -0.1])
    for t in ("Y2", "X2"):
        for f in (p.open, p.close, p.dollar, p.volume):
            f[t] = f[t[0]]
    two = pd.concat([k, k.assign(y="Y2", x="X2")], ignore_index=True)
    p.open.iloc[7, p.open.columns.get_loc("X2")] = np.nan
    ev = find_gaps(p, two, EX, CFG)
    assert len(ev) == 1 and ev.gaps_today[0] == 2


def test_halt_and_disappearance_look_the_same_on_the_day():
    exits = []
    for back in (30, None):
        p, k = one_couple([1, 2.5] + [1.5] * 40)
        p.close.iloc[12:back, p.close.columns.get_loc("Y")] = np.nan
        exits.append(find_gaps(p, k, EX, CFG).iloc[0].x)
    assert exits[0] == exits[1] == 15


def test_half_target_ends_the_trade_when_the_gap_has_halved():
    p, k = one_couple([1, 2.5, 2, 1.2, 0.5, -0.1])  # opens at row 6 with 2.5; at or below 1.25 on row 8; zero crossed on row 10
    full, half = (find_gaps(p, k, EX, CFG, target=v).iloc[0] for v in (0.0, 0.5))
    assert (full.e, full.x, full.reason) == (7, 11, "closed")
    assert (half.e, half.x, half.reason) == (7, 9, "closed")
