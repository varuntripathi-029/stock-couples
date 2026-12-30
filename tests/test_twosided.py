import numpy as np
import pandas as pd
import pytest
from test_core import CFG, EX, market, one_couple, panel

from couples.pairs import candidates, select
from couples.panel import refresh_rows
from couples.twosided import Rules, fill, find_trades, profit, run_account

SIMPLE = Rules(turn=False, ou_target=False, stop=False)


def couple(z, n=60):
    return one_couple(z, n, half_life=10.0)


def test_simple_trade_shorts_the_leader_and_ends_at_zero():
    p, k = couple([1, 2.5, 2, 1, -0.1])
    e = find_trades(p, k, EX, CFG, SIMPLE)[0].iloc[0]
    assert (e.a, e.b, e.t, e.e, e.x, e.reason) == ("Y", "X", 6, 7, 10, "target")
    assert e.ret_a == pytest.approx(np.exp(-0.2) - 1) and e.ret_b == 0  # leader falls from 2 to 0 times 10%


def test_waits_for_the_turn_and_takes_profit_at_the_expected_gap():
    # opens at 2.5 (row 6), peaks at 3 (row 7), 2.6 is 13% lower (row 8); target 2.6 * 0.5^2 = 0.65, reached on row 11
    p, k = couple([1, 2.5, 3, 2.6, 2, 1, 0.6, 0.3])
    e = find_trades(p, k, EX, CFG)[0].iloc[0]
    assert (e.t, e.e, e.x, e.reason, e.waited, e.peak) == (8, 9, 12, "target", 2, pytest.approx(3))
    assert e.target_gap == pytest.approx(.65)


def test_no_trade_if_it_never_turns_or_falls_too_far_first():
    p, k = couple([1, 2.5] + [2.5 + .1 * i for i in range(1, 14)])
    ev, skipped = find_trades(p, k, EX, CFG)
    assert ev.empty and skipped["never_turned"] == 1
    p, k = couple([1, 2.5, 1.2, 0.8])
    assert find_trades(p, k, EX, CFG)[0].empty
    p, k = couple([1, 2.5, 1.2, 1.8, 1.0])  # dips below 1.5, then qualifies on row 8, still inside the 10 days
    assert find_trades(p, k, EX, CFG)[0].iloc[0].t == 8


def test_stop_when_the_gap_runs_away():
    p, k = couple([1, 2.5, 2.2, 3, 4, 4.6, 5])  # peak before entry 2.5, so the stop is 4.5, reached on row 10
    e = find_trades(p, k, EX, CFG)[0].iloc[0]
    assert (e.e, e.x, e.reason) == (8, 11, "stop") and e.ret_b - e.ret_a < 0


def test_costs_and_borrowing_fee():
    ev = pd.DataFrame({"ret_a": [-.03], "ret_b": [.02], "days": [365]})
    assert profit(ev, .002, .03).iloc[0] == pytest.approx(.05 - .004 - .03)


@pytest.mark.parametrize("cost,borrow", [(0, 0), (.002, .03)])
def test_account_matches_a_hand_calculation(cost, borrow):
    p, k = couple([1, 2.5, 2, 1, -0.1])
    ev = find_trades(p, k, EX, CFG, SIMPLE)[0].assign(score=1.0)
    e = ev.iloc[0]
    v, tr, s = run_account(ev, p, str(p.dates[0].date()), str(p.dates[-1].date()), 1, cost, borrow)
    side = 50_000
    hand = 100_000 + side * (e.ret_b - e.ret_a) - side * cost / 2 * (2 + (1 + e.ret_a) + (1 + e.ret_b)) - side * borrow * e.days / 365
    assert v.iloc[-1] == pytest.approx(hand, rel=2e-5) and s["trades"] == 1


def test_a_stock_is_in_one_trade_at_a_time():
    ev = pd.DataFrame({"a": ["A", "B", "C"], "b": ["B", "D", "E"], "e": [1, 2, 2], "x": [5, 6, 6], "score": [1., 9., 1.]})
    assert fill(ev, 3).a.tolist() == ["A", "C"]


def test_trades_do_not_change_when_later_prices_are_removed():
    p = market(n=800, planted=8, noise=20)
    row = refresh_rows(p.dates, CFG.formation_days)[0]
    k = select(candidates(p, row, pd.Series("10", index=p.close.columns).drop("SPY"), pd.Series(dtype=str), CFG, jobs=1), CFG)[0].assign(end=len(p.dates))
    full = find_trades(p, k, EX, CFG)[0]
    assert len(full) > 10
    cut = int(full.t.median()) + CFG.max_hold + 1
    part = find_trades(p.until(cut), k, EX, CFG)[0]
    same = ["a", "b", "t", "e", "x", "z", "reason", "peak", "target_gap", "a_out", "b_out"]
    old = full[full.t + 1 + CFG.max_hold <= cut]
    assert len(part) and part[same].reset_index(drop=True).equals(old[same].reset_index(drop=True))
    assert profit(full, 0, 0).mean() > .01  # the planted pull is found


def test_a_short_that_triples_wipes_out_only_its_own_slot():
    from couples.twosided import compound
    ev = pd.DataFrame({"a": ["A", "C", "E"], "b": ["B", "D", "F"], "e": [1, 1, 9], "x": [5, 8, 12], "score": 1.0,
                       "ret_a": [3.0, -.1, -.5], "ret_b": [0, .1, .5], "days": 0})  # slot 1 loses 300% of a side, then would win
    value, n = compound(ev, 2, 0, 0)
    assert n == 3 and value == pytest.approx(50_000 * 1.1)
