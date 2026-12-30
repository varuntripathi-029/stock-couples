import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from test_core import CFG, market, panel

from couples.backtest import fill_slots, run_backtest
from couples.features import build_features, earnings_age
from couples.gaps import find_gaps
from couples.model import lightgbm, logistic, overlap_weights, split, walk_forward
from couples.pairs import candidates, select
from couples.panel import refresh_rows

FIELDS = dict(ret_b=0.0, excess=0.0, exit_px=0.0)


def prices(n=120, seed=1):
    r = np.random.default_rng(seed)
    p = panel({t: 50 * np.exp(r.normal(0, .02, n).cumsum()) for t in ["SPY", "A", "B", "C"]})
    p.open.iloc[:] = p.close.to_numpy() * np.exp(r.normal(0, .005, p.close.shape))
    return p


def sig(p, rows):
    df = pd.DataFrame(rows, columns=["b", "e", "x", "score"])
    df["exit_px"] = [p.open[b].iloc[x] for b, x in zip(df.b, df.x)]
    df["ret_b"] = [p.open[b].iloc[x] / p.open[b].iloc[e] - 1 for b, e, x in zip(df.b, df.e, df.x)]
    df["excess"] = df.ret_b - [p.open.SPY.iloc[x] / p.open.SPY.iloc[e] - 1 for e, x in zip(df.e, df.x)]
    return df


def test_no_trades_equals_index():
    p = prices()
    r = run_backtest(sig(p, []), p, "2000-01-03", "2001-01-01", 5, .002)
    assert r.stats["total_return"] == pytest.approx(p.close.SPY.iloc[-1] / p.open.SPY.iloc[0] - 1, abs=1e-9)


@pytest.mark.parametrize("cost", [0.0, .002, .004])
def test_hand_computed_trades(cost):
    p = prices()
    s = sig(p, [("A", 10, 20, 1), ("B", 20, 33, 1), ("C", 12, 30, .5)])
    r = run_backtest(s, p, "2000-01-03", "2001-01-01", 2, cost)
    o, c = p.open, p.close
    leg = lambda t, e, x: o[t].iloc[x] / o[t].iloc[e]
    fee = (1 - cost / 2) / (1 + cost / 2)
    one = leg("SPY", 0, 10) * leg("A", 10, 20) * fee * leg("B", 20, 33) * fee * c.SPY.iloc[-1] / o.SPY.iloc[33]
    two = leg("SPY", 0, 12) * leg("C", 12, 30) * fee * c.SPY.iloc[-1] / o.SPY.iloc[30]
    assert r.value.iloc[-1] == pytest.approx(50_000 * (one + two), rel=1e-9)


def test_slot_limit_and_one_position_per_stock():
    p = prices()
    s = sig(p, [("A", 10, 20, .9), ("A", 10, 25, .8), ("B", 10, 22, .7), ("C", 10, 22, .6), ("A", 15, 30, .9)])
    t = fill_slots(s, 2)
    assert list(t.b) == ["A", "B"] and t.x.tolist() == [20, 22]


def test_earnings_known_only_after_release():
    d = pd.bdate_range("2020-01-01", periods=10)
    a = earnings_age(d, "2020-01-06T17:00:00.000Z,2020-01-08T21:30:00.000Z")
    assert np.isnan(a[2]) and a[3] == 0 and a[5] == 2 and a[6] == 0  # noon counts that day; 16:30 New York counts from the 9th


def test_features_do_not_read_the_future():
    p = market(n=800, planted=8, noise=20)
    row = refresh_rows(p.dates, CFG.formation_days)[0]
    ind = pd.Series("1", index=p.close.columns)
    c = candidates(p, row, ind, pd.Series(dtype=object), CFG, jobs=1)
    k = select(c, CFG)[0]
    k["end"] = row + 125
    ev = find_gaps(p, k, pd.Series(dtype=object), CFG)
    g = {row: pd.Series("1", index=[t for t in p.close if t != "SPY"])}
    tick = pd.DataFrame({"ticker": p.close.columns})
    full = build_features(p, ev, tick, g, CFG)
    assert len(ev) > 10
    for i in (0, len(ev) // 2, len(ev) - 1):
        cut = build_features(p.until(int(ev.t[i])), ev[ev.t <= ev.t[i]], tick, g, CFG)
        pd.testing.assert_series_equal(full.loc[i], cut.loc[i])


def fake_events(n=6000, signal=1.0, seed=0):
    r = np.random.default_rng(seed)
    dates = pd.bdate_range("2002-01-01", "2010-12-31")
    t = np.sort(r.integers(0, len(dates) - 25, n))
    X = pd.DataFrame(r.normal(size=(n, 5)), columns=list("abcde"))
    y = (r.random(n) < 1 / (1 + np.exp(-signal * X.a))).astype(int)
    ev = pd.DataFrame({"b": r.integers(0, 300, n).astype(str), "t": t, "e": t + 1, "x": t + r.integers(2, 21, n), "label": y})
    return ev, X, dates


def test_split_is_purged():
    ev, _, dates = fake_events()
    fit, adj, test = split(ev, dates, 2008, CFG)
    s06, s08 = np.searchsorted(dates, pd.Timestamp("2006-01-01")), np.searchsorted(dates, pd.Timestamp("2008-01-01"))
    assert ev.x[fit].max() + 20 < s06 <= ev.t[adj].min() and ev.x[adj].max() + 20 < s08 <= ev.t[test].min()
    assert not (fit & adj).any() and not (adj & test).any()


@pytest.mark.parametrize("make", [lightgbm, logistic])
def test_learns_signal_but_not_shuffled_labels(make):
    ev, X, dates = fake_events()
    s = {"n_estimators": 50}
    good = walk_forward(ev, X, dates, [2008, 2009], make, s, CFG)
    bad = walk_forward(ev, X, dates, [2008, 2009], make, s, CFG, shuffle=1)
    assert roc_auc_score(ev.label[good.index], good.score) > 0.65
    assert abs(roc_auc_score(ev.label[bad.index], bad.score) - 0.5) < 0.06


def test_idle_years_are_not_wins_and_marks():
    from couples.evaluate import pass_marks
    p = prices(n=1300)
    s = sig(p, [("A", 10, 20, 1), ("B", 20, 33, 1), ("C", 12, 30, .5)]).assign(entry=p.dates[[10, 20, 12]], group="1")
    m = run_backtest(s, p, "2000-01-03", "2010-01-01", 10, .002)
    i = run_backtest(s.iloc[:0], p, "2000-01-03", "2010-01-01", 10, .002)
    base = {"model": m, "every": i, "logistic": i, "index": i}
    r = pass_marks(base, base, 3)
    assert max(r["years_won"].values()) <= 1 and "4_not_concentrated" in r["marks"]
    assert "4_not_concentrated" not in pass_marks(base, base, 3, concentration=False)["marks"]


def test_no_same_day_reentry():
    p = prices()
    assert len(fill_slots(sig(p, [("A", 10, 20, .9), ("A", 20, 25, .8)]), 2)) == 1


@pytest.mark.parametrize("make", [lightgbm, logistic])
def test_adjustment_never_reverses_the_ranking(make):
    ev, X, dates = fake_events()
    flip = ev.t >= np.searchsorted(dates, pd.Timestamp("2006-01-01"))  # the pattern turns upside down in the adjust years
    ev.loc[flip, "label"] = 1 - ev.label[flip]
    p = walk_forward(ev, X, dates, [2008], make, {"n_estimators": 50}, CFG)
    assert np.all(np.diff(p.sort_values("score").prob) >= -1e-12)


def test_longest_exit_moves_only_the_training_cutoff():
    dates = pd.bdate_range("2002-01-01", "2006-12-29")
    start = int(np.searchsorted(dates.values, np.datetime64("2006-01-01")))
    e = np.array([start - 200, start - 70, start - 70])
    ev = pd.DataFrame({"b": ["A", "B", "C"], "t": e - 1, "e": e, "x": e + [60, 5, 60]})
    adjust = split(ev, dates, 2006, CFG)[1]
    assert adjust.tolist() == [True, True, False]  # B is kept only because it closed early
    late = ev.assign(longest_exit=ev.e + 60)
    assert split(late, dates, 2006, CFG)[1].tolist() == [True, False, False]
    assert (overlap_weights(late) == overlap_weights(ev)).all()


def test_gap_inputs_use_only_the_past():
    from couples.experiments import gap_inputs
    p = market(n=800, planted=8, noise=20)
    row = refresh_rows(p.dates, CFG.formation_days)[0]
    industry = pd.Series("10", index=p.close.columns).drop("SPY")
    k, _, _ = select(candidates(p, row, industry, pd.Series(dtype=str), CFG, jobs=1), CFG)
    ev = find_gaps(p, k.assign(end=len(p.dates)), pd.Series(dtype=str), CFG, target=0.5)
    ev.attrs = {}
    groups = {row: industry}
    full = gap_inputs(p, ev, groups, CFG, 0.5)
    assert full.random_chance.between(0, 1).all() and full.notna().all().all()
    for i in ev.index[:: max(len(ev) // 5, 1)]:
        cut = gap_inputs(p.until(int(ev.t[i])), ev.loc[[i]], groups, CFG, 0.5)
        pd.testing.assert_frame_equal(cut, full.loc[[i]])
