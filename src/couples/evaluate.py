"""Turn probabilities into account backtests, compare strategies, and apply the pass marks."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .backtest import Result, run_backtest

NAMES = {"model": "LightGBM", "logistic": "Logistic regression", "every": "Buy every gap", "index": "Hold the index"}


def picks(ev: pd.DataFrame, probs: pd.DataFrame, cut: float) -> pd.DataFrame:
    p = probs[probs.score >= probs[f"cut_{cut:.2f}"]]
    return ev.loc[p.index].assign(score=p.score)


def compare(ev, probs: dict[str, pd.DataFrame], panel, start, end, slots, cut, cost) -> dict[str, Result]:
    test = ev.loc[probs["model"].index]
    sig = {"model": picks(ev, probs["model"], cut), "logistic": picks(ev, probs["logistic"], cut),
           "every": test.assign(score=test.z.abs()), "index": test.iloc[:0].assign(score=[])}
    return {k: run_backtest(s, panel, start, end, slots, cost) for k, s in sig.items()}


def extra_by(trades: pd.DataFrame, key) -> pd.Series:
    """Money made above the index, by group."""
    return trades.extra_money.groupby(key).sum()


def largest_share(trades: pd.DataFrame, key) -> float:
    g, total = extra_by(trades, key), trades.extra_money.sum()
    return float(g.max() / total) if total > 0 else np.inf


def range_by_month(trades: pd.DataFrame, boots: int = 5000) -> list[float]:
    """95% range of average extra profit per trade, resampling whole months so clustered trades stay together."""
    if len(trades) < 2:
        return [np.nan, np.nan]
    g = trades.extra.groupby(trades.entry.dt.to_period("M")).agg(["sum", "size"]).to_numpy()
    k = np.random.default_rng(0).integers(0, len(g), (boots, len(g)))
    s = g[k].sum(1)
    return np.quantile(s[:, 0] / s[:, 1], [.025, .975]).tolist()


def pass_marks(base: dict[str, Result], stress: dict[str, Result], need_years: int, concentration: bool = True) -> dict:
    m, others = base["model"], ["every", "logistic", "index"]
    t = m.trades
    years = {o: int(((m.yearly - base[o].yearly) > 1e-9).sum()) for o in others}
    marks = {
        "1_beats_all_overall": all(m.stats["total_return"] > base[o].stats["total_return"] for o in others),
        "2_beats_each_in_enough_years": all(v >= need_years for v in years.values()),
        "3_positive_at_double_cost": bool(stress["model"].stats["avg_extra_per_trade"] > 0),
    }
    if concentration:
        marks["4_not_concentrated"] = bool(len(t) and largest_share(t, t.entry.dt.year) <= .5 and largest_share(t, t.group) <= .5)
    return {"marks": marks, "passed": all(marks.values()), "years_won": years, "years_needed": need_years,
            "largest_year_share": largest_share(t, t.entry.dt.year) if len(t) else None,
            "largest_industry_share": largest_share(t, t.group) if len(t) else None}


def skill(ev: pd.DataFrame, probs: pd.DataFrame) -> dict:
    y, p = ev.label.loc[probs.index], probs.prob
    bins = pd.qcut(probs.score.groupby(probs.year).rank(pct=True), 5, duplicates="drop")
    table = pd.DataFrame({"said": p, "was": y}).groupby(bins, observed=True).agg(said=("said", "mean"), was=("was", "mean"), n=("was", "size"))
    return {"auc": float(roc_auc_score(y, probs.score)), "brier": float(brier_score_loss(y, p)), "base_rate": float(y.mean()),
            "brier_no_skill": float(y.mean() * (1 - y.mean())), "auc_by_year": {int(k): float(roc_auc_score(y.loc[g.index], g.score)) for k, g in probs.groupby("year")},
            "calibration": table.reset_index(drop=True).round(4).to_dict("records")}
