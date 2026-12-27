"""LightGBM and the logistic baseline, both from open-source libraries, with purged yearly walk-forward."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from .config import Config

DEFAULT = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100, colsample_bytree=0.6,
               reg_lambda=5.0)


def overlap_weights(ev: pd.DataFrame) -> np.ndarray:
    """1 / number of trades in the same stock that overlap this one."""
    w = np.ones(len(ev))
    for _, g in ev.groupby("b"):
        e, x = g.e.to_numpy(), g.x.to_numpy()
        n = ((e[:, None] < x[None, :]) & (x[:, None] > e[None, :])).sum(1)
        w[ev.index.get_indexer(g.index)] = 1 / np.maximum(n, 1)
    return w


def lightgbm(settings: dict, cfg: Config):
    p = {**DEFAULT, **settings, "subsample": 0.8, "subsample_freq": 1, "n_jobs": 1, "verbosity": -1}
    return VotingClassifier([(f"s{i}", LGBMClassifier(random_state=i, **p)) for i in range(cfg.seeds)], voting="soft")


def logistic(*_):
    return make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(output_distribution="normal", n_quantiles=200),
                         LogisticRegression(alpha=10, max_iter=2000))


def split(ev: pd.DataFrame, dates: pd.DatetimeIndex, year: int, cfg: Config):
    """(fit, adjust, test) masks. Fit and adjust trades must finish 20 trading days before the next block starts.
    Adjust = the last two years, reaching further back only until it holds enough gaps: some years have a handful."""
    start = lambda y: int(np.searchsorted(dates.values, np.datetime64(f"{y}-01-01")))
    done = (ev.longest_exit if "longest_exit" in ev else ev.x) + cfg.embargo_days
    known = done < start(year)
    first = year - 2
    while first > 2004 and (known & (ev.t >= start(first))).sum() < cfg.min_adjust_gaps:
        first -= 1
    fit = done < start(first)
    adjust = (ev.t >= start(first)) & known
    test = (ev.t >= start(year)) & (ev.t < start(year + 1))
    if "reason" in ev:  # an unexplained delisting may be a buyout: never teach it as a loss, still score it
        fit, adjust = fit & ev.reason.ne("delisted"), adjust & ev.reason.ne("delisted")
    return fit, adjust, test


def predict_year(ev, X, dates, year, make, settings, cfg, shuffle=None):
    fit, adj, test = split(ev, dates, year, cfg)
    y = ev.label.to_numpy()
    if shuffle is not None:
        y = np.random.default_rng(shuffle).permutation(y)
    w = overlap_weights(ev)
    m = make(settings, cfg)
    kw = {"logisticregression__sample_weight": w[fit]} if hasattr(m, "steps") else {"sample_weight": w[fit]}
    m.fit(X[fit], y[fit], **kw)
    cal = CalibratedClassifierCV(FrozenEstimator(m), method="sigmoid").fit(X[adj], y[adj], sample_weight=w[adj])
    past, now = m.predict_proba(X[adj])[:, 1], m.predict_proba(X[test])[:, 1]
    prob = cal.predict_proba(X[test])[:, 1]
    if cal.calibrated_classifiers_[0].calibrators[0].a_ > 0:  # adjustment would reverse the ranking: the model showed no skill
        prob = np.full(len(now), np.average(y[adj], weights=w[adj]))
    # Picks use the model's own score. The adjusted probability is only for reading, so it can never change the order.
    out = pd.DataFrame({"score": now, "prob": prob}, index=ev.index[test])
    for q in (0.05, 0.10, 0.20):
        out[f"cut_{q:.2f}"] = np.quantile(past, 1 - q)  # known before the test year starts
    return out, m


def walk_forward(ev, X, dates, years, make, settings, cfg, shuffle=None, keep_models=False):
    parts, models = [], {}
    for y in years:
        p, m = predict_year(ev, X, dates, y, make, settings, cfg, shuffle)
        parts.append(p.assign(year=y))
        models[y] = m
    out = pd.concat(parts)
    return (out, models) if keep_models else out
