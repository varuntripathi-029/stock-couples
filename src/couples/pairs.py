"""Find couples: same industry, most correlated, gap reliably closes (Engle-Granger), corrected for many tests."""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint

from .config import INDEX, SECTORS, Config
from .panel import Panel, reversed_spikes


def eligible(panel: Panel, row: int, cfg: Config) -> list[str]:
    """Stocks tradable just before `row`, judged only on earlier rows."""
    w = slice(row - cfg.formation_days, row)
    c = panel.close.iloc[w]
    ok = c.notna().mean() >= cfg.min_coverage
    ok &= c.iloc[-5:].notna().all()
    ok &= panel.dollar.iloc[w].iloc[-cfg.dollar_volume_days:].median() >= cfg.min_dollar_volume
    ok &= ~reversed_spikes(c).any()  # listed in spikes.parquet by the pipeline
    return [t for t in c.columns[ok] if t != INDEX and t not in SECTORS]


def assign_groups(returns: pd.DataFrame, industry: pd.Series) -> pd.Series:
    """Industry code, or the industry whose average return is closest when the code is missing."""
    g = industry.reindex(returns.columns)
    if g.isna().any() and g.notna().any():
        means = returns.T.groupby(g).mean().T
        for t in g.index[g.isna()]:
            g[t] = means.corrwith(returns[t]).idxmax()
    return g.fillna("all")


def _test(y, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return coint(y, x, trend="c", maxlag=1, autolag=None)[1]
        except Exception:
            return 1.0


def fit_line(y: np.ndarray, x: np.ndarray):
    """OLS y = alpha + beta x, residual std, and half-life of the residual."""
    b = np.cov(y, x, bias=True)[0, 1] / x.var()
    a = y.mean() - b * x.mean()
    e = y - a - b * x
    rho = (e[1:] @ e[:-1]) / (e[:-1] @ e[:-1])
    hl = -np.log(2) / np.log(rho) if 0 < rho < 1 else (0.5 if rho <= 0 else np.inf)
    return a, b, e.std(), hl


def candidates(panel: Panel, row: int, industry: pd.Series, company: pd.Series, cfg: Config, jobs: int = -1) -> pd.DataFrame:
    """Every tested pair at one refresh, with its statistics. `y` is the more heavily traded stock."""
    names = eligible(panel, row, cfg)
    w = slice(row - cfg.formation_days, row)
    px = np.log(panel.close[names].iloc[w].ffill().bfill())
    ret = px.diff().iloc[1:]
    group = assign_groups(ret, industry)
    dv = panel.dollar[names].iloc[w].iloc[-cfg.dollar_volume_days:].median()
    pairs = {}
    for g, members in group.groupby(group):
        m = list(members.index)
        if len(m) < 2:
            continue
        c = np.corrcoef(ret[m].to_numpy().T)
        firm = np.array([company.get(t, t) for t in m])
        c[firm[:, None] == firm[None, :]] = -np.inf  # itself and other share classes
        for i, t in enumerate(m):
            for j in np.argsort(-c[i])[: cfg.partners]:
                if not np.isfinite(c[i, j]):
                    continue
                y, x = sorted((t, m[j]), key=lambda s: (-dv[s], s))
                pairs[(y, x)] = (g, c[i, j])
    if not pairs:
        return pd.DataFrame()
    v = {t: px[t].to_numpy() for t in names}
    keys = list(pairs)
    p = Parallel(n_jobs=jobs, batch_size=256)(delayed(_test)(v[y], v[x]) for y, x in keys)
    fits = [fit_line(v[y], v[x]) for y, x in keys]
    out = pd.DataFrame(keys, columns=["y", "x"])
    out["group"], out["corr"] = zip(*(pairs[k] for k in keys))
    out["p"] = p
    out[["alpha", "beta", "sigma", "half_life"]] = fits
    out["row"] = row
    return out


def select(cands: pd.DataFrame, cfg: Config, fdr: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(couples, control, fast control): the same number of most-correlated pairs, without and with the couples' speed limit."""
    ok = multipletests(cands.p.fillna(1), alpha=fdr or cfg.fdr, method="fdr_bh")[0]
    good = cands.beta.gt(0) & cands.sigma.gt(1e-4)
    couples = cands[ok & good & cands.half_life.le(cfg.max_half_life)]
    control = cands[good].nlargest(len(couples), "corr")
    fast = cands[good & cands.half_life.le(cfg.max_half_life)].nlargest(len(couples), "corr")
    return couples.reset_index(drop=True), control.reset_index(drop=True), fast.reset_index(drop=True)
