"""Experiment 1: steadier ways to choose couples, on 2000-2009 only. Rule: docs/experiments/01-steady-supply.md"""
from joblib import Parallel, delayed

from couples.config import Config
from couples.experiments import OUT, load, lowest_p, report, run

OPTIONS = {"current": None, "top150": lowest_p(150), "top300": lowest_p(300), "p01": lambda c: c[c.p < .01]}

if __name__ == "__main__":
    data = load()
    report(Parallel(n_jobs=4)(delayed(run)(n, rule, Config(), data, "steady_supply") for n, rule in OPTIONS.items()), OUT / "steady_supply.json")
