"""Development on 2000-2009 only: stop-or-go checks, then choose settings once and freeze them.
Usage: 02_dev.py couples | tune"""
import json
import sys
import warnings

import mlflow
import optuna
import pandas as pd
from sklearn.metrics import log_loss

from couples.config import DATA, Config
from couples.evaluate import compare, skill
from couples.model import lightgbm, logistic, overlap_weights, walk_forward
from couples.panel import Panel
from couples.pipeline import build, hold_check, timed
from couples.store import load_prices

warnings.filterwarnings("ignore")
cfg, log, OUT = Config(), {}, DATA / "stage" / "dev"
YEARS = [2006, 2007, 2008, 2009]
mlflow.set_tracking_uri(f"sqlite:///{DATA / 'mlflow.db'}")
mlflow.set_experiment("stock-couples")


def couples():
    with timed("load prices", log):
        panel = Panel.from_long(load_prices("dev"))
    fdr = cfg.fdr
    cands, k, ev, ctl, X, skipped = build(panel, "dev", cfg, fdr, log)
    tried = {str(fdr): len(ev)}
    if len(ev) < 2000:
        fdr = cfg.fdr_fallback
        cands, k, ev, ctl, X, skipped = build(panel, "dev", cfg, fdr, log)
        tried[str(fdr)] = len(ev)
    hold = hold_check(ev, ctl)
    fast = hold_check(ev, pd.read_parquet(OUT / "fast_control_events.parquet"))
    fast.pop("by_refresh")
    gate = {"fdr": fdr, "gaps_by_fdr": tried, "couples": len(k), "pairs_tested": len(cands), "hold": hold, "hold_against_fast_control": fast, "skipped": skipped,
            "gate_gaps_2000": len(ev) >= 2000, "gate_hold_5_points": hold["difference"] >= .05, "timing": log}
    json.dump(gate, open(OUT / "gate.json", "w"), indent=1, default=float)
    print(json.dumps(gate | {"hold": {k: v for k, v in hold.items() if k != "by_refresh"}}, indent=1, default=float))


def tune():
    if (DATA / "official_runs.jsonl").exists():
        if len(sys.argv) < 3:
            sys.exit("Settings are frozen: an official run has already started. Give a reason to tune again; it is logged.")
        with open(DATA / "refreeze_log.jsonl", "a") as f:
            f.write(json.dumps({"time": pd.Timestamp.now(tz="UTC").isoformat(), "reason": sys.argv[2]}) + "\n")
    panel = Panel.from_long(load_prices("dev"))
    ev, X = pd.read_parquet(OUT / "events.parquet"), pd.read_parquet(OUT / "inputs.parquet")
    w = pd.Series(overlap_weights(ev), index=ev.index)

    def score(probs):
        i = probs.index
        return log_loss(ev.label[i], probs.prob.clip(.01, .99), sample_weight=w[i])

    def objective(trial):
        s = dict(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=50), learning_rate=trial.suggest_float("learning_rate", .01, .1, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 4, 31), min_child_samples=trial.suggest_int("min_child_samples", 40, 400, log=True),
                 colsample_bytree=trial.suggest_float("colsample_bytree", .3, 1.0), reg_lambda=trial.suggest_float("reg_lambda", .1, 50, log=True))
        v = score(walk_forward(ev, X, panel.dates, YEARS, lightgbm, s, cfg))
        with mlflow.start_run(run_name=f"dev-trial-{trial.number}"):
            mlflow.log_params(s)
            mlflow.log_metric("dev_log_loss", v)
        return v

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with timed("choose settings", log):
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=cfg.trials)
    probs = {"model": walk_forward(ev, X, panel.dates, YEARS, lightgbm, study.best_params, cfg),
             "logistic": walk_forward(ev, X, panel.dates, YEARS, logistic, None, cfg)}
    rows = []
    for cut in (.05, .10, .20):
        for slots in (5, 10, 20):
            r = compare(ev, probs, panel, "2006-01-01", "2009-12-31", slots, cut, cfg.cost)
            rows.append({"cut": cut, "slots": slots, **{f"{k}_return": v.stats["total_return"] for k, v in r.items()},
                         **{k: r["model"].stats[k] for k in ("trades", "slots_filled", "hit_rate", "avg_extra_per_trade")}})
    t = pd.DataFrame(rows)
    # Rule fixed in advance: for each cut-off use the slot count nearest half full, then take the highest return.
    near = t.loc[(t.slots_filled - .5).abs().groupby(t.cut).idxmin()]
    best = near.loc[near.model_return.idxmax()]
    shuffled = {n: skill(ev, walk_forward(ev, X, panel.dates, YEARS, f, study.best_params, cfg, shuffle=7))["auc"] for n, f in (("model", lightgbm), ("logistic", logistic))}
    gate = json.load(open(OUT / "gate.json"))
    frozen = {"settings": study.best_params, "cut": float(best["cut"]), "slots": int(best["slots"]), "fdr": gate["fdr"], "config": cfg.hash(), "inputs": list(X.columns)}
    dev = {"log_loss": study.best_value, "skill": {k: skill(ev, p) for k, p in probs.items()}, "shuffled_auc": shuffled, "grid": rows, "timing": log}
    json.dump(dev, open(OUT / "tuning.json", "w"), indent=1, default=float)
    json.dump(frozen, open(DATA / "frozen.json", "w"), indent=1)
    print(t.round(4).to_string())
    print(json.dumps({"frozen": frozen, "auc": {k: v["auc"] for k, v in dev["skill"].items()}, "shuffled": shuffled, "best_log_loss": study.best_value, "timing": log}, indent=1))


{"couples": couples, "tune": tune}[sys.argv[1]]()
