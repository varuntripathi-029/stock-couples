"""Official locked runs. Usage: 03_official.py walk | final
walk:  2010-2021, at most 3 runs ever. final: 2023-2026, once, only after a walk run has passed every mark."""
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone

import mlflow
import pandas as pd
import quantstats as qs

from couples.config import DATA, REPORTS, Config
from couples.evaluate import compare, extra_by, pass_marks, range_by_month, skill
from couples.model import lightgbm, logistic, walk_forward
from couples.panel import Panel
from couples.pipeline import build, hold_check, timed
from couples.store import load_prices

warnings.filterwarnings("ignore")
which, cfg, log = sys.argv[1], Config(), {}
start, end, years, need = {"walk": ("2010-01-01", "2021-12-31", range(2010, 2022), 8),
                           "final": ("2023-01-01", "2026-12-31", range(2023, 2027), 3)}[which]
runs = DATA / "official_runs.jsonl"
past = [json.loads(x) for x in open(runs)] if runs.exists() else []
done = [r for r in past if r["event"] == "started" and (r["which"] == which or (which == "walk" and r["which"] == "two_sided"))]
frozen = json.load(open(DATA / "frozen.json"))
fz = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:12]
if len(done) >= {"walk": 3, "final": 1}[which]:
    sys.exit(f"No official '{which}' runs left.")
if which == "final":
    ok = [r for r in past if r["event"] == "finished" and r["which"] == "walk" and r["passed"] and r["frozen"] == fz]
    if not ok:
        sys.exit("Locked: 2010-2021 has not passed every mark with these exact settings, so 2023-2026 stays closed.")
    x = json.load(open(DATA / "stage" / "walk" / f"run_{ok[-1]['run']}" / "extras.json"))["stress"]
    if not x["average_extra_if_1x_expected"] > 0:
        sys.exit("Locked: the result does not survive the missing-company stress test.")
assert frozen["config"] == cfg.hash(), "config changed since settings were frozen"
OUT = DATA / "stage" / which / f"run_{len(done) + 1}"
OUT.mkdir(parents=True, exist_ok=True)


def record(event, **more):
    with open(runs, "a") as f:
        f.write(json.dumps({"event": event, "which": which, "run": len(done) + 1, "time": datetime.now(timezone.utc).isoformat(), "frozen": fz} | more) + "\n")


record("started")  # counted before any locked price is read, so a crash still uses the attempt

with timed("load prices", log):
    panel = Panel.from_long(load_prices(which, unlock_reason=f"official {which} run {len(done) + 1}"))
cands, k, ev, ctl, X, skipped = build(panel, which, cfg, frozen["fdr"], log)
assert list(X.columns) == frozen["inputs"]
fast = pd.read_parquet(DATA / "stage" / which / "fast_control_events.parquet")
with timed("train and predict", log):
    model, models = walk_forward(ev, X, panel.dates, years, lightgbm, frozen["settings"], cfg, keep_models=True)
    probs = {"model": model, "logistic": walk_forward(ev, X, panel.dates, years, logistic, None, cfg)}
with timed("backtests", log):
    base, stress = (compare(ev, probs, panel, start, end, frozen["slots"], frozen["cut"], c) for c in (cfg.cost, cfg.cost_stress))
marks = pass_marks(base, stress, need, concentration=which == "walk")
lo = panel.dates.searchsorted(pd.Timestamp(start))
result = {
    "which": which, "run": len(done) + 1, "time": datetime.now(timezone.utc).isoformat(), "frozen": frozen, "marks": marks, "passed": marks["passed"],
    "strategies": {n: r.stats | {"yearly": {int(y): float(v) for y, v in r.yearly.items()}} for n, r in base.items()},
    "strategies_double_cost": {n: r.stats for n, r in stress.items()},
    "extra_per_trade_range": {n: range_by_month(r.trades) for n, r in base.items() if len(r.trades)},
    "skill": {n: skill(ev, p) for n, p in probs.items()}, "hold": hold_check(ev[ev.row >= lo], ctl[ctl.row >= lo]),
    "hold_against_fast_control": hold_check(ev[ev.row >= lo], fast[fast.row >= lo]),
    "pairs_distinct": len({frozenset(p) for p in k[k.row >= lo][["y", "x"]].to_numpy()}), "earnings_missing": X.loc[probs["model"].index, ["a_earnings_age", "b_earnings_age"]].isna().mean().to_dict(),
    "gaps": int(len(probs["model"])), "couples": int((k.row >= lo).sum()), "pairs_tested": int((cands.row >= lo).sum()), "skipped": skipped, "timing": log,
    "extra_by_industry": extra_by(base["model"].trades, base["model"].trades.group).sort_values().to_dict() if len(base["model"].trades) else {},
}
for n, r in base.items():
    r.trades.to_parquet(OUT / f"trades_{n}.parquet")
    probs.get(n, pd.DataFrame()).to_parquet(OUT / f"probs_{n}.parquet")
pd.DataFrame({n: r.value for n, r in base.items()}).to_parquet(OUT / "account.parquet")
last = models[max(models)]
imp = sum(pd.Series(m.booster_.feature_importance("gain"), index=X.columns) for m in last.estimators_)
result["importance"] = (imp / imp.sum()).sort_values(ascending=False).head(15).to_dict()
json.dump(result, open(OUT / "result.json", "w"), indent=1, default=float)
record("finished", passed=marks["passed"])
(REPORTS / "settings.json").write_text(json.dumps({"settings_used": frozen, "official_runs": [json.loads(x) for x in open(runs)]}, indent=1))
mlflow.set_tracking_uri(f"sqlite:///{DATA / 'mlflow.db'}")
mlflow.set_experiment("stock-couples")
with mlflow.start_run(run_name=f"official-{which}-{len(done) + 1}"):
    mlflow.log_params(frozen["settings"] | {"cut": frozen["cut"], "slots": frozen["slots"]})
    mlflow.log_metrics({f"{n}_{s}": r.stats[s] for n, r in base.items() for s in ("total_return", "sharpe", "max_drawdown")} | {"auc": result["skill"]["model"]["auc"]})
try:
    v, i = base["model"].value, base["index"].value
    r, bench = (s.pct_change().fillna(s.iloc[0] / 100_000 - 1) for s in (v, i))
    qs.reports.html(r, benchmark=bench, output=str(REPORTS / f"backtest_{which}.html"), title=f"Stock couples, {start[:4]}-{end[:4]}")
except Exception as e:
    print("QuantStats report failed:", repr(e))
result["hold"].pop("by_refresh")
result["hold_against_fast_control"].pop("by_refresh")
print(json.dumps({x: result[x] for x in ("marks", "strategies", "extra_per_trade_range", "hold", "hold_against_fast_control", "gaps", "couples", "timing")}, indent=1, default=float))
