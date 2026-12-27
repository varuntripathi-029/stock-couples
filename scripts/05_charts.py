"""Static charts for the report, from the latest official run. Usage: 05_charts.py walk | final"""
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from couples.config import DATA, REPORTS
from couples.evaluate import NAMES

which = sys.argv[1]
OUT = sorted((DATA / "stage" / which).glob("run_*"))[-1]
R, V = json.load(open(OUT / "result.json")), pd.read_parquet(OUT / "account.parquet")
COLOR = {"model": "#257de0", "logistic": "#f47230", "every": "#00b894", "index": "#666666"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 160, "ytick.left": False})


def save(fig, ax, title, name):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=26)
    fig.savefig(REPORTS / f"{which}_{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def end_labels(ax, data, fmt):
    last = data.iloc[-1].sort_values()
    lo, hi = ax.get_ylim()
    pos = last.to_numpy(float).copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + (hi - lo) * .055)
    for (k, v), y in zip(last.items(), pos):
        ax.annotate(f"{NAMES[k]}  {fmt(v)}", (data.index[-1], y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=10, color=INK, annotation_clip=False)


def lines(data, title, name, fmt, tick, ends=True):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k in [k for k in ["index", "every", "logistic", "model"] if k in data]:
        ax.plot(data.index, data[k], color=COLOR[k], lw=2, label=NAMES[k], solid_capstyle="round")
    ax.yaxis.set_major_formatter(tick)
    ax.margins(x=0)
    if ends:
        end_labels(ax, data, fmt)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=10, handlelength=1.4)
    save(fig, ax, title, name)


lines(V / 1000, "Account value, starting from $100,000", "growth", lambda v: f"${v:,.0f}k", lambda v, _: f"${v:,.0f}k")
dd = V / np.maximum(V.cummax(), 100_000) - 1
lines(dd[["index", "model"]].resample("W").min() * 100, "Worst drop from the previous peak, by week", "drops", None, lambda v, _: f"{v:.0f}%", ends=False)

y = pd.DataFrame({k: v["yearly"] for k, v in R["strategies"].items()})
gap = (y["model"] - y["index"]) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(gap.index, gap, width=.62, color=[COLOR["model"] if v >= 0 else "#ec4647" for v in gap])
ax.axhline(0, color=AXIS, lw=1)
for i, v in enumerate(gap):
    ax.annotate(f"{v:+.1f}" if abs(v) >= .05 else "0.0", (i, v), xytext=(0, 5 if v >= 0 else -5), textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=9.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
ax.margins(y=.15)
save(fig, ax, "LightGBM account return minus the index, percentage points per year", "yearly")

c = pd.DataFrame(R["skill"]["model"]["calibration"]).was * 100
base = R["skill"]["model"]["base_rate"] * 100
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.bar(["Liked\nleast", "", "Middle", " ", "Liked\nmost"], c, width=.62, color=COLOR["model"])
ax.axhline(base, color=INK, lw=1.2, ls=(0, (4, 3)))
ax.annotate(f"all gaps: {base:.0f}%", (4.55, base), xytext=(10, 0), textcoords="offset points", va="center", fontsize=10, annotation_clip=False)
for k, v in enumerate(c):
    ax.annotate(f"{v:.0f}%", (k, v), xytext=(0, -26), textcoords="offset points", ha="center", fontsize=11, color="white")
ax.set_ylim(0, 65)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
save(fig, ax, "How often gaps beat the index, by how much the model liked them", "ranking")
