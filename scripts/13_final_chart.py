"""Chart of the final test: average profit per trade by year, practice years against test years. Run after 12_final_test.py."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from couples.config import DATA, REPORTS

INK, MUTED, GRID, SURFACE, PRACTICE, TEST = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#eb6834"

if __name__ == "__main__":
    old, new = (json.load(open(DATA / "stage" / f"final_test_{n}" / "result.json")) for n in ("rehearsal", "official"))
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=160, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    top = max(old["profit_by_year"].values()) * 100
    for r, color, label in ((old, PRACTICE, "Practice years"), (new, TEST, "Final test")):
        years, values = [int(y) for y in r["profit_by_year"]], [v * 100 for v in r["profit_by_year"].values()]
        ax.bar(years, values, width=.72, color=color, zorder=3)
        ax.text(years[0] - .36, top + .75, f"{label} {years[0]}-{years[-1]}", color=INK, fontsize=10.5, weight="bold", va="bottom")
        ax.text(years[0] - .36, top + .68, f"average {r['quiet']['average'] * 100:+.2f}% per trade", color=MUTED, fontsize=9.5, va="top")
        for x, v in zip(years, values):
            ax.text(x, v + (.07 if v >= 0 else -.07), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=MUTED)
    ax.axhline(0, color=INK, lw=.8, zorder=4)
    ax.axvline(2009.5, color=MUTED, lw=.8, ls=(0, (3, 3)))
    ax.set_ylim(min(new["profit_by_year"].values()) * 100 - .5, top + 1.3)
    ax.set_xticks(range(2002, 2023, 2))
    ax.set_yticks(range(-1, 5))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, lw=.8, zorder=0)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("The profit disappeared in years the rule had never seen", x=.065, y=.985, ha="left", fontsize=13, weight="bold", color=INK)
    fig.text(.065, .012, "No-news pairs rule. Average profit per trade after costs, as a percentage of one side.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(.02, .035, 1, .95))
    fig.savefig(REPORTS / "final_test.png", facecolor=SURFACE)
