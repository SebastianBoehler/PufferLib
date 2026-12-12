"""Score vs wall-clock and vs agent steps from parsed dashboard CSVs.

Usage: plot_curves.py RESULTS_DIR [TITLE]   (reads RESULTS_DIR/logs/*.csv)
Stock = state obs (sim sanity reference), pixels = dense 96x55 baseline.
Solid = async=1 (production), dashed = async=0 (serial).
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1-2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path):
    # Training rows only: post-train eval keeps printing dashboards at a fixed
    # step count, so keep rows whose step count strictly increases.
    rows, last = [], -1.0
    for r in csv.DictReader(open(path)):
        st = float(r["steps"])
        if st > last and r.get("score"):
            rows.append(r)
        last = max(last, st)
    t = [float(r["uptime_s"]) for r in rows]
    s = [float(r["steps"]) / 1e6 for r in rows]
    y = [float(r["score"]) for r in rows]
    return t, s, y


def main():
    d = Path(sys.argv[1])
    title = sys.argv[2] if len(sys.argv) > 2 else d.name
    runs = []
    for f in sorted((d / "logs").glob("*.csv")):
        name = f.stem
        if "-th" in name:
            continue
        kind = "pixels" if name.startswith("pixels") else "stock"
        mode = "async" if "-async-" in name else "sync"
        runs.append((kind, mode, name, *load(f)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, xi, xlabel, logx in ((axes[0], 3, "wall-clock since start (s, log)", True),
                                 (axes[1], 4, "agent steps (M)", False)):
        for kind, mode, name, t, s, y in runs:
            x = t if xi == 3 else s
            color = BLUE if kind == "stock" else ORANGE
            ls = "-" if mode == "async" else (0, (4, 3))
            ax.plot(x, y, color=color, lw=2, ls=ls, solid_capstyle="round")
            if mode == "async" and x:
                ax.annotate(f"{kind} ({y[-1]:.0f})", (x[-1], y[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=9, color=TEXT)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel, color=TEXT2)
        ax.grid(True, color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=TEXT2)
    axes[0].set_ylabel("training episode score (max 864)", color=TEXT2)
    axes[0].set_ylim(0, 900)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, lw=2, label="stock state obs"),
               Line2D([], [], color=ORANGE, lw=2, label="pixels 96x55"),
               Line2D([], [], color=TEXT2, lw=2, label="async=1"),
               Line2D([], [], color=TEXT2, lw=2, ls=(0, (4, 3)), label="async=0")]
    axes[1].legend(handles=handles, frameon=False, loc="center right", fontsize=9)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = d / "curves.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
