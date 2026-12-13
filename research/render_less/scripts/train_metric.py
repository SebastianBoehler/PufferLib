"""FlashRL's metric on our runs: time to the first epoch whose mean training
score (games finished in that epoch, sampled actions) reaches the target.

Needs runs logged every epoch (ttt_job.sh sets PUF_EPOCH_LOG=1 for apong arms).
Reads RESULTS/logs/<env>/<run>.ini [metrics] (uptime, agent_steps, env/score,
env/n). This is FlashRL's run_flashrl.py "16 points" rule; the protocol's
result stays the held-out eval (ttt.py).

Usage: train_metric.py RESULTS [--target 16]
"""
import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path


def metrics(path):
    m = re.search(r"^\[metrics\]\n(.*)", path.read_text(), re.M | re.S)
    out = {}
    for line in m.group(1).splitlines():
        if " = " in line:
            k, v = line.split(" = ", 1)
            out[k.strip()] = [float(x) for x in v.split(",")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--target", type=float, default=16.0)
    a = ap.parse_args()
    rows = defaultdict(list)
    print(f"target: mean training score >= {a.target:g} in one epoch (FlashRL's metric)\n")
    print("| run | epochs logged | time (s) | steps |")
    print("|---|---:|---:|---:|")
    for ini in sorted(a.results.glob("logs/*/*.ini")):
        run = ini.stem
        if "-h" not in run or "-s" not in run:
            continue
        m = metrics(ini)
        hit = next((i for i, (s, n) in enumerate(zip(m["env/score"], m["env/n"]))
                    if n > 0 and s >= a.target), None)
        t = m["uptime"][hit] if hit is not None else float("inf")
        steps = m["agent_steps"][hit] if hit is not None else float("nan")
        arm, rest = run.split("-h", 1)
        rows[(arm, rest.split("-s")[0])].append(t)
        print(f"| {run} | {len(m['uptime'])} | {t:.2f} | {steps / 1e6:.1f}M |")
    print("\n| arm | horizon | reached | median time, misses = inf (s) |")
    print("|---|---:|---:|---:|")
    for (arm, h), ts in sorted(rows.items()):
        med = statistics.median(ts)
        print(f"| {arm} | {h} | {sum(t < float('inf') for t in ts)}/{len(ts)} | "
              f"{med:.2f} |" if med < float("inf") else f"| {arm} | {h} | "
              f"{sum(t < float('inf') for t in ts)}/{len(ts)} | - |")


if __name__ == "__main__":
    main()
