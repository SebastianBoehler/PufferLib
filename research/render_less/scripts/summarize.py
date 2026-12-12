"""Per-run timing breakdown and time/steps-to-score from parsed dashboard CSVs.

Usage: summarize.py RESULTS_DIR [--targets 100,150,400,800] [--warmup 2]
Prints markdown tables. Uses training rows only (step count strictly
increasing) and drops the first --warmup intervals from the time breakdown.
"""
import argparse
import csv
from pathlib import Path

KEYS = ["eval_env_ms", "eval_model_ms", "eval_copy_ms", "evaluate_ms",
        "train_model_ms", "train_misc_ms", "train_ms"]


def train_rows(path):
    rows, last = [], -1.0
    for r in csv.DictReader(open(path)):
        st = float(r["steps"])
        if st > last:
            rows.append(r)
        last = max(last, st)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--targets", default="100,150,400,800")
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    targets = [float(x) for x in a.targets.split(",")]
    files = sorted(Path(a.dir, "logs").glob("*.csv"))
    print("| run | steps | wall s | steps/s | env | infer | copy | rollout other | train model | train misc | final score |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    curves = []
    for f in files:
        rows = train_rows(f)
        use = rows[a.warmup:]
        tot = {k: sum(float(r[k]) for r in use if r.get(k)) for k in KEYS}
        denom = tot["evaluate_ms"] + tot["train_ms"]
        w0, w1 = float(rows[a.warmup - 1]["uptime_s"]), float(rows[-1]["uptime_s"])
        s0, s1 = float(rows[a.warmup - 1]["steps"]), float(rows[-1]["steps"])
        pct = lambda k: 100 * tot[k] / denom
        other = 100 * (tot["evaluate_ms"] - tot["eval_env_ms"] - tot["eval_model_ms"]
                       - tot["eval_copy_ms"]) / denom
        score = next((float(r["score"]) for r in reversed(rows) if r.get("score")), float("nan"))
        print(f"| {f.stem} | {s1/1e6:.0f}M | {w1:.1f} | {(s1-s0)/(w1-w0):,.0f} | "
              f"{pct('eval_env_ms'):.1f}% | {pct('eval_model_ms'):.1f}% | {pct('eval_copy_ms'):.1f}% | "
              f"{other:.1f}% | {pct('train_model_ms'):.1f}% | {pct('train_misc_ms'):.1f}% | {score:.1f} |")
        hits = []
        for t in targets:
            h = next((r for r in rows if r.get("score") and float(r["score"]) >= t), None)
            hits.append(f"{float(h['uptime_s']):.1f} s / {float(h['steps'])/1e6:.1f}M" if h else "never")
        curves.append((f.stem, hits, float(rows[0]["uptime_s"])))
    print("\nShares are of (rollout timer + learner timer) summed over intervals. With async=1 the two")
    print("overlap in wall time, so each is ~50% when they are balanced.\n")
    print("| run | first log at | " + " | ".join(f"score ≥ {t:.0f}" for t in targets) + " |")
    print("|---|---:|" + "---:|" * len(targets))
    for name, hits, first in curves:
        print(f"| {name} | {first:.2f} s | " + " | ".join(hits) + " |")


if __name__ == "__main__":
    main()
