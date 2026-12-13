"""Time/steps to target from held-out checkpoint evals (see PROTOCOL.md).

For each run: the first evaluated checkpoint whose eval score >= target. Its
time is the trainer's uptime when that checkpoint was saved, from the
CUDA_CHECKPOINT line (training time only; eval time excluded). Runs from before
that line existed fall back to the first dashboard row whose step count reaches
the checkpoint step (late by up to one ~0.6 s dashboard interval); the table
marks those times "dash".
Runs that never reach the target are reported with their best eval score.

Usage: ttt.py RESULTS_DIR [--target 800]
  RESULTS_DIR/evals/<run>.csv   step,score       (ttt_job.sh)
  RESULTS_DIR/logs/<run>.stdout dashboard output (parsed with parse_dashboard.py)
"""
import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from parse_dashboard import parse  # noqa: E402


def wall_times(results: Path):
    out = {}
    run_log = results / "run.log"
    if run_log.exists():
        for m in re.finditer(r"^(\S+) rc=(\d+) wall_s=([0-9.]+)", run_log.read_text(), re.M):
            out[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--target", type=float, default=800.0)
    a = ap.parse_args()
    walls = wall_times(a.results)
    rows = []
    for ev in sorted((a.results / "evals").glob("*.csv")):
        run = ev.stem
        m = re.match(r"(.+)-h(\d+)M-s(\d+)$", run)
        arm, horizon, seed = (m.group(1), int(m.group(2)), int(m.group(3))) if m else (run, 0, 0)
        evals = sorted((int(r["step"]), float(r["score"])) for r in csv.DictReader(ev.open())
                       if r["score"] not in ("", "nan"))
        dash = [r for r in parse(a.results / "logs" / f"{run}.stdout")
                if not math.isnan(r.get("steps", float("nan")))]
        stdout = (a.results / "logs" / f"{run}.stdout").read_text(errors="replace")
        ckpt_t = {int(m.group(1)): float(m.group(2)) for m in
                  re.finditer(r"CUDA_CHECKPOINT step=(\d+) uptime=([0-9.]+)", stdout)}
        hit = next(((s, sc) for s, sc in evals if sc >= a.target), None)
        t_hit = None
        clock = "ckpt" if ckpt_t else "dash"
        if hit and ckpt_t:
            t_hit = ckpt_t[hit[0]]  # KeyError = a checkpoint without its line: fail loudly
        elif hit:
            t_hit = next((r["uptime_s"] for r in dash if r["steps"] >= hit[0]), None)
            # The final checkpoint can be saved after the last dashboard row:
            # charge the run's last logged uptime (training had ended by then).
            if t_hit is None and dash:
                t_hit = dash[-1]["uptime_s"]
        best = max((sc for _, sc in evals), default=float("nan"))
        final = evals[-1][1] if evals else float("nan")
        sps = statistics.median(r["sps"] for r in dash[len(dash) // 4:]) if dash else float("nan")
        rows.append(dict(arm=arm, horizon=horizon, seed=seed, run=run, n_evals=len(evals),
                         steps_hit=hit[0] if hit else None, t_hit=t_hit, best=best,
                         final=final, sps=sps, wall=walls.get(run, (None, None))[1],
                         clock=clock))

    print(f"target: eval score >= {a.target:g} on held-out episodes\n")
    print("| run | evals | steps to target | train time to target (s) | best eval | final eval | median SPS | wall s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        st = f"{r['steps_hit'] / 1e6:.1f}M" if r["steps_hit"] else "not reached"
        tt = f"{r['t_hit']:.2f}" if r["t_hit"] is not None else "-"
        if r["clock"] == "dash" and r["t_hit"] is not None:
            tt += " dash"
        print(f"| {r['run']} | {r['n_evals']} | {st} | {tt} | {r['best']:.1f} | {r['final']:.1f} | "
              f"{r['sps'] / 1e6:.2f}M | {r['wall'] if r['wall'] is not None else '-'} |")

    # "median, misses = inf": median over all seeds with runs that never reach
    # the target counted as infinitely slow; undefined ("-") unless at least
    # half the seeds reached it. "median of hits" is over reached runs only.
    print("\n| arm | horizon | reached | median time, misses = inf (s) | median of hits (s) "
          "| range of hits (s) | median steps of hits |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    groups = {}
    for r in rows:
        groups.setdefault((r["arm"], r["horizon"]), []).append(r)
    for (arm, h), rs in sorted(groups.items()):
        ok = [r for r in rs if r["t_hit"] is not None]
        if ok:
            ts = sorted(r["t_hit"] for r in ok)
            ss = statistics.median(r["steps_hit"] for r in ok)
            m = statistics.median(ts + [math.inf] * (len(rs) - len(ok)))
            mi = f"{m:.2f}" if m != math.inf else "-"
            if any(r["clock"] == "dash" for r in rs):
                mi += " dash"
            print(f"| {arm} | {h}M | {len(ok)}/{len(rs)} | {mi} | {statistics.median(ts):.2f} | "
                  f"{ts[0]:.2f}-{ts[-1]:.2f} | {ss / 1e6:.1f}M |")
        else:
            print(f"| {arm} | {h}M | 0/{len(rs)} | - | - | - | - |")


if __name__ == "__main__":
    main()
