"""Pick the fastest sweep trial that reached the score, and print its config.

Reads RESULTS/sweep_<arm>.log ("sweep run=N score=S cost=C steps=T ...", cost =
training uptime in s) and the trial's logged ini (RESULTS/logs/<arm>/breakout/
sweep_*_NNNN.ini). The score is the trial's final training score, so a run
whose final score clears --min-score reached it within its cost. Tuning only:
the protocol result comes from ttt_job.sh on seeds 73-77.

Usage: sweep_best.py RESULTS ARM [--min-score 820] [--top 5] [--write-args FILE]
The args file gets the swept keys of the best trial, except total_timesteps
(the ttt horizon grid sets it; its value is printed as the suggested horizon).
"""
import argparse
import configparser
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def swept_keys():
    keys = set()
    for name in ("default.ini", "breakout.ini"):
        for m in re.finditer(r"^\[sweep\.([a-z_]+)\.([a-z_]+)\]", (REPO / "config" / name).read_text(), re.M):
            keys.add((m.group(1), m.group(2)))
    keys.discard(("env", "frameskip"))  # pinned at 3 in sweep_job.sh
    return sorted(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("arm")
    ap.add_argument("--min-score", type=float, default=820.0)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--write-args", type=Path)
    a = ap.parse_args()
    runs = []
    for m in re.finditer(r"^sweep run=(\d+) score=([-0-9.]+) cost=([0-9.]+) steps=([0-9.]+)",
                         (a.results / f"sweep_{a.arm}.log").read_text(), re.M):
        runs.append(dict(run=int(m.group(1)), score=float(m.group(2)),
                         cost=float(m.group(3)), steps=float(m.group(4))))
    ok = sorted((r for r in runs if r["score"] >= a.min_score), key=lambda r: r["cost"])
    print(f"{a.arm}: {len(runs)} trials, {len(ok)} with final score >= {a.min_score:g}")
    keys = swept_keys()
    best_cfg = None
    for r in ok[:a.top]:
        ini = list((a.results / "logs" / a.arm / "breakout").glob(f"sweep_*_{r['run']:04d}.ini"))
        cfg = {}
        if ini:
            cp = configparser.ConfigParser(strict=False, interpolation=None)
            cp.read_string(ini[0].read_text().replace("# PufferLib log v1\n", ""))
            cfg = {(s, k): cp.get(s, k) for s, k in keys if cp.has_option(s, k)}
        best_cfg = best_cfg or cfg
        shown = " ".join(f"{s}.{k}={v}" for (s, k), v in cfg.items())
        print(f"  run {r['run']}: score {r['score']:.1f} in {r['cost']:.1f} s, "
              f"{r['steps'] / 1e6:.1f}M steps | {shown}")
    if best_cfg and a.write_args:
        lines = [f"--{s}.{k}={v}" for (s, k), v in best_cfg.items() if k != "total_timesteps"]
        a.write_args.write_text(
            f"# {a.arm}: fastest sweep trial with final training score >= {a.min_score:g}\n"
            f"# from {a.results} ; its total_timesteps = "
            f"{best_cfg.get(('train', 'total_timesteps'), '?')}\n" + "\n".join(lines) + "\n")
        print(f"wrote {a.write_args}")


if __name__ == "__main__":
    main()
