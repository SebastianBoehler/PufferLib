"""Parse PufferLib 5 non-TTY dashboard blocks from a training stdout into CSV.

Each block is one log interval. Columns: steps, sps, uptime_s, and the timing
rows (ms, share of the interval) for evaluate/eval_model/eval_env/eval_copy and
train/train_model/train_misc, plus score, perf, episode_length, entropy, gpu
util and VRAM. Usage: parse_dashboard.py RUN.stdout [OUT.csv]
"""
import csv
import re
import sys
from pathlib import Path

NUM = r"([-+0-9.]+)"


def to_seconds(text: str) -> float:
    total = 0.0
    for value, unit in re.findall(r"([0-9.]+)\s*(h|ms|m|s)\b", text):
        v = float(value)
        total += {"h": 3600, "m": 60, "s": 1, "ms": 1e-3}[unit] * v
    return total


def to_count(text: str) -> float:
    m = re.match(r"([0-9.]+)\s*([KMB]?)", text.strip())
    if not m:
        return float("nan")
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2)]


def ms_pct(line: str, label: str):
    m = re.search(label + r"\s+([0-9.]+)\s*(ms|s)\s+([0-9.]+)%", line)
    if not m:
        return None, None
    v = float(m.group(1)) * (1000.0 if m.group(2) == "s" else 1.0)
    return v, float(m.group(3))


def read_log(path: Path) -> str:
    """Text of a log, or of its .xz (large per-epoch logs are committed compressed)."""
    if not path.exists() and path.with_name(path.name + ".xz").exists():
        import lzma
        return lzma.open(path.with_name(path.name + ".xz"), "rt", errors="replace").read()
    return path.read_text(errors="replace")


def parse(path: Path):
    text = read_log(path)
    blocks = text.split("PufferLib 5.0")[1:]
    rows = []
    for b in blocks:
        lines = b.splitlines()
        row = {}
        m = re.search(r"GPU:\s*([0-9]+)%\s+VRAM:\s*([0-9.]+)/", b)
        if m:
            row["gpu_util_pct"], row["vram_gb"] = float(m.group(1)), float(m.group(2))
        # timing rows appear in order: Evaluate, Model, Env, Copy, Train, Model, Misc
        model_seen = 0
        for ln in lines:
            for key, label in (("evaluate", "Evaluate"), ("eval_env", "Env  "),
                               ("eval_copy", "Copy"), ("train", "Train"), ("train_misc", "Misc")):
                if re.search(r"│\s*\S.*\b" + label.strip() + r"\b\s+[0-9.]+\s*(ms|s)\s+[0-9.]+%", ln):
                    v, p = ms_pct(ln, label.strip())
                    if v is not None and key not in row:
                        row[key + "_ms"], row[key + "_pct"] = v, p
            if re.search(r"\bModel\s+[0-9.]+\s*(ms|s)\s+[0-9.]+%", ln):
                v, p = ms_pct(ln, "Model")
                key = "eval_model" if model_seen == 0 else "train_model"
                row[key + "_ms"], row[key + "_pct"] = v, p
                model_seen += 1
            m = re.search(r"Steps\s+([0-9.]+\s*[KMB]?)", ln)
            if m:
                row["steps"] = to_count(m.group(1))
            m = re.search(r"SPS\s+([0-9.]+\s*[KMB]?)", ln)
            if m:
                row["sps"] = to_count(m.group(1))
            m = re.search(r"Uptime\s+(.+?)\s{2,}", ln)
            if m:
                row["uptime_s"] = to_seconds(m.group(1))
            for key in ("score", "perf", "episode_length", "entropy"):
                m = re.search(r"\b" + key + r"\s+" + NUM, ln)
                if m and key not in row:
                    row[key] = float(m.group(1))
        if "steps" in row:
            rows.append(row)
    return rows


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".csv")
    rows = parse(src)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("steps", "uptime_s", "sps"), k))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{src.name}: {len(rows)} blocks -> {out}")


if __name__ == "__main__":
    main()
