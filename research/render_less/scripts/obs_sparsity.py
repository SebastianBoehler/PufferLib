#!/usr/bin/env python3
"""Change sparsity of pixel observations dumped by the trainer (PUF_OBS_DUMP).

Usage: obs_sparsity.py DUMP H W OUT.csv

For every dumped epoch it reports how much of each frame differs from
  bg   : the per-pixel mode over a sample of all dumped frames (shared background)
  prev : the same agent's previous frame (transitions next to a terminal skipped)
as the fraction of pixels, of conv1 windows (8x8 stride 4) and of conv2 outputs
(4x4 stride 2 over conv1, a 20x20 px receptive field) that touch any change. The
frame sits top-left in the encoder's zero-padded input (breakout_pixels.cu
BPXE_PAD), and padding never changes, so windows are counted on that grid.
Equality is exact on the raw precision_t bits (observations are 0..255).
"""
import sys
import numpy as np

MAGIC = 0x4455504F


def pad(d):
    return 8 + 4 * ((((d) - 8 + 3) // 4) | 1)


def records(path):
    with open(path, "rb") as f:
        while True:
            hdr = f.read(56)
            if len(hdr) < 56:
                return
            magic, epoch, step, T, A, D, es = np.frombuffer(hdr, dtype=np.int64)
            assert magic == MAGIC, "bad record header"
            dt = {2: np.uint16, 4: np.uint32}[int(es)]
            obs = np.frombuffer(f.read(int(T * A * D * es)), dtype=dt).reshape(T, A, D)
            term = np.frombuffer(f.read(int(T * A * es)), dtype=dt).reshape(T, A)
            yield int(epoch), int(step), obs, term


def window_any(mask, k, s):
    """mask (..., H, W) bool -> (..., OH, OW): any True in each k x k window, stride s."""
    H, W = mask.shape[-2:]
    oh, ow = (H - k) // s + 1, (W - k) // s + 1
    c = np.zeros(mask.shape[:-2] + (H + 1, W + 1), dtype=np.int32)
    c[..., 1:, 1:] = mask.astype(np.int32).cumsum(-2).cumsum(-1)
    r0 = np.arange(oh) * s
    q0 = np.arange(ow) * s
    tot = (c[..., r0[:, None] + k, q0[None, :] + k] - c[..., r0[:, None], q0[None, :] + k]
           - c[..., r0[:, None] + k, q0[None, :]] + c[..., r0[:, None], q0[None, :]])
    return tot > 0


def stats(changed, H, W):
    """changed (N, H, W) bool -> dict of fractions (mean and percentiles over frames)."""
    Hp, Wp = pad(H), pad(W)
    m = np.zeros((changed.shape[0], Hp, Wp), dtype=bool)
    m[:, :H, :W] = changed
    a1 = window_any(m, 8, 4)
    a2 = window_any(a1, 4, 2)
    out = {}
    for name, x in (("px", changed), ("c1", a1), ("c2", a2)):
        f = x.reshape(x.shape[0], -1).mean(1)
        out[name + "_mean"] = f.mean()
        for p in (50, 90, 99):
            out[f"{name}_p{p}"] = np.percentile(f, p)
        out[name + "_max"] = f.max()
    return out


def main():
    path, H, W, out_csv = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    # Pass 1: background = per-pixel mode over up to 40k frames spread over all records.
    sample = []
    for _, _, obs, _ in records(path):
        T, A, D = obs.shape
        assert D == H * W, f"obs size {D} != {H}x{W}"
        sample.append(obs[:: max(1, T // 8)].reshape(-1, D)[:4096])
    sample = np.concatenate(sample)[:40000]
    vals = np.unique(sample)
    counts = np.stack([(sample == v).sum(0) for v in vals])
    bg = vals[counts.argmax(0)]
    print(f"background from {len(sample)} frames, {len(vals)} distinct values", file=sys.stderr)
    bgv = bg.astype(np.uint32) << 16 if bg.dtype == np.uint16 else bg.astype(np.uint32)
    np.save(out_csv[:-4] + "_bg.npy", bgv.view(np.float32).reshape(H, W))

    rows = []
    for epoch, step, obs, term in records(path):
        T, A, D = obs.shape
        fr = obs.reshape(T, A, H, W)
        cb = (fr != bg.reshape(H, W)).reshape(-1, H, W)
        diff = fr[1:] != fr[:-1]
        ok = (term[1:] == 0) & (term[:-1] == 0)
        cp = diff[ok]
        for ref, ch in (("bg", cb), ("prev", cp)):
            if len(ch) == 0:
                continue
            r = stats(ch, H, W)
            r.update(epoch=epoch, step=step, ref=ref, frames=len(ch))
            rows.append(r)
    keys = ["epoch", "step", "ref", "frames"] + [k for k in rows[0] if k not in
                                                ("epoch", "step", "ref", "frames")]
    with open(out_csv, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.5f}" if isinstance(r[k], float) else str(r[k])
                             for k in keys) + "\n")
    for ref in ("bg", "prev"):
        rs = [r for r in rows if r["ref"] == ref]
        if not rs:
            continue
        def m(k):
            return np.mean([r[k] for r in rs])
        last = rs[-1]
        print(f"{ref:4s} all epochs: px {m('px_mean'):.4f}  c1 {m('c1_mean'):.4f}  "
              f"c2 {m('c2_mean'):.4f} (c2 p90 {m('c2_p90'):.4f}) | last epoch {last['epoch']}: "
              f"px {last['px_mean']:.4f} c1 {last['c1_mean']:.4f} c2 {last['c2_mean']:.4f}")


if __name__ == "__main__":
    main()
