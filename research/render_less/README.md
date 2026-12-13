# Render Less, Learn Faster? (PufferLib pilot)

Question: can a pixel-based RL policy reach the same evaluation score sooner in
end-to-end wall-clock time if the simulator renders detail only where the
policy needs it? The metric is time to learn (score vs. wall-clock and vs.
environment steps, same hardware, several seeds), not renderer FPS.

Milestone 1 (this directory): a dense pixel baseline on Ocean Breakout, with
parity checks, a profile of the training loop, and custom CUDA kernels for the
encoder and a GPU-resident renderer. There is no gaze policy yet. Claims follow
[PROTOCOL.md](PROTOCOL.md): time to a fixed score on held-out eval episodes.
Earlier numbers in [MILESTONE1.md](MILESTONE1.md) are training-dashboard
crossings and are labelled as such.

- Fork / branch: `SebastianBoehler/PufferLib` @ `render-less/pixel-baseline`
- Upstream pin: PufferAI/PufferLib `5.0` @ `64e45702080a4fd60873ba0fbd0de6f08a16520b`
- Prior work and idea provenance: [CITATIONS.md](CITATIONS.md); literature reviews in [notes/](notes/)

## What changed (and what didn't)

| File | Change |
|---|---|
| `ocean/breakout/breakout.h` | +24 lines, all under `#ifdef BREAKOUT_PIXELS`: `obs_t` becomes `unsigned char`, `OBS_SIZE` comes from the pixel header, a render cache sits at the end of `struct Env`, and `compute_observations` calls the dirty-region renderer. Physics, rewards, actions, frameskip and resets are untouched. |
| `ocean/breakout/breakout_pixels_geom.h` | new: frame size (`BPX_SCALE`, default 6; `-DBPX_SCALE=N` for other resolutions) and gray levels, shared by both renderers |
| `ocean/breakout/breakout_pixels.h` | new: CPU rasterizer (exact area coverage, display draw order) and dirty-region rendering: it re-renders only the windows the ball, paddle and changed bricks touched. `-DBPX_FULL_RENDER` forces full frames (the parity suite checks both give identical frames) |
| `ocean/breakout/breakout.cu` | +150 lines under `#ifdef BREAKOUT_PIXELS`: GPU renderer for the `--cu` env, one block per env, byte-identical to the CPU rasterizer (`tests/gpu_render_check.cu` compares every frame) |
| `ocean/breakout/breakout_pixels.cu` | new: pixel encoder for the native trainer (conv 8×8/4 on the frame zero-padded so every pixel is read → conv 4×4/2 → linear → ReLU; static asserts check coverage). Per-sample shared-memory im2col/col2im, NHWC activations, ReLU fused into loads; cuBLAS GEMMs |
| `src/ocean.cu` | +5 lines: include and select the pixel encoder only when `PUFFER_BREAKOUT && BREAKOUT_PIXELS` |
| `research/render_less/**` | tests (`parity.c`, `encoder_check.cu`: GPU encoder vs a double-precision CPU reference, `gpu_render_check.cu`), scripts, notes, results |

The stock build is unchanged. `tests/run_parity.sh` preprocesses `breakout.h` with
default flags (float and native-bf16 obs paths) and compares it to the pinned
upstream header. The output is identical apart from `__FILE__`/`__LINE__` inside
one `assert()` message. Trainer code is untouched; the GPU env changes only
under `BREAKOUT_PIXELS`.

## The pixel observation

- 96×55 uint8 (at the default `BPX_SCALE` 6), one channel, row-major `[y][x]`: the 576×330 scene box-filtered by 6×6. 5,280 bytes per agent step vs. 236 B (118 bf16) for stock state obs. The GPU env stores it as bf16 (the trainer's `obs_t` there).
- Contents: background, paddle, ball (as a solid square; the display uses a sprite) and live bricks, at the luma of their display colors. No score text, ball count, coordinates or velocities.
- Single frame. Motion comes from the stock MinGRU recurrence (no frame stack).
- One environment step = one policy decision = 3 simulator frames (stock frameskip). `agent_steps` in logs counts these.
- The policy sees only the frame: the encoder's input is the `OBS_SIZE` bytes the rasterizer writes, and the parity suite checks that every byte comes from the renderer.

## Checks (Mac / any CPU, no GPU)

```bash
research/render_less/tests/run_parity.sh            # from repo root; writes results/parity_<os>_<time>/
```

1. Stock unchanged: preprocessed-header comparison against the pinned commit. Any difference fails the suite.
2. Sim parity: a stock build records 64 envs × 20,000 steps of scripted actions (uniform random, sticky random and two ball-tracking controllers) with the full state, rewards and terminals. The pixel build replays only the actions and must match bit for bit.
3. Frames: (a) every byte is written by the renderer, whatever the buffer held before; (b) layout: brick and paddle centre pixels that lie fully inside their rect have exact expected values; (c) initial frames and every terminal → reset; (d) **crop == direct window render**, bit-exact on random windows; (e) independent 96×96-supersampled reference, max error ≤ 3 gray levels.
4. Single-thread microbench: `puf_step` and the obs write alone, stock vs. pixel.

The sim is not bit-reproducible across platforms (Mac clang vs. Linux gcc trace
hashes differ: `882c5efb` vs. `af0b3e96`, from libm/FMA differences). Parity is
checked within one build platform, which is what matters. Every result records
its platform.

## Baseline command

Native training needs CUDA (no Mac). On a CUDA box, from the repo root:

```bash
# stock state-obs reference
./build.sh breakout puffer_stock
./puffer_stock train --base.seed=73 --sweep.downsample=64
# dense pixel baseline (config/breakout.ini hyperparameters). The default 55M
# steps is too short for pixels to reach 800, so give it the protocol horizon.
NVCC_EXTRA="-DBREAKOUT_PIXELS" ./build.sh breakout puffer_pixels
./puffer_pixels train --base.seed=73 --sweep.downsample=64 --train.total_timesteps=200000000
# GPU-resident env and renderer: add --cu to build.sh
```

The protocol runs (checkpoints, held-out evals, matched horizons, 5 seeds) are
`scripts/ttt_job.sh` and `scripts/ttt.py`; see [PROTOCOL.md](PROTOCOL.md).

On Galvani (staged commit, build + parity + training + nsys in one job):

```bash
research/render_less/scripts/submit_galvani.sh smoke                     # A100, bf16
PARTITION=2080-preemptable-galvani,2080-galvani \
  research/render_less/scripts/submit_galvani.sh smoke2080               # RTX 2080 Ti, fp32, smaller batch
```

`scripts/baseline_job.sh` records hardware, compilers and the commit. It builds
both binaries with identical flags, reruns the parity suite on the compute node,
then trains stock and pixels with `async=1` (production) and `async=0` (serial,
non-overlapping breakdown), and captures an nsys timeline of a short pixel run.
On GPUs under 20 GB it uses `--vec.total_agents=2048 --train.minibatch_size=16384`
for both stock and pixel runs.

## Profile: what is measured

PufferLib's built-in timers (`perf/*` in logs) per log interval:

| Timer | Contents |
|---|---|
| `eval_env` | CPU: `puf_step` over all envs (OpenMP); sim **plus** pixel rendering / obs write |
| `eval_copy` | actions D2H + obs/reward/terminal H2D (the pixel obs is 22× larger) |
| `eval_model` | policy inference during rollout (encoder + MinGRU + decoder) |
| `train_model`, `train_misc` | PPO update (forward/backward/optimizer) and the rest of the learner |
| `rollout` | whole rollout wall time |

Render cost is separated from sim cost by (1) the single-thread microbench in the
same job, and (2) differencing `eval_env` between the pixel and stock builds,
which have identical sim code. With `async=1` the learner overlaps the rollout, so
the timers overlap in wall time. The `async=0` runs give an additive breakdown.

## Evaluation

Fixed in [PROTOCOL.md](PROTOCOL.md) (2026-12-13), before any run under it:
eval score ≥ 800 on 256 held-out episodes, matched learning-rate horizons,
5 paired seeds, runs that never reach the target reported. Environment RNG
streams are per env index (trainer default), so they are identical across
policy seeds. Only the ball's launch direction is random.
