# Time-to-target protocol (fixed 2026-12-13, before any run under it)

Applies to every arm comparison from here on: stock state obs vs. pixels, and
the pixel method arms. Earlier numbers in MILESTONE1.md are training-dashboard
crossings and are labelled as such.

**Target.** Mean score >= 800 (Breakout max 864) over 256 held-out episodes,
from `puffer eval <checkpoint>` with 256 eval agents and eval seed = train seed + 1000.

**Time.** Training dashboard uptime at the first checkpoint that reaches the
target. Eval time is excluded. Checkpoint saving is included and is the same
for every arm. Each run's process wall time (startup and graph capture
included) is reported next to it.

**Checkpoints.** Every 20 epochs: 4096 agents x 32 steps x 20 = 2.6M steps.
The job first evaluates every 4th checkpoint and the last one. It then
evaluates, in order, the checkpoints just before the first passing coarse
point. The reported crossing is the first evaluated checkpoint that passes.
It can miss a crossing that is followed by a failing coarse point. That is
noise above the target, not learning.

**Matched schedules.** Learning rate anneals to 0 over `train.total_timesteps`,
so every arm runs at the same horizons (55M and 200M). Results are reported
per horizon and at each arm's best horizon. Other hyperparameters stay at
`config/breakout.ini` unless an arm is defined as changing them.

**Seeds.** 73-77, paired across arms, on one node type per table. Reported:
median and range of time to target, the count that reached it, and the best
and final eval of runs that did not.

**Backend.** The GPU env (`--cu`, `async=0`) for both state and pixel arms, so
the comparison isolates observations and encoder. CPU-env results are a
separate table.

**Claims.** A faster renderer that doesn't shorten time to target is a
rendering result, not a learning result. Generality needs a second task.

Job: `scripts/ttt_job.sh`. Analysis: `scripts/ttt.py RESULTS_DIR`.

## Amendment 1 (2026-12-13, after job 3228258, before the runs it adds)

Two horizons were too coarse: each arm's best horizon decides its result
(scale 12 failed at 55M and won at 200M). Added grid: 40M, 70M, 100M for
stock, scale 8 and scale 12, same seeds, target and eval. An arm's result is
its best horizon by median time to target over all horizons tried, and the
table names the horizon. Choosing the best of several horizons favours every
arm the same way; the per-horizon numbers stay in the results.

## Amendment 2 (2026-12-13, before the runs it adds)

New arm: `patchcuN`, the patch encoder (`-DBPXE_PATCH=8`: learned linear
embedding of non-overlapping 8×8 patches, 16 channels, ReLU, linear, ReLU)
on the same pixels at BPX_SCALE N. Same target, eval, seeds and horizon grid
rules. It must pass the same encoder check against a double-precision
reference before training.

## Amendment 3 (2026-12-13, before the sweeps)

Hyperparameters may be tuned, the same way for every arm compared: PufferLib's
Protein sweep (`scripts/sweep_job.sh`), cost = training uptime, same sweep space
(`config/default.ini` + `config/breakout.ini` `[sweep.*]`, frameskip pinned at
3), 150 trials per arm, train seed 1 (not an evaluation seed), cost cap 10 s
(stock) / 60 s (pixels, ~5x each arm's untuned best). The picked config is the
fastest trial with final training score ≥ 820 (`scripts/sweep_best.py`). It is
then evaluated exactly as above on seeds 73-77 over the horizon grid plus the
picked trial's own horizon. Tuned and untuned results are both reported.

## Amendment 4 (2026-12-13, Pong as the second task, before any Pong run)

Task: Ocean Pong, default `config/pong.ini` (frameskip 8, first to 21 against
the scripted tracker). Score = final point difference (`score_r - score_l`,
-21..21), the same `env/score` the dashboard and `puffer eval` report.

**Target.** Eval score ≥ 16 on 256 held-out episodes (eval agents 256, eval
seed = train seed + 1000), fixed now. 16 is the point difference FlashRL
reports for its pixel Pong agent after about 1 s on an RTX 5090, the result
this task is compared against later.

**Arms.** `pong` (stock 8-float state obs), `pongpx10` (54×64 pixels,
`-DPONG_PIXELS -DPPX_SCALE=10`) and `pongpx16` (34×40). Same CNN encoder as
Breakout; same hidden size, layers and train config as stock Pong. The pixel
frame has no score digits; the state obs includes the scores.

**Backend.** The CPU env for all three arms (upstream Pong has no GPU env), at
the default `async = 1` and `config/pong.ini` threads/agents.

**Checkpoints and horizons.** Every 8 epochs (8 × 1024 agents × 64 steps =
524k steps); coarse eval of every 4th, then refine, as above. Horizons 5M, 10M,
20M, 40M for every arm; an arm's result is its best horizon. Seeds 73-77.

**Gates.** Before training: stock `pong.h` preprocesses identical to the pin,
the pixel build replays the stock sim bit for bit and its frames match a 128×128
supersampled reference within 3 gray levels (`tests/run_pong_parity.sh`), and
the encoder passes its check.

**What counts as agreement with Breakout.** Pixels reach the target on Pong,
and the ordering found on Breakout holds: stock fastest, the smaller frame
faster than the larger. Anything else is reported as disagreement.

## Amendment 5 (2026-12-13, after job 3228506, before the runs it adds)

Frame scale with the swept config: arms `pixelscu8-tuned` (42×72) and
`pixelscu16-tuned` (21×36) train with scale 12's swept config
(`configs/pixelscu12-tuned.args`, copied; not re-swept per scale), and
`pixelscu12-tuned` is rerun alongside them on the same node. Same target,
eval, seeds and horizon grid (35/40/55/70/100M; 200M dropped, as no tuned
arm needed it). Both new arms pass the encoder and GPU render gates first. A
scale that wins here is reported as "with scale 12's config", not as tuned.

## Amendment 6 (2026-12-13, after job 3228562 and the kernel change d633b9ca, before the runs it adds)

Job 3228562 (built before the kernel change) put scale 16 ahead of 12 and 8
at the same steps to target. Next, on the current kernels (vectorized encoder
data movement, renderer without the per-rect division), one job on one node:
`stockcu` (default config), `pixelscu12-tuned`, `pixelscu16-tuned`, and two
smaller frames with the same copied config, `pixelscu20-tuned` (17×29) and
`pixelscu24-tuned` (14×24). Horizons 35.5/40/55/70M, seeds 73-77, same target
and eval. Every pixel arm passes the GPU render (byte-identical to the CPU
rasterizer) and encoder gates first; the CPU rasterizer passes the parity
suite at every scale used (the reference supersampler now uses a sample
count that is a multiple of the scale, and the reset check skips the reset
frame's ball, which the brick band reaches at scale 20).

## Amendment 7 (2026-12-14, GPU Pong env and the checkpoint clock, before the runs it adds)

**GPU Pong.** New arms on our CUDA port of Pong (`ocean/pong/pong.cu`):
`pongcu` (state obs) and `pongpxcu16` (34×40 frames rendered on the GPU),
run in the same job as the CPU-env arms `pong` and `pongpx16` (amendment 4)
for a matched comparison. Same target (eval ≥ 16 on 256 held-out episodes),
seeds 73-77, horizons 5M and 10M (every Pong arm's best horizon so far), and
`config/pong.ini` unchanged. GPU-env arms run with `async = 0`, as the GPU
Breakout arms do; CPU-env arms keep the default `async = 1`. A GPU-env run
with `async = 1` is a separate, labeled experiment.

**Gates.** Before training, the GPU env replays a 64-env × 20,000-step CPU
trace (`tests/pong_gpu_check.cu`, recorded by `tests/pong_parity.c` on the
job's Linux node) and must match it bit for bit at every step: state, RNG,
rewards, terminals, obs (stock: the CPU float obs rounded to bf16; pixels:
every frame equal to the CPU rasterizer's), and the final per-env logs. 129
GPU envs run so the launch has partial blocks. The amendment-4 gates still
apply to the pixel arm.

**Clock.** Time to target is now the trainer's uptime when the first passing
checkpoint was saved (`CUDA_CHECKPOINT step= uptime=`, printed after the save;
training time only, graph capture excluded, as the dashboard's uptime).
Earlier results used the first dashboard row at or past the checkpoint, late
by up to one ~0.6 s interval; they stay as published and are marked "dash".
Checkpoints go to node-local disk. Pong checkpoints every 2 epochs (131k
steps), coarse eval of every 8th checkpoint plus the last, then refine. When
only the last checkpoint passes, the interval before it is refined too.

**Note on "held-out".** The env's RNG is seeded by env index, not by
`base.seed`, so eval episodes differ from training only through policy
sampling (and, on Pong, the serve directions that follow from it). This holds
for every arm alike and is stated here, not changed.

## Amendment 8 (2026-12-14, fused encoder kernels, before the runs it adds)

The pixel encoder's convolutions now run as fused tensor-core kernels
(`bpxe_conv_fwd`, `bpxe_conv_bwd`; same function class, init and checkpoint
layout; fp32 summation order differs from cuBLAS, so training is not
bit-identical to the im2col build). Gates: the encoder check against the
double-precision reference at B = 16 and 17 (tolerance 2e-2, cosine ≥ 0.999),
pixel coverage probes, and bit-identical gradients on a repeated
forward + backward. Profile job 3229403 (same node, scale 16, tuned config):
kernel time 2836 → 2223 ms per 19.9M steps.

**Breakout.** `stockcu` (default config), `pixelscu16-tuned` and
`pixelscu24-tuned` in one job on one node, horizons 35.5M and 55M (every
arm's best horizon in job 3228697 was 35-55M), seeds 73-77, same target (eval
≥ 800 on 256 held-out episodes) and eval. Checkpoint clock (amendment 7),
checkpoints every 5 epochs (655k steps at 4096 × 32), coarse eval of every
8th checkpoint plus the last, then refine.

**Pong.** Both GPU-env arms with the fused encoder, `pongcu` and
`pongpxcu16`, each at three configs: `config/pong.ini` unchanged; replay
ratio 2 (`-r2`); 4096 agents with minibatch 65536 (`-a4k`, same replay
ratio, so the same number of minibatch updates per collected step).
Horizons 5M and 10M, seeds 73-77, target eval ≥ 16, checkpoints every 2
epochs (131k steps at 1024 agents, 524k at 4096). A config counts for an arm
only as that arm's result; stock and pixels are compared at each one's best
config, and every config's row is reported.

## Amendment 9 (2026-12-14, Pong sweeps, before the sweeps)

Job 3229414 left pixel Pong limited by reliability, not speed: its best
config reached eval ≥ 16 in 0.82 s but on 3/5 seeds. Both Pong arms are now
tuned the same way, as Breakout was in amendment 3:

- **Sweep.** Protein (`scripts/sweep_job.sh`) on the GPU env with the fused
  encoder, `pongcu` and `pongpxcu16`, 150 trials each, train seed 1, async 0,
  cost = training uptime. Same sweep space for both: `config/default.ini` +
  `config/pong.ini` `[sweep.*]`, frameskip pinned at 8, and the `vf_coef` range
  widened from [0.1, 4] to [0.1, 5] (job 3229533 stopped before its first trial:
  `puffer sweep` refuses a default outside its range, and pong.ini at the pin
  has vf_coef = 5). Cost cap 10 s for
  pixels (~5× its untuned 2.11 s) and 3 s for stock (~10× its untuned
  0.32 s, raised so the sweep's 5M-step minimum fits at ~5M steps/s).
- **Candidates.** The three fastest trials with final training score ≥ 18
  per arm (`sweep_best.py --min-score 18 --candidates 3`).
- **Screen.** Every candidate trains on seeds 2-4 (outside 73-77) at horizons
  5M and 10M, with the eval and target of amendment 8. The pick is the
  candidate × horizon that reaches on the most seeds, ties broken by median
  time. Selecting on seed 1 alone would favor configs that got lucky once.
  Checkpoints are spaced in steps, not epochs (`CKPT_STEPS=131072`, the
  amendment-8 spacing at pong.ini's 1024 × 64): the candidates' epochs range
  from 16k to 262k steps, and every save is charged to the checkpoint clock,
  so a fixed epoch count would save stock configs ~16× as often. An epoch
  longer than 131k steps checkpoints every epoch; the actual spacing per arm
  is logged and reported.
- **Result.** The pick runs on seeds 73-77 at horizons 5M and 10M, as in
  amendment 8, with the same step spacing. Untuned (job 3229414) and tuned rows are both reported. If an
  arm has no passing trial, that is reported and it keeps its untuned row.

Screen result (job 3229612, seeds 2-4, recorded before the confirmation run):
`pongcu-c3` at 5M (3/3, median 0.17 s) and `pongpxcu16-c3` at 10M (3/3,
median 0.85 s). The sweep's fastest pixel trial (`-c1`) reached on 0/3 seeds at
5M and 2/3 at 10M. The confirmation job also reruns the untuned `pongcu` and
`pongpxcu16` on the same node as a control; the registered untuned row stays
job 3229414's (same checkpoint spacing, 131k steps).

## Amendment 10 (2026-12-14, Breakout sweeps, async, FlashRL; before the runs it adds)

**Breakout, both arms swept the same way.** Amendment 9's method on Breakout:
Protein sweeps of `stockcu` and `pixelscu16` (fused kernels), 150 trials
each, train seed 1, async 0, frameskip pinned at 3, same sweep space
(`config/default.ini` + `config/breakout.ini`). Cost cap ~7× each arm's best
time in job 3229411: 10 s for stock (1.49 s), 17 s for pixels (2.38 s). The
three fastest trials with final training score ≥ 820 per arm are screened on
seeds 2-4 at horizons 35.5M and 55M; the candidate × horizon reaching on the
most seeds wins, ties broken by median time; the pick runs on seeds 73-77 at
both horizons. Target, eval and checkpoint clock as in amendment 8, with
checkpoints every ~655k steps (`CKPT_STEPS=655360`, amendment 8's spacing at
4096 × 32). The amendment-3 picks (`stockcu-tuned`, which did not transfer,
and `pixelscu12-tuned`) are superseded for this comparison, not deleted.

**Async on the GPU path.** `--base.async=1` (Cleanba two-slot: collect epoch
k+1 while training on epoch k, so the policy acting is one update stale) has
not been run with a GPU env. First a profile of the tuned Pong arms and the
Breakout arms at async 0 and 1 (steps/s and kernel overlap). Only an arm
whose steps/s rises gets a time-to-target run with async 1, reported as its
own row next to the async-0 row.

**FlashRL head-to-head.** FlashRL's Pong is a ROM-exact Atari 2600 Pong with
sticky actions (0.25) and a scripted bot, not Ocean Pong, so its time and
ours are not comparable as published. Two steps:
1. FlashRL's own runner (`blog/appendix/run_flashrl.py`, commit e801768e,
   16 seeds, its pixel config and its metric: first epoch whose mean
   training points ≥ 16) on our A100, as published.
2. FlashRL's env compiled into PufferLib unchanged (its header vendored with
   its MIT license), so both trainers run the same game on the same GPU, with
   RAM (state) and pixel (52×40, its `pixel_scale` 4) observations. Each
   trainer is then scored both ways: its training-points crossing (FlashRL's
   metric) and held-out eval ≥ 16 on 256 games (ours). Its gate: our GPU
   build's states, rewards and frames match FlashRL's own CPU build of the
   header on a replayed random trace.

**Breakout screen result (job 3229867, seeds 2-4, recorded before the
confirmation runs).** Every candidate reached 800 on 3/3 seeds at 55M; at
35.5M none did (best 2/3). Medians at 55M: stockcu-c1 1.30 s, c2 1.46 s,
c3 1.07 s; pixelscu16-c1 2.77 s, c2 3.18 s, c3 2.89 s. Picks:
`stockcu-c3` and `pixelscu16-c1`, horizon 55M. They run on seeds 73-77 at
both horizons, async 0, and, because both Breakout arms' steps/s rose with
async 1 in the profile (jobs 3229808/3229809), again with async 1 as their own
rows. These runs use the default W2^T smem stage in the fused backward
(commit 29d7c4cf); its gradients match the screen's kernel bit for bit in the
encoder gate, so only the pixel arm's speed changes.

## Amendment 11 (2026-12-14, Atari Pong tuning for the FlashRL head-to-head, before the sweeps)

Smoke job 3229838: our GPU build of FlashRL's Atari Pong header is
bit-identical to its host build (state, rewards, logs, all RAM and pixel
obs); untuned, `apongcu` reached eval 15.1 at 20M steps and `apongpxcu4` did
not learn. FlashRL's configs are tuned by its author, so both of our arms are
tuned with amendment 9's method before the head-to-head:

- Protein sweeps of `apongcu` (8 RAM features) and `apongpxcu4` (52×40
  frame, fused CNN encoder), 150 trials each, seed 1, async 0, sweep space
  `config/default.ini` + `config/atari_pong.ini` (total_timesteps 1e7-1e8, a
  range that contains FlashRL's 55M and 79M). Cost caps 5 s (RAM) and 20 s
  (pixels).
- Three fastest trials with final training score ≥ 18 per arm, screened on
  seeds 2-4 at horizons 30M and 80M, eval ≥ 16 on 256 held-out games,
  checkpoints every ~1M steps (`CKPT_STEPS=1048576`); pick = most seeds
  reached, ties by median time; the pick runs on seeds 73-77 at both
  horizons.
- Each of our runs is scored both ways: held-out eval ≥ 16 (checkpoint clock)
  and FlashRL's metric (first epoch whose mean training score ≥ 16, epoch
  logging on, `train_metric.py`). FlashRL is scored with its own runner (16
  seeds) and its own metric. The table reports which metric each number uses.

**Results so far under amendments 10-11 (recorded before the Atari Pong
confirmation runs).**
- Breakout confirmation, seeds 73-77, async 0 (job 3229892): `stockcu-c3`
  1.01 s (5/5 at 55M), `pixelscu16-c1` 2.31 s (5/5 at 55M); both 2/5 at
  35.5M. Async 1 (job 3229893): pixels 2.09 s (5/5 at 55M), stock 2/5 at 55M
  (0/5 at 35.5M): the one-update-stale policy costs the stock config its
  reliability, while the pixel config gains 10%. Both rows are reported.
- FlashRL's own runner on our A100 (job 3229895), commit e801768e, pixels,
  16 seeds, its metric: 16 points at 1.24 s / 1.25 s (passes 1 / 2), beats
  the computer at 0.73 s, 150 epochs done at 1.40 s (78.6M steps, ~56M
  steps/s), 10/16 seeds with final points ≥ 16. Deviation: the A100 (sm_80)
  is below FlashRL's native-arch minimum (sm_86); it ran via FlashRL's own
  `FLASHRL_ARCH=sm_80` build knob with its code unchanged.
- Atari Pong screen (job 3229894, seeds 2-4): every candidate 3/3 at both
  horizons. Held-out eval medians: apongcu-c1/c2/c3 1.41/1.20/1.43 s at 30M,
  2.78/1.51/2.17 s at 80M; apongpxcu4-c1/c2/c3 8.42/12.66/8.58 s at 30M,
  8.13/11.36/9.08 s at 80M. Picks (ties on seeds, by median time):
  `apongcu-c2` at 30M and `apongpxcu4-c1` at 80M. FlashRL's metric on the
  same runs: apongcu-c2 1.48 s (30M), apongpxcu4-c1 11.57 s (80M).
- Atari Pong confirmation (job 3229977, seeds 73-77): `apongcu-c2` 1.22 s
  held-out (5/5 at 30M) and 1.60 s on FlashRL's metric; `apongpxcu4-c1`
  9.60 s held-out (5/5 at 80M; 4/5 at 30M) and 11.77 s on FlashRL's metric.
- FlashRL RAM (jobs 3229978, 3229986): `CONFIGS['ram']` with
  run_flashrl.py's loop (`scripts/flashrl_ram.py`, 16 seeds) beats the bot at
  0.11 s but ends at 6.3 points (0/16 reach 13 or 16); FlashRL's own
  `train.py -c ram` on seeds 1-3 agrees (final 6.6 / 12.9 / 3.9). Its
  source's "0.09 s" is therefore a beat-the-bot time, not 16 points.

## Measurement M1 (2026-12-14, before the run): current profile and change sparsity

Not a comparison and no claim. It decides which encoder design is worth building
(explainers/encoders_101.html, section 8).

- **Profile:** nsys kernel summaries for the six tuned arms (`pixelscu16-c1`,
  `pongpxcu16-c3`, `apongpxcu4-c1`, `stockcu-c3`, `pongcu-c3`, `apongcu-c2`) with
  the current fused kernels, 20M steps, seed 73, plus the encoder bench at each arm's
  shapes. Replaces the pre-ldmatrix profile (job 3229808) as the reference split.
- **Change sparsity:** each pixel arm trains once (seed 73, its confirmed horizon:
  55M / 10M / 80M) with `PUF_OBS_DUMP` (opt-in, outside the CUDA graph, async 0;
  this run is not timed). `scripts/obs_sparsity.py` reports, per dumped epoch, the
  fraction of pixels, conv1 windows (8x8/4) and conv2 outputs (4x4/2) that differ
  from (a) the per-pixel mode over the dump (shared background) and (b) the same
  agent's previous frame, skipping transitions next to a terminal.
- **How it will be used:** an exact sparse encoder (design B) can at most save the
  inactive share of conv1 and conv2 work. Design B is worth building on a task only if
  the mean active conv1 fraction vs the background is at most 25% there (the
  interdisciplinary memo's estimate of where batched packing pays, unmeasured).
  Below 50%, it is noted as marginal. Designs G and A do not depend on this number.

*Note added after submitting job 3230547, before any result:* the wave-2 sparse-kernel memo
puts the A100 break-even at ~30-50% active conv1 windows with packed blocks (~15-30% with
per-window gathers). It also shows that the interdisciplinary memo's 78-92% figures are for
sparse weights. The 25% threshold above is unchanged and stays conservative under both
estimates.

**M1 result (job 3230547).** All gates passed; the sparsity runs trained normally (final
training return: Breakout 863, Ocean Pong 21.0, Atari Pong 19.8).

| pixel arm | encoder share of kernel time | conv1 active vs background (mean, p90) | conv2 active vs background | conv1 active vs previous frame |
|---|---:|---:|---:|---:|
| `pixelscu16-c1` Breakout | 36.4% | 47.8%, 52% | 84% | 17.5% |
| `pongpxcu16-c3` Ocean Pong | 41.4% | 13.1%, 15% | 57% | 16.7% |
| `apongpxcu4-c1` Atari Pong | 26.8% | 17.0%, 21% | 58% | 12.7% |

Kernel ms per 20M steps, pixel arm vs its state twin: Breakout 1824 vs 518 (encoder convs
664, render 241, matmuls +268); Ocean Pong 6666 vs 2411 (encoder 2761, matmuls +753, MinGRU
+449); Atari Pong 8873 vs 1449 (encoder 2376, env incl. dense render +2180, matmuls +1944).
Matmuls include the pixel encoder's projection, and they reflect the arms' different tuned batch
and update settings.

By the pre-registered rule, design B qualifies on Ocean Pong and Atari Pong (conv1 <= 25%)
and not on Breakout (48%: broken bricks make frames drift from the shared background). The
profile caps what B can buy, though. Even a free conv stack leaves pixels 2.2x (Breakout),
1.6x (Ocean Pong) and 4.5x (Atari) behind state in kernel time. Here is a rough estimate
(analytical, not measured): conv2 stays ~57% active, and SIGE suggests a fixed overhead of
~30% of dense. With those, exact sparsity would cut encoder time by ~40%, which is ~1.1-1.2x
end to end.

## Amendment 12 (2026-12-14, before the runs): design G, background-subtracted input

- **Change:** `-DBPXE_BG_SUB`. The fused encoder (all three input paths) and the CPU
  reference see `(frame - bg) / 255`. `bg` is the per-pixel mode of training frames from M1
  (`ocean/breakout/bpxe_bg_breakout.h`, `ocean/pong/bpxe_bg_pong.h`). Ocean Pong's mode is a
  flat 19 (pure centering). Breakout's is a partly broken brick layout. Padding and samples past
  the batch stay 0. Without the flag the encoder is unchanged bit for bit.
- **Arms:** `pongpxcu16bg-c3` and `pixelscu16bg-c1` use the raw arms' tuned configs, unchanged
  (no tuning for G, so any tuning advantage is the raw arm's). Raw arms run in the same job.
- **Runs:** as the confirmations. Ocean Pong: horizons 5M and 10M, eval >= 16,
  `CKPT_STEPS=131072`. Breakout: horizons 35.5M and 55M, eval >= 800, `CKPT_STEPS=655360`.
  Seeds 73-77, 256 eval episodes, `EVAL_STRIDE=8`, async 0.
- **Gates:** the encoder check passes for the G builds. The raw arms' seed-73 evals are
  byte-identical to jobs 3229665 / 3229892, which shows the shared code path is unchanged.
- **Reported:** per arm, seeds reached, median time and median steps to target (checkpoint clock,
  misses infinite).
- **Decision rule:** G "helps" on a task if it reaches on at least as many seeds and its median
  steps are lower. It counts as "neutral" if seeds reached are equal and median steps are within
  ±10%. Anything else is "hurts". G becomes the input for design B only on tasks where it is
  neutral or helps. One task does not establish generality.

## Amendment 13 (2026-12-14, before the run): Atari Pong box-cell rendering

- **Change:** the Atari port redraws only the FlashRL header's box cells (ball, paddles, scores)
  each step, after restoring the previous boxes to the static background
  (`DENSE_PIXELS 0`). Reset still draws the full frame. The gate now also requires the kept
  frames to equal a dense GPU render bit for bit (all 129 envs, every checked step).
- **Arms:** `apongpxcu4-c1` (new render) and `apongpxcu4dense-c1` (old render,
  `-DAPONG_DENSE_RENDER`), same config, same job. Horizons 30M and 80M, eval >= 16,
  `CKPT_STEPS=1048576`, seeds 73-77.
- **Expected:** identical evals for both arms and vs job 3229977, since the observations are
  bit-identical. Only time changes. The faster arm's time becomes the Atari pixel number. Both
  are reported.

**Amendment 13 result (job 3230561, commit 8fae5fd4; first attempt 3230559 did not build:
`USE_PATCHES` undefined, no training ran).** Gates: `gpu boxes==dense: 0/1019616000 values
differ` and gpu==host PASS for both arms. Evals: all 10 runs byte-identical between the arms
and to job 3229977, as expected. Steps to 16 are unchanged (median 19.9M at 80M, 13.6M at 30M).
Time to 16 (checkpoint clock, misses infinite), same job and node:

| arm | 30M: reached, median time | 80M: reached, median time | env bench, 1024 / 4096 envs |
|---|---|---|---|
| `apongpxcu4dense-c1` (old render) | 4/5, 7.02 s | 5/5, 10.11 s | 152.4 / 70.4 ns per env-step |
| `apongpxcu4-c1` (box cells) | 4/5, 5.53 s | 5/5, **8.11 s** | 32.0 / 21.3 ns per env-step |

Box rendering is 3.3-4.8x faster per env step and cuts median time to 16 by 20% at 80M.
Per the amendment, 8.11 s becomes the Atari pixel number. The dense arm took 10.11 s here
against 9.60 s in job 3229977 (different node, identical evals), so only same-job ratios
are compared.

**Amendment 12, first run (jobs 3230558 Breakout, 3230560 Pong; commits d5d4a463 / 8fae5fd4;
the first Pong attempt 3230557 stopped in the parity gate on a script bug, no training ran).**
- Ocean Pong passed every gate, and the raw arm's seed-73 evals are byte-identical to job 3229665.
- Breakout **failed the identity gate**: the raw arm's seed-73 evals differ from job 3229892 from
  the first checkpoint on. Single-seed bisection on the same A100 model (jobs 3230566-3230572):
  4260de52, 935795b6 and e1cf22e3 reproduce 3229892 exactly; d5d4a463 reproduces 3230558
  exactly, built alone or next to the G arm, on two nodes. So training is deterministic, and the
  G commit changed the raw Breakout build. The only change on that path is
  `breakout_pixels.cu`, where the raw build gained masked selects (`i < n ? x : 0`) whose
  masked inputs are already 0. Values are equal by inspection, so the likely cause is codegen
  (e.g. FMA contraction), unconfirmed. The raw build also ran 7% slower (10.7M vs 11.5M
  steps/s, same node).
- G also cost throughput: 7.5M vs 10.7M steps/s on Breakout and 1.9M vs 3.0M on Pong, from
  reading the background from `__constant__` memory with 32 distinct addresses per warp.
- First-run numbers, reported but superseded by the rerun below:

  | task | horizon | raw: reached, median steps of hits | G: reached, median steps of hits |
  |---|---|---|---|
  | Breakout | 35.5M | 3/5, 27.5M | 5/5, 26.9M |
  | Breakout | 55M | 5/5, 26.2M | 5/5, 23.6M |
  | Ocean Pong | 5M | 5/5, 2.4M | 5/5, 2.1M |
  | Ocean Pong | 10M | 5/5, 2.4M | 5/5, 2.4M |

**Amendment 12a (before the rerun).** The raw build gets exactly the pre-G expressions back
(masks only under `-DBPXE_BG_SUB`), and the background moves from `__constant__` to global
memory read via `__ldg` (same values). Both tasks rerun with the amendment 12 arms, configs,
horizons, seeds, gates and decision rule, unchanged. The rerun decides. If Breakout's raw arm
again differs from 3229892, the run is void and reported as such.

**Amendment 12a result (jobs 3230578 Breakout on cn227, 3230579 Pong on cn222; commit c134846f).**
Gates: encoder checks pass for the G builds, and both raw arms' seed-73 evals are
byte-identical to jobs 3229892 / 3229665. The Breakout identity gate passes again, so the
restored raw source was the fix. Checkpoint clock, misses infinite:

| task | horizon | raw: reached, median steps of hits, median time | G: reached, median steps of hits, median time | verdict |
|---|---|---|---|---|
| Breakout | 35.5M | 2/5, 26.5M, inf | 4/5, 22.3M, 2.19 s | helps |
| Breakout | 55M | 5/5, 26.9M, 2.38 s | 5/5, 22.9M (-15%), 2.16 s (-9%) | helps |
| Ocean Pong | 5M | 5/5, 2.4M, 0.89 s | 5/5, 2.1M (-12.5%), 0.78 s | helps |
| Ocean Pong | 10M | 5/5, 2.4M, 0.80 s | 5/5, 2.1M (-12.5%), 0.77 s | helps |

Throughput, raw vs G: Breakout 11.4M vs 10.7M steps/s (-6%), Pong 3.1M vs 2.8M (-10%; the
`__constant__` build lost 30-37%). Fewer steps outweigh the slower steps on both tasks.
By the amendment 12 rule G "helps" on both tasks, so it becomes the input for design B on both.
Caveats: 5 seeds, and per-seed ranges overlap (Breakout 55M: raw 23.6-32.1M, G 21.6-32.8M;
Pong 10M: raw 2.1-2.6M, G 1.6-2.9M). Pong's step resolution is one checkpoint (131k), so
2.1M vs 2.4M is about two checkpoints. The G arm's numbers changed between the `__constant__`
and `__ldg` builds (codegen), which shows how sensitive individual seeds are. The effect is
consistent in direction on both tasks, but it is not yet a significance claim.

## Amendment 14 (2026-12-14, before the runs): pixel builds with the state arms' configs

- **Question:** how much of the pixel-state gap comes from the tuned configs rather than the
  pixels? M1 put the matmuls (policy width, projection, minibatch work) at 27-35% of pixel kernel
  time. The tuned pixel configs are 2-4x wider (hidden 64/128 vs 32) and differ in horizon,
  agents and minibatch.
- **Arms:** `pixelscu16-sc`, `pongpxcu16-sc`, `apongpxcu4-sc`. These are the current pixel builds
  (Atari with box rendering, raw input) run with `stockcu-c3`, `pongcu-c3` and `apongcu-c2`'s
  args, copied unchanged (no tuning). Each job also runs the task's tuned state arm and tuned
  pixel arm (and G on Breakout and Pong), so every ratio is same-job.
- **Runs:** horizons, targets, checkpoint steps and seeds 73-77 as in the confirmations
  (Breakout 35.5M/55M, eval >= 800, 655360; Ocean Pong 5M/10M, >= 16, 131072; Atari Pong
  30M/80M, >= 16, 1048576). `EVAL_STRIDE=8`, async 0. Evals per amendment 15.
- **Reported:** per arm, seeds reached, median time (misses infinite), median steps, steps/s,
  and the pixel/state time ratio for both pixel configs.
- **Decision rule:** the state config "helps" a pixel build on a task if it reaches the target
  on at least as many seeds and its median time is lower than the tuned pixel arm's. Otherwise
  it "does not help". Either way the result is reported. One task does not establish generality.

## Amendment 15 (2026-12-14, before the runs): disjoint env streams for evals

- **Change:** the GPU envs (`breakout.cu`, `pong.cu`, `atari_pong.cu`) read an optional
  `PUF_ENV_SEED`. When it is set and nonzero, env i's RNG starts from a hash of (seed, i)
  (`ocean/env_seed.h`) instead of i. `ttt_job.sh` with `EVAL_DISJOINT=1` sets it to the eval
  seed (train seed + 1000) for every eval. Training never sets it, so training is unchanged.
  This resolves the "Note on held-out" above: evals no longer replay the training envs' streams.
- **Gates:** each job's first seed (73) is also scored the old way (`evals_legacy/`). Those
  files must be byte-identical to the latest earlier job for the same arm (3230578, 3230579,
  3230561, 3229892, 3229665, 3229977). That shows training and the old eval path are unchanged.
  The refactored eval search was checked locally against the old loop on 300 random
  sequences (identical).
- **Reported:** from now on, numbers use the disjoint evals. Training is deterministic, so
  for every seed the earlier jobs' evals are the same checkpoints scored on the old streams.
  The shift per arm (disjoint vs legacy median) is reported, and earlier conclusions are
  rechecked against it.

## Amendment 16 (2026-12-14, before any B run): design B, exact row-sparse convs

- **Change:** `-DBPXE_SPARSE` (arms `pongpxcu16bgsp-c3`, `pixelscu16bgsp-c1`; it requires G
  input to be useful). The encoder has no conv biases, so with G a conv1 window whose input
  equals the background has mm1 = 0 exactly. The forward kernel marks nonzero stride cells
  while staging the frame, runs conv1's MMA only on windows over a marked cell (outputs
  bit-identical to the dense G kernel, since each row is its own MMA row) and writes zeros
  elsewhere. conv2 stays dense: 12 rows per sample is one MMA group anyway. The backward kernel
  compacts, per tile, the g2 rows with any nonzero (ReLU-masked) and the conv1 rows with
  relu(mm1) != 0. Then dW2, gc and col2im run only over those, and so does dW1. Skipped rows are
  exactly zero, so g1 is bit-identical to dense. Only the fp32 order of the weight-gradient sums
  changes. The dense source is unchanged token for token (macros differ by `+ 0`).
- **Gates:** `encoder_check` passes for the sparse builds on dense random inputs and on
  background+sprite inputs (B = 16, 17, 16, 33), including bit-identical repeated gradients. The
  dense G and raw builds still pass. In training jobs, the raw arms' legacy evals must be
  byte-identical to earlier jobs.
- **Go/no-go (kernel bench on real M1 frames, `KB_REAL=1`):** B goes to time-to-target runs
  on a task only if its fwd+bwd ns/sample at the tuned minibatch is at least 1.25x faster than
  the dense G build's on the same frames. Otherwise B stops there and is reported as a miss.
- **Then (if go):** same protocol as amendment 12 (5 seeds, tuned G config, same horizons,
  amendment 15 evals), with arms G and G+B in one job. Decision: B "helps" if it reaches the
  target on at least as many seeds as G and its median time is lower.

**Amendment 16 result (job 3230624, commit 46f972d8): B is a no-go on both tasks.**
`encoder_check` passes for every build: dense G, sparse G and raw; dense and sparse inputs
(12.6-14.8% of windows active); B = 16/17/16/33; repeated gradients bit-identical.
Kernel bench, fwd+bwd ns/sample at the tuned minibatch on real M1 frames (median of 3 reps):

| task (windows active) | raw dense | G dense | G + B sparse | B vs G dense |
|---|---:|---:|---:|---:|
| Ocean Pong, B=16384 (12.9%) | 39.8 | 42.5 | 38.9 | 1.09x (gate 1.25x) |
| Breakout, B=32768 (47.1%) | - | 23.4 (21.1-31.5, noisy) | 26.9 | 0.87x |

Per the gate, B gets no training runs. The phase split of the sparse backward on real Pong
frames (block 0 clocks) explains it: staging plus compaction 54%, dW2+gc 19%, col2im 18%,
dW1 9%, 6.0e7 clocks in total. The dense raw backward was 4.7e7, with staging at 16%.
The row-skipping does shrink the compute phases, but two overheads cancel the gain:
G's per-pixel background subtraction inside the encoder (dense G is already slower than raw),
and Pong's 2-sample backward tile, which pays three block barriers per tile for the
compaction. A tile-size diagnostic follows (job 3230640; not a gate, the miss stands).

**Amendments 14 and 15 result (jobs 3230598 Breakout, 3230597 Pong, 3230596 Atari; commit
d78dd852; the first submission 3230587/3230588 did not build, `ocean/env_seed.h` unstaged).**
Gates: every arm passes its checks (Atari boxes == dense, 0/1.02e9 differ). Every legacy eval
(seed 73, old streams) is byte-identical to its earlier job: stockcu-c3, pongcu-c3 and
apongcu-c2 vs 3229892/3229665/3229977; the pixel and G arms vs 3230578/3230579/3230561.

*Amendment 15 (disjoint eval streams).* Identical checkpoints scored on the old and new
streams: every arm reaches the target on the same seeds, and the median steps to target are
identical everywhere except `apongcu-c2` at 80M (21.0M vs 16.8M: one or two seeds cross one
checkpoint later). Mean final evals move by at most 0.5%. Reusing the training envs' streams
did not inflate any result, and every earlier conclusion stands. All numbers below use the
disjoint streams.

*Amendment 14 (pixel builds with the state configs).* Median time, misses infinite, same job:

| task | state arm | pixel, tuned config | pixel, state config | verdict |
|---|---|---|---|---|
| Breakout 55M | 1.01 s (5/5), 39.2M steps/s | 2.32 s (5/5), 11.6M | 0/5 (best evals 430-602), 13.6M | does not help |
| Ocean Pong 10M | 0.23 s (5/5), 9.0M | 0.77 s (5/5), 3.1M | 1.74 s (5/5, 5.4M steps), 3.2M | does not help |
| Atari Pong 80M | 1.56 s (5/5), - | 7.73 s (5/5) | 15.09 s (3/5, 59.8M steps) | does not help |

The state configs make the pixel builds learn worse, and they barely raise throughput
(+17% Breakout, +3% Pong), even though they shrink the policy 2-4x. The pixel-state gap is
not the tuned configs' width or minibatch work. It sits in the encoder and obs pipeline,
which is where the remaining work goes. Same-job pixel/state ratios with the tuned configs:
Breakout 2.3x, Pong 3.3x, Atari 5.0x (G: Breakout 2.2x, Pong 3.3x).

*Tile-size diagnostic for B (job 3230640, not a gate).* Larger backward tiles do not rescue B.
At 110 KB of smem, sparse G runs at 40.9 ns vs dense G 46.8 (1.14x); at 160 KB, 49.7. Dense
G's backward is 6.9e7 clocks (staging 36%) vs raw 4.7e7 (staging 16%). Most of B's saving is
eaten by G's subtraction inside the encoder, so the next candidate is subtracting the
background in the renderer.

## Amendment 17 (2026-12-14, before the runs): background subtraction in the renderer

- **Change:** `-DRENDER_BG_SUB` (arm suffix `rg`). The GPU renderers write `frame - bg`
  instead of `frame`, and the encoder is the raw build (`obs / 255`). Breakout and Ocean Pong
  subtract design G's tables (`bpxe_bg_breakout.h`, `bpxe_bg_pong.h`). Frames and tables are
  integers in 0..255, so `frame - bg` is exact in bf16, and the raw encoder's input equals G's
  `(frame - bg) / 255` bit for bit. Atari Pong subtracts its exact static background
  (`d_apong_bg` as float), computed in float and rounded to bf16 once. Cells outside the box
  cells are exactly 0 there. Without the flag every renderer write is the old expression,
  token for token. The flag cannot be combined with `-DBPXE_BG_SUB` (compile error).
- **Why:** dense G spends 36% of its backward staging the frames (raw: 16%; job 3230640),
  and it loses 6-10% steps/s against raw (amendment 12a). The renderer already touches every
  pixel, so the subtraction should cost nothing there.
- **Arms and runs (one job per task, amendment 12 horizons, seeds 73-77, 256 eval episodes,
  `EVAL_STRIDE=8`, async 0, `EVAL_DISJOINT=1`):**
  - Breakout: `pixelscu16-c1`, `pixelscu16bg-c1`, `pixelscu16rg-c1`.
  - Ocean Pong: `pongpxcu16-c3`, `pongpxcu16bg-c3`, `pongpxcu16rg-c3`.
  - Atari Pong: `apongpxcu4-c1`, `apongpxcu4rg-c1` (`rg` arms use the raw arms' configs,
    unchanged; amendment 13/14 horizons 30M and 80M, `CKPT_STEPS=1048576`).
- **Gates:**
  - Render checks with the flag compare `env frame + bg` to the CPU rasterizer
    (Breakout: byte-identical; Pong: frame hashes) or the host build (Atari: the amendment 13
    tolerance, and box cells == dense GPU render bit for bit). `encoder_check` passes on dense
    and on sprite-on-zero inputs of either sign.
  - Every legacy eval (seed 73, old streams) of the raw and G arms is byte-identical to jobs
    3230598 / 3230597 / 3230596.
  - **Identity:** every `rg` eval file on Breakout and Ocean Pong (all seeds and horizons,
    disjoint and legacy) is byte-identical to the G arm's in the same job. If any differs, the
    run is void and reported as such.
- **Reported:** steps/s and median time to target per arm (checkpoint clock, misses infinite),
  and the same-job pixel/state ratios using amendment 14's state numbers.
- **Decision:** on Breakout and Ocean Pong the learning is G's by construction, so `rg`
  replaces G as the G input if it has at least G's steps/s. On Atari, `rg` is a new input,
  decided against `apongpxcu4-c1` by the amendment 12 rule ("helps", "neutral" or "hurts").
  This is the third task for G, and it uses an exact background rather than a measured mode.

**Amendment 17b (before the run): design B again, on renderer-subtracted frames.** Kernel
bench with `KB_REAL=1`. The M1 dumps hold raw frames, so for `rg` builds the bench subtracts
the same table on the host before the run. Builds: `pongpxcu16rg-c3` (= the raw encoder),
`pongpxcu16rgsp-c3`, `pixelscu16rg-c1`, `pixelscu16rgsp-c1`, and the dense G builds for
reference, plus phase splits for the Pong `rg` and `rgsp` builds. Go/no-go as in amendment 16:
B gets time-to-target runs on a task only if the `rgsp` build's fwd+bwd ns/sample at the tuned
minibatch is at least 1.25x faster than the `rg` build's on the same frames. The gate is
against `rg` (the new dense baseline), not against dense G.

**Amendment 17 result, Breakout and Ocean Pong (jobs 3230666 / 3230667, commit 38b92b57).**
Gates: render checks pass with the flag (Breakout `gpu==cpu render: 0/1536512 frames differ`
after adding the background back; Pong 0/1280064 frames differ, 0 non-integer values).
Encoder checks pass. All legacy evals of the raw and G arms are byte-identical to jobs
3230598 / 3230597. **Identity holds:** every `rg` eval file is byte-identical to the G arm's
(10/10 disjoint plus 2/2 legacy per task). So the learning is exactly G's, and only time
changes. Checkpoint clock, misses infinite, same job:

| task | horizon | raw | G (in encoder) | rg (in renderer) |
|---|---|---|---|---|
| Breakout | 35.5M | 2/5, inf | 4/5, 2.13 s | 4/5, **1.95 s** |
| Breakout | 55M | 5/5, 2.32 s, 11.6M steps/s | 5/5, 2.14 s, 10.8M | 5/5, **1.95 s**, 11.8M |
| Ocean Pong | 5M | 5/5, 0.85 s | 5/5, 0.77 s | 5/5, **0.76 s** |
| Ocean Pong | 10M | 5/5, 0.76 s, 3.1M steps/s | 5/5, 0.76 s, 2.8M | 5/5, **0.68 s**, 3.1M |

`rg` runs at raw throughput with G's learning: -16% time to target vs raw on Breakout and
-11% on Pong (10M). Per the decision rule, `rg` replaces G as the input on both tasks.

**Amendment 17b result (job 3230669): B is still a no-go.** Real frames minus the background,
fwd+bwd ns/sample at the tuned minibatch (median of 3): Pong `rg` 33.8 vs `rgsp` 30.3
(1.12x); Breakout `rg` 22.6 vs `rgsp` 22.1 (1.02x). The gate was 1.25x. Phase split on Pong:
the dense `rg` backward is 3.46e7 clocks (dense G 6.9e7): staging 21%, dW2+gc 26%,
col2im 22%, dW1 32%. Sparse cuts dW1 to 11%, but compaction raises staging to 43% and the
total to 4.7e7 clocks. B stops here.

## Amendment 18 (2026-12-14, before the runs): a fixed first conv layer (last test of the pilot)

- **Question (from the user):** conv1 does generic feature extraction. Can it be a fixed,
  deterministic transform instead of a learned layer? A fixed layer has no backward pass, so
  on Pong 54% of the fused conv backward (col2im + dW1), plus the frame staging, goes away.
- **Change:** `-DBPXE_FREEZE_C1`. The fused backward computes only dW2 (no frame load or
  staging, gc, col2im or dW1) and writes dW1 = 0. Muon has no weight decay and a zero
  momentum buffer, so conv1 stays exactly at its initial value. `-DBPXE_C1_DCT` also sets
  conv1 to a fixed bank: the 8 lowest-frequency 8x8 DCT-II basis functions in zigzag order,
  each as a +/- pair (16 channels, so the ReLU keeps both signs), scaled to the mean norm of
  a Kaiming-uniform filter. It runs after the random inits, so conv2 and the projection get the
  same initial weights in all arms. Forward is unchanged: conv1 still runs in the encoder.
  Moving it into the renderer is not tested. Its ceiling is the conv1 forward time.
- **Arms (renderer-subtracted input, raw arms' tuned configs unchanged):** `pixelscu16rg-c1`,
  `pixelscu16rgfz-c1` (frozen random), `pixelscu16rgfd-c1` (fixed DCT), and the same three
  `pongpxcu16*-c3` arms. Horizons, seeds 73-77, targets, `CKPT_STEPS`, eval settings and
  `EVAL_DISJOINT=1` as in amendment 17.
- **Gates:** `encoder_check` passes for the frozen builds (dW1 exactly 0, everything else
  against the CPU reference, repeated gradients bit-identical). The `rg` arms' evals are
  byte-identical to jobs 3230666 / 3230667, since the dense source is unchanged token for token.
- **Also reported:** a kernel bench of the frozen builds against `rg` on real frames (not a gate).
- **Decision, per frozen arm and task:** "helps" if it reaches the target on at least as many
  seeds as `rg` at both horizons and its median time (misses infinite) at the longer horizon is
  lower. Anything else is "hurts". A general claim needs both tasks to agree. Whatever the
  outcome, this is the pilot's last experiment, so it is reported and the pilot is written up.

**Amendment 17 result, Atari Pong (job 3230668, commit 38b92b57).** Gates: gpu==host obs
0/505856000 values differ (max |d| 0) and boxes == dense 0/1019616000 for both arms. The raw
arm's legacy evals are byte-identical to job 3230596. Same job, misses infinite:

| arm | 30M: reached, median time, median steps | 80M: reached, median time, median steps |
|---|---|---|
| `apongpxcu4-c1` (raw) | 4/5, 5.38 s, 13.6M | 5/5, 7.74 s, 19.9M |
| `apongpxcu4rg-c1` (renderer-subtracted) | 5/5, **3.90 s**, 9.4M | 5/5, **3.67 s**, 9.4M |

Both arms run at 2.6M steps/s, so the whole gain is learning: about half the steps. By the
amendment 12 rule, background subtraction **helps** on Atari too, the third task (here with
an exact static background). The per-seed range is wide (80M: 2.04-10.22 s).

**Amendment 18 result (jobs 3230688 Breakout, 3230689 Pong, 3230691 kernel bench; commit
70f9a0f7).** Gates: `encoder_check` passes for all four frozen builds (`0/1024 dW1 entries
nonzero` on every check). The `rg` arms' evals are byte-identical to jobs 3230666 / 3230667
(12/12 per task). Same job, misses infinite:

| task | horizon | `rg` (learned conv1) | `rgfz` (frozen random) | `rgfd` (fixed DCT) |
|---|---|---|---|---|
| Breakout | 35.5M | 4/5, 1.94 s | 0/5 | 0/5 |
| Breakout | 55M | 5/5, 1.95 s, 11.8M steps/s | 0/5 (best evals 652-745), 13.4M | 0/5 (best evals 624-762), 13.4M |
| Ocean Pong | 5M | 5/5, 0.68 s | 5/5, 0.65 s | 5/5, 0.64 s |
| Ocean Pong | 10M | 5/5, 0.68 s, 2.1M steps, 3.1M steps/s | 5/5, 0.65 s, 2.4M steps, 3.7M | 5/5, **0.57 s**, 2.1M steps, 3.7M |

Kernel: the frozen backward takes 7.6e6 clocks on real Pong frames, against 3.46e7 for `rg`
(4.6x fewer). Training throughput rises 14% (Breakout) and 19% (Pong). The fwd+bwd bench
timings were noisy on this node (rg Pong 33.7-48.4 ns/sample), so the clock counts are the
reliable number.
Verdicts: both frozen arms **hurt** on Breakout (no seed reaches 800 by 55M) and **help** on
Ocean Pong (fixed DCT -16%, frozen random -4%, at 5/5 seeds). The tasks disagree, so there is
no general claim. A fixed first layer is enough for Pong's three moving rectangles. It is not
enough for Breakout's brick wall, where the learned conv1 matters. This was the pilot's last
experiment.
