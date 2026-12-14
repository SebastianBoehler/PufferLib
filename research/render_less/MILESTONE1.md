# Milestone 1: dense pixel baseline, run log and profile

Status (2026-12-14): every arm is now tuned the same way (amendments 9-11:
150-trial Protein sweep per arm, 3 candidates screened on seeds 2-4, pick
confirmed on seeds 73-77). Pixels lose on all three tasks, by 2.3× to 7.9×
in wall-clock time. In steps they are close to or better than state obs, so
the gap is throughput.

## Final numbers (jobs 3230666-3230668, 3230688-3230689; amendments 17-18, end of the pilot)

The background is now removed in the renderer (`frame - bg`, exact), not in the encoder, so
pixel arms learn like G and run at raw speed. Median time to target, misses infinite, 5 seeds,
disjoint eval streams. The state column comes from amendment 14's jobs (same node type, other
jobs), so the ratios are approximate:

| task | state | pixels, raw | pixels, bg removed in renderer | ratio to state |
|---|---|---|---|---|
| Breakout 55M | 1.01 s | 2.32 s | **1.95 s** (-16%) | 1.9x (was 2.3x) |
| Ocean Pong 10M | 0.23 s | 0.76 s | **0.68 s** (-11%) | 3.0x (was 3.3x) |
| Atari Pong 80M | 1.56 s | 7.74 s | **3.67 s** (-53%, half the steps) | 2.4x (was 5.0x) |

Last test: a fixed first conv layer (no learning, so 4.6x fewer backward clocks and +14-19%
steps/s). It hurts on Breakout (0/5 seeds reach 800) and helps on Pong (fixed DCT bank
0.57 s, -16%). The tasks disagree, so there is no general claim.

What did not work: state configs on pixel builds (amendment 14), and exact row-sparse convs
(B, amendments 16/17b: at most 1.12x, gate 1.25x).

## Current numbers, disjoint eval streams (jobs 3230596-3230598; amendments 14-16)

Evals now give the envs their own RNG streams (amendment 15). On identical checkpoints this
changes no seed count and no median step count (except Atari RAM at 80M), so the results
below continue the earlier ones. Same job per task, median time, misses infinite:

| task | state | pixels (tuned) | pixels + G | pixels, state config |
|---|---|---|---|---|
| Breakout 55M | 1.01 s | 2.32 s (2.3x) | **2.20 s (2.2x)** | 0/5 |
| Ocean Pong 10M | 0.23 s | 0.77 s (3.3x) | 0.77 s (3.3x, 2.1M vs 2.4M steps) | 1.74 s |
| Atari Pong 80M | 1.56 s (1.21 s at 30M) | **7.73 s** (box render) | - | 3/5, 15.1 s |

What did not work, and why it matters:
- **State configs on pixel builds (amendment 14):** they learn worse, and throughput rises only
  +3% to +17%. The gap is not the policy's width; it sits in the encoder and obs pipeline.
- **B, exact row-sparse convs (amendment 16):** correct (bit-identical forward, every check
  passes) but only 1.09x on Pong and 0.87x on Breakout against dense G, under the 1.25x gate.
  G's per-pixel subtraction inside the encoder costs about as much as the skipped rows save.
  Next candidate: subtract the background in the renderer.

## Since the tuned baseline (jobs 3230561, 3230578, 3230579; amendments 12a, 13)

Two changes, each compared with its control in the same job (same node):

| task | change | control → change, median time | steps | steps/s |
|---|---|---|---|---|
| Atari Pong (80M) | box-cell render (obs bit-identical) | 10.11 s → **8.11 s** (-20%) | 19.9M, identical evals | env step 3.3-4.8x faster |
| Breakout (55M) | G: frame minus fixed background | 2.38 s → **2.16 s** (-9%) | 26.9M → 22.9M | 11.4M → 10.7M |
| Ocean Pong (10M) | G | 0.80 s → **0.77 s** (-4%) | 2.4M → 2.1M | 3.1M → 2.8M |

G also reaches the Breakout target on 4/5 seeds at 35.5M (raw 2/5). Five seeds, with
overlapping per-seed ranges: the direction agrees on both tasks, but this is not yet a
significance claim (PROTOCOL.md amendment 12a). Against the state arms, from other jobs
and nodes, so approximate: Breakout pixels 2.16 s vs state 1.01 s (2.1x, was 2.3x), Atari
pixels 8.11 s vs RAM 1.22 s (6.6x, was 7.9x).

## Both arms tuned (jobs 3229665, 3229892/3, 3229977; amendments 9-11)

Checkpoint clock, median over seeds 73-77, misses infinite. Each arm passed
its gates first (encoder check, bit-identical gradients, GPU env bit-exact
against the CPU env or FlashRL's host build).

| task (target) | arm | horizon | reached | **median time** | median steps | steps/s |
|---|---|---:|---:|---:|---:|---:|
| Ocean Pong (eval ≥ 16) | `pongcu-c3` state | 10M | 5/5 | **0.22 s** | 2.0M | 9.0M |
| | `pongpxcu16-c3` pixels | 10M | 5/5 | **0.95 s** | 2.4M | 2.5M |
| Breakout (eval ≥ 800) | `stockcu-c3` state | 55M | 5/5 | **1.01 s** | 40.0M | 39.3M |
| | `pixelscu16-c1` pixels | 55M | 5/5 | **2.31 s** | 26.9M | 11.6M |
| Atari Pong (eval ≥ 16, 256 games) | `apongcu-c2` RAM | 30M | 5/5 | **1.22 s** | 16.8M | 13.9M |
| | `apongpxcu4-c1` pixels 52×40 | 80M | 5/5 | **9.60 s** | 19.9M | 2.1M |

At the shorter horizon: Breakout both arms 2/5 at 35.5M; Atari pixels 4/5 at
30M (6.80 s median of hits).

**Async 1** (Cleanba two-slot, one-update-stale policy), same picks:

| task | arm | async 0 | async 1 |
|---|---|---:|---:|
| Ocean Pong | state | 0.22 s, 5/5 | 0.21 s, 5/5 |
| | pixels | 0.95 s, 5/5 | 1.20 s, 5/5 (steps 2.4M → 3.1M) |
| Breakout | state | 1.01 s, 5/5 | 2/5 at 55M (hits 0.90 s) |
| | pixels | 2.31 s, 5/5 | **2.09 s**, 5/5 |

Async helps only the Breakout pixel arm (−10%). It costs Ocean Pong pixels
steps, and the stock Breakout config loses reliability.

**FlashRL head-to-head, same A100** (FlashRL commit e801768e, built with its
own `FLASHRL_ARCH=sm_80` because its native check wants sm_86+; its code is
unchanged). The metrics differ: FlashRL's is the first epoch whose mean
*training* points ≥ 16, over 16 seeds; ours is held-out eval ≥ 16 on 256
games. Our runs are scored with both metrics.

| trainer, obs | its metric (train mean ≥ 16) | held-out eval ≥ 16 | steps/s |
|---|---:|---:|---:|
| FlashRL, pixels (fixed 8×8 DCT patches, `run_flashrl.py`) | **1.25 s** (10/16 seeds end ≥ 16) | – | ~56M |
| FlashRL, RAM (`CONFIGS['ram']`) | never (final 6.3 points, 0/16); beats the bot at 0.11 s | – | ~370M |
| PufferLib tuned, RAM `apongcu-c2` | 1.60 s (5/5) | 1.22 s (5/5) | 13.9M |
| PufferLib tuned, pixels `apongpxcu4-c1` | 11.77 s (5/5) | 9.60 s (5/5) | 2.1M |

FlashRL learns Pong from pixels 7.7× faster than our pixel arm (9.4× on its own metric), and
faster than our RAM arm. Its trainer runs ~27× more pixel steps per second.
Its pixel features are a *fixed* 8×8 DCT basis (8 coefficients per patch,
30 patches = 240 features, `flashrl/models.py` `dct_basis`, no parameters),
computed sparsely from a precomputed background plus the cells around ball
and paddles, into a 128×2 MLP with no recurrence; nothing is backpropagated
into the pixels. Ours renders every pixel and trains a 2-layer CNN. Our
`-DBPXE_PATCH` arm is a *learned*, padded (35 patches), ReLU patch encoder, a
different architecture. The RAM
config's "0.09 s" in FlashRL's source matches its beat-the-bot time (ours
0.11 s on the A100), not 16 points. FlashRL's own `train.py -c ram`
(job 3229986, seeds 1-3) agrees with our runner: final 6.6 / 12.9 / 3.9.

**Kernels (fused conv backward, fwd+bwd ns/sample, A100, best rep):**
pipeline (register prefetch of the next tile), 16-byte col2im, `ldmatrix`
operand loads and W2^T staged in smem took Ocean Pong 52.3 → 33.8, Breakout
27.1 → 17.6, Atari 83.1 → 58.1 (jobs 3229849-3229874). Every step passed the
encoder check with identical error numbers. Nsight Compute is blocked on
Galvani (ERR_NVGPUCTRPERM); phases were timed with clock64.

## Before the Breakout/Atari sweeps (jobs 3229411, 3229665; amendments 8-9, checkpoint clock)

Time is the trainer's uptime when the first passing checkpoint was saved
(checkpoints every 5 epochs on Breakout, 2 on Pong), the median over seeds
73-77 with misses counted as infinite. Every arm passed its gates first:
encoder check against the reference, bit-identical repeated gradients, and
the GPU env and renderer bit-exact against the CPU env.

**Breakout** (eval ≥ 800 on 256 held-out episodes, best of horizons 35.5M and
55M; pixel arms use scale 12's swept config):

| arm (GPU env) | frame | steps/s | best horizon | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|---:|---:|
| stock state obs (default config) | – | 29.8M | 55M | 4/5 | **1.49 s** | 43.3M |
| **CNN, scale 16, fused kernels** | 21×36 | 9.4M | 35M | 5/5 | **2.38 s** | 22.3M |
| CNN, scale 24, fused kernels | 14×24 | 12.0M | 55M | 5/5 | 2.48 s | 29.5M |

- The fused encoder kernels took the scale-16 arm from 7.1M to 9.4M steps/s;
  its steps to target (21-25M) are unchanged.
- The same runs timed from the dashboard would read about 0.3 s later on
  average, so the earlier 3.1 s vs 1.8 s is not directly comparable. The
  ratio went from 1.7× to 1.6×.

**Pong, tuned** (job 3229665; eval ≥ 16 on 256 held-out episodes, seeds
73-77, best of horizons 5M and 10M, our GPU Pong env with the fused encoder,
async 0, checkpoints every ~131k steps). Each tuned config is the Protein
sweep's (150 trials per arm, job 3229574) candidate that did best on seeds
2-4 (job 3229612), picked before this run:

| arm | config | steps/s | best horizon | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|---:|---:|
| **stock** | swept (`pongcu-c3`) | 9.0M | 10M | 5/5 | **0.22 s** | 2.0M |
| **pixels 34×40** | swept (`pongpxcu16-c3`) | 2.5M | 10M | 5/5 | **0.95 s** | 2.4M |
| stock, same-node control | pong.ini | 5.0M | 5M | 5/5 | 0.32 s | 1.6M |
| pixels 34×40, same-node control | pong.ini | 2.1M | 5M | 3/5 | 1.98 s | 4.1M |

- At the screened 5M horizon, swept stock reached on 3/5 seeds (the misses
  ended at 15.0 and 15.3); at 10M it reached 5/5. Swept pixels reached 5/5 at
  both horizons (5M: 1.05 s).
- The sweep's fastest pixel trial on seed 1 (`-c1`, 1.7 s) reached on 0/3
  screen seeds at 5M and 2/3 at 10M; picking from one seed would have kept the
  reliability problem.
- Sample efficiency is now close (2.4M vs 2.0M steps). Pixels lose on
  throughput: the swept pixel config collects 256-step rollouts from 1024
  envs and trains at 2.5M steps/s, the stock config 9.0M.
- 0.95 s is at FlashRL's reported ~1 s for Pong from pixels, but on
  different hardware and a different evaluation; a same-A100 head-to-head is
  still to do.

**Pong, untuned** (job 3229414, amendment 8; job 3229339 for the im2col
encoder row):

| arm | config | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|
| **stock** | pong.ini | 5/5 | **0.32 s** | 1.6M |
| stock | replay 2 | 4/5 | 0.40 s | 3.3M |
| stock | 4096 agents, minibatch 65536 | 5/5 | 0.55 s | 6.3M |
| pixels 34×40 | pong.ini | 3/5 | 2.11 s | 4.1M |
| **pixels 34×40** | **replay 2** | 3/5 | **0.82 s** | 2.9M |
| pixels 34×40 | 4096 agents, minibatch 65536 | 3/5 | 2.09 s | 5.2M |
| pixels 34×40, im2col encoder (job 3229339) | pong.ini | 4/5 | 1.15 s | 1.9M |
| stock, CPU env (job 3229339) | pong.ini | 5/5 | 0.53 s | 2.1M |
| pixels 34×40, CPU env (job 3229339) | pong.ini | 3/5 | 2.16 s | 3.0M |

- Pixel Pong's problem is now reliability, not speed: in every config, 1-2
  of 5 seeds stall near a score of 0 or collapse. Medians with misses counted
  as infinite are dominated by which seeds stall, so differences between the
  pixel rows are within seed noise.
- The 0.82 s row beats FlashRL's reported ~1 s on time, but reaches the
  target on only 3 of 5 seeds; it is not yet a robust result, and FlashRL's
  number comes from different hardware and a different evaluation.

## Previous best (job 3228697, amendment 6; one A100 node, all arms)

Same protocol (eval ≥ 800 on 256 held-out episodes, 5 seeds, median with
misses counted as infinite, best horizon of 35.5/40/55/70M). Pixel arms use
scale 12's swept config (`configs/pixelscu12-tuned.args`; only scale 12 was
swept) and the vectorized encoder kernels (commit d633b9ca).

| arm (GPU env) | frame | steps/s | best horizon | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|---:|---:|
| stock state obs (default config) | – | 28.0M | 55M | 4/5 | **1.8 s** | 43.3M |
| CNN, scale 12 | 28×48 | 5.0M | 35M | 5/5 | 4.3 s | 21.0M |
| **CNN, scale 16** | 21×36 | 7.1M | 35M | 5/5 | **3.1 s** | 21.0M |
| CNN, scale 20 | 17×29 | 9.1M | 35M | 3/5 | 3.1 s | 26.2M |
| **CNN, scale 24** | 14×24 | 10.5M | 40M | 5/5 | **3.0 s** | 28.8M |

- **Pixels at 1.7× stock** (3.0-3.1 s vs 1.8 s), down from 16× at the
  start of the matched protocol (28.7 s, 55×96, stock hyperparameters).
- Below 21×36 the frame stops paying: each smaller frame is faster per step
  but needs more steps (21M → 29M), so 16, 20 and 24 tie within the time
  resolution.
- Time resolution is the dashboard interval (~0.6 s), comparable to the
  remaining differences between pixel arms; 3.0 vs 3.1 s is a tie.
- Kernel change alone (same configs, job 3228562 → 3228697): scale 12
  4.9 → 4.3 s, scale 16 3.7 → 3.1 s (6.0 → 7.1M steps/s).
- Stock is untuned here; its swept pick did not transfer (job 3228506), so
  a faster stock config may exist.

## Best result per arm (jobs 3228258, 3228331, 3228337; PROTOCOL.md)

All on A100-PCIE-40GB (three nodes; stock's 55M and 200M medians agree to
0.1 s between jobs 3228258 and 3228337). Median training time to eval
score ≥ 800 on 256 held-out episodes, 5 seeds, at each arm's best horizon of
40/55/70/100/200M. The median counts a seed that never reaches the target as
infinitely slow (so it exists only if ≥ 3/5 reach it); an earlier version of
this table took the median over hits only, which made 4/5 and 3/5 rows look
faster (scale 12: 11.7 s, patch 8: 15.4 s). Per-horizon tables, both
medians: `results/*ttt*/ttt.md`.

| arm (GPU env) | frame | encoder MACs/sample | steps/s | best horizon | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|---:|---:|---:|
| stock state obs | – | – | 29M | 70M | 5/5 | **1.8 s** | 52.4M |
| CNN, scale 6 | 55×96 | 0.95M | 1.1M | 55M | 5/5 | 28.7 s | 31.5M |
| CNN, scale 8 | 42×72 | 0.48M | 2.1M | 55M | 5/5 | 19.0 s | 36.7M |
| **CNN, scale 12** | 28×48 | 0.17M | 4.5M | 70M | 4/5 | **12.8 s** | 51.1M |
| CNN, scale 12 | 28×48 | 0.17M | 4.5M | 100M | 5/5 | 14.8 s | 65.5M |
| patch 8×8, scale 6 | 55×96 | 0.13M | 3.3M | 200M | 3/5 | 37.7 s | 120.6M |
| patch 8×8, scale 8 | 42×72 | 0.07M | 5.1M | 100M | 3/5 | 16.7 s | 76.0M |
| patch 8×8, scale 8 | 42×72 | 0.07M | 5.1M | 200M | 5/5 | 22.8 s | 115.3M |
| stock, swept config | – | – | 33M | 70M | 3/5 | 1.8 s | 52.4M |
| **CNN, scale 12, swept config** | 28×48 | 0.17M | 4.3M | 35M | 5/5 | **5.0 s** | 21.0M |

Swept rows: job 3228506 (A100, same protocol, horizon grid plus each pick's
own horizon; amendment 3). The pixel arm's picked config (lr 0.027,
gae_lambda 0.95, gamma 0.97, replay_ratio 1.6, minibatch 65536,
`configs/pixelscu12-tuned.args`) reaches 800 on all 5 held-out seeds in
4.3-5.6 s at every horizon tried (median 5.0-6.2 s), at the same 4.3M steps/s:
the gain is sample efficiency, 21M steps instead of 51M, now fewer than
stock's 52M. Stock's pick (1.5 s on its one sweep seed) did not transfer: 3/5
at best, so stock's best stays its default config at 1.8 s. The selection rule
(fastest single-seed trial over 820) is noisy; it worked for pixels, not for
stock, and stock may have a faster config the sweep did not find.

- **Best pixel policy: 5.0 s, 2.8× stock, after the sweep** (12.8 s, 7×, at
  stock's hyperparameters). The rest of this list is about untuned arms.
- Untuned: **12.8 s, 7× stock** (CNN on a 28×48 frame), down from
  28.7 s for the default 55×96 frame. Rendering fewer pixels is what helped,
  but only once the horizon matched the lower sample efficiency at 28×48.
- **The cheap patch encoder doesn't win here.** FlashRL-style patch geometry
  with a *learned* linear embedding runs 2.5× faster per step than the CNN at
  the same resolution, but needs 2–3× the steps (76–121M vs 37–51M), so its
  wall time is no better. The CNN's overlapping local features are worth
  their cost on this task at stock hyperparameters.
- Steps to target: pixel CNNs need as few steps as stock (31–51M vs 52M). The
  remaining gap is throughput: 4.5M vs 29M steps/s at scale 12.
- Untuned rows use stock's hyperparameters. Sweep: job 3228394 (150 trials
  per arm); held-out test of the picks: job 3228506 (rows above).

## Second task: Pong (jobs 3228407, 3228424; PROTOCOL.md amendment 4)

Target eval score ≥ 16 (point difference, max 21) on 256 held-out episodes,
5 seeds, CPU env (upstream Pong has no GPU env), A100 node, horizons
5/10/20/40M. Job 3228424 uses the renderer without libm min/max in the pixel
loop (gcc build 5.2-5.8× faster, `results/pong_render_gcc_3228418/`); job
3228407 the first renderer. Learning is bit-identical between the two (same
steps to target per seed); only speed differs.

| arm (CPU env) | frame | steps/s | best horizon | reached | **median time** | median steps of hits |
|---|---|---:|---:|---:|---:|---:|
| stock state obs | – | 4.3M | 5M | 5/5 | **0.7 s** | 2.1M |
| CNN, scale 16 | 34×40 | 1.8M | 5M | 3/5 | **2.7 s** | 3.1M |
| CNN, scale 10 | 54×64 | 0.8M | 10M | 4/5 | 6.0 s | 3.7M |

- **Agrees with Breakout** by amendment 4's rule: pixels reach the target,
  stock is fastest, the smaller frame beats the larger. Gap 3.9× (Breakout 7×).
- Pixels again need about as many steps as stock (2.1-3.7M vs 2.1M); the gap
  is throughput.
- Some pixel seeds stall near score 0 at every horizon (e.g. 34×40 seeds 76
  and 77), and one (34×40, 40M, seed 75) reached 19.8 then ended at -21.
- Time resolution is the dashboard interval (~0.65 s), coarse for stock Pong.
- FlashRL reports a 16-point win from pixels after ~1 s on an RTX 5090. Our
  stock Pong gets there in 0.7 s on an A100, our pixels in 2.7 s. Not yet
  run head to head on one GPU, and FlashRL's timing protocol (setup, train vs
  held-out score) is not stated.

## A100 job 3228258: time to target on held-out evals (PROTOCOL.md)

A100-PCIE-40GB, AMD EPYC 7742, commit `8e160551`. Gates passed on the node
for every pixel arm: GPU renderer == CPU rasterizer on all 1,536,512 compared
frames; encoder within tolerance of its double-precision reference.
Seeds 73–77, each arm at horizons 55M and 200M (LR anneals to 0 over the
horizon), checkpoints every 2.6M steps, eval = 256 held-out episodes (eval
seed = train seed + 1000). Time = training uptime at the first passing
checkpoint. Full table: `results/a100fat_ttt_3228258/ttt.md`.

| arm (GPU env) | frame | steps/s | best horizon | reached 800 | **median time to 800** | range | median steps |
|---|---|---:|---:|---:|---:|---:|---:|
| stock state obs | – | 29.0M | 55M | 4/5 | **1.8 s** | 1.8–2.2 s | 43.3M |
| pixels, scale 6 | 55×96 | 1.1M | 55M | 5/5 | **28.7 s** | 26.3–40.1 s | 31.5M |
| pixels, scale 8 | 42×72 | 2.1M | 55M | 5/5 | **19.0 s** | 17.2–19.7 s | 36.7M |
| pixels, scale 12 | 28×48 | 4.5M | 200M | 5/5 | **19.2 s** | 17.1–24.9 s | 83.9M |

Other horizon: stock 200M 4.8 s (5/5); scale 6 200M 78.2 s; scale 8 200M
37.2 s; scale 12 55M never (best evals 722–798). One stock seed at 55M
peaked at 799.7 and is counted as not reached.

- **Pixels are not less sample-efficient here.** At the matched 55M horizon,
  scale-6 pixels reach 800 in a median 31.5M steps and stock in 43.3M. The
  earlier "pixels learn faster per step" impression was partly the LR
  schedule; this matched comparison still shows no per-step penalty. The
  whole wall-time gap is throughput.
- **Rendering fewer pixels learns faster in wall time, up to a point.** Scale 8
  reaches 800 1.5× sooner than scale 6 (19.0 vs 28.7 s), at similar steps.
  Scale 12 runs 4× faster per step than scale 6 but needs ~84M steps and the
  long horizon, so it lands at the same 19 s as scale 8. This is the first
  "render less, learn faster" result, within one task.
- **Gap to stock: 10.6×** (19.0 vs 1.8 s), down from 16× at the default
  resolution. Throughput is 14× lower at scale 8 (2.1M vs 29.0M steps/s).
- Horizon matters as much as resolution: each arm's best horizon differs, and
  only two were tried. A finer horizon grid (or a Protein sweep with wall
  time as cost) is needed before claiming a best setting for any arm.

## A100 job 3228121: GPU-resident pixels; the encoder is now the limit

Same A100-PCIE-40GB model, a faster-CPU node (stock CPU-env async runs at
10.1–10.4M steps/s here). Commit `dd39d958`. Gates passed: parity suite,
encoder check, and the GPU renderer equals the CPU rasterizer on all
1,536,512 frames compared (0 differing pixels). Logs and nsys:
`results/a100cu_3228121/`.

| run (training dashboard, 2 seeds) | steps | steps/s | dashboard score ≥ 800 | post-train eval score |
|---|---:|---:|---:|---:|
| stock, CPU env, async | 55M | 10.1–10.4M | 5.4–5.5 s (at 55M, end of LR schedule) | 826–846 |
| pixels, CPU env, async | 200M | 1.18–1.19M | 49–59 s / 58–70M | 862–863 |
| stock, GPU env | 55M | 29.6–29.9M | 1.8 s / one seed never | 799–835 |
| **pixels, GPU env** | 200M | **1.14–1.15M** | 68–72 s / 79–82M | 861–862 |

- **On this node the GPU-resident renderer gives no speedup** over the CPU env
  with async rollouts (1.15M vs 1.19M steps/s). Async already hid the CPU
  render and the copy behind the GPU. Both paths are now bound by GPU kernels.
- **The pixel policy is 26× slower per step than stock on the GPU env**
  (1.15M vs 29.7M steps/s).
- nsys, GPU env, 8M steps: 7.19 s of kernel time in 7.4 s of training. The GPU
  is busy the whole time, so only less GPU work helps.

| kernel group (pixels, GPU env) | share of kernel time |
|---|---:|
| encoder data movement (im2col ×2, col2im, transpose, ReLU fwd/bwd) | 45% |
| GEMMs (conv, projection, MinGRU, decoder) | 41% |
| GPU renderer | 10% |
| rest | 4% |

- Rough ceiling: the encoder costs ~0.95M multiply-adds per sample forward,
  ~3.8M per agent step with the backward pass. At A100 bf16 peak that is
  ~40M steps/s; we run at 1.15M, about 3% of peak. The data-movement kernels
  (im2col writes a 4× expanded copy of each input) are the main waste.
- Two levers, cheapest first, as both reviews recommended: (1) fewer pixels
  (`-DBPX_SCALE=8/12`, job 3228151; this changes the observation, so it is
  judged by time to target), (2) then an implicit-GEMM conv (no im2col
  buffers) or a library conv, if the encoder still dominates.

## A100 job 3228071 (dashboard crossings, unmatched horizons)

A100-PCIE-40GB (PCIe gen4 x16), bf16, AMD EPYC 7302 (16 CPUs, 8 cores × 2 HT,
a different and slower-CPU node than job 3226852: the stock state-obs runs
reach 5.0–6.1M steps/s here vs 8.4–9.6M there, so compare throughput within
this job only). Commit `b533e9cf`, stock `breakout.ini` hyperparameters,
4096 agents, minibatch 65536. Gates passed on the node: parity suite
(dirty == full on 1,280,000 frames) and encoder check (v2 bf16 equals the
rounding-aware reference exactly; fp32 within 1e-6; all probe pixels reach the
network). Logs, curves, nsys: `results/a100v3_3228071/`.

![A100 v3 curves](results/a100v3_3228071/curves.png)

(The rightmost dashed orange curve is `pixelsfull-sync`; same scores as
`pixels-sync`, later in wall time.)

| run | steps | wall s | steps/s | dashboard ≥ 400 | dashboard ≥ 800 | final train score |
|---|---:|---:|---:|---:|---:|---:|
| stock, async (2 seeds) | 55M | 9.4–11.9 | 5.0–6.1M | 7.0–9.9 s | 8.9–11.7 s / 52–54M | 835–848 |
| **pixels, async (2 seeds)** | 200M | 260–271 | 739–771k | 18.2–25.5 s / 15–22M | **68–103 s / 57–70M** | **862–864** (max 864) |
| pixels, sync, dirty render | 20M | 32.7 | 617k | 23.5 s / 14.3M | never (20M) | 488.5 |
| pixels, sync, full render | 20M | 77.3 | 260k | 58.7 s / 14.3M | never (20M) | 488.5 |

- **The pixel baseline learns Breakout.** Post-train evals: 856 and 859 of 864.
  The dashboard crossings of 800 (68 and 103 s) were each followed by a drop
  below 800, so they say little about *when* it learned.
- *Not a matched comparison:* stock ran a 55M-step LR schedule and pixels a
  200M-step one. At 40M steps stock had ~17% of its initial LR left, pixels
  ~90%, so neither the per-step comparison (dashboard 400 at 15–22M vs 41–43M
  steps) nor the 5.8×/11.6× wall-time ratio isolates the observation.
- **Dirty-region rendering: 2.36× less wall time in serial mode, same
  frames.** Same node, seed and code except `-DBPX_FULL_RENDER`: 20M serial
  steps take 32.7 s instead of 77.3 s. Frames are byte-identical (1.28M
  compared), and both runs end at the same final score (488.5). Intermediate
  dashboard rows differ because their wall-clock log windows differ. This is
  a rendering result: async rollouts were not measured.
- **Env threads no longer matter:** 4 / 8 / 15 threads give 556k / 632k / 529k
  steps/s (10M serial, one seed each).
- **Target score 800** (93% of max) is now fixed in PROTOCOL.md, measured on
  held-out eval episodes.

### Where the time goes now (serial run, 1.63 µs per agent step)

| stage | share | µs/step | before (job 3226852, v1 + full render) |
|---|---:|---:|---:|
| CPU env (sim + dirty render) | 22% | 0.36 | 35% (1.48 µs) |
| policy inference | 14% | 0.24 | 14% (0.60 µs) |
| **host→device copy** | **29%** | **0.48** | 10% (0.41 µs) |
| PPO update | 33% | 0.53 | 40% (1.71 µs) |

- GPU kernel time for an 8M-step capture fell from 19.2 s to 6.5 s. The
  encoder's data-movement kernels are now 40% of kernel time (was 70%) and the
  GEMMs 46%.
- **The observation copy is now the largest rollout cost**: 4096 × 5,280 B per
  step, 3.8 s of H2D in the 8M-step capture (~11 GB/s). It did not get slower;
  everything around it got faster.

### What this means for "render less"

Rendering is no longer where the time goes: dirty-region rendering already
removed most of it without changing a single observation byte. A direct-crop
renderer can therefore save little *render* time. What crops and lower
resolutions can still save is **bytes copied to the GPU and encoder work**,
the two largest remaining costs. Next levers, cheapest first:

1. **Dirty-tile transfer** (keep a persistent device-side frame and upload only
   changed windows; the dirty renderer already knows them). Byte-identical
   observations, so a pure systems win, like dirty rendering.
2. Fused implicit-GEMM convs (no im2col buffers) for the encoder.
3. Then the observation-changing arms (low-res, crop + periphery) at an equal
   pixel budget, against target 800, charging all extra passes to each arm.

## Correction (2026-12-13): the smoke-run encoder could not see the paddle

The encoder used in job 3226777 applied two valid (unpadded) strided convs to
the 55×96 frame: conv 8×8/4 gives 12×23, then conv 4×4/2 gives 5×10. Together
they read only **input rows 0–51 and columns 0–91**. The paddle is drawn at
y = 312–320 source px, i.e. frame rows 52–53, so the policy **never saw its own
paddle**. The rightmost 4 columns (24 source px) were also invisible. The
literature review (`notes/research_gpt63_sota.md` §4) flagged the coverage gap;
I didn't act on it before the smoke run.

- **Invalid:** the pixel learning numbers below (scores, time to score, the
  async-vs-sync sample-efficiency comparison). They describe a policy blind to
  the paddle, not a pixel baseline.
- **Still valid, approximately:** the timing profile and the render-vs-sim
  split. The renderer, observation size, copies and env cost are unchanged. The
  fixed encoder costs more (conv1 output 12×23 → 14×24, flat 1600 → 2112), so
  inference and update shares rise somewhat.
- **Fix** (`ocean/breakout/breakout_pixels.cu`): conv1 reads a zero-padded
  60×100 virtual input (5 rows at the bottom, 4 columns at the right), so both
  convs cover every pixel. Static asserts now refuse any geometry that leaves a
  row or column unread; the old geometry fails them. The observation (5,280 B)
  and the parity suite are unchanged.
- The A100 job (3226852) had already run overnight with the old encoder
  (results below; timing valid, learning invalid). The 2080 replication
  (3226853) had not started; its staged source was replaced in place with the
  fixed commit so it keeps its queue position (`RESTAGED.txt` in its stage dir).

## Encoder v2 kernels (2026-12-13, awaiting GPU validation)

Commit `ceee3372` rewrites the encoder's data-movement kernels; the GEMMs and
the network are unchanged up to a fixed weight permutation:

- im2col (both convs) and col2im: one block per sample, the sample staged in
  shared memory, 32-bit indices with compile-time divisors, contiguous global
  reads and writes. v1 did 64-bit div/mod per element and a strided gather.
- Activations stay in GEMM row layout (NHWC), so the four NCHW↔rows kernels
  are gone. conv1's ReLU is applied while conv2's im2col loads it, and its
  backward mask inside col2im, so conv1 activations are never stored.
- `tests/encoder_check.cu` compares the GPU encoder with a double-precision CPU
  reference (output and all three weight gradients; fp32 tolerance 1e-4, bf16
  3e-2), probes single pixels at the corners, paddle rows and right edge for
  coverage, and benchmarks rollout forward and training forward+backward at
  trainer batch sizes, for v2 and for the v1 copy.
- `baseline_job.sh` runs that check after the parity suite and skips training
  if it fails. Compile check on a CPU node (job 3228048): all six builds pass
  (sm_80 bf16/fp32 trainer and tests, sm_75 fp32 trainer, stock).
- Queued: 2080 replication 3226853 (restaged in place to `ceee3372`, seeds 74
  75) and A100 job 3228049 (seeds 73 74, 200M pixel steps).

## A100 profile (job 3226852, old encoder: timings valid, scores invalid)

A100-PCIE-40GB, bf16, AMD EPYC 7302 (16 CPUs = 8 cores × 2 HT, affinity
12-15,28-31,44-47,60-63), commit `61b0358b`, stock `breakout.ini` (no batch
shrink), parity PASS on the node. Full table: `results/a100_3226852/summary.md`.

| run | steps/s | CPU env | inference | copy | PPO update |
|---|---:|---:|---:|---:|---:|
| pixels async=1 (2 seeds, 200M) | 404–410k | 28% | 14% | 8% | 48–49% |
| pixels async=0 (20M) | 236k | 35% | 14% | 10% | 40% |
| stock async=1 (2 seeds, 55M) | 8.4–9.6M | 47–48% | 12–13% | 18–20% | 15% |

- With async on the A100, rollout (env + inference + copy ≈ 50%) and learner
  (≈ 49%) are **balanced**, so both are on the critical path. Serial render
  share ≈ 35% × 95% ≈ 33%. Both go criteria from the 2080 section are met.
- **Where the GPU time goes** (nsys, 8M serial steps, ~35 s wall, 19.2 s of
  kernels): `bpxe_im2col` + `bpxe_col2im` = **70%** of kernel time, layout
  shuffles + ReLU 17%, and the actual GEMMs only 13%. So ~48% of wall time goes
  to my naive encoder data-movement kernels (64-bit index div/mod per element,
  gather col2im), and the conv arithmetic is only ~7%. The "PPO update ≈ 50%"
  share is mostly implementation overhead, not intrinsic CNN cost.
- H2D observation copies: 3.2 s of ~35 s (~9%).
- Env thread sweep (serial, 10M steps, env µs per agent step vs 6.96 µs
  single-thread): 4 threads 1.77 (3.9×), 8 threads 1.56 (4.5×), 15 threads
  0.91 (7.6×). Single seed each, so treat the 8-thread dip as noise until the
  replication. More threads alone cut env time ~2× from the default 8.

**Updated go/no-go (A100):** go, but in this order.
1. Fix the baseline encoder's implementation first (same math, faster
   kernels: 32-bit indexing / space-to-depth for the stride-4 first conv, or
   cuDNN). This is baseline hygiene, not a method; without it every arm pays
   ~48% overhead and render savings are diluted.
2. Then rendering (~33% serial, ~28% of the async rollout) is the next
   largest cost and sits on the critical path. Direct crop rendering, cheaper
   full rendering (dirty regions; the frame is mostly static), more env
   threads, and GPU rendering all compete for it.

## Run log

| | |
|---|---|
| Upstream pin | PufferAI/PufferLib 5.0 @ `64e45702080a4fd60873ba0fbd0de6f08a16520b` |
| Code | fork `render-less/pixel-baseline` @ `a8f3b152` (job), parity + build flags in `results/smoke2080_3226777/` |
| Slurm | job 3226777, `2080-galvani`, node galvani-cn123, 2026-12-12 17:10–17:22 UTC |
| GPU | NVIDIA GeForce RTX 2080 Ti, 11 GB, driver 580.173.02, sm_75, PCIe gen3 x16 |
| CPU | 2× Xeon Gold 6240 @ 2.6 GHz (36 cores, HT on); 16 CPUs allocated to the job |
| Build | nvcc 12.8, conda gcc 12.4, `-O2`, **fp32** (`-DPRECISION_FLOAT`; Turing has no bf16) |
| Config | `config/breakout.ini` hyperparameters, except `vec.total_agents=2048`, `train.minibatch_size=16384` (11 GB limit), applied to stock and pixel runs alike; `vec.num_threads=8`, `num_buffers=1`, horizon 32, frameskip 3 |
| Seed | `base.seed=73` (policy init/sampling). Env RNG = env index (trainer default) |
| Env step | 1 agent step = 1 policy decision = 3 simulator frames (frameskip). `steps` / `SPS` count agent steps |
| Warm-up | first log interval at 0.8 s (pixels) / 0.06 s (stock). PufferLib subtracts CUDA-graph capture time from uptime. Breakdowns drop the first 2 intervals |
| Post-train eval | aborted (OOM) on pixel runs: PufferLib builds a second trainer without freeing the first. Training was complete; curves come from the per-interval dashboard (`scripts/parse_dashboard.py`) |

Parity on the compute node: PASS (same suite as on the Mac; see `results/smoke2080_3226777/parity/parity.log`).

## Learning curves (invalid: blind encoder, see Correction)

![smoke curves](results/smoke2080_3226777/curves.png)

| run | steps | wall s | steps/s | score ≥ 100 | score ≥ 150 | score ≥ 400 | final train score |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock, async=1 | 55M | 8.3 | 6.6M | 1.9 s / 12.4M | 2.5 s / 16.4M | 4.9 s / 32.6M | 857.6 |
| stock, async=0 | 20M | 4.7 | 4.3M | 1.9 s / 8.0M | 1.9 s / 8.0M | 3.7 s / 15.8M | 798.7 |
| **pixels, async=1** | 55M | 318.3 | 173k | 170.6 s / 29.6M | 232.3 s / 40.2M | never | 172.8 |
| **pixels, async=0** | 20M | 168.2 | 119k | 95.1 s / 11.3M | 160.0 s / 19.0M | never | 135.2 |

- Pixel-to-state cost: the pixel baseline is ~38× slower per step (173k vs 6.6M steps/s, async) and learns much less per step (score 173 at 55M vs 858). It is far from converged. The stock hyperparameters were swept for state obs (hidden size 32, lr 0.063), so the pixel baseline needs its own small tuning budget before arms are compared (each arm gets the same budget).
- In this single seed, serial mode (`async=0`) reached score 150 **faster in wall time** (160 s vs 232 s) and in half the steps. Stale-actor pipelining seems to cost the pixel policy more samples than it saves time. The 2080 replication (2 more seeds) checks this.

## Profile (pixel baseline)

Shares of the summed rollout and learner timers, after warm-up (`results/smoke2080_3226777/summary.md`):

| run | CPU env (sim + render) | policy inference | H2D/D2H copy | rollout other (sync/wait) | PPO update | learner misc |
|---|---:|---:|---:|---:|---:|---:|
| pixels async=0 (serial, additive) | 26.8% | 14.7% | 5.4% | 0.1% | **52.0%** | 0.9% |
| pixels async=1 (overlapped) | 20.6% | 12.6% | 3.9% | 12.9% | **49.0%** | 1.0% |
| stock async=0 | 21.2% | 12.7% | 20.5% | 2.4% | 42.1% | 1.1% |

Per agent step in serial mode (20M steps / 168 s = 8.4 µs): env 2.25 µs, inference 1.24 µs, copy 0.45 µs, update 4.4 µs.

Render vs sim, single-thread microbench on the same node (`puf_step` 7.0 µs, obs write alone 6.6 µs, stock step 0.19 µs): **~95% of pixel env time is rendering and obs writing; simulation is ~5%**.

The env scales poorly with workers: 8 threads deliver ~3.1× single-thread throughput, both stock and pixel. PufferLib's main and vec threads busy-wait, and the 16 allocated CPUs include hyperthread siblings. The v2 job records CPU affinity and sweeps `vec.num_threads` ∈ {4, 8, 15}.

nsys (`results/smoke2080_3226777/nsys/`): H2D copies took 3.6 s of an 8M-step capture (5,280 B/obs at ~11 GB/s on PCIe gen3). Kernel time was not captured: rollout and train run inside CUDA graphs, which nsys only traces with `--cuda-graph-trace=node` (fixed in the v2 job).

## Go / no-go for direct crop rendering (preliminary, 2080 Ti)

What direct rendering can save is bounded by render's share of the **critical path**:

- **Serial (`async=0`): at most ~25% of wall time** (env 26.8% × 95% render share), and only if rendering became free. A crop at ¼ of the pixels saves at most ~19%.
- **Pipelined (`async=1`): ≈ 0%** on this GPU. The learner (`train_model` ≈ wall time) is the critical path, and the rollout already has ~13% slack (`rollout other`). CPU render savings are hidden unless the learner also gets cheaper.
- The largest cost is the PPO update through the conv encoder (~50%), plus inference (~13–15%). Both shrink with **smaller encoder input**, not with cheaper rendering. That is the "changes what the policy sees" effect, which the follow-up's second comparison (low-res vs fixed crop + periphery vs learned crop, equal pixel budget) measures.

**Recommendation: conditional go, cheap.**
1. Build the full-render-then-crop vs direct-crop comparison now: `bpx_render_window` exists and crop == direct is already bit-exact on 10k random windows. Measure it as a rollout-throughput test, not a learning run.
2. Only treat direct rendering as a learning-time lever if the **A100 profile** shows rendering on the critical path: serial render share ≥ 20%, **or** with `async=1` the rollout timer exceeding the learner timer. On a faster bf16 learner that is plausible, but the 2080 Ti doesn't show it.
3. It must also beat cheaper fixes for the same cost: more env threads (thread sweep), dirty-region rendering (Breakout frames are mostly static), and GPU-side rendering (`breakout.cu` exists, which removes the H2D copy as well).

Expected negative result to watch for: render savings that are real in rollout FPS but invisible in time-to-score, because the learner, not the renderer, sets the pace.
