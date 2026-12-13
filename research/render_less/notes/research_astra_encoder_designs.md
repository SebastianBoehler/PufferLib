# Encoder designs and paper plan (GPT-6.3 Astra delegate, 2026-12-14)

Read-only research memo from a GPT-6.3 Astra subagent, saved verbatim in substance.
The agent states it opened every external citation (no memory-only citations).
Costs are analytical estimates; sparsity assumptions are unmeasured.

**Recommendation:** build an exact, trainable sparse encoder first. The strongest paper
would show that exploiting redundancy in the observation pipeline keeps the learning
dynamics of a dense CNN while cutting end-to-end training time. A faster patch encoder
alone is weaker: the earlier Breakout patch run already found 2.5x throughput at the cost
of 2-3x more experience (MILESTONE1.md).

## 1. Required speedup (unchanged pixel sample efficiency)

| Task | Pixel steps/s now | Needed for state time | Speedup |
|---|---:|---:|---:|
| Ocean Pong | 2.5M | 10.9M | 4.4x |
| Breakout | 11.6M | 26.6M | 2.3x |
| Atari Pong | 2.1M | 16.3M | 7.8x |

A fixed DCT still consumes pixels; the stronger question is whether *task-adaptive*
features can be learned end to end at comparable cost.

## 2. Designs (52x40 gray, bf16, 2 FLOPs/MAC; estimates excluding projection/policy)

| Encoder | Fwd FLOPs | Fwd+bwd FLOPs | Obs storage |
|---|---:|---:|---:|
| Existing 2-conv stem | 573k | 1,475k | 4,160 B |
| Dense 8x8 learned patch, 8 ch | 35.8k | 71.7k | 4,160 B |
| A. Sparse learned patch | 1.0k | 2.0k | ~256 B |
| B. Sparse overlapping CNN (exact) | 156k | 418k | ~256 B |
| C. Rectangle-integrated learned filters | ~1.2k | ~2.4k | ~96 B |
| D. Learned appearance + motion, no RNN | ~1.5k | ~3k | ~384 B |

A/B assume 64 foreground pixels (16-bit index + bf16 residual); B assumes 20 active
conv1 and 7 active conv2 positions; C assumes 8 visible rectangle fragments.

**A. Background-factored learned patch embedding** (first to build). 35 padded 8x8
patches, 8 shared trainable filters initialized with orthonormal low-frequency DCT,
ReLU, 128-unit projection, existing MinGRU. With reference image B and sparse residual r:
z_p = W B_p + sum_{i in S_p} W[:,i] r_i + b. Exact weight gradient:
dW = sum_p (sum_n g_np) B_p^T + sum_{n,p} sum_{i in S_np} g_np r_npi e_i^T.
Background term once per weight version; residuals stored relative to a fixed reference
per PPO observation (shuffle-safe). CUDA: warp per env builds residuals and accumulates
channels; grouped weight-grad kernel with block partials + deterministic reduce.
Risks: patch boundaries, changing backgrounds (Breakout bricks), reduction overhead.
Ablate random init vs DCT init vs frozen DCT.

**B. Exact sparse execution of the overlapping CNN** (highest scientific value). Same
weights/nonlinearities; reference image evaluated once per weight version; recompute
only outputs whose receptive fields touch residual pixels; keep exact per-layer
differences (ReLU on reconstructed preactivation minus reference activation). Backward
must aggregate identical reference computations across samples and add corrections for
active positions, including their effect on earlier-layer reference gradients (masking
the backward to moving objects alone is wrong). CUDA: bitmasks over the 120/20 spatial
positions, compact active rows into tensor-core tiles, grouped GEMMs. Risk: conv2 sees
20x20 input regions, so ball + paddles may activate most outputs. Measure active
support before writing kernels.

**C. Rasterization directly into learned filters** (most distinctive). A's architecture,
but keep a summed-area table per learned 8x8 filter; a constant-gray axis-aligned
rectangle inside a patch contributes via a four-corner lookup (bilinear in the prefix
table for fractional coverage). Backward: four signed corner updates per rectangle and
channel, then a reverse prefix reduction. Same learned linear map as render-then-A for
compatible renderers, without materializing frames. Risks: occlusion, antialiasing,
sprite complexity, bf16 rounding; only integrated features may reach the policy (raw
rectangles would leak hidden state). Needs a dense reference test; Pong-like renderers
only unless shown otherwise.

**D. Learned appearance + motion, feedforward policy.** 8 appearance + 4 signed
frame-difference filters per patch, 128x128 ReLU MLP, no recurrence; motion reset at
episode boundaries. FlashRL already supports fixed appearance + difference embeddings,
so treat as an ablation.

## 3. Prior art (agent opened each)

Precedent exists for every primitive; the agent found no paper with the full combination
(GPU renderer-derived sparse observations + exact trainable visual gradients + PPO replay
+ matched state-vs-pixel time-to-target). Provisional novelty. Sources are logged in
CITATIONS.md section D.

## 4. Paper plan

Working title: *Learning from Pixels at State-Observation Speed through Renderer-Aware
Sparse Training*. Hypothesis: in visually sparse environments, a trainable pixel policy
reaches a predeclared held-out score within 1.5x state-observation training time while
keeping dense-encoder sample efficiency.

| Stage | Experiment | Decision |
|---|---|---|
| 0 | Measure residual pixels, rectangle fragments, conv support, learner time over training | Achievable speedup before kernel work |
| 1 | Dense vs sparse on identical obs/weights/upstream grads | Exactness of features, logits, losses, grads |
| 2 | Ocean Pong, Breakout, Atari Pong | Central hypothesis |
| 3 | Freeway, Space Invaders, a scrolling/dense game (Enduro), given GPU pixel ports | Generalization and failure boundary |
| 4 | Leave-one-game-out pretraining of shared filters | Frozen random / frozen pretrained / fine-tuned / scratch |

Baselines: state/RAM, our 2-conv CNN, full Nature CNN, IMPALA CNN, FlashRL fixed DCT,
dense learned patches, each design's dense equivalent, plus FlashRL's own trainer.
Protocol: held-out targets, matched tuning budgets, disjoint confirmation seeds (>= 10 for
the final comparison), randomized timing order, warm and cold clocks, all costs included;
censored misses, bootstrap intervals, performance profiles (Agarwal et al. 2021); for
transfer report pretraining cost and break-even run count.
Thresholds: workshop = speedup on 3 games + exactness tests; RLC main = several distinct
games, matched baselines, negative results, reusable code; NeurIPS/ICLR = general method
across rendering regimes with a predictive account of when sparse execution wins.

## 5. Ranking (subjective priors)

| Rank | Design | Gain | P(keeps sample eff.) | Novelty | Score |
|---|---|---:|---:|---:|---:|
| 1 | C. Integrated learned filters | 7x | 0.55 | 0.90 | 3.47 |
| 2 | A. Sparse learned patches | 6x | 0.60 | 0.75 | 2.70 |
| 3 | B. Exact sparse CNN | 3x | 0.95 | 0.85 | 2.42 |
| 4 | D. Appearance + motion | 8x | 0.45 | 0.35 | 1.26 |

Order: A first, then C with A as numerical reference; measure B's active support right
away; D as a cheap recurrence ablation. Decisive question: does the learned sparse
representation keep the CNN's sample efficiency? At 3.5x more Atari Pong experience,
state-time parity needs ~57M steps/s, i.e. all of FlashRL's measured throughput.
