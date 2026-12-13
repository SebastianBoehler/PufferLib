# Cross-field survey: fast learned pixel encoders for RL (Fable subagent, 2026-12-14)

Read-only research memo from a Fable subagent, saved in substance. All compute figures
are the agent's estimates, not measurements. Citation status as the agent reported it
("verified" = opened this session). Sources are logged in CITATIONS.md section D.

**Bottom line:** the most promising route is a background-referenced sparse forward AND
backward pass that is exact, so the encoder still learns; the agent found no paper that
does this.

Two repo facts shaping the ranking:
- Overlap matters: the learned non-overlapping patch arm (`-DBPXE_PATCH`) ran 2.5x faster
  per step but needed 2-3x the steps (MILESTONE1.md). A FlashRL-shaped learned encoder is
  not enough on its own.
- FlashRL takes the changed cells from env state (`obs_patches_sparse` reads the env's
  changed-cell list, not a pixel diff) and has no gradient for `w_embed`; its only atomics
  are in the norm statistics (both files opened at e801768e).

## Survey (condensed)

| Field / idea | Fit | Learned end to end? | Verdict |
|---|---|---|---|
| Video coding, CoViAR [1] | Static background = one I-frame shared by the batch, sprites = residual; P-frame chains don't suit shuffled PPO | Yes if the split is exact | Use a background reference (stateless, drift-free), not previous-frame |
| Compressed-domain (JPEG DCT) [2][3] | Orthonormal DCT + learned linear = same class as learned patch embed; helps only truncated (= FlashRL) | Only above fixed basis | Adds nothing over -DBPXE_PATCH |
| Delta inference: DeltaCNN [4], Skip-Conv [5], CBInfer [6], RRM [7], Sigma-Delta [8], Delta RNN [9] | Receptive fields dilate: conv2 sees a 20 px field at stride 8, a ball touches 4-9 of ~20 conv2 positions; win mostly in conv1 and bytes | All inference-only | Conv1 ~50x fewer MACs, conv2+proj <2x; sparse work on CUDA cores ~16x below tensor peak |
| Sparse/submanifold conv [11][12], SBNet [13] | Active set 10-40% of a 12x10 map; rulebook overhead dominates; SBNet gather-to-dense usable | Yes | <2x after first layer; deterministic counting sort, no atomics needed |
| Event cameras [14][15][16] | Env can emit exact events for free; pure events = partial observability | Yes | Fixed cap + overflow fallback |
| Mobile / low-bit nets [17][18] | conv1 has 1 input channel; we are memory-bound | Yes (binary via STE, noisy under PPO) | Wash or worse |
| Sparse linear features, n-tuples [19][20] | Per-window lookup instead of conv+ReLU | Yes, poor generalization | Fixed-point integer atomics for determinism |
| Tile / VQ vocabularies [21][22][23] | Exact window hashing = lossless tokenizer if content finite | Embedding yes; VQ codebook by reconstruction | Vocabulary explodes with sub-cell offsets |
| Graphics: neural textures [25], box filters [26], analytic rasterization [27] | Sprite = axis-aligned constant rectangle: its conv1 response is a box sum over W1 = 4 lookups in a summed-area table of W1 | Yes, exact adjoint | Table 9x9x16 fits in smem; occlusion needs disjoint clipped rectangles. OCAtari [28] feeds objects as state (different function class) |

## Top 3

### 1. Exact background-referenced sparse forward and backward ("sprite-delta backprop")
x = x_bg + s with s sparse. Conv1 is linear: output = background output + sparse
correction; positions whose receptive field holds no sprite cell keep the background
activation and ReLU mask. Every weight gradient splits into a dense background term and a
sparse one, e.g. dP = a2_bg (sum_b g_b)^T + sum_b delta_a2_b g_b^T; the dense term needs one
backward of the batch-summed gradient through the background network (one sample per
minibatch). Nothing thresholded. Removes frame storage, transpose and H2D copy (~40 cells x
3 B vs 2-4 KB per sample). Caveat: with the current 2-conv stem most conv2 positions are
touched (expect ~2x at 52x40); needs a stem with limited receptive-field growth: conv
8x8/4, ReLU, then 1x1 mix or per-position linear (<= 4 positions touched per changed cell).
Estimate (52x40, ~40 sprite cells): ~55k sparse MACs vs ~370k dense; expect 2-4x end to
end, not 7x. Pitfalls: Breakout's destroyed bricks grow the delta (per-env reference or
brick-row bias); emulator Atari has no sprite list (pixel diff vs learned/median
background); separate bf16 rounding of background and delta differs from rounding the sum
(validate within tolerance); reduce sparse grads with per-block partials
(bpxe_wgrad_reduce), not float atomics. Novelty: DeltaCNN, Skip-Conv, CBInfer and [14] are
inference-only and FlashRL is fixed; no exact sparse backward with a batch-shared
background found in two searches (not exhaustive).
**First experiment (no new kernels):** dense arm with conv 8x8/4, ReLU, linear (no conv2)
under the time-to-target protocol on Ocean Pong and Breakout, 5 seeds. If steps to target
stay within ~1.3x of the 2-conv CNN, write the sparse kernel; if it degrades like the patch
arm, stop.

### 2. Analytic rasterization into conv1 feature space
Never produce pixels: for each sprite rectangle add g x boxsum(W1) to each overlapping
window via the summed-area table (bilinear for fractional edges) = convolving the
exact-area-coverage render. Gradient: four-corner scatter into a 9x9 accumulator then a 2D
prefix sum. Claim: policy is function-identical to a pixel CNN and deployable on real frames
with the same weights ("train render-less, deploy on pixels"). Cost independent of
resolution: no gain at 52x40 with 1-4-cell sprites, matters at native 210x160. Risks: draw
list may be called privileged state (defence: parity test vs rendered frames); bitmaps
(digits) need run decomposition; keep the table fp32. Novelty: Box Convolutions [26] learn
box filters over images (the reverse); no RL/CNN use of a summed-area table over the
weights found. **First experiment:** offline parity of table-path features vs
`bpxe_conv_fwd` on rendered frames at scales 1, 6, 12 (max error, ns/sample vs resolution).

### 3. Hashed window dictionary (pixel n-tuple network)
Learned table E[hash of quantized 8x8 window content], overlapping at stride 4, background
key factored out; 2-3 tables at different window sizes. Deterministic fixed-point atomics.
Sceptical: vocabulary explosion, no transfer across similar sprites, sparse Adam on rare
rows. **First experiment:** count distinct window contents over 10M frames (Ocean Pong,
Breakout, Atari Pong) at stride 4; drop if > ~1e5 with a heavy tail.

## Citations (agent's status)
1 CoViAR (Wu et al., CVPR 2018) arXiv 1712.00636 verified; 2 Gueguen et al. NeurIPS 2018
verified via search; 3 Xu et al. CVPR 2020 arXiv 2002.12416 verified; 4 DeltaCNN arXiv
2203.03996 verified; 5 Skip-Conv arXiv 2104.11487 ledger; 6 CBinfer arXiv 1704.04313 ledger;
7 RRM arXiv 1802.09723 verified; 8 Sigma-Delta arXiv 1611.02024 verified; 9 Delta Networks
arXiv 1612.05571 verified; 10 SEER arXiv 2103.02886 verified; 11 Submanifold sparse conv arXiv
1706.01307 verified; 12 Minkowski arXiv 1904.08755 verified; 13 SBNet arXiv 1801.02108
verified; 14 Messikommer et al. ECCV 2020 arXiv 2003.09148 verified; 15 Gehrig et al. ICCV
2019 arXiv 1904.08245 verified; 16 Vemprala et al. arXiv 2103.00806 verified; 17 MobileNets
arXiv 1704.04861 memory; 18 XNOR-Net arXiv 1603.05279 verified; 19 Blob-PROST arXiv
1512.01563 abstract verified; 20 n-tuple 2048 (Szubert, Jaskowski CIG 2014) search only; 21
VQ-VAE arXiv 1711.00937 memory; 22 IRIS arXiv 2209.00588 verified; 23 Instant-NGP arXiv
2201.05989 verified; 24 NLE arXiv 2006.13760 verified (glyph detail memory); 25 Deferred
Neural Rendering arXiv 1904.12356 verified; 26 Box Convolutions NeurIPS 2018 verified via
search; 27 Manson and Schaefer analytic rasterization (search hit); 28 OCAtari arXiv
2306.08649 verified; Ivanov et al. Sci. Rep. 2023 (search hit only).
