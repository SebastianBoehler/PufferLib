# Pass 2: GPU kernels and measured break-even for exact batched sparse CNN training (Opus subagent, 2026-12-14)

Read-only research memo. It extends `research_pass2_interdisciplinary.md`, `research_fable_crossfield_encoders.md`,
`research_astra_encoder_designs.md`, `research_pass2_prior_art.md` and CITATIONS.md section D. It does not redo
their novelty arguments. This memo is about kernels: what exists, what it measured, and which code to reuse.

**Effort.** 37 web searches. 31 primary sources opened. Fetch readers return the first ~40k characters
verbatim and a model summary of the rest; claims from that summary are marked **(tail)**. I read nine PDFs
myself, at the pages that matter: Khachatourian (all), PCEngine pp. 1-8, ReSprop pp. 1-2 and 6-7,
ConvNeXt V2 Appendix C and Fig. 6, SIGE Fig. 10 and limitations, Tuteja results, SBNet pp. 6-7, DeltaCNN
Sec. 3.2 and 5, and the Skip-Conv runtime footnote. I also read source code or docs on GitHub for DeltaCNN
and spconv, and the license files of every repo named. Status codes in the
table: **opened** = full text or the relevant section read; **opened (tail)** = key number from the summary
part; **abstract**; **search** = snippet only; **memory**. Numbers marked DERIVED are my arithmetic.

**Repo facts used.** `bpxe_conv_fwd` (`ocean/breakout/breakout_pixels.cu:269`) runs one warp per sample. It
stages the bf16 frame in shared memory, keeps conv1 activations in shared memory, and writes `mm1` (conv1
activations for the backward pass, 120 x 16 bf16 = 3.8 KB/sample) and `flat` (20 x 32 bf16 = 1.3 KB). The
backward (`bpxe_conv_bwd`, line 493) rereads the frame and `mm1` and writes per-block weight-gradient partials
that `bpxe_wgrad_reduce` sums in fixed order. conv1 GEMM is K = 64, N = 16. conv2 is K = 256, N = 32.

## Bottom line

1. **Nobody has built exact, batched, sparse *training* of a small CNN against a dense reference.** The
   closest working systems are the point-cloud engines (spconv 2, TorchSparse++, MinkowskiEngine,
   WarpConvNet). They do exact sparse forward + dgrad + wgrad, batch all samples into one gather-GEMM-scatter
   (the batch index is just a coordinate), and use fp16 tensor cores. But they assume a zero background,
   large point counts and wide channels. Our decomposition maps onto them exactly for the linear part:
   conv(d) on the zero-background delta d *is* a regular (non-submanifold) sparse convolution. What none of
   them has is the shared, spatially varying background, the ReLU re-composition
   relu(bg_pre + delta_pre) - relu(bg_act), and the batch-summed background gradient term.
2. **Measured gains are smaller than pass 2's estimate, and every number comes from wider layers or bigger
   images than ours.** The best packed, fused 2D kernels (SIGE, SBNet) beat dense up
   to 40-75% active sites in fp32 on consumer GPUs. At 10-15% active they reach about 2x, not 5-10x
   (SIGE: 1.9x at 15.5% for one 3x3/128-ch layer, with gather+scatter eating 41% of the sparse time).
   Small networks do worse: EvConv's 83-98% FLOP cuts bought 0.94-1.6x on an RTX 3060. ConvNeXt V2's sparse
   encoder at 40% active gave about 1.05x on its smallest model (3.7M params) and 1.3x on average.
3. **One earlier number was misread.** The "A100 break-even 91-92%" figure (Tuteja et al., used in
   `research_pass2_interdisciplinary.md` Sec. 6) is for *weight* sparsity on CUDA cores. It does not apply
   to active-site sparsity. I checked the PDF: "sparse convolution (sparse weights, dense images)".
4. **Row packing across the batch is the one regime with near-ideal training speedups.** MAE drops 75% of
   tokens: 3.3x fewer FLOPs, 2.8x wall clock. FLIP: 0.28x FLOPs, 0.33x time. These work because the dropped
   units are independent rows of a dense GEMM with no halo. For conv1 at stride 4, an active window *is* an
   im2col row, so conv1 sits in this regime. conv2 inherits a halo (a 20 px receptive field), so it sits in
   the SIGE/SBNet regime.
5. **Expected break-even for us (DERIVED from the closest data): about 30-50% active conv1 windows.** That
   assumes a block gather with halo reuse and cross-minibatch packing. Per-window gathers that lose the 4x
   pixel reuse of overlapping windows drop it to about 15-30%. Expect about 2x per layer at 10-15% active.
   SIGE's latency fits T_sparse ≈ (f + a)·T_dense with a fixed overhead f ≈ 0.3, so the ceiling is 1/f.
   The first microbenchmark from pass 2 is still the right next step. It should report f (the time at
   0% active) as well as the slope; this memo only narrows the prior.

---

## 1. Sparse-convolution engines (gather-GEMM-scatter family)

| System | What is sparse | Fwd / bwd | Measured gain (vs what, size) | HW, precision | Code |
|---|---|---|---|---|---|
| **spconv 2.x** (Yan; traveller59) | Active sites (point/voxel coords, any ndim incl. **SparseConv2d**) | Exact fwd, dgrad, wgrad; regular and submanifold | BENCHMARK.md, A100 fp16: fwd/bwd 13.0/12.4 (120k voxels), 19.9/31.2 (900k voxels); units not stated | Tensor cores need C % 8 == 0 ("multiple of 32 is better"); **fast algorithm only for kernel volume <= 32** | Apache-2.0 |
| **TorchSparse++** (Tang et al., MICRO 2023) | Active sites, 3D | Exact fwd + dgrad + wgrad, autotuned; on A100 binding dgrad and wgrad is best | Training (batch 2, fp16 mixed): 1.16x over SpConv 2.3.5 on A100, 1.27x on 2080 Ti; 4.6-4.8x over MinkowskiEngine. Inference 1.4-1.7x over SpConv 2 | A100, 3090, 2080 Ti, Orin; fp16/tf32/fp32 | MIT |
| **MinkowskiEngine** (Choy et al.) | Active sites, generalized sparse conv | Exact fwd + bwd; no fp16 (per TorchSparse++) | 3->32 ch single conv, ~26k pts, Titan X: fwd 0.093 s, bwd 0.0056 s (k = 3) | Titan X | MIT |
| **Minuet** (Yang et al., EuroSys 2024) | Active sites, 3D | Forward only (no training in the text) | 1.74x end to end over MinkowskiEngine and TorchSparse; map step 15.8x; GMaS 1.39x | 2070S, 2080 Ti, 3090, A100 | Apache-2.0 |
| **PCEngine** (Hong et al., MLSys 2023) | Active sites, 3D | Inference, FP32 | 1.81x op / 1.64x end to end over TorchSparse/SpConv. Separate fused gather-MM-scatter ran at **22.84% GPU utilization**; gather+scatter "up to 40%" of time; fetch-on-demand wins for small channels and small inputs (Fig. 7) | 2080, 3090, FP32 | MIT |
| **Spira** (MLSys 2026) | Voxels | Inference | 1.71x end to end, 2.13x layer-wise over prior engines | GPU | Apache-2.0 |
| **WarpConvNet** (NVlabs) | Active sites | Separate autotuned fwd (AB), dgrad (ABt), wgrad (AtB); `mask_gemm` path "No atomicAdd"; grouped path uses atomicAdd | Grouping "helps least" at C <= 16; `implicit_gemm` recommended for C <= 64 | RTX 6000 Ada in docs | Apache-2.0 |
| **SparseConvNet** (Graham; Graham & van der Maaten 2017) | Active sites, 2D/3D | Training; ground state once per pass (see prior-art memo) | No 2D batched wall clock found | — | BSD |
| **Hackel et al.** (IJCV 2020) | Sparse 3D features (k-selection keeps density fixed) | Sparse backward on GPU, but "stricter" (errors only to non-zero features): **approximate** w.r.t. dense | ScanNet r = 256 "trains more than 10x faster"; conv layer at r = 256, density 0.1: 14x (7x with k-selection). Atomics in global memory hurt "particularly ... at small resolution and high density" (PDF Sec. 4) | Titan Xp, vs TF/cuDNN dense | — |

What transfers:
- **Packing across the batch is standard practice.** In spconv and TorchSparse, the sample index is
  coordinate 0, so one gather-GEMM-scatter serves the whole minibatch. Our "pack the active windows of the
  whole minibatch" is that design with T x B samples.
- **Small channels break the standard dataflow.** PCEngine measured 22.84% utilization for separate fused
  kernels on light workloads; it picks fetch-on-demand (fused, no buffers) for channel pairs up to 64. Our
  C = 1/16/32 is far into that regime. WarpConvNet's docs agree (C <= 64: implicit GEMM; grouping does not
  help at C <= 16).
- **wgrad is where determinism is lost.** None of the engines promise deterministic gradients; the grouped
  paths use atomicAdd. Our per-block partials plus fixed-order reduce (`bpxe_wgrad_reduce`) are already the
  right pattern. WarpConvNet's atomic-free `mask_gemm` is the nearest public precedent for the forward.
- **spconv can't run conv1 on its fast path.** conv1 is 8x8 = kernel volume 64 > 32, which falls back to "a
  slower (and more inaccurate in fp16) algorithm", and conv1 has 1 input channel (not a multiple of 8). conv2
  (4x4 = 16, 16 -> 32 ch) fits the fast path.

## 2. Delta and spatially sparse 2D vision (closest to our frames)

| Work | What is sparse | Fwd / bwd | Measured speedup at what active fraction | HW, precision | Code |
|---|---|---|---|---|---|
| **SIGE** (Li et al., NeurIPS 2022 / T-PAMI) | Edited blocks vs a cached original image (our "background") | Inference only; "does not require any ... extra model training" | Single 3x3/128-ch/256^2 layer: dense 0.78 ms, sparse 0.42 ms at **15.5%** edit (1.9x), gather+scatter 0.17 ms = **41%**. DDPM 3.0x, SD 7.2x, GauGAN 5.6x at ~1% edits. Faster than dense "up to edit ratios between 65% and 75%" on 3090, up to 45% on Core i9. "Limited speedup on convolutions with low resolution" | 3090, 2080 Ti, M1 Pro; **FP32**, batch 1 | BSD-3 |
| **SBNet** (Ren et al., CVPR 2018) | Active blocks from a mask | Inference timings only; Sec. 3.3: gather gradient = scatter, with atomics on overlapping tile edges | Single 3x3 conv at 90% sparsity (Table 1): 3.39x (400x704x24) falling to **0.88x** at 50x88x96; residual blocks: 8.22x down to 1.64x. Fig. 6 (conv-2 residual, 400x704x96, synthetic mask, read off the plot): close to the 1/(1-s) ideal, ~2.3x at 60%, ~4.5x at 80%, ~8x at 90% sparsity. Full detector ~1.4x at 50% (Fig. 7); "does not slow down ... at 50-60%". The submanifold baseline (SparseConvNet) was **0.13-0.85x, slower than dense**, on the same layers | 1080 Ti, TF 1.2 | Apache-2.0 |
| **DeltaCNN** (Parger et al., CVPR 2022) | Thresholded frame deltas, all layers | **Inference only**: no backward in the paper, and the repo's CUDA/PyTorch code has no autograd function (checked `src/deltacnn/sparse_layers.py`, `src/cuda/`) | HRNet 384^2, ~16% tiles active: 3090 3.0x at b = 1, 4.1x at b = 32; "High-end GPUs like the RTX 3090 require larger batch sizes to benefit"; its own dense mode is 0.9x cuDNN at b = 32 | Jetson fp16; 1050/3090 **fp32**; no tensor cores | **CC BY-NC 4.0** |
| **Skip-Convolutions** (Habibian et al., CVPR 2021) | Gated residuals between frames | Training with masks and Gumbel/STE gates (dense compute) | MAC 2.5x -> 1.48x time; 7.9x MAC -> 4.1x time (speed about half the MAC cut), im2col implementation | CPU only (Xeon E5-1620, footnote 3; checked in PDF) | BSD-3-Clause-Clear |
| **DynConv** (Verelst & Tuytelaars, CVPR 2020) | Gated pixels per residual block | Training dense with masks; gather/scatter at inference | Pose: 1.6x at no loss, 2.25x at -0.6%; gather 0.30-0.59 ms and scatter 0.27-0.76 ms vs residual 8-27 ms | GTX 1050 Ti | no license file |
| **EvConv** (Durvasula et al., RA-L 2023) | Zero blocks of event-tensor deltas | Inference only | FLOP cuts of 83-98% gave **0.94-1.6x** across 7 small networks (e.g. RecEVFlowNet 91% fewer FLOPs, 0.94x) | RTX 3060 | — |
| **Khachatourian** (2019) | Changed rectangle since the previous frame | **Training and inference**, Atari, 2 conv + dense layer, REINFORCE | CPU reuse model much faster than dense CPU; **on GPU, "For training, the reuse model was slower than the base GPU model"** | i7-7700K, 1080 Ti | — |

What transfers:
- **SIGE is the closest kernel to our forward.** It caches activations of the original image, gathers
  active blocks with a halo, *stacks them along the batch dimension*, runs a dense conv, then scatters into
  the cached output. It fuses norm and element-wise ops into gather/scatter (Table 3 (tail): sparse conv
  alone 1.6x, with fusion 2.9x). That is our background-referenced design without training and without a
  minibatch of different images.
- **Khachatourian is the only prior on Atari RL training with activation reuse.** Its GPU result is
  negative. It recomputed one bounding rectangle per frame (its Fig. 3: the rectangle is far larger than the
  changed pixels) and did not pack across a batch. It is the cautionary prior to cite.
- **Speed follows MAC savings at only 50-60%** (Skip-Conv) and much worse on small networks (EvConv).
- **Tile granularity sets the real active fraction.** DeltaCNN (Sec. 3.2, PDF): "In the case of even only
  one pixel of a tile being updated, the cost is nearly as high as when all pixels are updated"; tiles with
  >= 5 of 64 active pixels run dense. It also notes one updated pixel grows to 49 after three 3x3 layers.
  For us the unit is the conv1 window (8x8 at stride 4): a 2x2 ball touches 1-4 windows, so count active
  *windows*, not changed pixels, when sweeping the microbenchmark.
- **Resolution matters more than sparsity.** SBNet's gain at fixed 90% sparsity falls from 3.39x to 0.88x
  as the map shrinks from 400x704 to 50x88. Our per-sample maps are 12x10, so the batch-wide packing is
  what has to supply the large GEMM, not the single frame.
- **Event cameras: no GPU *training* kernel found.** EvConv and the 2025 Frontiers sparse operator are
  inference-only, and ESDA is an FPGA design. SparseVoxelDet (2026) trains a detector with spconv but
  reports memory and storage, not training time (search only). Event-RL work densifies events into
  frames (pass 2, Sec. 2).

## 3. Token dropping and packing (the one regime with near-ideal training speedups)

| Work | What is dropped | Training speedup | Why it works / doesn't |
|---|---|---|---|
| **MAE** (He et al., 2021) | 75% of patch tokens before the ViT encoder | 2.8x wall clock (ViT-L, 8-block decoder) for 3.3x fewer FLOPs; 3.5-4.1x with a smaller decoder or ViT-H; 128 TPU-v3 | Tokens are independent rows; "no sparse operations are needed" |
| **FLIP** (Li et al., CVPR 2023) | 50% / 75% of image patches | Time 0.50x / 0.33x at FLOPs 0.52x / 0.28x (256 TPU-v3) | Same |
| **PatchDropout** (Liu et al., WACV 2023) | Random patches | FLOPs and memory 0.5x at keep 0.5; no wall-clock number in the text | Same |
| **ConvNeXt V2 FCMAE** (Woo et al., CVPR 2023) | 60% of 32x32 patches, MinkowskiEngine submanifold conv | vs dense masked conv: **1.3x on average, ~1.05x on Atto (3.7M params) up to ~1.8x on Large** (Fig. 6, RTX A6000, read off the plot); released weights trained dense-masked on TPU | CNNs keep a grid and halos; "sparse convolution libraries ... are not highly optimized for modern hardware" |
| **SparK** (Tian et al., ICLR 2023) | Masked patches, submanifold sparse conv | No speed claim: sparse conv is used "rather than ... speeding up" | — |
| **BERT packing / unpadding** (Graphcore; NVIDIA MLPerf) | Padding tokens across the batch | ~2x when >50% is padding; NVIDIA notes unpadding gives dynamic shapes that clash with CUDA graphs and moved to packing | Our CUDA graph needs a fixed cap plus dense overflow, as pass 2 said |

Code: MAE repo CC BY-NC 4.0 (checked), ConvNeXt-V2 MIT (checked), SparK MIT (checked); FLIP and
PatchDropout code not checked.

Takeaway: ideal packing pays about 85% of the FLOP saving in training (MAE 2.8/3.3). A CNN through a
sparse-conv library pays about 1.05-1.8 of an ideal 2.5 (ConvNeXt V2), and the smallest model gains least.
Our conv1 can be written as row dropping (each active window is one im2col row, no halo inside the GEMM);
conv2 cannot.

## 4. Sparse backprop (sparse gradients, not sparse inputs)

| Work | What is sparse | Exact? | Measured speedup | HW |
|---|---|---|---|---|
| **meProp** (Sun et al., ICML 2017) | Top-k of output gradient | Approximate | CPU 18-69x on backprop; GPU (GTX 1080) synthetic 4.4-36.8x at batch 1024, h = 8192. GPU needs one **unified top-k across the minibatch** so the sparse part stays a dense matrix | Xeon CPU, GTX 1080 |
| **SparseProp** (Nikdan et al., ICML 2023) | Weights (unstructured) | Gradient restricted to the mask | CPU only: backward matches dense at ~90% sparsity, 5x at 99%; end to end 1.2-1.85x | AVX2 CPU |
| **SWAT** (Raihan & Aamodt, NeurIPS 2020) | Top-K weights and activations | Approximate | **Simulated** accelerator: 3.3-5.6x fwd, 3.4-6.3x bwd at 80-90%; GPU runs were dense cuDNN with masks | Simulation |
| **ReSprop** (Goli & Aamodt, CVPR 2020) | Output-gradient components reused from the last iteration | Approximate | 10x fewer backprop FLOPs; 2.5-2.9x *theoretical* training speedup; fine-grained sparsity "reduces computation efficiency on GPUs", hence a proposed accelerator (8x vs 1080 Ti, simulated) | 2080 Ti for accuracy |
| **SparseTrain** (Gong et al., 2020) | ReLU zeros in activations and gradients | Exact | CPU: 1.31-2.19x on non-initial conv layers; "the sparsity cross-over point ... is between 10%-20%" (PDF); 3x3 BWW 3.15x at 90%. BatchNorm kills gradient sparsity | Skylake-X |

None of these is our case. They sparsify gradients or weights and accept approximation, or they get exact
gains only on CPUs. meProp's unified top-k is the same move as our cross-minibatch packing: make the sparse
set shared by the batch so dense GEMMs stay usable.

## 5. Lookup-table convolution (the sprite-table candidate)

| Work | Table holds | Exact? | Training | Measured |
|---|---|---|---|---|
| **LUT-NN** (Tang et al., MobiCom 2023) | Centroid x weight dot products | Approximate (nearest centroid) | Soft-PQ: argmin forward, softmax backward; tables rebuilt every iteration; training is not accelerated | CPU only; "real speedup is less than the FLOPs reduction" |
| **PECAN** (Ran et al., DATE 2023) | Prototype x weight products | Approximate | End to end with softmax/tanh surrogates | Op counts only |
| **DeepGEMM** (Ganji et al., CVPRW 2023) | All products of 2-bit weights x activations | Exact over quantized values | None (inference) | 1.58x end to end vs QNNPACK int8 on x86 |
| **TabConv** (Gupta et al., CF 2024) | Prototype x kernel-slice products | Approximate; some layers kept exact by masking | Retrain after masking; not accelerated | Op counts; tables up to hundreds of MB |
| **Deep Convolutional Tables** (Dekel et al., TNNLS 2024) | Votes indexed by K binary queries | Different function class | Soft relaxation of the index | CPU |

No LUT work supports **exact training with the original conv weights as the parameters**. All of them
either learn the table under a relaxation or freeze it for inference. Our sprite table is exact because
the sprite set is finite: it is a precomputed conv1 response per (sprite, offset), rebuilt from W1 each
update. The weight-gradient-as-histogram backward has no precedent I could find. The nearest relatives
are Instant-NGP's sparse table updates (pass 2) and the bit-plane first layers that pixel-embedding papers
cite (search only).

---

## Answers

### (1) Has anyone built exact batched sparse training for small CNNs?

**No, not found** in 37 searches and 31 opened sources. The pieces exist separately:
- exact sparse fwd + bwd, batched over samples, on tensor cores: spconv 2, TorchSparse++, WarpConvNet
  (3D point clouds, zero background, wide channels);
- a cached reference image with gather/stack-along-batch/scatter: SIGE (inference, one image, fp32);
- activation reuse for Atari RL *training*: Khachatourian 2019 (CPU wins, **GPU slower than dense**);
- a ground state computed once per pass in training: Graham's SparseConvNet (constant background).

The combination of a spatially varying shared background, exactness against the dense CNN including
ReLU masks, batch-packed tensor-core tiles, deterministic wgrad, and tiny 52x40 frames is open. That
matches `research_pass2_prior_art.md` (threat MEDIUM).

### (2) What break-even should we expect on an A100 for our shapes?

No source measures our regime. The closest data, ordered by similarity:

| Source | Regime | Sparse beats dense up to | Speedup at ~10-15% active |
|---|---|---|---|
| SIGE | 2D, cached reference, batch-stacked blocks, fused, fp32, 3090 | 65-75% active; latency linear in edit ratio (Fig. 10). Ablation (2080 Ti): naive tiling 7.6x fewer MACs -> 1.6x; with precomputed norm and fused gather/scatter 2.9x | 1.9x at 15.5% (one 128-ch layer) |
| SBNet | 2D blocks, 1080 Ti | >= 40-50% active ("no slowdown at 50-60%" sparsity); near-ideal for 96-ch residual blocks on 400x704 maps; 0.88x for a single conv on a 50x88 map at 10% active | 2.5-3.4x single conv, ~8x residual block, on large maps |
| DeltaCNN | 2D tiles, 3090 fp32 | n/a (needs b >= 32 on high-end GPUs) | 3-4x network-level at ~16% tiles |
| ConvNeXt V2 / MinkowskiEngine | 2D CNN training, 40% active | — | ~1.05x (Atto) to ~1.8x (Large) at 40% active |
| EvConv | Small 2D nets, 3060 | barely above 1x at any measured point | 0.94-1.6x at 2-17% of FLOPs |
| MAE / FLIP | Independent rows, training | ~linear | 2.8x at 25% kept |

**A simple model that fits SIGE's curve.** SIGE Fig. 10 (PDF, read off the plot) shows latency linear in
edit ratio. For DDPM on a 3090: ~11 ms at 0% edits, ~0.37 ms per percent, dense 37.5 ms. So
T_sparse ≈ f·T_dense + a·T_dense with f ≈ 0.3 (DERIVED). The per-unit cost of active work equals dense,
because packing blocks along the batch keeps the GEMM efficient. All the loss is a fixed overhead f.
Speedup is then 1/(f + a), with break-even at a = 1 - f. With f = 0.3 that gives 3.2x at 1% (SIGE
measured 3.0x at 1.2%), 2.5x at 10% and break-even at 70% (SIGE: 65-75%). For us, **f is the number to
measure first**. It includes the index build, whatever stays dense per sample (the `flat` write, conv2
positions that are always touched, the projection), and the background composite. f, not FLOP
counts, caps the speedup at 1/f.

Two effects move our case relative to these:
- **Tensor-core dense baseline (worse for sparse).** SIGE, SBNet, DeltaCNN and EvConv are fp32 on CUDA
  cores. Our dense kernel uses bf16 `mma.sync`. The A100 tensor-core to CUDA-core gap is 16x (TorchSparse++
  Sec. 6.1). Gather and scatter bytes do not get faster, so break-even moves toward sparser inputs.
- **Memory-bound tiny layers (better for packed sparse, worse for per-window gather).** DERIVED: conv1 is
  2048 FLOP per window over ~160 B (128 B bf16 patch in, 32 B out), about 13 FLOP/B. The A100 ridge is
  about 150-200 FLOP/B. So conv1 cost is bytes, dense or sparse. Dense conv1 reads a ~4 KB bf16 frame
  per sample, which is ~35 B per window thanks to the 4x overlap of 8x8/4 windows. A per-window gather
  reads 64-128 B per active window (u8 or bf16) and loses that reuse. On input bytes alone it breaks even
  at 120·a·(64..128) ≈ 4.2 KB, i.e. a ≈ 27-54%. Saved `mm1` bytes scale with a. Index building, the
  scatter, and compositing with the background pull this down. SIGE measured gather+scatter at 41% of
  sparse time, which takes it to roughly 15-30%. A block gather with halo (SIGE/SBNet style), or computing
  windows straight from the env's sparse cell list, keeps the reuse: input bytes alone then break even
  above 50%, and about 30-50% after the same overheads.

**Prior for the microbenchmark:** conv1 break-even at **30-50% active windows** with block gather and
cross-minibatch packing, **15-30%** with per-window gather; **~2x per layer at 10-15% active**; conv2 lower
because of its halo (Fable: a ball touches 4-9 of 20 positions). That revises pass 2's DERIVED
"break-even near 50%, 5-10x on conv1 at 10-20% active": the break-even part is plausible, the 5-10x is not
supported by any measurement (best measured single-layer number is SIGE's 1.9x at 15.5%). The
sprite-table path is different: it avoids gather/GEMM, so its cost is table reads plus a histogram, and
none of these numbers bound it.

### (3) What code to reuse or cite

| Use | Code | License | Note |
|---|---|---|---|
| **Correctness and timing oracle for the delta term** conv(d), fwd + dgrad + wgrad, batched | spconv 2 `SparseConv2d` (regular, not SubM) | Apache-2.0 | docs: "equivalent to perform dense convolution when you convert SparseConvTensor to dense". conv2 fits the fast path; conv1 (volume 64, IC = 1) does not, so time conv1 only as a slow-path oracle |
| Batch-stacked block gather, fused scatter, precomputed norm | SIGE | BSD-3 | Closest forward design; cite; read `sige/cuda` before writing the gather |
| Gather/scatter with overlapping tiles and the gather gradient | SBNet | Apache-2.0 | Gradient of gather = scatter with atomics at overlaps: replace the atomics with fixed-order partials |
| Sorted map building without hash tables | Minuet | Apache-2.0 | Segmented sort; our counting sort over T x B x 120 windows is simpler |
| Atomic-free forward GEMM, per-shape autotune, separate AB/ABt/AtB | WarpConvNet | Apache-2.0 | Precedent for "no atomicAdd" and for treating wgrad as its own tuned kernel |
| Fused gather-MM-scatter for small channels | PCEngine | MIT | Small-C dataflow choice (fetch-on-demand) |
| dgrad/wgrad binding, split dataflows | TorchSparse++ | MIT | Training autotuner design; cite for 16x TC vs CUDA-core gap |
| Cite only | DeltaCNN | CC BY-NC 4.0 | Non-commercial: do not copy into MIT PufferLib; no backward anyway |
| Cite only | Skip-Conv (BSD-3-Clause-Clear), DynConv and meProp (no license file: all rights reserved), Khachatourian | — | Related work and the negative GPU prior |

---

## Citations

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| TorchSparse++: Efficient Training and Inference Framework for Sparse Convolution on GPUs, Tang et al., 2023 | https://arxiv.org/abs/2311.12862 ; https://github.com/mit-han-lab/torchsparse | Exact sparse training on GPUs; dgrad/wgrad binding; 1.16x over SpConv 2 on A100 at batch 2 | kernel design, related work | opened (~80% verbatim) + README |
| spconv 2.x (Yan et al.; traveller59/spconv), 2018-2024 | https://github.com/traveller59/spconv | Batched exact sparse conv incl. SparseConv2d; TC needs C % 8; fast path only kernel volume <= 32 | oracle for conv(d) | opened (README, USAGE, PERFORMANCE_GUIDE, BENCHMARK, conv.py class list) |
| MinkowskiEngine / 4D Spatio-Temporal ConvNets, Choy et al., 2019 | https://nvidia.github.io/MinkowskiEngine/benchmark.html | Generalized sparse conv fwd/bwd timings; used by ConvNeXt V2 | related work | opened (benchmark page) |
| Minuet: Accelerating 3D Sparse Convolutions on GPUs, Yang et al., 2024 | https://arxiv.org/abs/2401.06145 ; https://github.com/UofT-EcoSystem/Minuet | Sorted map build, padding-efficient GEMM grouping; inference only | map building | opened (~88% verbatim) |
| Exploiting Hardware Utilization and Adaptive Dataflow for Efficient Sparse Convolution in 3D Point Clouds (PCEngine), Hong et al., 2023 | https://proceedings.mlsys.org/paper_files/paper/2023/file/8e3e27d07b3f663b7f85c819b9692163-Paper-mlsys2023.pdf | 22.84% utilization on light workloads; fetch-on-demand for small C; gather+scatter up to 40% | small-channel dataflow | opened (PDF pp. 1-8) |
| Spira: Exploiting Voxel Data Structural Properties for Efficient Sparse Convolution, 2026 | https://arxiv.org/abs/2511.20834 | Latest engine, inference only | related work | search |
| WarpConvNet (NVlabs), 2025-2026 | https://nvlabs.github.io/WarpConvNet/user_guide/sparse_convolutions_internals/ | AB/ABt/AtB as separate tuned kernels; atomic-free mask_gemm; C <= 16 guidance | kernel design | opened (2 doc pages) |
| Submanifold Sparse Convolutional Networks / SparseConvNet, Graham & van der Maaten, 2017 | https://github.com/facebookresearch/SparseConvNet | Training with a ground state | related work (see prior-art memo) | search (license checked) |
| Inference, Learning and Attention Mechanisms that Exploit and Preserve Sparsity in CNNs, Hackel et al., 2018/2020 | https://arxiv.org/abs/1801.10585 | GPU sparse backward ("stricter", approximate); >10x on 3D; weak at small resolution | related work | opened (HTML + PDF Sec. 4) |
| Efficient Spatially Sparse Inference for Conditional GANs and Diffusion Models (SIGE), Li et al., 2022/2023 | https://arxiv.org/abs/2211.02048 ; https://github.com/lmxyy/sige | Cached reference + batch-stacked block gather + fused scatter; 1.9x at 15.5%; break-even 65-75% on 3090; weak at low resolution | forward kernel design; break-even; the f + a latency model | opened (v1 verbatim; v4 PDF Fig. 10, ablation, limitations) |
| SBNet: Sparse Blocks Network for Fast Inference, Ren et al., 2018 | https://arxiv.org/abs/1801.02108 ; https://github.com/uber-research/sbnet | Block gather/scatter; gather gradient = scatter + atomics; 0.88x on small maps; submanifold baseline slower than dense | kernel design; break-even | opened (HTML + PDF pp. 6-7) |
| DeltaCNN: End-to-End CNN Inference of Sparse Frame Differences in Videos, Parger et al., 2022 | https://arxiv.org/abs/2203.03996 ; https://github.com/facebookresearch/DeltaCNN | Inference-only delta CNN; tile granularity rule; 3090 needs large batch; fp32; CC BY-NC | related work (cite, don't copy) | opened (HTML + PDF Sec. 3.2/5 + source grep) |
| Skip-Convolutions for Efficient Video Processing, Habibian et al., 2021 | https://arxiv.org/abs/2104.11487 | MAC cut 7.9x -> 4.1x time, CPU only | related work | opened (HTML + PDF footnote 3) |
| Dynamic Convolutions: Exploiting Spatial Sparsity for Faster Inference, Verelst & Tuytelaars, 2020 | https://arxiv.org/abs/1912.03203 | Gather/scatter overhead table; trained with dense masks | related work | opened |
| EvConv: Fast CNN Inference on Event Camera Inputs, Durvasula et al., 2023 | https://arxiv.org/abs/2303.04670 | 83-98% FLOP cut -> 0.94-1.6x on small nets | break-even caution | opened (~75% verbatim) |
| Reusing Convolutional Activations from Frame to Frame to Speed up Training and Inference, Khachatourian, 2019 | https://arxiv.org/abs/1909.05632 | Atari RL training with reuse: GPU slower than dense | negative prior; related work | opened (full PDF) |
| Masked Autoencoders Are Scalable Vision Learners, He et al., 2021 | https://arxiv.org/abs/2111.06377 | Row dropping: 2.8x wall clock for 3.3x FLOPs | packing analogy for conv1 | opened |
| Scaling Language-Image Pre-training via Masking (FLIP), Li et al., 2023 | https://arxiv.org/abs/2212.00794 | 0.33x time at 0.28x FLOPs | packing analogy | opened |
| PatchDropout: Economizing Vision Transformers Using Patch Dropout, Liu et al., 2023 | https://arxiv.org/abs/2208.07220 | FLOP/memory halving; no wall clock | related work | opened |
| ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders, Woo et al., 2023 | https://arxiv.org/abs/2301.00808 | Sparse-conv CNN training only ~1.05-1.8x at 40% active (A6000) | break-even for small CNNs | opened (incl. Appendix C, Fig. 6 PDF) |
| Designing BERT for Convolutional Networks (SparK), Tian et al., 2023 | https://arxiv.org/abs/2301.03580 | Sparse conv for masking, not for speed | related work | opened |
| Efficient Sequence Packing without Cross-contamination (v1: "Packing: Towards 2x NLP BERT Acceleration"), Krell et al. (Graphcore), 2021 | https://arxiv.org/abs/2107.02027 | Cross-sample packing ~2x at >50% padding | packing analogy | search (title from memory) |
| ESDA: A Composable Dynamic Sparse Dataflow Architecture for Efficient Event-based Vision Processing on FPGA, 2024 | https://arxiv.org/abs/2401.05626 | Event sparse conv lands on FPGAs, not GPUs | event-camera note | search |
| No Dense Tensors Needed: Fully Sparse Object Detection on Event Voxel Grids (SparseVoxelDet), 2026 | https://arxiv.org/abs/2603.21638 | Event detector trained with spconv; memory numbers only | event-camera note | search |
| High-efficiency sparse convolution operator for event-based cameras, Frontiers in Neurorobotics, 2025 | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11936924/ | Claims first sparse conv faster than dense on event data (inference) | event-camera note | search |
| Boosting MLPerf Training Performance with Full-Stack Optimization, NVIDIA blog | https://developer.nvidia.com/blog/boosting-mlperf-training-performance-with-full-stack-optimization/ | Unpadding = dynamic shapes vs CUDA graphs | fixed cap + overflow | search |
| meProp: Sparsified Back Propagation, Sun et al., 2017 | https://arxiv.org/abs/1706.06197 | Unified top-k across the minibatch keeps dense GEMMs | packing analogy; related work | opened (+README) |
| SparseProp: Efficient Sparse Backpropagation, Nikdan et al., 2023 | https://arxiv.org/abs/2302.04852 | CPU backward break-even ~90% weight sparsity | related work | opened |
| Sparse Weight Activation Training (SWAT), Raihan & Aamodt, 2020 | https://arxiv.org/abs/2001.01969 | Speedups only on a simulated accelerator | related work | opened (overheads in tail) |
| ReSprop: Reuse Sparsified Backpropagation, Goli & Aamodt, 2020 | https://openaccess.thecvf.com/content_CVPR_2020/papers/Goli_ReSprop_Reuse_Sparsified_Backpropagation_CVPR_2020_paper.pdf | Fine-grained backward sparsity doesn't pay on GPUs | related work | opened (PDF pp. 1, 2, 6, 7) |
| SparseTrain: Leveraging Dynamic Sparsity in Training DNNs on General-Purpose SIMD Processors, Gong et al., 2020 | https://arxiv.org/abs/1911.10175 | Exact ReLU-sparsity training on CPU; cross-over 10-20%; BN removes it | related work | opened (HTML + PDF Sec. 5) |
| Sparse GPU Kernels for Deep Learning (Sputnik), Gale et al., 2020 | https://arxiv.org/abs/2006.10901 | Weight-sparse SpMM beats dense from 71% sparsity on V100 | weight-sparsity contrast | opened |
| Theoretical and Empirical Analysis of Sparse Convolution, Tuteja et al., 2026 | https://arxiv.org/abs/2611.17212 | A100 91-92% break-even is for **weight** sparsity, CUDA cores, 256^2, N = 32 | correction to pass-2 Sec. 6 | opened (PDF text) |
| LUT-NN: Empower Efficient Neural Network Inference with Centroid Learning and Table Lookup, Tang et al., 2023 | https://arxiv.org/abs/2302.03213 | Soft-PQ training; approximate; CPU | sprite-table related work | opened (sections 1-3; eval in tail) |
| PECAN: A Product-Quantized Content Addressable Memory Network, Ran et al., 2022/2023 | https://arxiv.org/abs/2208.13571 | Learned prototype tables, approximate | sprite-table related work | opened (training details in tail) |
| DeepGEMM: Accelerated Ultra Low-Precision Inference on CPU Architectures using Lookup Tables, Ganji et al., 2023 | https://arxiv.org/abs/2304.09049 | Exact LUT over quantized values; inference only | sprite-table related work | opened |
| TabConv: Low-Computation CNN Inference via Table Lookups, Gupta et al., 2024 | https://arxiv.org/abs/2404.05872 | PQ tables; huge memory | sprite-table contrast | opened (results in tail) |
| Deep Convolutional Tables: Deep Learning without Convolutions, Dekel, Keller, Bar-Hillel, 2024 | https://arxiv.org/abs/2304.11706 | Table-indexed layers trained by soft relaxation | sprite-table related work | search |
| Pixel Embedding: Fully Quantized CNN with Differentiable Lookup Table, 2024 | https://arxiv.org/abs/2407.16174 | First-layer LUT with a differentiable table | sprite-table related work | search |
| Differentially Encoded Observation Spaces for Perceptive RL, 2023 | https://arxiv.org/abs/2310.01767 | Frame-difference replay compression slows PPO by 5% | related work | search |

## Summary

1. No exact, batched, sparse *training* kernel for small CNNs was found; spconv/TorchSparse++ train exactly and pack across the batch but assume a zero background, so the background/delta split and ReLU re-composition are ours to build.
2. Measured active-site break-evens sit at 40-75% active for packed, fused 2D kernels (SIGE, SBNet), all fp32 with wide channels; small networks gain least (EvConv 0.94-1.6x, ConvNeXt V2 Atto ~1.05x at 40% active).
3. Prior for our A100 microbenchmark: conv1 break-even ~30-50% active (block gather + cross-minibatch packing), ~2x at 10-15% active, capped at 1/f by the fixed overhead f; the "91-92%" A100 figure was weight sparsity and should be dropped.
4. Reuse spconv `SparseConv2d` (Apache-2.0) as the oracle for conv(d) (conv2 on its fast path, conv1 off it), borrow SIGE (BSD-3) and SBNet (Apache-2.0) gather/scatter designs, and cite but don't copy DeltaCNN (CC BY-NC, no backward).
5. No LUT conv supports exact training with the original weights (LUT-NN, PECAN, TabConv approximate; DeepGEMM inference-only), so the sprite table with a histogram wgrad is new and is not bounded by these gather/scatter break-evens.
