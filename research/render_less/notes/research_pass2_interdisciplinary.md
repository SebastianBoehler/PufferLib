# Pass 2: mechanisms from other fields for a cheaper learned pixel encoder (Opus subagent, 2026-12-14)

Read-only research memo. It extends `research_fable_crossfield_encoders.md`,
`research_astra_encoder_designs.md`, `research_opus_interdisciplinary.md` and CITATIONS.md
sections A-D, and does not repeat them. 39 web searches; 28 primary sources opened (most
as partial HTML, 2 abstract-only), the rest search-only or memory, as marked in the table.
Numbers marked DERIVED are my arithmetic, not measurements.

**Repo facts used** (`ocean/breakout/breakout_pixels.cu`, defines at lines 47-68): conv1 is
8x8/4, 1->16 channels (GEMM K = 64); conv2 is 4x4/2, 16->32 (K = 256). At 52x40 that is
~120 conv1 and ~20 conv2 positions: conv1 ~123k MAC, conv2 ~164k MAC, projection
640->128 ~82k MAC per sample (DERIVED; matches Astra's 573k fwd FLOPs and Fable's ~370k
MAC). conv1 is only ~33% of encoder MACs, so any conv1-only trick is capped at ~1.5x on the
encoder.

**Main new finding:** the GPU break-even sparsities in the literature (78-92% for
unstructured sparse conv, SBNet "no slowdown at 50-60%") were measured on one image or
small batches at large resolution. Our case is the reverse: tiny frames, minibatches of
thousands of frames. If active windows are compacted *across the minibatch*, the work
lands in full tensor-core tiles, and break-even should be set by gather/scatter bytes,
not MMA efficiency. No source measures this regime. It is the first microbenchmark to run.

---

## 1. Video coding and compressed-domain learning

**Intuition.** Codecs code one reference (I-frame) and then only what changed (residuals,
motion vectors, skip flags for unchanged blocks). Compressed-domain learners feed those
signals to the network and skip decoding.

**What the sources show.**
- The gain comes from skipping the decode, not from a cheaper network. dos Santos et al.:
  "the speed-up obtained by partially decoding the images is outweighed by the increase in
  the computational cost" (Sec. IV); their DCT ResNet costs 5.40 vs 3.86 GFLOPs.
  Gueguen et al.: 1.77x faster than ResNet-50 at about the same accuracy (abstract; they
  removed the first stage). Park & Johnson (JPEG ViT): up to 39.2% faster per *training*
  iteration on ViT-Ti, mostly from decode.
- Motion vectors can be dropped. Battash et al. use I-frame + accumulated residuals only:
  128 vs 401 GFLOPs against DMC-Net, with a small loss (HMDB51 66.9 vs 69.6 RGB).
- 2026 codec-guided reuse is approximate. CodecSight keeps a patch when its motion-vector
  score is >= 0.5 and reuses KV elsewhere, giving 3.0-5.4x time-to-first-token with up to
  4.64 pp quality loss. The paper calls reuse "approximate".
- Learned codecs (DCVC line) condition on temporal context instead of subtracting a
  prediction, and DCVC-FM periodically refreshes the reference to stop error drift
  (search only).

**Transfer.** (a) The env's changed-cell list is a per-cell *skip flag*. FlashRL already
consumes it for a fixed DCT. Use it to drive an exact learned sparse path (Sec. 6, top
transfer 2). (b) Keep residual-only: never feed sprite velocities (motion vectors). They are
privileged and Battash shows them unnecessary. (c) Codec I-frame refresh maps onto Breakout's
changing background. Keep a per-env reference whose conv1 activations are recomputed only on
brick events. This is exact (a recompute, not drift), and costs one dense conv1 per brick
event per env, plus one per env per weight update.

**Cost/benefit.** No new speed beyond Fable's sprite-delta. The value is the framing and the
evidence that the decode skip is the win. For us that means skipping frame materialization,
transpose and H2D, not DCT-domain conv.
**Risk.** A DCT-input encoder adds nothing over the learned patch arm (dos Santos). Don't build one.

## 2. Event cameras, delta and sigma-delta networks

**Intuition.** Send only signed changes, and update downstream state only where something
changed. Sigma-delta is exact when unquantized. Thresholded deltas are approximate.

**What the sources show.**
- Training *for* temporal sparsity multiplies the savings. Delta Networks (Neil et al.,
  TIDIGITS): converting a trained GRU gives 2.2x op reduction at 95% accuracy; training
  with deltas in the loop gives 8x at 98%; adding an L1 cost on changes gives 11.9x at 97%
  (op counts, not GPU time; search extract of the paper). Yousefzadeh & Sifalakis report
  ~3x more activation sparsity from a trainable delta layer on UCF101 (abstract).
- Event-RL in practice densifies. Souissi et al. (2024) stack 3 event frames (5 ms each)
  into ResNet-18s with no compute numbers. 2026 event-policy papers (search only) also
  report no GPU-throughput gains.
- Sparse event backbones struggle on GPUs. Qin (2026) found five ways of exploiting spike
  sparsity all lose to dense conv on an Apple M3 (search extract). event2vec (2025) argues
  tokenization, not sparse conv, is the GPU-friendly route (search only).

**Transfer.** The env emits exact events for free: changed cells with polarity. Two concrete uses:
(a) **ON/OFF polarity split** of the residual (as in retina and DVS) into two input channels,
so the encoder sees sign without a learned subtraction. This is cheap and exact.
(b) **Activation-change penalty** (Neil's L1 on deltas) on conv1 outputs against the
background activations, to shrink the set of conv2 positions that change. This is only a
*speed* knob, never an exactness one, because the sparse path stays exact at any sparsity.
But a delta is exactly zero only where both pre-activations are ReLU-dead or the receptive
field is unchanged, so the penalty pushes features toward ReLU-dead around sprites, which is
exactly where the signal is.

**Cost/benefit.** (a) is cheap. (b) cuts conv2 support only if features die, and I expect
it to hurt sample efficiency.
**Risk.** (b) trades learning for speed: run it as an ablation only.

## 3. Graphics: tiles, G-buffers, rasterization, atlases, integral images

**Intuition.** Renderers bin primitives to screen tiles so that each tile processes only the
primitives that touch it (tile-based deferred shading; Vello's sparse strips and per-tile
command lists). Sprite engines draw from a texture atlas: a finite set of bitmaps at integer
offsets. Integral images make box sums O(1).

**What the sources show.** Zhang, Halber & Rusinkiewicz: SAT box filters cost "equivalent to
conventional 4x4 convolution" per pixel, independent of size, with gradients for box
position through bilinear corner interpolation (Eq. 3-4). They report no timings. Vello
moved coarse rasterization partly to the CPU and calls GPU-driven binning open research
(slides, search only).

**Transfer: the feature-space sprite atlas.** This generalizes Fable/Astra's SAT design from
rectangles to arbitrary bitmaps.
- conv1 is linear before the ReLU. A sprite s (delta bitmap d_s = sprite minus the
  background under it) at offset (dy, dx) relative to a conv1 window contributes
  R[s,dy,dx,:] = sum over the overlap of W1[:,y,x] d_s(y-dy, x-dx).
- The table R has (8+h-1)(8+w-1) entries x 16 channels per sprite: a 2x2 ball has 81
  entries, a 2x8 paddle 135 (DERIVED). It is rebuilt once per weight version in ~40k MAC
  total, which is negligible.
- Forward: conv1 pre-activation = background pre-activation + a few table lookups per
  sprite-window pair (~4-9 windows per small sprite at stride 4). That is ~300 adds per
  Pong frame instead of 123k MAC (DERIVED).
- **Backward is a histogram.** dR[s,dy,dx,:] = sum of upstream conv1 gradients over all
  (sample, window) pairs with that key. Then dW1 = sum over keys of dR (x) d_s-patch: one
  ~200-key x 64 x 16 GEMM *per minibatch*, not per sample. Accumulate the histogram per block
  in shared memory (200 x 16 fp32 = 12.8 KB) and reduce in fixed order (as
  `bpxe_wgrad_reduce` already does), so the result is deterministic.
- Tile binning supplies the (sprite, window) pairs: one warp per env, a cell bitmask.
- G-buffers (render object ids, learn one embedding per id) are the NetHack-glyph route. They
  change the function class (OCAtari critique), so keep them as a baseline only.

**Cost/benefit.** conv1 forward and backward become near-free and frame storage disappears.
The encoder speedup is capped by conv2 + projection (~67% of MACs) unless combined with
Sec. 5's bottleneck.
**Risk.** Needs the draw list (render-less only; the emulator Atari port has no sprite list,
so use Sec. 4's content-keyed variant). Overlapping sprites break additivity: fall back to a
dense window where two sprite footprints intersect. bf16 sums differ from rendering then
convolving, so validate within tolerance (parity test vs `bpxe_conv_fwd`).

## 4. Neural fields, hashing and lookup-table networks

**Intuition.** Replace arithmetic with indexed reads of learned or precomputed tables.

**What the sources show.**
- Instant-NGP: L = 16 levels, T = 2^14-2^24 entries, F = 2. Colliding samples' "gradients
  average", and training "over 8x faster, due to the sparsity of updates" (Fig. 2 caption).
- LUT-NN: soft-PQ centroids (argmin forward, softmax with learned temperature backward),
  trained end to end. ResNet18 FLOPs fall 0.555 -> 0.098 G, yet "the real speedup is less
  than the FLOPs reduction due to the unfriendly support for table lookup in hardware". CPU
  only; no GPU numbers. Accuracy ranges from +1.98% to -2.42%.
- TabConv: PQ tables for convs, retrained with a priority mask. Arithmetic falls 36.5% /
  25.8% / 99.4% (ResNet-18 CIFAR-10 / CIFAR-100 / MNIST) at >= 93% of original performance;
  table memory grows from 11.7 MB to 343 MB (summary of the later sections).
- LBCNN: fixed sparse binary filters plus a learned 1x1 mix, 9-169x fewer learnable
  parameters (search only). AdderNet: no CUDA kernels, GPU speed never measured (search only).

**Transfer.** LUT-NN's centroids are approximate because image content is continuous. Ours
is not: the sprite vocabulary is finite, so **the atlas in Sec. 3 is LUT-NN with exact
centroids**. For pixel-only envs (emulator Atari), key the table by a hash of the quantized
8x8 window delta and verify the full key on hit, so the lookup stays exact; on a miss,
compute dense. That is Fable's hashed dictionary, but used as an exact *cache* of conv1
responses (rebuilt each weight version), not as a learned embedding. It inherits CNN
generalization instead of n-tuple brittleness. Our tables are KB-sized and live in shared
memory, which sidesteps LUT-NN's "lookups are hardware-unfriendly" problem (that was about
MB tables in DRAM or cache).
**Cost/benefit.** Exact, and as cheap as the atlas when the hit rate is high. First measure
the distinct-window count (Fable's experiment 3).
**Risk.** Hit rate collapses with sub-cell motion or noise. Multiplication-free nets: reject,
because tensor cores do MACs anyway.

## 5. Neuroscience and vision science

**Intuition.** The retina compresses through a narrow optic nerve, foveates, and signals
change (transient cells, ON/OFF). Predictive coding forwards only prediction errors.

**What the sources show.**
- Lindsey et al. tested retinal bottlenecks of N_BN = 1, 2, 4 channels (32 = no bottleneck).
  With a deep "cortex" the bottlenecked retina becomes quasi-linear and keeps the scene
  (var. expl. 0.9 at N_BN = 1); with a shallow one it turns into nonlinear feature detectors.
  Accuracy rises with bottleneck width and depth (Fig. 1D, qualitative).
- Glimpses: Querido et al. process 86% fewer pixels (4,800 vs 33,600). Pong ties (20.06 vs
  20.03) but SpaceInvaders drops (596 vs 900); no wall-clock reported. Goransson & Krueger:
  log-polar input cut image data 5x at similar Pong/Breakout scores (search only).
- PredNet forwards only error units (search only). No compute savings were measured.

**Transfer.** **Narrow conv1 output (16 -> 4 channels) as an "optic nerve".** conv2's K drops
from 256 to 64, so conv2 goes 164k -> 41k MAC. The atlas shrinks 4x, and so do the per-cell
delta storage and the sparse gather bytes. Encoder total goes ~370k -> ~154k MAC dense
(conv1 31k + conv2 41k + projection 82k), and to ~123k with the atlas (DERIVED; the
projection then dominates, so shrink conv2 OC next).
This is a dense experiment with no new kernels. It also tests whether encoder FLOPs matter
for wall clock at all. Foveation: our frames are already 52x40, and learned gaze costs
samples (SUGARL, Querido), so skip it. Predictive coding beyond a zero-order (background)
prediction adds nothing once the sparse path is exact.
**Risk.** Our "cortex" is shallow (conv2 + MLP + MinGRU), so Lindsey predicts a lossy
nonlinear retina. Sample efficiency may drop like the patch arm's. That is why the cheap
dense test comes first.

## 6. Hardware: when sparsity and low precision pay on a GPU

| Mechanism | Measured gain in source | Regime of the measurement | Our case (A100, K = 64/256, N = 16/32) |
|---|---|---|---|
| 2:4 weight sparsity | cuSPARSELt BERT-Large GEMMs 1.3-1.6x (M,K >= 1024, N = 16384); end-to-end pretraining 1.18-1.21x (RTX 3090, summary) | Large GEMMs; "the larger the workload is, the more that sparsity can help" | <= 2x on MMA issue only; our kernels are load/im2col-bound, so expect < 1.1x. Masks need SR-STE-style training. **Skip** |
| 2:4 activation sparsity | FFN up to 1.3x fwd+bwd; backward is harder because GPUs only accelerate sparsity along the reduction dimension | LLM FFN, Squared-ReLU | Our activations are not 2:4-shaped. **Skip** |
| Unstructured sparse conv | Break-even ~78-90% (V100, batch 128); A100 ~91-92% (OC 64-128), max 1.65x at 98% vs PyTorch dense | Large images (256^2) | Irrelevant: use compaction, not sparse formats |
| Block-gather sparse conv (SBNet) | "Does not slow down ... at 50-60%"; 3.39x / 2.47x at 90% (synthetic); 2.7x full detector | 400x704 maps, 1080Ti, inference only | **The pattern to copy**, but gather across the minibatch (see below) |
| Delta video CNN (SparseTem, on DeltaCNN) | 1.57-1.79x vs cuDNN (EfficientDet), 4.72x CRNN, 2x RTX 4090 | Inference only | Confirms the inference-only gap |
| FP8 | 1.3-1.5x on H100 LLM training | Large GEMMs | **A100 has no FP8 tensor cores** (from memory; FP8 arrived with Hopper) |
| INT8 | A100 peak 624 TOPS vs 312 bf16 (datasheet); Jetfire 1.42x per transformer block (RTX 4090) | Dynamic quantization overhead dominates small K | Pixel deltas are a small palette (exact in int8), but weights are not. < 1.2x, inexact. Low priority |
| TMA / async copy | TMA frees registers and address math; no small-tile measurement found | Hopper+ only | A100: `cp.async` multistage instead of the current one-deep register prefetch in `bpxe_bwd_load`. Modest; profile first |
| Persistent / megakernel | Launch ~2.1 us per kernel (1.3 us with CUDA graphs, H100); Llama-1B megakernel ~2.5x vs vLLM at batch 1; but separate kernels with PDL were 5.7% faster than an ordered persistent kernel (2026) | Batch-1 decode, latency-bound | We already use CUDA graphs. 10 kernels x 1.3 us is < 1% of a ms-scale step (DERIVED). Only matters at small env counts |

**Cross-minibatch compaction (the key point).** Every break-even above comes from a regime
where the sparse kernel must still fill tensor-core tiles from *one* image. We have T x B
frames per minibatch, each with a handful of changed conv1 windows. Gather the active
(sample, window) rows into a dense [n_active x 64] matrix and run the same `mma.sync` path.
MMA efficiency is unchanged. The overhead is index building (deterministic counting sort, no
atomics) plus the gather and scatter: 128 B in and 32-64 B out per active window, against
dense im2col reads. My estimate is break-even near 50% active and ~5-10x on conv1 at 10-20%
active (DERIVED, unmeasured; this is the microbenchmark to run before any kernel).

## 7. Token pruning and merging

**What the sources show.** Training speedups appear only when tokens are physically
removed. ToMe gives a 1.5x training speedup for DeiT-S (1552 vs 930 im/s, -0.4 acc, Table 4)
and up to 2x for MAE video fine-tuning. EViT fuses inattentive tokens into one weighted token:
+50% throughput at keep rate 0.7 (DeiT-S, -0.3 acc); ~20% fewer training GPU-hours (summary,
unverified). DynamicViT prunes by attention *masking* during training, so it gains at
inference only (+40% throughput, abstract). STTS: 33-46% fewer FLOPs, within 0.7%.
Eventful Transformers: 2-4x at inference, approximate outputs, and the gate is not trained.
ResidualViT: 2.5x, but the ViT is frozen.

**Transfer.** EViT's fused token maps exactly onto our static background: one *precomputed*
background token, plus tokens only for changed 8x8 patches (1-6 of 35 at 52x40), fed to a
small attention or DeepSets pool. A fixed cap K with a dense overflow fallback keeps tensor
shapes static for CUDA graphs. The selection is exact (the env says what changed), so ToMe's
similarity matching is unnecessary.
**Cost/benefit.** ~6x fewer tokens than a 35-patch encoder (DERIVED).
**Risk.** The non-overlapping patch arm already cost 2-3x more steps (MILESTONE1.md), and
ViTs trail CNNs in pixel RL (Tao et al. 2022, ledger). Ranked below the CNN-preserving
transfers.

---

## Top 3 transfers, ranked

1. **Feature-space sprite atlas = exact LUT conv1 with a histogram backward** (graphics
   atlas + LUT-NN + integral images). conv1 forward becomes a few table adds per sprite and
   its weight gradient one tiny GEMM per minibatch; no frames are stored. For emulator
   Atari, the same tables are keyed by verified window hashes. *First experiment:* offline
   parity and ns/sample of atlas vs `bpxe_conv_fwd`/`bpxe_conv_bwd` on Ocean Pong and
   Breakout frames, then the distinct-window count for Atari Pong.
2. **Cross-minibatch compaction of skip-flagged windows** (codec skip blocks + SBNet), as the
   kernel for Fable's exact sprite-delta path at conv1 and conv2. It turns the literature's
   78-92% break-even into what should be ~50% (unverified). *First experiment:* a
   microbenchmark sweeping the active fraction 5-100% at T x B = 64k frames, compacted
   gather + mma vs the dense kernel, forward and backward.
3. **Retinal bottleneck (16 -> 4 conv1 channels)** (Lindsey et al.). A dense change with no
   new kernels: conv2 MACs fall 4x, and the atlas and gather bytes shrink with it. It also
   measures how much encoder FLOPs matter to steps/s. *First experiment:* time-to-target on
   Ocean Pong and Breakout, 5 seeds, against the 16-channel CNN. Proceed if steps-to-target
   stays within 1.3x.

Not recommended: 2:4 / FP8 / INT8, megakernels (already graph-launched), DCT-domain
inputs, learned gaze, multiplication-free nets, motion-vector inputs.

## Citations

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Theoretical and Empirical Analysis of Sparse Convolution, Tuteja et al., 2026 (SC'26 workshop) | https://arxiv.org/abs/2611.17212 | A100 sparse-conv break-even ~91-92%, max 1.65x at 98% | break-even discussion (Sec. 6) | opened (partial HTML; Fig. 5 values from summary) |
| When deep learning models on GPU can be accelerated by taking advantage of unstructured sparsity, Pietroń & Żurek, 2020 | https://arxiv.org/abs/2011.06295 | Sparse path only pays above ~78-90% | Sec. 6 | opened (partial HTML) |
| Exploiting NVIDIA Ampere Structured Sparsity with cuSPARSELt, Busato & Pool, 2020 | https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/ | 2:4 GEMM 1.3-1.6x on large BERT GEMMs | reject 2:4 | opened (full) |
| Accelerating Transformer Pre-training with 2:4 Sparsity, Hu et al., 2024 | https://arxiv.org/abs/2404.01847 | End-to-end 2:4 training only ~1.2x | reject 2:4 | opened (partial; Table 11 from summary) |
| Accelerating Transformer Inference and Training with 2:4 Activation Sparsity, Haziza et al., 2025 | https://arxiv.org/abs/2503.16672 | Backward sparsity is hard (reduction-dim only) | reject 2:4 | opened (full HTML) |
| SBNet: Sparse Blocks Network for Fast Inference, Ren et al., 2018 | https://arxiv.org/abs/1801.02108 | Gather active blocks into dense tiles; no slowdown at 50-60% | top transfer 2 | opened (~75% HTML) |
| Exploiting Activation based Gradient Output Sparsity to Accelerate Backpropagation in CNNs, Sarma et al., 2021 | https://arxiv.org/abs/2109.07710 | Backward sparsity gains only on a simulated accelerator | related work (training-side sparsity) | opened (partial) |
| SparseTem, Wang et al., 2024 | https://arxiv.org/abs/2410.20790 | DeltaCNN-style 1.57-1.79x on RTX 4090, inference only | related work | opened (partial) |
| ResidualViT for Efficient Temporally Dense Video Encoding, Soldan et al., 2025 | https://arxiv.org/abs/2509.13255 | I-frame features + residual tokens, 2.5x, frozen ViT | related work (token path) | opened (partial) |
| CATS: Combined Activation and Temporal Suppression, Zhu et al., WACV 2024 | https://openaccess.thecvf.com/content/WACV2024/papers/Zhu_CATS_Combined_Activation_and_Temporal_Suppression_for_Efficient_Network_Inference_WACV_2024_paper.pdf | Train with delta-sparsity penalty | Sec. 2 ablation | search only (403 on fetch) |
| Training for temporal sparsity in deep neural networks, Yousefzadeh & Sifalakis, 2021 | https://arxiv.org/abs/2107.07305 | Trainable delta layer, ~3x activation sparsity | Sec. 2 ablation | abstract (search extract) |
| Delta Networks for Optimized Recurrent Network Computation, Neil et al., ICML 2017 | https://arxiv.org/abs/1612.05571 | Training with deltas/L1 on changes: 2.2x -> 8x -> 11.9x op savings | Sec. 2 ablation | search extract (fable opened earlier) |
| Faster Neural Networks Straight from JPEG, Gueguen et al., NeurIPS 2018 | https://papers.nips.cc/paper/2018/hash/7af6266cc52234b5aa339b16695f7fc4-Abstract.html | 1.77x vs ResNet-50 by skipping decode + stage 1 | related work | abstract only |
| RGB no more: Minimally-decoded JPEG Vision Transformers, Park & Johnson, 2023 | https://arxiv.org/abs/2211.16421 | Training gains come from skipped decoding (up to 39.2%) | related work | opened (partial) |
| CNNs for JPEGs: A Study in Computational Cost, dos Santos, Sebe, Almeida, 2020/2023 | https://arxiv.org/abs/2012.14426 | DCT input is not cheaper per se | reject DCT-domain arm | opened (partial) |
| Mimic The Raw Domain, Battash et al., 2020 | https://arxiv.org/abs/1911.08206 | I-frame + residuals, no motion vectors | residual-only input | opened (most of text) |
| CodecSight, Zou et al., 2026 | https://arxiv.org/abs/2604.06036 | Codec signals pick patches to recompute; 3-5.4x but approximate | contrast for exact skip flags | opened (partial) |
| Deep Contextual Video Compression (DCVC), Li, Li, Lu, 2021; DCVC-FM, 2024 | https://arxiv.org/abs/2109.15047 ; https://arxiv.org/abs/2402.17414 | Conditional coding; periodic reference refresh | per-env reference refresh (Breakout) | search only |
| LUT-NN, Tang et al., MobiCom 2023 | https://arxiv.org/abs/2302.03213 | Precomputed centroid x weight tables, soft-PQ training; lookups slower than FLOPs suggest | top transfer 1 (exact centroids) | opened (partial) |
| TabConv: Low-Computation CNN Inference via Table Lookups, Gupta et al., CF 2024 | https://arxiv.org/abs/2404.05872 | PQ tables for conv; big table memory | Sec. 4 contrast | opened (partial) |
| Local Binary Convolutional Neural Networks, Juefei-Xu, Boddeti, Savvides, CVPR 2017 | https://arxiv.org/abs/1608.06049 | Fixed sparse filters + learned 1x1 mix | fixed-front-end baseline | search only |
| AdderNet, Chen et al., CVPR 2020 | https://arxiv.org/abs/1912.13200 | Multiplication-free conv; no GPU kernels | rejected | search only |
| Accelerating Large-Kernel Convolution Using Summed-Area Tables, Zhang, Halber, Rusinkiewicz, 2019 | https://arxiv.org/abs/1906.11367 | Box-filter gradients via bilinear SAT corners | top transfer 1 (rectangle case) | opened (partial) |
| Instant Neural Graphics Primitives, Müller et al., SIGGRAPH 2022 | https://arxiv.org/abs/2201.05989 | Sparse table updates (8x faster); collisions average gradients | hashed-key atlas | opened (partial; fable opened earlier) |
| MarioNette: Self-Supervised Sprite Learning, Smirnov et al., NeurIPS 2021 | https://arxiv.org/abs/2104.14553 | Learn a sprite dictionary from game frames | atlas for envs without a draw list | search only |
| Vello sparse strips (Levien talk + README), 2025 | https://skia.googlesource.com/external/github.com/linebender/vello/+/refs/heads/main/sparse_strips | Per-tile command lists, coarse binning | sprite-to-window binning | search only |
| Deferred Rendering for Current and Future Rendering Pipelines, Intel (Lauritzen), 2010 | https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html | Tile-based culling in compute shaders | sprite-to-window binning | search only |
| Token Merging: Your ViT But Faster, Bolya et al., ICLR 2023 | https://arxiv.org/abs/2210.09461 | Physical token reduction gives training speedup (1.5x DeiT-S) | token path (Sec. 7) | opened (partial) |
| Not All Patches are What You Need (EViT), Liang et al., ICLR 2022 | https://arxiv.org/abs/2202.07800 | Fuse dropped tokens into one token | background token | opened (partial) |
| DynamicViT, Rao et al., NeurIPS 2021 | https://arxiv.org/abs/2106.02034 | Masked pruning in training gives no training speedup | Sec. 7 lesson | abstract only |
| Efficient Video Transformers with Spatial-Temporal Token Selection (STTS), Wang et al., ECCV 2022 | https://arxiv.org/abs/2111.11591 | Differentiable top-K token selection | Sec. 7 | opened (partial) |
| Eventful Transformers, Dutson, Li, Gupta, ICCV 2023 | https://arxiv.org/abs/2308.13494 | Update only changed tokens; approximate; untrained gate | Sec. 7 contrast | opened (partial; ledger had abstract) |
| A Unified Theory of Early Visual Representations from Retina to Cortex, Lindsey, Ocko, Ganguli, Deny, ICLR 2019 | https://arxiv.org/abs/1901.00945 | Narrow retinal bottleneck (1-4 ch) | top transfer 3 | opened (partial) |
| Learning to Perceive in Deep Model-Free RL, Querido, Sardinha, Melo, 2023 | https://arxiv.org/abs/2301.03730 | Glimpses: 86% fewer pixels, Pong tie, SpaceInvaders worse | reject learned gaze | opened (partial; GBAC tables from summary) |
| Learning Actions and Control of Focus of Attention with a Log-Polar-like Sensor, Göransson & Krueger, 2023 | https://arxiv.org/abs/2309.12634 | Log-polar input, 5x less data on Pong/Breakout | related work | search only |
| Deep Predictive Coding Networks (PredNet), Lotter, Kreiman, Cox, ICLR 2017 | https://arxiv.org/abs/1605.08104 | Forward only prediction errors | related work | search only |
| Leveraging Event Streams with Deep RL for End-to-End UAV Tracking, Souissi, Fradi, Papadakis, 2024 | https://arxiv.org/abs/2410.14685 | Event RL densifies events into frames | related work | opened (full) |
| event2vec, 2025 | https://arxiv.org/abs/2504.15371 | Events as tokens for GPU efficiency | token path related work | search only |
| Qin, spike sparsity on SIMD hardware (Temporal Aggregated Convolution), 2026 | https://arxiv.org/abs/2603.13810 | Five sparse-spike methods lose to dense conv | Sec. 2 caution | search extract |
| Look Ma, No Bubbles! Low-Latency Megakernel for Llama-1B, Spector et al., 2025 | https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles | Launch cost ~2.1 us (1.3 us with graphs) | Sec. 6 (reject megakernel) | opened (full) |
| Understanding GPU Megakernels: Why Residency Can Mislead, Qiang et al., 2026 | https://arxiv.org/abs/2611.00495 | Separate kernels with PDL beat ordered persistent by 5.7% | Sec. 6 | opened (partial) |
| Jetfire: INT8 Transformer Pretraining, Xi et al., ICML 2024 | https://arxiv.org/abs/2403.12422 | INT8 training 1.42x per block | Sec. 6 (low priority) | search extract |
| When and Why to Use TMA, 2026 | https://arxiv.org/abs/2610.34907 | TMA vs cp.async characterization | Sec. 6 | search only |
| NVIDIA A100 datasheet | https://images.nvidia.com/data-center/a100/a100-datasheet.pdf | bf16 312 / int8 624 TOPS, 2x with 2:4 | Sec. 6 | search extract |
