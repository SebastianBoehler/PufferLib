# Pass-2 lead searches (main session, 2026-12-14)

Searches I ran myself while the delegated memos were in progress. They target the novelty
questions that decide the paper. "Checked" is honest: `snippet` means I only saw the search
engine's extract, not the paper, so treat it like an abstract at best.

## What the searches say

- **Delta methods break during training.** O'Connor and Welling (Temporally Efficient Deep
  Learning with Spikes, 2017) say the quantized-change approach approximates a trained
  network but "breaks down" when the weights change over time. That is the problem with
  previous-frame caching in a learner. A *shared-background* reference doesn't need cached
  activations from the previous frame, so it doesn't have this problem. Cite this as the
  motivating limitation.
- **Inference-only reuse is crowded:** DeltaCNN (accumulate updates through linear convs,
  static camera), MotionDeltaCNN (moving camera costs 40-60% of the FLOP savings),
  Skip-Convolutions (gated residual frames), EVA2 (warp activations by motion; it argues
  delta updates "do not address the primary efficiency bottlenecks"), Event Neural
  Networks, SparseTem. None of them trains through the sparse path.
- **Training-side relatives are approximate:** Sideways (DeepMind, 2020) overwrites
  activations as new frames arrive, so gradients are not exact. Delta Activation Layer
  (Yousefzadeh and Sifalakis) trains for activation sparsity at some accuracy cost. Neither
  gives exact dense-equivalent gradients.
- **No hit for "exact sparse conv training against a background, in RL"** across
  several phrasings. Absence in search is weak evidence; the prior-art delegate does the
  adversarial pass.
- **Sparse conv speed is hard on GPUs:** a 2025 Frontiers paper claims the *first* sparse
  conv operator that beats dense conv inference speed on event-camera data. That supports
  the interdisciplinary memo's point that published break-even sparsity is high, and that
  batching active windows across the minibatch is the part that would need to be new.
- **Box filters / SATs as learnable layers exist:** Burkov and Lempitsky (NeurIPS 2018)
  and Zhang, Halber and Rusinkiewicz (2019, sub-pixel-correct gradients) learn box
  sizes and offsets on images. Our candidate C is different: it computes ordinary conv1
  features of *rendered rectangles* analytically from per-filter SATs, without
  rendering. Cite both as the SAT-in-CNN lineage.
- **Rendering-aware lookup:** the closest hits are MobileNeRF (precompute the encoder and
  store it) and a tile-aware emulator upscaler that caches per-map outputs (cartouche
  PR #33, a hobby project). No RL encoder that indexes conv responses by sprite was
  found.
- **Pixel vs state wall-clock in 2025-2026:** MSPR (pixels about 30% slower than state
  per run on an RTX 4090), SAGE (arXiv 2612.11022, notes state SAC has the highest
  throughput), PixelBrax (GPU rendering in JAX to remove host transfers; no parity
  claim). None claims parity.
- **Encoder architecture SOTA for model-free Atari:** Hadamax (NeurIPS 2025) gives +80%
  over PQN's Nature CNN by using Hadamard products of parallel GELU layers and max-pool
  downsampling, at extra compute. It's an accuracy result, not a wall-clock one. Note that
  "Hadamard" there means elementwise products, not a fixed Walsh-Hadamard transform. No
  paper found that uses a fixed Walsh-Hadamard basis as an RL encoder.
- **Object-centric speed:** SCoBots trained in 7.5 h vs 10.8 h for deep agents on
  average, but slower on object-heavy games (Kangaroo); its concept extraction runs on
  the CPU. OCAtari's RAM extraction is cheap; extraction from pixels is slow.

## Direct checks of the three sources design B now rests on (web-fetch, 2026-12-14)

- **Graham 2014** (HTML v1, Sec. 2.3): "the ground state is generally non-zero because of bias
  terms"; one row per layer for it plus one per active site. Backprop: "Similar data
  structures can be used in reverse order". Exactness vs dense conv is implied by the
  memoization framing, not stated. The ground state is spatially constant (justified by
  translational invariance of an all-zero input). No dense-vs-sparse timings; ~6% active
  sites at l=6 (Sec. 3.1.1). So a *position-varying* reference is our generalization, and
  a background-subtracted input makes Graham's constant ground state apply directly.
- **PrefixFlow** (Li et al., SIGOPS ATC 2026, arXiv 2606.01143 v4): prefix forward once,
  suffixes accumulate gK/gV, one prefix backward; "prefix backward is linear in gK/gV"
  (Sec. 3.1). Parity: |x-y| <= 1e-3 + 1e-2 max(|x|,|y|) (Sec. 5.2.1); 100-step replay RMSE
  ~1.24e-5. 1.90x end to end (Qwen3-8B GRPO, 8x H20, prefix ratio ~95%); "suffix-dominated
  splits gain little". Partly from the fetch tool's summary past the first 40k characters.
- **Norton 2026** (arXiv 2611.29752): abstract verbatim, frozen random encoder on Pong:
  "On unaltered screens none of the agents reached a training score of 18 in 50 million
  steps. With the subtraction all did within 5 million." Per-game mean screen. Trained
  encoders were tested too (summary, Table 4): centred 1.67-2.29M steps to 18 vs unaltered
  2.83-4.64M, one run per encoder, six encoders. Breakout: no clear effect. No wall-clock.
  This makes "background-subtracted input" a cheap first experiment that might also save
  steps on Pong, not only enable sparsity.

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Spatially-sparse convolutional neural networks, Graham, 2014 | https://arxiv.org/abs/1409.6070 | constant ground state once per layer; sparse train path | design B closest prior | opened (HTML v1, Sec. 2.3, 3.1.1) |
| PrefixFlow, Li et al., ATC 2026 | https://arxiv.org/abs/2606.01143 | shared-part forward once, accumulated grads, one backward; parity protocol | design B backward + parity test | opened (first 40k chars verbatim, rest summary) |
| Why Units Die in the Layer After a Frozen Random Encoder, Norton, 2026 | https://arxiv.org/abs/2611.29752 | mean-screen subtraction: frozen Pong reaches 18 in <5M; trained 1.67-2.29M vs 2.83-4.64M | background-subtracted input experiment | opened (abstract verbatim, tables via summary) |
| Emergent Sparsity in Frozen Random CNN Feature Extractors, Norton, 2026 | https://arxiv.org/abs/2607.26059 | frozen random encoder baseline; no subtraction experiment | frozen-encoder arm | opened (partly summary) |

## Sources

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Temporally Efficient Deep Learning with Spikes, O'Connor & Welling, 2017 | https://arxiv.org/abs/1706.04159 | delta coding breaks when weights change: motivates background reference over previous-frame cache | related work, design B motivation | snippet |
| Sideways: Depth-Parallel Training of Video Models, Malinowski et al., 2020 | https://arxiv.org/abs/2001.06232 | approximate activation reuse during video training | related work (approximate training reuse) | snippet |
| EVA2: Exploiting Temporal Redundancy in Live Computer Vision, Buckler et al., 2018 | https://arxiv.org/abs/1803.06312 | motion-compensated activation reuse; argues deltas miss the real bottleneck | related work, kernel-cost argument | snippet |
| MotionDeltaCNN, Parger et al., 2022 | https://arxiv.org/abs/2210.09887 | camera motion eats 40-60% of delta savings | related work; Atari scrolling games caveat | snippet |
| Skip-Convolutions for Efficient Video Processing, Habibian et al., 2021 | https://arxiv.org/abs/2104.11487 | gated residual-frame convs | related work | snippet (already in sec. A-C) |
| SparseTem, 2024 | https://arxiv.org/abs/2410.20790 | temporal continuity in CNN video encoders | related work | snippet |
| Event Neural Networks, Dutson et al., 2022 | https://arxiv.org/abs/2112.00891 | event-style sparse updates for frame CNNs | related work | snippet |
| Delta Activation Layer (Yousefzadeh & Sifalakis), 2021 | https://arxiv.org/abs/2107.07305 | training for temporal activation sparsity (approximate) | related work | snippet |
| High-efficiency sparse convolution operator for event-based cameras, 2025 (Frontiers) | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11936924/ | claims first sparse conv faster than dense on event data: break-even is hard | kernel-design discussion | snippet |
| Deep Neural Networks with Box Convolutions, Burkov & Lempitsky, 2018 | https://papers.nips.cc/paper/7859-deep-neural-networks-with-box-convolutions | learned box filters via integral images | design C lineage | snippet |
| Accelerating Large-Kernel Convolution Using Summed-Area Tables, Zhang, Halber & Rusinkiewicz, 2019 | https://arxiv.org/abs/1906.11367 | SAT conv with correct sub-pixel gradients | design C lineage | snippet |
| MobileNeRF (via Neural Rendering hardware review), Chen et al., 2023 | https://arxiv.org/abs/2208.00277 | precompute and store an encoder's output | design C/lookup analogy | snippet (via review 2402.00028) |
| MSPR: Multi-scale Predictive Representations for GCRL, 2026 | https://arxiv.org/abs/2605.09364 | pixel vs state run time, ~30% overhead | related work (pixel-state gap) | snippet |
| State-Assisted Guidance for Efficient Visual RL (SAGE), 2026 | https://arxiv.org/abs/2612.11022 | state SAC has highest throughput | related work | snippet |
| PixelBrax, 2025 | https://arxiv.org/abs/2502.00021 | end-to-end GPU pixel RL in JAX | related work (systems) | snippet |
| Hadamax Encoding, Kooi, Yang & François-Lavet, NeurIPS 2025 | https://arxiv.org/abs/2505.15345 | strongest model-free Atari encoder; accuracy, extra compute | baseline encoder candidate; related work | snippet |
| Interpretable Concept Bottlenecks to Align RL Agents (SCoBots), Delfosse et al., 2024 | https://arxiv.org/abs/2401.05821 | object-centric training time vs deep agents | related work (object lists vs pixels) | snippet |
| OCAtari, Delfosse et al., 2023 | https://arxiv.org/abs/2306.08649 | RAM object extraction cheap, pixel extraction slow | related work | snippet |
| OCCAM: Deep RL via Object-Centric Attention Masking, 2025 | https://arxiv.org/abs/2504.03024 | mask non-object pixels before the CNN; reports lower sample complexity and better robustness on Atari | background-subtracted input experiment (closest learned-masking prior) | snippet |
| SPIRL: salient patch selection with MAE background separation, 2024 | https://arxiv.org/abs/2402.03329 | separate background from moving objects, keep salient patches | related work (patch selection) | snippet |
| Don't Look Twice: Faster Video Transformers with Run-Length Tokenization, Choudhury et al., NeurIPS 2024 | https://arxiv.org/abs/2411.05222 | drop static patches during training; 30% (NeurIPS PDF) or 40% (arXiv abstract) fine-tuning speedup | related work (approximate static-patch dropping); cite the NeurIPS figure | snippet |
| JAXtari: High-Throughput and Easy-to-Modify ALE, NeurIPS 2026 | https://arxiv.org/abs/2610.23650 | 100M frames PPO on one A100 in under an hour; pixel + object observations | systems baseline / competitor | snippet |
| A Differentiable Atari VCS, 2026 | https://arxiv.org/abs/2606.22447 | different "Jaxtari" numbers (3M steps/s, GTX 1080 Ti): name clash, check before citing | footnote | snippet |
| TResNet: High Performance GPU-Dedicated Architecture, Ridnik et al., WACV 2021 | https://arxiv.org/abs/2003.13630 | space-to-depth stem instead of strided conv, because low-FLOP layers are memory-bound on GPUs | dense baseline: conv1 8x8/4 rewritten as space-to-depth (4x4 -> 16 ch) + 2x2 conv removes our im2col pass; strengthens the fair baseline | snippet |
| No More Strided Convolutions or Pooling (SPD-Conv), Sunkara & Luo, 2022 | https://arxiv.org/abs/2208.03641 | SPD + non-strided conv for low-res images and small objects | same as above; small-sprite argument | snippet |
| Improving Computational Efficiency in Visual RL via Stored Embeddings (SEER), Chen et al., 2021 | https://arxiv.org/abs/2103.02886 | freeze encoder early, store latents, drop encoder fwd/bwd from updates | design D / frozen-encoder wall-clock prior | snippet |
| Impoola: The Power of Average Pooling for Image-Based Deep RL, 2025 | https://arxiv.org/abs/2503.05546 | global average pooling shrinks the projection; Impala-CNN beats Nature-CNN | encoder-architecture related work; projection cost | snippet |
| Background-modeling-based coding for surveillance video (background reference prediction), Zhang et al., IEEE TIP 2014 | https://idm.pku.edu.cn/__local/C/B0/FC/F0CA27B409E95E59F7DE080BBDA_B2F4ACB5_6539FE.pdf | codecs keep a modeled background picture as a long-term reference and code frames as background differences: the codec analogue of designs G and B | intro/related work (interdisciplinary motivation) | snippet |
| Optimizing hierarchical prediction in HEVC with a background G-picture, IEEE TIP 2014 | (PKU IDM PDF via search) | background as long-term reference can hurt foreground blocks: analogue of per-env reference drift on Breakout | discussion of Breakout's changing background | snippet |
| Motion background modeling for moving-camera surveillance coding, IEEE TMM 2018 | https://doi.org/10.1109/TMM.2018.2829163 | running-average background with global motion compensation | future work: scrolling games | snippet |
| Effective Image Differencing with ConvNets for Real-time Transient Hunting (TransiNet), Sedaghat & Mahabal, 2018 | https://arxiv.org/abs/1710.01422 | astronomy: template subtraction then CNN; learned differencing | intro analogy for background-subtracted CNN input | snippet |
| Tucker et al. 2017, CNN on reference-subtracted optical images | https://academic.oup.com/mnras/article/472/3/3101/4093080 | CNNs work well on difference images | intro analogy | snippet |
| There's no difference: CNNs for transient detection without difference imaging, 2022 | https://arxiv.org/abs/2203.07390 | bypass subtraction; subtraction is the bottleneck there (opposite cost structure to ours: our background is free and exact) | discussion | snippet |
