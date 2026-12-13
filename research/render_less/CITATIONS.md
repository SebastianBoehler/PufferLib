# Citations ledger: Render Less, Learn Faster?

Every external idea that shaped a design choice, with where it shows up. Add an
entry when a paper changes code, an experiment arm or a reporting choice.

"Checked" names who read the source. `gpt63` = `notes/research_gpt63_sota.md`,
`opus` = `notes/research_opus_interdisciplinary.md` (both mark each quantitative
claim VERIFIED/UNVERIFIED; see those files for page and table locators). `memory`
means cited from background knowledge and not yet re-read for this project:
check it before it goes into a paper.

## A. Already shaped code or method

| Work | Link | What we took | Where | Checked |
|---|---|---|---|---|
| Suarez, PufferLib 2.0 (RLC 2025); PufferLib 5.0 source | https://rlj.cs.umass.edu/2025/papers/Paper151.html ; github.com/PufferAI/PufferLib @ 64e45702 | Platform: Ocean Breakout, native CUDA trainer, built-in perf timers (`eval_env`, `eval_copy`, `eval_model`, `train_*`) | whole pilot | opus (paper), us (code) |
| Mnih et al., Human-level control through deep RL (Nature DQN), 2015 | https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf | Conv stem shape (8×8 stride 4 → 4×4 stride 2), luminance (grayscale) single-channel input | `ocean/breakout/breakout_pixels.cu`, `breakout_pixels.h` | gpt63 |
| ITU-R BT.601 luma coefficients | memory | Gray levels = 0.299R + 0.587G + 0.114B of the display colors | `breakout_pixels.h` (`BPX_*` constants) | memory |
| Squint (fast visual RL for sim-to-real), 2026 | https://arxiv.org/pdf/2602.21203v2 | Rendering high and area-downsampling beat direct low-res rendering at 16², so sampling quality is a confound. We render **direct but exactly area-averaged** (box filter), so low-res and crop arms share one anti-aliased sampling model | `breakout_pixels.h` rasterizer; parity reference check | gpt63 |
| Shang & Ryoo, Active-Gym / SUGARL, NeurIPS 2023 | https://proceedings.neurips.cc/paper_files/paper/2023/file/20e6b4dd2b1f82bc599c593882f67f75-Paper-Conference.pdf | Learned crops are taken from full observations, so rendering is never skipped. That motivates our crop == direct-window invariant, tested bit-exact now so the follow-up can isolate renderer savings | `bpx_render_window`, parity check 3 | gpt63, opus |
| Huang et al., Cleanba, 2023 (named in PufferLib's `async` option) | memory | Rollout/learner overlap means per-stage timers overlap in wall time. We profile both `async=1` (production) and `async=0` (serial breakdown) | `scripts/baseline_job.sh` | memory |
| Feng et al., Were RNNs All We Needed? (minGRU), 2024 | memory | PufferLib's recurrent core; we feed single frames and rely on recurrence for velocity instead of frame stacking | pixel encoder → stock MinGRU | memory |
| Agarwal et al., Deep RL at the Edge of the Statistical Precipice (rliable), NeurIPS 2021 | https://arxiv.org/pdf/2108.13264v4 | Seeds, IQM, bootstrap CIs, and reporting runs that never reach the target | evaluation plan (README) | gpt63 |
| Henderson et al., Deep Reinforcement Learning that Matters, AAAI 2018 | https://arxiv.org/abs/1709.06560 | Results and hyperparameter choices vary strongly across random seeds, so a config picked on one seed is a noisy pick. Motivated amendment 9's screen: three sweep candidates retrained on seeds 2-4 (disjoint from the eval seeds 73-77) before the confirmation run; the seed-1 winner reached 2/3 at best | `PROTOCOL.md` amendment 9, `sweep_best.py --candidates` | memory |
| Parger et al., DeltaCNN, CVPR 2022; Habibian et al., Skip-Convolutions, CVPR 2021; Cavigelli et al., CBinfer; dirty-rectangle / damage-region rendering (classic 2D graphics practice) | https://arxiv.org/abs/2203.03996 ; https://arxiv.org/abs/2104.11487 ; https://arxiv.org/abs/1704.04313 | Change-based compute on mostly static frames. We apply it to the renderer, not the CNN: the env caches the state its frame shows and re-renders only windows covering the old/new ball and paddle and changed bricks, byte-identical to a full render (checked on every replay step). The dirty-tile *transfer* (Arm Mali transaction elimination, opus) remains a follow-up | `breakout_pixels.h` (`bpx_render_dirty`), `tests/parity.c` check 0 | opus (papers), memory (dirty rectangles) |
| Suarez, PufferLib `SKILL_ISSUES.md` style guide @ 64e45702; public posts on benchmarking (engineering-4.0 blog, X) | github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/SKILL_ISSUES.md ; https://puffer.ai/blog/engineering-4.0/ | Report time to a predeclared score on held-out evals, not steps/s; matched settings; style rules for the upstream extraction | `PROTOCOL.md`, `scripts/ttt_job.sh` | us (style guide), user (posts) |
| Fisch, FlashRL ("Road to FlashRL", posts 1-5, Dec 2026) | https://github.com/codingfisch/flashrl ; https://codingfisch.github.io/2026/12/09/flashrl5.html | Target to beat: Pong "from pixels" in ~1 s (RTX 5090) with a **fixed** 8×8 patch DCT (8 coeffs/patch) on 52×40 gray frames, embedded incrementally from changed pixels, MLP policy. Motivated the cheap patch encoder arm: same patch geometry idea, but a **learned** linear embedding, so the policy still learns from raw pixels (Suarez's objection to the fixed transform). Their comparison was against rl_games/EnvPool at very different sample budgets | `breakout_pixels.cu` (`-DBPXE_PATCH`), ttt `patchcu*` arms | us (post, via fetch) |
| Dosovitskiy et al., An Image is Worth 16x16 Words (ViT patch embedding), ICLR 2021 | https://arxiv.org/abs/2010.11929 | Non-overlapping patch → linear embedding as the first layer | `-DBPXE_PATCH` encoder | memory |
| Fast and Data Efficient RL from Pixels via Non-Parametric Value Approximation (DCT features), 2022 | https://arxiv.org/abs/2203.03078 | Fixed low-frequency 2D DCT coefficients as an image representation for RL: the fixed-feature baseline a learned patch embedding should be compared against | follow-up arm (not built) | search result only |
| Chetlur et al., cuDNN: Efficient Primitives for Deep Learning, 2014 (implicit-GEMM convolution) | https://arxiv.org/abs/1410.0759 | Convolution as a GEMM whose operand tiles are gathered on the fly from the input instead of materialized by im2col. Our fused encoder kernels do this in shared memory for both convs, forward and backward | `bpxe_conv_fwd`, `bpxe_conv_bwd` in `breakout_pixels.cu` | memory |
| NVIDIA PTX ISA, `mma.sync.aligned.m16n8k16` (bf16, fp32 accumulate); Suarez's inline-PTX entity encoder in PufferLib `ocean/minimal/minimal.cu` | https://docs.nvidia.com/cuda/parallel-thread-execution/index.html ; github.com/PufferAI/PufferLib @ 64e45702 | Fragment layouts and the inline-PTX style (no CUTLASS/WMMA templates, CUDA C) for the fused kernels | `breakout_pixels.cu` (`bpxe_mma`) | us (code), gpt63 + opus (design reviews) |
| NVIDIA PTX ISA, `ldmatrix.sync.aligned` (`.x2/.x4`, `.trans`); CUDA C++ Programming Guide, shared-memory bank layout | https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix ; https://docs.nvidia.com/cuda/cuda-c-programming-guide/ | Warp-cooperative loads of mma A/B fragments from shared memory (one row address per lane; `.trans` for the transposed operands of the weight-gradient GEMMs). Row strides padded to 16-byte multiples (24/40 bf16) so the lane row addresses hit distinct banks | `bpxe_ldsm4`, `bpxe_ldsm2t`, `BPXE_BACT_S`, `BPXE_W2T_S` | us (code, PTX docs from memory) |
| Software pipelining / multi-stage prefetch of GEMM tiles (as in CUTLASS's multistage mainloop; Kerr et al., CUTLASS, NVIDIA GTC 2018 and the CUTLASS docs) | https://github.com/NVIDIA/cutlass/blob/main/media/docs/efficient_gemm.md | Load the next tile from global memory into registers while the current tile computes, store to shared memory after the barrier. We use a register (not `cp.async`) prefetch, one tile deep | `bpxe_bwd_load` in `bpxe_conv_bwd` | memory |
| Fixed-order partial-sum reduction for deterministic GPU gradients (common practice, e.g. deterministic modes in cuDNN/PyTorch) | memory | Per-block fp32 weight-gradient partials summed in block order instead of float atomics, so repeated backward passes are bit-identical (checked by the encoder gate) | `bpxe_conv_bwd`, `bpxe_wgrad_reduce` | memory |
| glibc `rand_r` (stdlib/rand_r.c) | https://codebrowser.dev/glibc/glibc/stdlib/rand_r.c.html | Three-step LCG; Pong's serve bit is bit 16 of the third state. Ported exactly so the GPU Pong env replays the CPU env bit for bit | `ocean/pong/pong.cu` (`pong_reset_round`) | gpt63, opus (design reviews; opus checked 8M draws) |

## B. Shapes the follow-up arms (not built yet)

| Work | Link | Relevance | Checked |
|---|---|---|---|
| FOVI-Dex, 2026 (closest prior art) | https://fovi-dex.github.io/assets/paper.pdf | Direct foveated rendering for RL: 17.23 vs 27.74 h to curriculum level 50, but environments/GPU and tokens changed together. Our design separates those effects | gpt63 |
| JAXtari, 2026 | https://arxiv.org/pdf/2610.23650v1 | Native low-res full-frame pixel RL reference (Breakout ≈ 20 min / 100M decisions on A100). A reference point, not a matched number | gpt63 |
| Dalton et al., CuLE (GPU Atari), 2019/2020 | https://arxiv.org/pdf/1907.08467v2 | Separate emulation and raster kernels allow skipping renders; lower training FPS still reached score 18 faster. Throughput ≠ time to learn | gpt63 |
| MuJoCo Playground, 2025 | https://arxiv.org/pdf/2502.08844v1 | Stage-by-stage time split (render 6–18%, updates 57–91%), the model for our profile table | gpt63 |
| Weng et al., EnvPool, NeurIPS 2022 | https://arxiv.org/pdf/2206.10558v2 | Step/inference/train breakdown methodology | gpt63 |
| Petrenko et al., Sample Factory, ICML 2020 | https://arxiv.org/pdf/2006.11751v2 | Sim FPS vs training FPS ratio; overlap hides renderer time | gpt63 |
| Shacklett et al., Large Batch Simulation for Deep RL, ICLR 2021 | https://arxiv.org/abs/2103.07013 | Resolution × batch interaction in batched rendering | gpt63, opus |
| Rosenzweig et al., Madrona batch renderer, SIGGRAPH Asia 2024 | https://madrona-engine.github.io/madrona-renderer.pdf | GPU batch rendering; a GPU-rendered baseline removes the H2D cost that crop arms might "win" on | opus |
| Mnih et al., Recurrent Models of Visual Attention (RAM), 2014 | https://arxiv.org/abs/1406.6247 | Glimpse networks: learned crop + low-res periphery | opus |
| Guenter et al., Foveated 3D Graphics, SIGGRAPH Asia 2012; Patney et al. 2016 | https://www.microsoft.com/en-us/research/publication/foveated-3d-graphics | Foveated rendering savings | opus |
| Meta fixed vs eye-tracked foveated rendering docs; UploadVR Quest Pro test | https://developers.meta.com/horizon/documentation/native/android/os-fixed-foveated-rendering/ | Fixed foveation captures most of the gain (26–36% vs 33–45%), so the fixed crop + periphery arm is a strong baseline | opus |
| Albert et al., Latency Requirements for Foveated Rendering, ACM TAP 2017 | https://research.nvidia.com/publication/2017-09_latency-requirements-foveated-rendering-virtual-reality | Gaze can lag 20–40 ms harmlessly. Idea: choose the next crop in the same forward pass (one-step-lagged gaze), so there is no extra pass or sync | opus |
| Kim, Ohmura & Kuniyoshi, Gaze-based dual resolution imitation, RA-L 2021 | https://arxiv.org/abs/2102.01295 | Glance-and-focus: 8.1× fewer MACs, 27.7× less training time at 1280×720; smaller upside at our 576×330 | opus |
| Grossman & Plancher, Differentially Encoded Observation Spaces, ICRA 2024 | https://arxiv.org/abs/2310.01767 | Frame differencing cuts storage 14×, but post-render differencing still pays for rendering | gpt63, opus |
| Touvron et al., FixRes, 2019; Leclerc et al., FFCV, CVPR 2023 | https://arxiv.org/abs/1906.06423 ; https://arxiv.org/abs/2306.12517 | Low-to-high resolution curriculum as a cheap extra arm | opus |
| Wang et al., Glance and Focus (GFNet), NeurIPS 2020; Uzkent & Ermon, CVPR 2020 | https://arxiv.org/abs/2010.05300 ; https://arxiv.org/abs/2003.00425 | Learned where/when to zoom with compute accounting | opus |
| Chen et al., Foveal vision reduces neural resources in agent-based game learning, Front. Neurosci. 2025 | https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2025.1547264/full | Two-stream foveal DQN on Pong with compute counts | gpt63, opus |
| Kostrikov et al., DrQ, ICLR 2021 | https://arxiv.org/abs/2004.13649 | Random-shift augmentation interacts with crops | opus |

## C. Context only

Koch et al. 2006 (optic-nerve bandwidth); Rao & Ballard 1999 (predictive coding);
Simoncelli & Olshausen 2001 (efficient coding); Cheung, Weiss & Olshausen 2017
(emergent foveal sampling); Gallego et al. (event-camera survey); Matthews et al.
2024 (Craftax); Querido et al. 2023 (learning to perceive); Zhang et al. 2020
(Atari-HEAD). Links are in `notes/research_opus_interdisciplinary.md` §7.

## D. Paper track: candidate encoder designs (2026-12-14, not built yet)

From three research subagents: `astra` = `notes/research_astra_encoder_designs.md`
(GPT-6.3 Astra; says it opened every source), `fable` =
`notes/research_fable_crossfield_encoders.md` (Fable; per-source status below), `opus` =
`notes/research_opus_rl_encoders_wallclock.md` (Opus; status per row). Sources already in sections A-C (DeltaCNN, Skip-Conv,
CBinfer, DCT-based RL, Differentially Encoded Observation Spaces, CuLE, EnvPool, Madrona,
Agarwal et al. 2021) are not repeated. Both agents independently ranked an exact
background-referenced sparse forward+backward ("sprite-delta backprop") and rasterizing
straight into learned filters via summed-area tables as the most promising designs.

| Source | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Wu et al., Compressed Video Action Recognition (CoViAR), CVPR 2018 | https://arxiv.org/abs/1712.00636 | I-frame/P-frame split: big net on a reference, small on residuals. Our reference = static background shared by the batch | sprite-delta design | fable (opened) |
| Gueguen et al., Faster Neural Networks Straight from JPEG, NeurIPS 2018 | https://papers.nips.cc/paper/2018/hash/7af6266cc52234b5aa339b16695f7fc4-Abstract.html | Learn on block-DCT coefficients, skip decode/early layers. Same function class as a learned patch embed unless truncated | related work; DCT-init ablation | astra (opened), fable (search) |
| Xu et al., Learning in the Frequency Domain, CVPR 2020 | https://arxiv.org/abs/2002.12416 | Frequency-channel selection for CNN inputs | related work | fable (opened) |
| Ulicny et al., DCT-Conv (harmonic/DCT convolution) | https://arxiv.org/abs/2001.08517 | Convolutions parameterized in a DCT basis | DCT-init of learned filters | astra (opened) |
| Pan et al., Recurrent Residual Module for Fast Inference in Videos, CVPR 2018 | https://arxiv.org/abs/1802.09723 | Reuse previous-frame features, compute on residuals (inference) | related work (inference-only prior) | fable (opened) |
| O'Connor, Welling, Sigma Delta Quantized Networks, 2016 | https://arxiv.org/abs/1611.02024 | Propagate only activation changes | related work | fable (opened) |
| Neil et al., Delta Networks for Optimized RNN Computation, 2016 | https://arxiv.org/abs/1612.05571 | Delta updates in recurrent nets | related work | fable (opened) |
| O'Connor, Welling, Temporally Efficient Deep Learning with Spikes, ICLR 2018 | https://mlanthology.org/iclr/2018/oconnor2018iclr-temporally/ | Sparse temporal training signal | related work (training-side prior) | astra (opened) |
| Temporally sparse BPTT (TU Delft, AAAI 2024) | https://pure.tudelft.nl/ws/portalfiles/portal/185956368/29020-Article_Text-33074-1-2-20240324.pdf | Sparse backprop through time | related work (training-side prior); authors to fill in | astra (opened) |
| Microsoft DeepCache (mobile vision cache) | https://www.microsoft.com/en-us/research/publication/deepcache-principled-cache-for-mobile-deep-vision/ | Cache and reuse CNN computation across frames | related work | astra (opened) |
| Ning, Shen et al., Adaptive Deep Reuse, ICDE 2019 | https://guanh01.github.io/files/2019icde.pdf | Reuse similar neuron vectors during training | related work (training-side prior) | astra (opened) |
| Graham, Spatially-sparse CNNs, 2014 | https://arxiv.org/abs/1409.6070 | Compute only at active sites | sparse CNN design | astra (opened) |
| Graham, van der Maaten, Submanifold Sparse Convolutional Networks, 2017 | https://arxiv.org/abs/1706.01307 | Active-site convolution with rulebooks | sparse CNN design | astra, fable (opened) |
| Choy et al., Minkowski CNNs, CVPR 2019 | https://arxiv.org/abs/1904.08755 | Sparse tensor convolution engine | related work | fable (opened) |
| Ren et al., SBNet, CVPR 2018 | https://arxiv.org/abs/1801.02108 | Gather active tiles into dense blocks for tensor cores | kernel design for sparse conv | fable (opened) |
| Messikommer et al., Event-based Asynchronous Sparse CNNs, ECCV 2020 | https://arxiv.org/abs/2003.09148 | Asynchronous sparse updates equal to the dense network (inference) | closest exactness prior | fable (opened) |
| Gehrig et al., End-to-End Learning of Representations for Asynchronous Event-Based Data, ICCV 2019 | https://arxiv.org/abs/1904.08245 | Learned event-to-grid kernels | event-style observations | fable (opened) |
| Vemprala et al., Representation Learning for Event-based Visuomotor Policies, 2021 (+ code microsoft/event-vae-rl) | https://arxiv.org/abs/2103.00806 ; https://github.com/microsoft/event-vae-rl | Event inputs for RL via pretrained VAE (not end to end) | related work | fable, astra (opened) |
| Chen et al., SEER: Stored Embeddings for efficient visual RL, 2021 | https://arxiv.org/abs/2103.02886 | Freeze encoder, store embeddings to save compute | related work (fixed-encoder baseline) | fable (opened) |
| Howard et al., MobileNets, 2017 | https://arxiv.org/abs/1704.04861 | Depthwise-separable convs | rejected (conv1 has 1 input channel; memory-bound) | memory |
| Rastegari et al., XNOR-Net, 2016 | https://arxiv.org/abs/1603.05279 | Binary nets | rejected for now | fable (opened) |
| Liang et al., Shallow RL / Blob-PROST, 2016 | https://arxiv.org/abs/1512.01563 | Sparse linear features competitive with DQN on ALE | n-tuple/hash design baseline | fable (abstract) |
| Szubert, Jaskowski, TD learning of n-tuple networks for 2048, CIG 2014 | https://mszubert.github.io/papers/Szubert_2014_CIG.pdf | Lookup-table features with sparse updates | hashed window dictionary | fable (search only) |
| van den Oord et al., VQ-VAE, 2017 | https://arxiv.org/abs/1711.00937 | Discrete visual tokens | related work | memory |
| Micheli et al., IRIS, ICLR 2023 | https://arxiv.org/abs/2209.00588 | Tokenized observations for RL world models | related work | fable (opened) |
| Mueller et al., Instant-NGP multiresolution hash encoding, 2022 | https://arxiv.org/abs/2201.05989 | Multiresolution hashed tables | hashed window dictionary | fable (opened) |
| Kuettler et al., The NetHack Learning Environment, 2020 | https://arxiv.org/abs/2006.13760 | Glyph (tile id) embeddings | tile-vocabulary encoders | fable (paper opened; glyph detail memory) |
| Thies et al., Deferred Neural Rendering (neural textures), 2019 | https://arxiv.org/abs/1904.12356 | Rasterize into a learned feature space | rasterize-into-features design | fable (opened) |
| Burkov, Lempitsky, Deep Neural Networks with Box Convolutions, NeurIPS 2018 | https://proceedings.neurips.cc/paper/2018/hash/8e489b4966fe8f703b5be647f1cbae63-Abstract.html | Box filters via integral images (over the image; ours would be over the weights) | summed-area-table design (closest prior) | astra (opened), fable (search) |
| Manson, Schaefer, Analytic rasterization with polynomial filters | https://people.engr.tamu.edu/schaefer/research/scanline.pdf | Exact area coverage of primitives against filters | summed-area-table design | fable (search hit only) |
| Delfosse et al., OCAtari, 2023 | https://arxiv.org/abs/2306.08649 | Object-centric Atari state (different function class) | baseline / related work | astra, fable (opened) |
| Karpathy, Pong from Pixels, 2016 | https://karpathy.github.io/2016/05/31/rl/ | Frame-difference input for Pong | motion-channel ablation | astra (opened) |
| Stooke et al., Decoupling Representation Learning from RL (ATC), ICML 2021 | https://proceedings.mlr.press/v139/stooke21a.html | Pretrained encoders for RL | cross-game transfer stage | astra (opened) |
| Schwarzer et al., SPR (self-predictive representations), 2020 | https://arxiv.org/abs/2007.05929 | Self-supervised auxiliary losses for pixel RL | related work / transfer | astra (opened) |
| Schwarzer et al., Pretraining Representations for Data-Efficient RL (Atari pretraining), 2021 | https://arxiv.org/abs/2106.04799 | Atari encoder pretraining | cross-game transfer stage | astra (opened) |
| Lu et al., PureJaxRL | https://github.com/luchris429/purejaxrl | End-to-end GPU RL (JAX) | systems related work | astra (opened) |
| Ivanov et al., Scientific Reports 2023 (delta MLP inference for RL) | https://www.nature.com/articles/s41598-023-47245-y.pdf | Delta inference in RL policies | related work; check before citing | fable (search hit only) |
| FlashRL source, `obs_patches_sparse` and `PatchEmbed.dct_basis` @ e801768e | https://github.com/codingfisch/flashrl/blob/e801768e7707054bd55eb9eb6b46f630fc5f1733/flashrl/flash/cuda/gemm_common.cuh ; .../flashrl/models.py | Sparse observation from the env's changed-cell list into a fixed DCT embedding, no encoder gradient | the fixed-feature baseline every new design must beat | astra, fable, us (opened) |


**Opus survey additions** (`opus` = `notes/research_opus_rl_encoders_wallclock.md`):

| Source | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Long, Blair, van Hoof, NAIT (fast RL from pixels via non-parametric values), AAAI 2022 | https://arxiv.org/abs/2203.03078 | Fixed DCT + kNN values; wall-clock on one CPU thread; fixed features saturate | fixed-feature baseline | opus (full text) |
| Schwarzer et al., Bigger, Better, Faster (BBF), ICML 2023 | https://arxiv.org/abs/2305.19452 | Compute cost of sample-efficient pixel agents | related work | opus (compute section) |
| Cuccu, Togelius, Cudre-Mauroux, Playing Atari with Six Neurons, AAMAS 2019 | https://arxiv.org/abs/1806.01363 | Dictionary-compressed observations, tiny policy | encoder-free baselines | opus (abstract) |
| Stooke, Lee, Abbeel, Laskin, ATC (arXiv version) | https://arxiv.org/abs/2009.08319 | Multi-game encoder pretraining hurt 3 of 8 games | cross-game encoder (gap C) risk | opus (abstract) |
| Parisi et al., Unsurprising Effectiveness of Pre-Trained Vision Models for Control, ICML 2022 | https://arxiv.org/abs/2203.03580 | Frozen pretrained features matched true state | related work | opus (abstract) |
| Hansen et al., On Pre-Training for Visuo-Motor Control: Revisiting a Learning-from-Scratch Baseline, ICML 2023 | https://arxiv.org/abs/2212.05749 | From-scratch competitive with frozen PVR/MVP/R3M | related work | opus (abstract) |
| Schneider et al., Pretrained Visual Representations in RL, 2024 | https://arxiv.org/abs/2407.17238 | Frozen encoders can help or hurt | related work | opus (abstract) |
| Khan et al., Pretrained Encoders are All You Need, 2021 | https://arxiv.org/abs/2106.05139 | Frozen CLIP matched Atari SSL methods (expensive per step) | related work | opus (abstract) |
| Nair et al., R3M, CoRL 2022 | https://arxiv.org/abs/2203.12601 | Pretrained visual representation for control | related work | opus (abstract) |
| Norton, Emergent Sparsity in Frozen Random CNN Feature Extractors for Deep RL, 2026 | https://arxiv.org/abs/2607.26059 | Frozen random CNN reaches expert Pong on 2 of 3 seeds | frozen-random baseline | opus (abstract) |
| Seo et al., RE3 (random encoders), 2021 | https://arxiv.org/abs/2102.09430 | Random encoders in RL | related work | opus (abstract) |
| Lee, Lee, Shin, Lee, Network Randomization, ICLR 2020 | https://arxiv.org/abs/1910.05396 | Random conv layers in RL | related work | opus (abstract) |
| Tao, Reda, van de Panne, Evaluating ViT Methods for Deep RL from Pixels, 2022 | https://arxiv.org/abs/2204.04905 | ViT worse than CNN+RAD | related work | opus (abstract) |
| Yoon, Wu, Bae, Ahn, OCRL: pre-training object-centric representations for RL, ICML 2023 | https://arxiv.org/abs/2302.04419 | Slots help relational tasks only | related work | opus (abstract) |
| Delfosse et al., SCoBots (concept bottlenecks), NeurIPS 2024 | https://arxiv.org/abs/2401.05821 | Object-centric RL | related work | opus (abstract) |
| Bluml et al., OCCAM (object-centric attention), 2025 | https://arxiv.org/abs/2504.03024 | Object-centric attention for RL | related work | opus (abstract) |
| O'Connor et al., SCOPE (sparse DCT + CMA-ES, Space Invaders), 2025 | https://arxiv.org/abs/2508.08526 | Sparse fixed DCT features in RL | fixed-feature related work | opus (abstract) |
| Khachatourian, Reusing Convolutional Activations from Frame to Frame, 2019 | https://arxiv.org/abs/1909.05632 | Frame-to-frame activation reuse (inference) | sparse/delta prior | opus (abstract) |
| Dutson et al., Eventful Transformers, 2023 | https://arxiv.org/abs/2308.13494 | Recompute only changed tokens (inference) | sparse/delta prior | opus (abstract) |
| Choudhury et al., Don't Look Twice (Run-Length Tokenization), 2024 | https://arxiv.org/abs/2411.05222 | Drop repeated video patches | sparse/delta prior | opus (abstract) |
| Sokar, Castro, Mind the GAP!, 2025 | https://arxiv.org/abs/2505.17749 | Encoder-to-dense bottleneck in deep RL | projection-layer size | opus (abstract) |
| Trumpp et al., Impoola (higher resolution, better generalization), TMLR 2026 | https://arxiv.org/abs/2605.10546 | Resolution helps with global average pooling | frame-size ablation | opus (abstract) |
| Hilton, Tang, Schulman, Scaling laws for single-agent RL, 2023 | https://arxiv.org/abs/2301.13442 | Compute-optimal RL scaling | related work | opus (abstract) |
| Yarats et al., DrQ-v2, ICLR 2022 | https://arxiv.org/abs/2107.09645 | Augmentation; 8 h DMC on one GPU | related work | opus (abstract) |
| Srinivas, Laskin, Abbeel, CURL, ICML 2020 | https://arxiv.org/abs/2004.04136 | Contrastive pixel RL | related work | opus (abstract) |
| Ye et al., EfficientZero, NeurIPS 2021 | https://arxiv.org/abs/2111.00210 | Sample-efficient Atari at high compute | related work | opus (abstract) |
| Gallici et al., Simplifying Deep TD Learning (PQN), ICLR 2025 | https://arxiv.org/abs/2407.04811 | GPU-vectorized Atari at ~1 h / 200M frames | systems related work | opus (abstract; authors from memory) |
| Clark et al., Beyond The Rainbow, ICML 2025 | https://arxiv.org/abs/2411.03820 | 200M frames in 12 h on one machine | systems related work | opus (abstract) |
| Stooke, Abbeel, Accelerated Methods for Deep RL, 2018 | https://arxiv.org/abs/1803.02811 | Large-batch GPU Atari | systems related work | opus (abstract) |
| Lu et al., Discovered Policy Optimisation (PureJaxRL lineage), NeurIPS 2022 | https://arxiv.org/abs/2210.05639 | End-to-end JAX RL | systems related work | opus (abstract) |
| McInroe, Garcin, PixelBrax, 2025 | https://arxiv.org/abs/2502.00021 | GPU pixel envs | systems related work | opus (abstract) |
| Tao et al., ManiSkill3, 2024 | https://arxiv.org/abs/2410.00425 | State ~1 min vs RGB ~10 min on a 4090 | state-vs-pixel wall-clock prior | opus (abstract; authors from memory) |
| Almuzairee, Christensen, Squint, 2026 | https://arxiv.org/abs/2602.21203 | 16x16 renders from high-res, fast visual SAC | frame-size related work | opus (abstract) |
| Matthews et al., Craftax, ICML 2024 | https://arxiv.org/abs/2402.16801 | Symbolic env ~10x faster than pixels | state-vs-pixel prior | opus (abstract) |
| Delfosse et al., JAXtari, 2026 | https://arxiv.org/abs/2610.23650 | 15 GPU-native Atari games; object PPO 8 min vs pixel 32 min per 100M | more games for gap B; transfer | opus (abstract) |
| Xiao et al., MVP; Ma et al., VIP; Majumdar et al., VC-1; Locatello et al., Slot Attention; Yarats et al., SAC-AE; Cobbe et al., Procgen; Freeman et al., Brax | https://arxiv.org/abs/2203.06173 ; https://arxiv.org/abs/2210.00030 ; https://arxiv.org/abs/2303.18240 ; https://arxiv.org/abs/2006.15055 ; https://arxiv.org/abs/1910.01741 ; https://arxiv.org/abs/1912.01588 | Pretrained/object/AE encoders and benchmarks | related work | memory: check before citing |

## Engineering lessons worth citing or footnoting

- Coverage-based "over" compositing mis-blends pixels shared by abutting shapes
  (conflation artifact): our first rasterizer was off by >8 gray levels on ~10%
  of pixels at brick-row seams against a supersampled reference. Fixed with exact
  area accumulation. Background: Porter & Duff 1984, "Compositing Digital
  Images" (memory).
- nvcc contracts `a * b + c` into an FMA by default, which changes float
  results against the CPU env; the GPU Pong env and renderers use `__fmul_rn` /
  `__fadd_rn` at those sites to stay bit-exact. And gcc without -ffast-math
  emitted fminf/fmaxf as libm calls, which made the CPU Pong rasterizer 5-6x
  slower until replaced by comparisons.
- The trainer dashboard prints every ~0.6 s; timing time-to-target from it
  biased every result late by up to one row. The checkpoint clock (uptime
  printed at each save) fixed it (PROTOCOL amendment 7).
