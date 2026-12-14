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
| Bellemare et al., The Arcade Learning Environment, JAIR 2013 (Basic/BASS features); Liang et al., Blob-PROST, AAMAS 2016 | https://ar5iv.labs.arxiv.org/html/1207.4708 ; https://arxiv.org/abs/1512.01563 | Remove a fixed per-game background before computing features (ALE §3.1.1). We built it first in the encoder (design G, amendment 12) and then, at the user's direction, in the renderer (`-DRENDER_BG_SUB`, amendment 17), where it is free and leaves the encoder raw. Blob-PROST shows that hand-built pixel features before a (linear) learner can rival DQN on ALE, which backs moving deterministic preprocessing out of the network | `bpxe_bg_*.h`, `breakout.cu`/`pong.cu`/`atari_pong.cu` (`BPX_OUT`, `PPX_OUT`, `APX_OUT`) | prior_art pass (ALE §3.1.1), search (2026-12-14) |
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

## D2. Paper track, pass-2 research (2026-12-14)

Second research pass. Three delegates (Opus 5.5) wrote `notes/research_pass2_prior_art.md`
(adversarial prior-art audit), `notes/research_pass2_sota_wallclock.md` (wall-clock SOTA) and
`notes/research_pass2_interdisciplinary.md` (other fields). The main session wrote
`notes/research_pass2_lead_searches.md`, its own searches plus direct checks of Graham 2014,
PrefixFlow 2026 and Norton 2026. Wave-2 memos (verification, sparse kernels) are merged below
when done. Rows already listed in sections A-D are skipped. The last column starts with the memo
tag; `snippet` means only a search-engine extract was seen, `partial`/`summary` means part of the
reading came from a fetch tool's summary. Check those against the paper before citing.

Main corrections from this pass: sprite-delta backprop has prior art (Graham 2014 constant ground
state; PrefixFlow 2026 shared-part delayed backward), so it is a systems contribution. Frozen
cross-game encoders and frame-difference inputs are largely done. New cheap first experiment:
background-subtracted input (ALE Basic 2013, Norton 2026).

| Source | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Submanifold Sparse Convolutional Networks, Graham & van der Maaten, 2017 | https://ar5iv.labs.arxiv.org/html/1706.01307 | Ground state once per forward in training; SC discards it, VSC ≠ dense conv | Candidate 1 related work | prior_art: full |
| PrefixFlow: Training-Time KV Caching for Schedule-Level Prefix Reuse in LLM RL Training, Li et al., 2026 (ATC 2026) | https://arxiv.org/abs/2606.01143 | Shared-prefix forward once, accumulate grads, one delayed backward; bf16-tolerance parity protocol; 1.9x end to end | Candidate 1 backward design + parity test; new idea 2 | prior_art: full (tail summary for Sec. 4) |
| Prefix Grouper: Efficient GRPO Training through Shared-Prefix Forward, Liu et al., 2025 | https://arxiv.org/abs/2506.05433 | Proof of identical forward outputs and gradients with shared prefix | Candidate 1 exactness proof template | prior_art: full |
| AEGNN: Asynchronous Event-based Graph Neural Networks, Schaefer, Gehrig, Scaramuzza, CVPR 2022 | https://arxiv.org/abs/2203.17149 | Synchronous training, asynchronous exact inference | Candidate 1 contrast | prior_art: full |
| TorchSparse++, Tang et al., MICRO 2023 | https://arxiv.org/abs/2311.12862 | Exact sparse conv training on GPUs; dgrad/wgrad share maps; 1.2-1.3x over SpConv v2 | Candidate 1 kernel design | prior_art: full (tail summary for backward) |
| Stochastic Backpropagation, Cheng et al., CVPR 2022 | https://arxiv.org/abs/2203.16755 | Approximate sparse backward for video (10% faster) | Candidate 1 contrast | prior_art: abs |
| Training for temporal sparsity in deep neural networks, Yousefzadeh & Sifalakis, 2021 | https://arxiv.org/abs/2107.07305 | Delta Activation Layer: trains for temporal sparsity, surrogate grads, inference savings | Candidate 1 contrast | prior_art: full (tail summary) |
| SpVOS: Efficient VOS with Triple Sparse Convolution, Lin, Chen, Yu, IEEE TIP 2023 | https://arxiv.org/abs/2310.15115 | Mixed sparse training, forward-only sparse masks, STE | Candidate 1 contrast | prior_art: full (tail summary) |
| meProp: Sparsified Back Propagation, Sun et al., ICML 2017 | https://arxiv.org/abs/1706.06197 | Top-k gradient sparsification (approximate) | Candidate 1 related work | prior_art: search |
| SparseProp: Efficient Sparse Backpropagation, Nikdan et al., ICML 2023 | https://arxiv.org/abs/2302.04852 | Sparse *weights* backprop on CPU, not input sparsity | Candidate 1 related work (to dismiss) | prior_art: search |
| Accelerating Large-Kernel Convolution Using Summed-Area Tables, Zhang, Halber, Rusinkiewicz, 2019 | https://arxiv.org/abs/1906.11367 | Bilinear-interpolated SAT corners with closed-form gradients | Candidate 2 fractional-edge backward | prior_art: full |
| Recognizing Vector Graphics without Rasterization (YOLaT), Jiang et al., NeurIPS 2021 | https://arxiv.org/abs/2111.03281 | Learn on primitives without rasterizing; 1.3 vs 8.2 ms | Candidate 2 related work | prior_art: full |
| AlphaStar Unplugged, Mathieu et al., 2023 | https://arxiv.org/abs/2308.03526 | Scatter unit embeddings into feature planes | Candidate 2 closest prior; new idea 3 | prior_art: full (§4.2) |
| DI-engine ScatterConnection source | https://di-engine-docs.readthedocs.io/en/latest/_modules/ding/torch_utils/network/scatter_connection.html | Reference implementation (add/cover) | New idea 3 baseline | prior_art: full |
| DRaCoN, Raj et al., 2022 | https://arxiv.org/abs/2203.15798 | Differentiable rasterization of learned features, then CNN | Candidate 2 related work | prior_art: search |
| Investigating Pre-Training Objectives for Generalization in Vision-Based RL (Atari-PB), Kim et al., ICML 2024 | https://arxiv.org/abs/2406.06037 | Frozen ResNet-50 from 50 games, near/far-OOD held out; no wall-clock | Candidate 3 closest prior | prior_art: full (tail summary) |
| Value Explicit Pretraining, Lekkala et al., RA-L 2026 | https://arxiv.org/abs/2312.12339 | Frozen encoder + PPO on held-out Atari shooters | Candidate 3 related work | prior_art: full (tail summary) |
| Why Units Die in the Layer After a Frozen Random Encoder, Norton, 2026 | https://arxiv.org/abs/2611.29752 | Mean-screen subtraction: Pong to 18 in <5M vs none in 50M; Breakout gap stays | New idea 1; candidate 3 | prior_art: full (tail summary for tables) |
| Multi-Game Decision Transformers, Lee et al., 2022 | https://arxiv.org/abs/2205.15241 | 41-game pretraining, held-out fine-tuning | Candidate 3 related work | prior_art: search |
| The Arcade Learning Environment, Bellemare et al., JAIR 2013 | https://ar5iv.labs.arxiv.org/html/1207.4708 | Basic/BASS: per-game precomputed background removed before features | New idea 1 precedent | prior_art: full (§3.1.1) |
| Harmonic Convolutional Networks based on DCT, Ulicny, Krylov, Dahyot, 2020 | https://arxiv.org/abs/2001.06570 | Learned mixing of fixed DCT filters; truncation compresses | Candidate 4 DCT parameterization | prior_art: abs |
| DCT-Based Decorrelated Attention for ViTs, Pan et al., 2024 | https://arxiv.org/abs/2405.13901 | DCT init of attention (not patch embed) | Candidate 4 (no DCT patch-init precedent) | prior_art: search |
| Convolutional Initialization for Data-Efficient ViTs, Zheng, Li, Lucey, 2024 | https://arxiv.org/abs/2401.12511 | Structured init for ViTs (no DCT in abstract) | Candidate 4 related work | prior_art: abs |
| Motion Perception in RL with Dynamic Objects, Amiranashvili et al., CoRL 2018 | https://arxiv.org/abs/1901.03162 | Image difference ≥ stack, > LSTM; TinyFlowNet ~1800 pairs/s | Candidate 5 closest prior | prior_art: full |
| Reinforcement Learning with Latent Flow (Flare), Shang et al., NeurIPS 2021 | https://arxiv.org/abs/2101.01857 | Latent differences beat stacking; pixel-difference variant weaker | Candidate 5 related work | prior_art: full |
| Temporal Shift Reinforcement Learning, Thomas et al., 2021 | https://arxiv.org/abs/2109.02145 | Parameter-free temporal channel shift beats stacking | Candidate 5 related work | prior_art: full |
| State-Assisted Guidance for Efficient Visual RL (SAGE), Jing et al., Dec 2026 | https://arxiv.org/abs/2612.11022 | State teacher → pixel student; no wall-clock | Related work (newest pixel-vs-state) | prior_art: full (tail summary) |
| PufferLib 4.0 release, Suarez, 2026 | https://puffer.ai/blog/4.0/ | 15M / >20M SPS on one 5090; no pixel numbers | systems related work | sota_wallclock: opened |
| PufferLib 3.0 release, Suarez, 2025 | https://puffer.ai/blog/3.0/ | up to 4M SPS on one 5090 | systems related work | sota_wallclock: opened |
| Octax, Radji, Michel, Piteau, 2025/26 | https://arxiv.org/abs/2510.01764 | 350k SPS CHIP-8 pixels vs EnvPool 25k; 65 min runs | GPU pixel env related work | sota_wallclock: partial |
| PyBatchRender, Rudakov, Shock, Cowley, 2026 | https://arxiv.org/abs/2601.01288 | 1.6M FPS render vs Madrona 403k; PPO 30-50k FPS bound | render-cost related work | sota_wallclock: opened |
| Rendering-Free Event Frame Simulation, Ou et al., 2026 | https://arxiv.org/abs/2610.37543 | skip rendering entirely: 17 µs vs 6.9 ms/frame | "render less" related work | sota_wallclock: opened |
| Demonstrating Agile Flight from Pixels without State Estimation, Geles et al., 2024 | https://arxiv.org/abs/2406.12505 | state ~3 h vs pixels ~1 day | gap prior | sota_wallclock: opened |
| MSPR, Chidambaram Adaikkappan et al., 2026 | https://arxiv.org/abs/2605.09364 | state 3.5 h vs pixels 4.5 h | gap prior | sota_wallclock: partial |
| DreamerV3, Hafner, Pasukonis, Ba, Lillicrap, 2023/25 | https://arxiv.org/abs/2301.04104 | Atari 100k 0.1 A100 GPU-days (Table 10 of arXiv v2; was misread as Table 9) | Atari 100k compute context | sota_wallclock: opened (PDF) |
| EfficientZero V2, Wang et al. (authors from memory), 2024 | https://arxiv.org/abs/2403.00564 | no Atari wall-clock found | related work | sota_wallclock: partial |
| SpeedyZero, Mei et al., ICLR 2023 | https://mlanthology.org/iclr/2023/mei2023iclr-speedyzero/ | Atari 100k human-level in 35 min, distributed | wall-clock context | sota_wallclock: abstract |
| MR.Q, Fujimoto et al., 2025 | https://arxiv.org/abs/2501.16142 | small model, faster than model-based; no Atari timing | related work | sota_wallclock: partial |
| RISE, Clark, Evers, Hare, 2025 | https://arxiv.org/abs/2512.20513 | precomputed frozen-encoder features cut walltime 84% | frozen-encoder arm | sota_wallclock: opened |
| Cleanba, Huang et al., ICLR 2024 | https://arxiv.org/abs/2310.00036 | 1 A100 + 10 CPU Atari; reproducible async | systems related work | sota_wallclock: snippet |
| RAD, Laskin et al., NeurIPS 2020 | https://arxiv.org/abs/2004.14990 | augmentation time per 100k steps (Table 6, not 5) | augmentation cost | sota_wallclock: partial |
| V-Simba, Kim et al., RLC 2026 | https://arxiv.org/abs/2608.07870 | pointwise convs + LN encoder, 5.4→4.8 h per 1M steps | encoder design related work | sota_wallclock: opened |
| SimBa, Lee et al., ICLR 2025 | https://arxiv.org/abs/2410.09754 | architecture-level compute efficiency (state) | related work | sota_wallclock: snippet |
| SimbaV2, Lee et al., ICML 2025 | https://arxiv.org/abs/2502.15280 | state-only; no pixel results | related work | sota_wallclock: snippet |
| BRO, Nauman et al., 2024 | https://arxiv.org/abs/2405.16158 | wall-clock vs TD-MPC2 (state) | related work | sota_wallclock: snippet |
| FlashSAC, Kim et al., RSS 2026 | https://arxiv.org/abs/2604.04539 | vision DMC wall-clock only in figures | related work | sota_wallclock: partial |
| Gaze on the Prize, Lee et al., 2025 | https://arxiv.org/abs/2510.08442 | PPO iteration: CNN 0.90 s vs ViT-2M 9.00 s on A40 | encoder-cost evidence | sota_wallclock: partial |
| In value-based deep RL, a pruned network is a good network, Obando-Ceron, Courville, Castro, ICML 2024 | https://arxiv.org/abs/2402.12479 | 95% sparse Impala +50-60%; Nature CNN little gain; no speed | sparse encoder arm | sota_wallclock: partial |
| The State of Sparse Training in Deep RL, Graesser, Evci, Elsen, Castro, ICML 2022 | https://arxiv.org/abs/2206.10369 | sparse > dense at equal params; FLOP savings only theoretical | sparse encoder arm | sota_wallclock: partial |
| A Closer Look at Sparse Training in Deep RL, NeurIPS 2024 | https://neurips.cc/virtual/2024/109144 | RigL in DQN; bias removal | sparse related work | sota_wallclock: snippet |
| QuaRL, Krishnan et al., TMLR 2022 | https://arxiv.org/abs/1910.01055 | int8 actors 1.5-5.41x end-to-end | low-precision arm | sota_wallclock: partial |
| Simplicial Embeddings, Obando-Ceron et al., 2025/26 | https://arxiv.org/abs/2510.13704 | pixel Atari PPO gains, runtime-neutral (timed on humanoid only) | projection-layer idea | sota_wallclock: partial |
| Hausknecht & Stone, Deep Recurrent Q-Learning, 2015 | https://arxiv.org/abs/1507.06527 | LSTM vs frame stack on ALE | frame stack vs MinGRU ablation | sota_wallclock: memory (via POPGym Arcade snippet) |
| POPGym Arcade, 2025 | https://arxiv.org/abs/2503.01450 | GPU pixel POMDPs; memory vs stacking | frame stack vs recurrence | sota_wallclock: snippet |
| Theoretical and Empirical Analysis of Sparse Convolution, Tuteja et al., 2026 (SC'26 workshop) | https://arxiv.org/abs/2611.17212 | A100 break-even ~91-92% for sparse WEIGHTS (not active sites), max 1.65x at 98% | break-even discussion (Sec. 6) | interdisciplinary: opened (partial HTML; Fig. 5 values from summary) |
| When deep learning models on GPU can be accelerated by taking advantage of unstructured sparsity, Pietroń & Żurek, 2020 | https://arxiv.org/abs/2011.06295 | Sparse path only pays above ~78-90% | Sec. 6 | interdisciplinary: opened (partial HTML) |
| Exploiting NVIDIA Ampere Structured Sparsity with cuSPARSELt, Busato & Pool, 2020 | https://developer.nvidia.com/blog/exploiting-ampere-structured-sparsity-with-cusparselt/ | 2:4 GEMM 1.3-1.6x on large BERT GEMMs | reject 2:4 | interdisciplinary: opened (full) |
| Accelerating Transformer Pre-training with 2:4 Sparsity, Hu et al., 2024 | https://arxiv.org/abs/2404.01847 | End-to-end 2:4 training only ~1.2x | reject 2:4 | interdisciplinary: opened (partial; Table 11 from summary) |
| Accelerating Transformer Inference and Training with 2:4 Activation Sparsity, Haziza et al., 2025 | https://arxiv.org/abs/2503.16672 | Backward sparsity is hard (reduction-dim only) | reject 2:4 | interdisciplinary: opened (full HTML) |
| Exploiting Activation based Gradient Output Sparsity to Accelerate Backpropagation in CNNs, Sarma et al., 2021 | https://arxiv.org/abs/2109.07710 | Backward sparsity gains only on a simulated accelerator | related work (training-side sparsity) | interdisciplinary: opened (partial) |
| SparseTem, Wang et al., 2024 | https://arxiv.org/abs/2410.20790 | DeltaCNN-style 1.57-1.79x on RTX 4090, inference only | related work | interdisciplinary: opened (partial) |
| ResidualViT for Efficient Temporally Dense Video Encoding, Soldan et al., 2025 | https://arxiv.org/abs/2509.13255 | I-frame features + residual tokens, 2.5x, frozen ViT | related work (token path) | interdisciplinary: opened (partial) |
| CATS: Combined Activation and Temporal Suppression, Zhu et al., WACV 2024 | https://openaccess.thecvf.com/content/WACV2024/papers/Zhu_CATS_Combined_Activation_and_Temporal_Suppression_for_Efficient_Network_Inference_WACV_2024_paper.pdf | Train with delta-sparsity penalty | Sec. 2 ablation | interdisciplinary: search only (403 on fetch) |
| RGB no more: Minimally-decoded JPEG Vision Transformers, Park & Johnson, 2023 | https://arxiv.org/abs/2211.16421 | Training gains come from skipped decoding (up to 39.2%) | related work | interdisciplinary: opened (partial) |
| CNNs for JPEGs: A Study in Computational Cost, dos Santos, Sebe, Almeida, 2020/2023 | https://arxiv.org/abs/2012.14426 | DCT input is not cheaper per se | reject DCT-domain arm | interdisciplinary: opened (partial) |
| Mimic The Raw Domain, Battash et al., 2020 | https://arxiv.org/abs/1911.08206 | I-frame + residuals, no motion vectors | residual-only input | interdisciplinary: opened (most of text) |
| CodecSight, Zou et al., 2026 | https://arxiv.org/abs/2604.06036 | Codec signals pick patches to recompute; 3-5.4x but approximate | contrast for exact skip flags | interdisciplinary: opened (partial) |
| Deep Contextual Video Compression (DCVC), Li, Li, Lu, 2021; DCVC-FM, 2024 | https://arxiv.org/abs/2109.15047 ; https://arxiv.org/abs/2402.17414 | Conditional coding; periodic reference refresh | per-env reference refresh (Breakout) | interdisciplinary: search only |
| LUT-NN, Tang et al., MobiCom 2023 | https://arxiv.org/abs/2302.03213 | Precomputed centroid x weight tables, soft-PQ training; lookups slower than FLOPs suggest | top transfer 1 (exact centroids) | interdisciplinary: opened (partial) |
| TabConv: Low-Computation CNN Inference via Table Lookups, Gupta et al., CF 2024 | https://arxiv.org/abs/2404.05872 | PQ tables for conv; big table memory | Sec. 4 contrast | interdisciplinary: opened (partial) |
| Local Binary Convolutional Neural Networks, Juefei-Xu, Boddeti, Savvides, CVPR 2017 | https://arxiv.org/abs/1608.06049 | Fixed sparse filters + learned 1x1 mix | fixed-front-end baseline | interdisciplinary: search only |
| AdderNet, Chen et al., CVPR 2020 | https://arxiv.org/abs/1912.13200 | Multiplication-free conv; no GPU kernels | rejected | interdisciplinary: search only |
| MarioNette: Self-Supervised Sprite Learning, Smirnov et al., NeurIPS 2021 | https://arxiv.org/abs/2104.14553 | Learn a sprite dictionary from game frames | atlas for envs without a draw list | interdisciplinary: search only |
| Vello sparse strips (Levien talk + README), 2025 | https://skia.googlesource.com/external/github.com/linebender/vello/+/refs/heads/main/sparse_strips | Per-tile command lists, coarse binning | sprite-to-window binning | interdisciplinary: search only |
| Deferred Rendering for Current and Future Rendering Pipelines, Intel (Lauritzen), 2010 | https://www.intel.com/content/www/us/en/developer/articles/technical/deferred-rendering-for-current-and-future-rendering-pipelines.html | Tile-based culling in compute shaders | sprite-to-window binning | interdisciplinary: search only |
| Token Merging: Your ViT But Faster, Bolya et al., ICLR 2023 | https://arxiv.org/abs/2210.09461 | Physical token reduction gives training speedup (1.5x DeiT-S) | token path (Sec. 7) | interdisciplinary: opened (partial) |
| Not All Patches are What You Need (EViT), Liang et al., ICLR 2022 | https://arxiv.org/abs/2202.07800 | Fuse dropped tokens into one token | background token | interdisciplinary: opened (partial) |
| DynamicViT, Rao et al., NeurIPS 2021 | https://arxiv.org/abs/2106.02034 | Masked pruning in training gives no training speedup | Sec. 7 lesson | interdisciplinary: abstract only |
| Efficient Video Transformers with Spatial-Temporal Token Selection (STTS), Wang et al., ECCV 2022 | https://arxiv.org/abs/2111.11591 | Differentiable top-K token selection | Sec. 7 | interdisciplinary: opened (partial) |
| A Unified Theory of Early Visual Representations from Retina to Cortex, Lindsey, Ocko, Ganguli, Deny, ICLR 2019 | https://arxiv.org/abs/1901.00945 | Narrow retinal bottleneck (1-4 ch) | top transfer 3 | interdisciplinary: opened (partial) |
| Learning to Perceive in Deep Model-Free RL, Querido, Sardinha, Melo, 2023 | https://arxiv.org/abs/2301.03730 | Glimpses: 86% fewer pixels, Pong tie, SpaceInvaders worse | reject learned gaze | interdisciplinary: opened (partial; GBAC tables from summary) |
| Learning Actions and Control of Focus of Attention with a Log-Polar-like Sensor, Göransson & Krueger, 2023 | https://arxiv.org/abs/2309.12634 | Log-polar input, 5x less data on Pong/Breakout | related work | interdisciplinary: search only |
| Deep Predictive Coding Networks (PredNet), Lotter, Kreiman, Cox, ICLR 2017 | https://arxiv.org/abs/1605.08104 | Forward only prediction errors | related work | interdisciplinary: search only |
| Leveraging Event Streams with Deep RL for End-to-End UAV Tracking, Souissi, Fradi, Papadakis, 2024 | https://arxiv.org/abs/2410.14685 | Event RL densifies events into frames | related work | interdisciplinary: opened (full) |
| event2vec, 2025 | https://arxiv.org/abs/2504.15371 | Events as tokens for GPU efficiency | token path related work | interdisciplinary: search only |
| Qin, spike sparsity on SIMD hardware (Temporal Aggregated Convolution), 2026 | https://arxiv.org/abs/2603.13810 | Five sparse-spike methods lose to dense conv | Sec. 2 caution | interdisciplinary: search extract |
| Look Ma, No Bubbles! Low-Latency Megakernel for Llama-1B, Spector et al., 2025 | https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles | Launch cost ~2.1 us (1.3 us with graphs) | Sec. 6 (reject megakernel) | interdisciplinary: opened (full) |
| Understanding GPU Megakernels: Why Residency Can Mislead, Qiang et al., 2026 | https://arxiv.org/abs/2611.00495 | Separate kernels with PDL beat ordered persistent by 5.7% | Sec. 6 | interdisciplinary: opened (partial) |
| Jetfire: INT8 Transformer Pretraining, Xi et al., ICML 2024 | https://arxiv.org/abs/2403.12422 | INT8 training 1.42x per block | Sec. 6 (low priority) | interdisciplinary: search extract |
| When and Why to Use TMA, 2026 | https://arxiv.org/abs/2610.34907 | TMA vs cp.async characterization | Sec. 6 | interdisciplinary: search only |
| NVIDIA A100 datasheet | https://images.nvidia.com/data-center/a100/a100-datasheet.pdf | bf16 312 / int8 624 TOPS, 2x with 2:4 | Sec. 6 | interdisciplinary: search extract |
| Temporally Efficient Deep Learning with Spikes, O'Connor & Welling, 2017 | https://arxiv.org/abs/1706.04159 | delta coding breaks when weights change: motivates background reference over previous-frame cache | related work, design B motivation | lead_searches: snippet |
| Sideways: Depth-Parallel Training of Video Models, Malinowski et al., 2020 | https://arxiv.org/abs/2001.06232 | approximate activation reuse during video training | related work (approximate training reuse) | lead_searches: snippet |
| EVA2: Exploiting Temporal Redundancy in Live Computer Vision, Buckler et al., 2018 | https://arxiv.org/abs/1803.06312 | motion-compensated activation reuse; argues deltas miss the real bottleneck | related work, kernel-cost argument | lead_searches: snippet |
| MotionDeltaCNN, Parger et al., 2022 | https://arxiv.org/abs/2210.09887 | camera motion eats 40-60% of delta savings | related work; Atari scrolling games caveat | lead_searches: snippet |
| Event Neural Networks, Dutson et al., 2022 | https://arxiv.org/abs/2112.00891 | event-style sparse updates for frame CNNs | related work | lead_searches: snippet |
| High-efficiency sparse convolution operator for event-based cameras, 2025 (Frontiers) | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11936924/ | claims first sparse conv faster than dense on event data: break-even is hard | kernel-design discussion | lead_searches: snippet |
| Deep Neural Networks with Box Convolutions, Burkov & Lempitsky, 2018 | https://papers.nips.cc/paper/7859-deep-neural-networks-with-box-convolutions | learned box filters via integral images | design C lineage | lead_searches: snippet |
| MobileNeRF (via Neural Rendering hardware review), Chen et al., 2023 | https://arxiv.org/abs/2208.00277 | precompute and store an encoder's output | design C/lookup analogy | lead_searches: snippet (via review 2402.00028) |
| Hadamax Encoding, Kooi, Yang & François-Lavet, NeurIPS 2025 | https://arxiv.org/abs/2505.15345 | strongest model-free Atari encoder; accuracy, extra compute | baseline encoder candidate; related work | lead_searches: snippet |
| SPIRL: salient patch selection with MAE background separation, 2024 | https://arxiv.org/abs/2402.03329 | separate background from moving objects, keep salient patches | related work (patch selection) | lead_searches: snippet |
| A Differentiable Atari VCS, 2026 | https://arxiv.org/abs/2606.22447 | different "Jaxtari" numbers (3M steps/s, GTX 1080 Ti): name clash, check before citing | footnote | lead_searches: snippet |
| TResNet: High Performance GPU-Dedicated Architecture, Ridnik et al., WACV 2021 | https://arxiv.org/abs/2003.13630 | space-to-depth stem instead of strided conv, because low-FLOP layers are memory-bound on GPUs | dense baseline: conv1 8x8/4 rewritten as space-to-depth (4x4 -> 16 ch) + 2x2 conv removes our im2col pass; strengthens the fair baseline | lead_searches: snippet |
| No More Strided Convolutions or Pooling (SPD-Conv), Sunkara & Luo, 2022 | https://arxiv.org/abs/2208.03641 | SPD + non-strided conv for low-res images and small objects | same as above; small-sprite argument | lead_searches: snippet |
| Impoola: The Power of Average Pooling for Image-Based Deep RL, 2025 | https://arxiv.org/abs/2503.05546 | global average pooling shrinks the projection; Impala-CNN beats Nature-CNN | encoder-architecture related work; projection cost | lead_searches: snippet |
| Background-modeling-based coding for surveillance video (background reference prediction), Zhang et al., IEEE TIP 2014 | https://idm.pku.edu.cn/__local/C/B0/FC/F0CA27B409E95E59F7DE080BBDA_B2F4ACB5_6539FE.pdf | codecs keep a modeled background picture as a long-term reference and code frames as background differences: the codec analogue of designs G and B | intro/related work (interdisciplinary motivation) | lead_searches: snippet |
| Motion background modeling for moving-camera surveillance coding, IEEE TMM 2018 | https://doi.org/10.1109/TMM.2018.2829163 | running-average background with global motion compensation | future work: scrolling games | lead_searches: snippet |
| Effective Image Differencing with ConvNets for Real-time Transient Hunting (TransiNet), Sedaghat & Mahabal, 2018 | https://arxiv.org/abs/1710.01422 | astronomy: template subtraction then CNN; learned differencing | intro analogy for background-subtracted CNN input | lead_searches: snippet |
| Tucker et al. 2017, CNN on reference-subtracted optical images | https://academic.oup.com/mnras/article/472/3/3101/4093080 | CNNs work well on difference images | intro analogy | lead_searches: snippet |
| There's no difference: CNNs for transient detection without difference imaging, 2022 | https://arxiv.org/abs/2203.07390 | bypass subtraction; subtraction is the bottleneck there (opposite cost structure to ours: our background is free and exact) | discussion | lead_searches: snippet |


### D2 corrections from the verification pass (`notes/research_pass2_verification.md`)

A delegate read the full PDF behind 87 claims: 68 match as written, 13 need a setup caveat,
6 were wrong. Apply these when citing (rows above fixed inline where marked):

- JAXtari env throughput is >= 1M SPS, not 11M. Object-centric time: mean 8 min, max 12 min
  (App. E.1); pixel mean 32 min, max 52 min; both include JAX compile.
- DreamerV3 GPU-days are Table 10 of arXiv v2, not Table 9 (fixed inline).
- The "PufferLib 2.0" Pong 3-5 s / Breakout 20-30 s are PufferLib 3.0 on an RTX 5090
  (the RLC paper's Versioning Note).
- FlashRL does have a held-out greedy eval (post 5 appendix: real ALE/Pong-v5, 18.0-19.1).
  What it lacks is a held-out time-to-score curve. README numbers (120 / 8400, 7.6M / 21.9M)
  don't match `examples/ale_pong.py` at e801768e; cite post 5.
- Norton: the +18.7 seed (c10) has 11 active FC1 neurons under sticky actions; 1-3 neurons is
  deterministic Pong.
- Sparse-conv break-even (Tuteja, Pietroń) is for sparse *weights* at batch 32/128, not sparse
  active sites. Pietroń's 2D break-even is ~90% (78% is a 1D text CNN). Do not use these to
  bound design B. SBNet's 90%-sparse conv runs at 0.88x dense on a 50x88 map, larger than ours.
- Statements, not measurements: Craftax "~10x faster than pixels" (§3.1), Squint ">5x" and
  "similar training speed as the SAC state agent" (curve comparison, Fig. 5 right, input
  includes proprioception). ManiSkill3's RGB arm uses proprioception and separately tuned
  hyperparameters.
- PQN's GPU is an A40 (App. C). Its Fig. 11 shows Atari Pong reaching 20 in under 4 min, a direct
  Atari-Pong wall-clock competitor.
- ToMe: 1.5x training speed (Table 4); 1552 vs 930 im/s inference. Lindsey et al. "var. expl.
  0.9" measures linearity of the retinal response, not scene preservation.
- Verified from PDF: Squint, ManiSkill3 (§V.C, Fig. 11), Mind the GAP! (higher runtime for
  masked sparsity), EViT, Hu et al. 2:4, RAD Table 6, BBF 6 h / 10 h, NAIT, Octax, BTR, RISE,
  DrQ-v2, V-Simba, MSPR, agile flight, event frames, PyBatchRender, Gaze, Impoola, MuJoCo
  Playground Table XI, LUT-NN, TabConv, Delta Networks, SparseTem.
- Still unverified: FlashRL posts 1-4, CodecSight 3.0x, Hazy megakernel blog, cuSPARSELt blog,
  A100 datasheet, Obando-Ceron "60%", ManiSkill3 venue, DreamerV3 Nature numbering, and rows
  marked `snippet` or search-only.

### D2 sparse-kernel sources (`notes/research_pass2_sparse_kernels.md`, wave 2)

Main points: nobody has built exact batched sparse *training* for small CNNs. Point-cloud
libraries (spconv 2, TorchSparse++, WarpConvNet) do exact sparse fwd+bwd with a zero
background, the shape of our conv(d) term. Khachatourian 2019 reused activations in Atari RL
training and was slower than dense on a GPU (negative result to cite). The expected A100
break-even is ~30-50% active conv1 windows with packed overlapping blocks (~15-30% with
per-window gathers), about 2x per layer at 10-15% active. Plan for a fixed overhead of ~30%
of dense (SIGE fit). DeltaCNN is CC BY-NC with no backward: cite, don't copy.

| Source | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| spconv 2.x (Yan et al.; traveller59/spconv), 2018-2024 | https://github.com/traveller59/spconv | Batched exact sparse conv incl. SparseConv2d; TC needs C % 8; fast path only kernel volume <= 32 | oracle for conv(d) | sparse_kernels: opened (README, USAGE, PERFORMANCE_GUIDE, BENCHMARK, conv.py class list) |
| MinkowskiEngine / 4D Spatio-Temporal ConvNets, Choy et al., 2019 | https://nvidia.github.io/MinkowskiEngine/benchmark.html | Generalized sparse conv fwd/bwd timings; used by ConvNeXt V2 | related work | sparse_kernels: opened (benchmark page) |
| Minuet: Accelerating 3D Sparse Convolutions on GPUs, Yang et al., 2024 | https://arxiv.org/abs/2401.06145 ; https://github.com/UofT-EcoSystem/Minuet | Sorted map build, padding-efficient GEMM grouping; inference only | map building | sparse_kernels: opened (~88% verbatim) |
| Exploiting Hardware Utilization and Adaptive Dataflow for Efficient Sparse Convolution in 3D Point Clouds (PCEngine), Hong et al., 2023 | https://proceedings.mlsys.org/paper_files/paper/2023/file/8e3e27d07b3f663b7f85c819b9692163-Paper-mlsys2023.pdf | 22.84% utilization on light workloads; fetch-on-demand for small C; gather+scatter up to 40% | small-channel dataflow | sparse_kernels: opened (PDF pp. 1-8) |
| Spira: Exploiting Voxel Data Structural Properties for Efficient Sparse Convolution, 2026 | https://arxiv.org/abs/2511.20834 | Latest engine, inference only | related work | sparse_kernels: search |
| WarpConvNet (NVlabs), 2025-2026 | https://nvlabs.github.io/WarpConvNet/user_guide/sparse_convolutions_internals/ | AB/ABt/AtB as separate tuned kernels; atomic-free mask_gemm; C <= 16 guidance | kernel design | sparse_kernels: opened (2 doc pages) |
| Submanifold Sparse Convolutional Networks / SparseConvNet, Graham & van der Maaten, 2017 | https://github.com/facebookresearch/SparseConvNet | Training with a ground state | related work (see prior-art memo) | sparse_kernels: search (license checked) |
| Inference, Learning and Attention Mechanisms that Exploit and Preserve Sparsity in CNNs, Hackel et al., 2018/2020 | https://arxiv.org/abs/1801.10585 | GPU sparse backward ("stricter", approximate); >10x on 3D; weak at small resolution | related work | sparse_kernels: opened (HTML + PDF Sec. 4) |
| Efficient Spatially Sparse Inference for Conditional GANs and Diffusion Models (SIGE), Li et al., 2022/2023 | https://arxiv.org/abs/2211.02048 ; https://github.com/lmxyy/sige | Cached reference + batch-stacked block gather + fused scatter; 1.9x at 15.5%; break-even 65-75% on 3090; weak at low resolution | forward kernel design; break-even; the f + a latency model | sparse_kernels: opened (v1 verbatim; v4 PDF Fig. 10, ablation, limitations) |
| Dynamic Convolutions: Exploiting Spatial Sparsity for Faster Inference, Verelst & Tuytelaars, 2020 | https://arxiv.org/abs/1912.03203 | Gather/scatter overhead table; trained with dense masks | related work | sparse_kernels: opened |
| EvConv: Fast CNN Inference on Event Camera Inputs, Durvasula et al., 2023 | https://arxiv.org/abs/2303.04670 | 83-98% FLOP cut -> 0.94-1.6x on small nets | break-even caution | sparse_kernels: opened (~75% verbatim) |
| Masked Autoencoders Are Scalable Vision Learners, He et al., 2021 | https://arxiv.org/abs/2111.06377 | Row dropping: 2.8x wall clock for 3.3x FLOPs | packing analogy for conv1 | sparse_kernels: opened |
| Scaling Language-Image Pre-training via Masking (FLIP), Li et al., 2023 | https://arxiv.org/abs/2212.00794 | 0.33x time at 0.28x FLOPs | packing analogy | sparse_kernels: opened |
| PatchDropout: Economizing Vision Transformers Using Patch Dropout, Liu et al., 2023 | https://arxiv.org/abs/2208.07220 | FLOP/memory halving; no wall clock | related work | sparse_kernels: opened |
| ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders, Woo et al., 2023 | https://arxiv.org/abs/2301.00808 | Sparse-conv CNN training only ~1.05-1.8x at 40% active (A6000) | break-even for small CNNs | sparse_kernels: opened (incl. Appendix C, Fig. 6 PDF) |
| Designing BERT for Convolutional Networks (SparK), Tian et al., 2023 | https://arxiv.org/abs/2301.03580 | Sparse conv for masking, not for speed | related work | sparse_kernels: opened |
| Efficient Sequence Packing without Cross-contamination (v1: "Packing: Towards 2x NLP BERT Acceleration"), Krell et al. (Graphcore), 2021 | https://arxiv.org/abs/2107.02027 | Cross-sample packing ~2x at >50% padding | packing analogy | sparse_kernels: search (title from memory) |
| ESDA: A Composable Dynamic Sparse Dataflow Architecture for Efficient Event-based Vision Processing on FPGA, 2024 | https://arxiv.org/abs/2401.05626 | Event sparse conv lands on FPGAs, not GPUs | event-camera note | sparse_kernels: search |
| No Dense Tensors Needed: Fully Sparse Object Detection on Event Voxel Grids (SparseVoxelDet), 2026 | https://arxiv.org/abs/2603.21638 | Event detector trained with spconv; memory numbers only | event-camera note | sparse_kernels: search |
| Boosting MLPerf Training Performance with Full-Stack Optimization, NVIDIA blog | https://developer.nvidia.com/blog/boosting-mlperf-training-performance-with-full-stack-optimization/ | Unpadding = dynamic shapes vs CUDA graphs | fixed cap + overflow | sparse_kernels: search |
| Sparse Weight Activation Training (SWAT), Raihan & Aamodt, 2020 | https://arxiv.org/abs/2001.01969 | Speedups only on a simulated accelerator | related work | sparse_kernels: opened (overheads in tail) |
| ReSprop: Reuse Sparsified Backpropagation, Goli & Aamodt, 2020 | https://openaccess.thecvf.com/content_CVPR_2020/papers/Goli_ReSprop_Reuse_Sparsified_Backpropagation_CVPR_2020_paper.pdf | Fine-grained backward sparsity doesn't pay on GPUs | related work | sparse_kernels: opened (PDF pp. 1, 2, 6, 7) |
| SparseTrain: Leveraging Dynamic Sparsity in Training DNNs on General-Purpose SIMD Processors, Gong et al., 2020 | https://arxiv.org/abs/1911.10175 | Exact ReLU-sparsity training on CPU; cross-over 10-20%; BN removes it | related work | sparse_kernels: opened (HTML + PDF Sec. 5) |
| Sparse GPU Kernels for Deep Learning (Sputnik), Gale et al., 2020 | https://arxiv.org/abs/2006.10901 | Weight-sparse SpMM beats dense from 71% sparsity on V100 | weight-sparsity contrast | sparse_kernels: opened |
| PECAN: A Product-Quantized Content Addressable Memory Network, Ran et al., 2022/2023 | https://arxiv.org/abs/2208.13571 | Learned prototype tables, approximate | sprite-table related work | sparse_kernels: opened (training details in tail) |
| DeepGEMM: Accelerated Ultra Low-Precision Inference on CPU Architectures using Lookup Tables, Ganji et al., 2023 | https://arxiv.org/abs/2304.09049 | Exact LUT over quantized values; inference only | sprite-table related work | sparse_kernels: opened |
| Deep Convolutional Tables: Deep Learning without Convolutions, Dekel, Keller, Bar-Hillel, 2024 | https://arxiv.org/abs/2304.11706 | Table-indexed layers trained by soft relaxation | sprite-table related work | sparse_kernels: search |
| Pixel Embedding: Fully Quantized CNN with Differentiable Lookup Table, 2024 | https://arxiv.org/abs/2407.16174 | First-layer LUT with a differentiable table | sprite-table related work | sparse_kernels: search |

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
