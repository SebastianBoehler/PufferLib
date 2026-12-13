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
