# Pass 2: pixel RL SOTA judged by wall-clock (Opus research subagent, 2026-12-14)

Read-only literature pass. Extends `research_opus_rl_encoders_wallclock.md`,
`research_gpt63_sota.md`, `research_astra_encoder_designs.md` and CITATIONS.md A-D; rows
already verified there are not repeated unless this pass corrected or upgraded them.

Method: 38 web searches; ~45 primary pages opened through fetch agents (arXiv abstract +
HTML full text, blogs, READMEs) plus the DreamerV3 PDF read locally with pdftotext. For long
papers the fetch agent read the first ~40k characters verbatim and summarised the rest; such
claims are marked "partial" below and need a PDF check before they go into a paper. Elapsed
time was not measured precisely; the fetch agents alone ran ~7 min in parallel, so total
effort was probably near, not clearly above, 30 minutes. Status words: **opened** (full or
main text read), **partial** (abstract + part of the text; locator came from a summary),
**abstract**, **snippet** (search result only), **memory**.

Cross-paper numbers mix GPUs, metrics (env-only SPS, training SPS, time to fixed frames,
time to a score) and score definitions. They do not rank methods.

## (a) Systems and papers with wall-clock numbers

| System / paper | Task, obs | Hardware | Number | What it measures |
|---|---|---|---|---|
| **Ours** (render-less pilot) | Atari Pong port, pixels vs state, PPO + fused CNN | A100 | state 1.2 s, pixels 9.6 s to held-out 18; pixel SPS 2.1M vs 16.3M needed | held-out time-to-score |
| FlashRL post 5 (Dec 9 2026) | Atari Pong from RAM-computed 52x40 gray pixels, fixed 8x8 DCT (8 coeffs/patch), MLP | RTX 5090; Ryzen 5950X | "~1 second" to +16 point diff (median, 16 seeds); 8 s on CPU; rl_games/EnvPool median +6 in 2 min at sticky 0.25; ~79M steps (150x128x4096, our arithmetic) | **training** point difference, sampled actions; compile inclusion unstated |
| FlashRL README | same | RTX 30+ | "~1B SPS" `flash` backend; "120 DCT coefficients (instead of 8400 pixels)" | throughput; README and post disagree on obs size (120/8400 vs 240/2080) |
| PufferLib 4.0 blog | Ocean suite, MinGRU, no pixel envs | RTX 5090 | 15M SPS standard model, >20M small; "3-5x faster" solves vs 3.0 | training SPS; no pixel/CNN numbers |
| PufferLib 3.0 blog | Ocean | RTX 5090 | up to 4M SPS; Breakout "30 second demo" video | training SPS; no obs type / score stated |
| PufferLib 2.0 (RLC 2025) | Ocean Pong / Breakout (state) | RTX 4090 | Pong 3-5 s, Breakout 20-30 s | solve time (snippet only) |
| JAXtari (NeurIPS 2026) | 15 JAX Atari games, 84x84 gray 4-stack vs objects | A100 40GB | pixel PPO mean 32 min / 100M steps (2048 envs); object 8 min (8192 envs) but paper also says 12 and 17 min; ">=11M SPS" env | fixed-work time incl. JIT; not time-to-score |
| PQN (ICLR 2025) | Atari-10, Nature-style CNN, Craftax | GPU type not found in read text | Atari-10: 1 h vs 2.5 h PPO; +100M frames ~30 min reaches Rainbow median | time to fixed frames |
| Octax (ICLR 2026) | CHIP-8 64x32 pixels, PPO | RTX 3090 (env); A100 (training) | 350k SPS env-only (8192 envs) vs EnvPool ~25k; training runs avg 65 min for 5M steps with 24 runs sharing one A100 | env-only; shared-GPU training |
| Craftax (ICML 2024) | Craftax symbolic vs pixels | RTX 4090 | symbolic "around 10x faster" than pixels (§3.1); Classic-Symbolic 405,618 SPS end-to-end (Table 1); PPO 1B steps in 51 min | training SPS (symbolic only measured) |
| ManiSkill3 (2024/25) | PickCube PPO, state vs 128x128 RGB | RTX 4090 | state ~1 min, RGB ~10 min to near-100% success | time to success, tuned for speed (partial) |
| Squint (RA-L 2026) | ManiSkill3, 16x16 wrist cam (area-downsampled from 128x128) + proprio, SAC | RTX 3090 | 15 min budget, most tasks <6 min; "similar training speed as the SAC state agent" (§VI, Fig. 5); compile + CUDA graphs + bf16 ">5x"; 60% updates / 38% sim+render | time to success curve |
| MuJoCo Playground (2025) | Madrona-rendered Cartpole / Panda | RTX 4090 | render 6% / 18%, updates 91% / 57% | per-stage split (verified pass 1) |
| PyBatchRender (Jan 2026) | CartPoleBalance render | RTX 4090 | 1.6M FPS vs Madrona MJX 403k at 64x64; cites PPO at 30-50k FPS | render-only throughput |
| PixelBrax (2025) | Brax from pixels in JAX | A100 40GB | "two orders of magnitude faster" than CPU-render benchmarks (figure only) | env + render + conv fwd |
| Rendering-free event frames (Oct 2026) | analytic event proxy, 64x64 | RTX 4090 | 17 µs vs 6.9 ms per frame; 40M steps in 34 min (abstract: <30 min) | training time; changes the sensor |
| Agile flight from pixels (RSS 2024) | quadrotor, 84x84 gate mask | n/s | state ~3 h vs pixels ~1 day (400M steps), Fig. 4 | training time |
| MSPR (2026) | goal-cond. RL, 64x64 | RTX 4090 / H100 MIG | state ~3.5 h vs pixels ~4.5 h (App. C.3, partial) | training time |
| SAGE (Dec 2026) | DMC/Meta-World pixels with state guidance | — | no wall-clock; ~85% of SAC-state return | frames only |
| CuLE (2019/20) | Atari Pong on GPU emulator | Titan V | 3.1 / 5.9 min to score 18 | time-to-score (verified pass 1) |
| BBF (ICML 2023) | Atari 100k, scaled IMPALA | A100 | "10 hours with a single CPU and half of an A100" (RR8, §5); "about 6 hours on single GPU" (§4) | time to 100k steps |
| DreamerV3 (2023/25) | Atari 100k | A100 | 0.1 A100 GPU-days per run (Table 9), vs EffMuZero 0.6, IRIS 3.5, SPR 0.1 | GPU-days to 100k steps |
| SpeedyZero (ICLR 2023) | Atari 100k | multi-node cluster | human-level in 35 min, 14.5x EfficientZero | distributed (abstract only) |
| BTR (ICML 2025) | Atari 200M, IMPALA-style | RTX 4090 desktop | 200M frames in 12 h (11.5 h); A100 22 h; PQN "2 Hours" in Table A3 | time to fixed frames (partial) |
| RISE (Dec 2025) | Atari, recurrent off-policy + frozen ResNet18 encodings | RTX 4090 | 84% less walltime than LSTM baseline | time to fixed frames |
| MR.Q (ICLR 2025) | Atari + continuous | n/s | Atari only parameter counts (4.4M vs DreamerV3 187M); FPS only for HalfCheetah (49 vs 18) | no Atari wall-clock |
| DrQ-v2 (ICLR 2022) | DMC pixels | V100 | 96 FPS vs DrQ 28 / CURL 16; easy/medium/hard 2.9/8.6/86 h | training FPS |
| V-Simba (RLC 2026) | DMC/Adroit/Meta-World pixels, pointwise-conv encoder | RTX 3090 | 5.4 → 4.8 h per 1M DMC steps, 7.2M → 5.0M params | training time |
| Gaze on the Prize (2025) | ManiSkill3 PPO 128x128 | A40 | CNN 0.90 s/iter (2,120 SPS); ViT-2M 9.00 s (410); DINOv2 ViT-S 3.01 s | per-iteration encoder cost |
| Impoola / Higher resolution (TMLR 2026) | Procgen-HD 48-112 px | A100 | 64→112 px ~2.7x training time; Impoola 0.9M vs Impala 4.4M params | training time vs resolution (partial) |
| QuaRL / ActorQ (TMLR 2022) | DMC/Gym, int8 actors | V100 + CPU actors | 1.5-5.41x end-to-end to 95% reward | time-to-reward (actor-only quantisation) |
| Simplicial Embeddings (ICLR 2026 per OpenReview) | FastTD3/PPO incl. 28 pixel Atari games | — | "no loss in runtime"; timing table covers humanoid only | timing on state tasks only |

## (b) Our claims: known vs open

Already known (cite, do not claim):
- Pixels cost several times state per step at similar sample counts: ManiSkill3 (~10x),
  Craftax (~10x), JAXtari (~4x with batch confound), agile flight (~8x), MSPR (~1.3x).
- Low resolution and native low-res rendering speed training: JAXtari, Squint, SEER;
  higher resolution costs ~2.7x time (Impoola).
- Updates, not rendering, dominate many GPU pixel pipelines: MuJoCo Playground, Squint (60/38).
- Fixed transforms (DCT) make pixel RL very fast: NAIT, FlashRL (~1 s Pong), SCOPE.
- Engineering (compile, CUDA graphs, bf16, fusion) gives >5x: Squint, PufferLib 4.0.
- Encoder choice dominates PPO iteration cost (ViT ~10x CNN): Gaze on the Prize.
- Pruned/sparse encoders keep or improve score at 90-95% sparsity (Obando-Ceron 2024,
  Graesser 2022, Sokar & Castro 2025), but none measures wall-clock; Sokar & Castro say masked
  sparsity gives no runtime gain.

Look open (no source found after 38 searches):
- A **learned, end-to-end** pixel encoder reaching **held-out time-to-score within ~1.5x of
  the state policy in the same trainer and GPU** on Atari-like games.
- Time-to-score comparison of learned encoders vs FlashRL-style fixed DCT in one trainer.
- Exploiting render structure in the encoder (sprite-delta forward+backward, rasterising into
  learned filters): no RL or graphics paper.
- Real (not masked) sparse or low-precision **training** kernels for an RL CNN with measured
  wall-clock. QuaRL quantises actors only; Squint bundles bf16 with other changes.
- Per-stage profiles of a fused pixel PPO trainer at >1M SPS (published splits are at 10-50k).

## (c) Strongest competitors to "Render less, learn faster"

1. **FlashRL (codingfisch, Dec 2026 blog + code)**: same task (Atari Pong from pixels), same
   speed range (~1 s on a 5090; 1.25 s on our A100), with a "100x" claim over rl_games/EnvPool.
   Weak spots: fixed DCT on pixels computed from RAM, training-return metric with sampled
   actions, no held-out eval, compile time unstated, README/post inconsistencies, not peer
   reviewed. A paper must beat or match it at held-out time-to-score, or show the learned
   encoder matters on games where a fixed DCT saturates.
2. **Squint (RA-L 2026)**: the only peer-reviewed claim found that visual RL reaches
   "similar training speed as the SAC state agent". Robotics, SAC, 16x16 **plus
   proprioception** (partly state), figure-level comparison. It already owns the "low-res +
   compile + bf16" recipe; our novelty must lie in the encoder, not those tricks.
3. **JAXtari (NeurIPS 2026)**: strongest peer-reviewed Atari pixel-throughput baseline
   (100M pixel steps in ~32 min, objects 8-17 min) and the natural multi-game testbed; it
   reports fixed-work time, not time-to-score.
No 2025-2026 paper found titled or framed as closing the pixel-to-state wall-clock gap on
games with a learned encoder. SAGE (Dec 2026) uses "efficient" for sample efficiency only.

## (d) Citation table

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Road to FlashRL, posts 1-5, codingfisch, 2026 | https://codingfisch.github.io/2026/12/09/flashrl5.html | Pong pixels ~1 s on 5090 via fixed DCT; 100x vs rl_games; cookie env 525M-1.59B SPS | main baseline / intro | opened (post 5 + posts 1-4) |
| FlashRL README, codingfisch, 2026 | https://github.com/codingfisch/flashrl | "~1B SPS"; 120 DCT coeffs vs 8400 pixels (conflicts with post 5) | baseline; footnote on obs size | opened |
| PufferLib 4.0 release, Suarez, 2026 | https://puffer.ai/blog/4.0/ | 15M / >20M SPS on one 5090; no pixel numbers | systems related work | opened |
| PufferLib 3.0 release, Suarez, 2025 | https://puffer.ai/blog/3.0/ | up to 4M SPS on one 5090 | systems related work | opened |
| PufferLib 2.0, Suarez, RLC 2025 | https://rlj.cs.umass.edu/2025/papers/Paper151.html | Ocean Pong 3-5 s, Breakout 20-30 s (state) | state baseline context | snippet (pass 1: opus paper) |
| JAXtari, Delfosse, Emunds, Seitz, Wette, Blüml, Kirn, Mandok, Kersting, 2026 | https://arxiv.org/abs/2610.23650 | pixel 32 min vs object 8-17 min per 100M on A100; OC time inconsistent in paper | competitor; multi-game testbed | partial |
| Simplifying Deep TD Learning (PQN), Gallici, Fellows, Ellis, Pou, Masmitja, Foerster, Martin, 2025 | https://arxiv.org/abs/2407.04811 | Atari-10 in 1 h vs 2.5 h PPO | systems related work | partial (authors now verified) |
| Octax, Radji, Michel, Piteau, 2025/26 | https://arxiv.org/abs/2510.01764 | 350k SPS CHIP-8 pixels vs EnvPool 25k; 65 min runs | GPU pixel env related work | partial |
| Craftax, Matthews et al., 2024 | https://arxiv.org/html/2402.16801v1 | symbolic ~10x faster than pixels; Table 1 is symbolic | state-vs-pixel gap prior | opened |
| ManiSkill3, Tao et al., 2024/25 | https://arxiv.org/abs/2410.00425 | PickCube state ~1 min vs RGB ~10 min, 4090 | state-vs-pixel gap prior | partial |
| Squint, Almuzairee, Christensen, 2026 | https://arxiv.org/html/2602.21203v2 | "similar training speed as the SAC state agent"; >5x from compile/CUDA graphs/bf16; 60/38 split | closest competitor claim; related work | opened |
| PyBatchRender, Rudakov, Shock, Cowley, 2026 | https://arxiv.org/abs/2601.01288 | 1.6M FPS render vs Madrona 403k; PPO 30-50k FPS bound | render-cost related work | opened |
| PixelBrax, McInroe, Garcin, 2025 | https://arxiv.org/abs/2502.00021 | GPU rendering 100x CPU-render benchmarks | systems related work | opened |
| Rendering-Free Event Frame Simulation, Ou et al., 2026 | https://arxiv.org/abs/2610.37543 | skip rendering entirely: 17 µs vs 6.9 ms/frame | "render less" related work | opened |
| Demonstrating Agile Flight from Pixels without State Estimation, Geles et al., 2024 | https://arxiv.org/abs/2406.12505 | state ~3 h vs pixels ~1 day | gap prior | opened |
| MSPR, Chidambaram Adaikkappan et al., 2026 | https://arxiv.org/abs/2605.09364 | state 3.5 h vs pixels 4.5 h | gap prior | partial |
| SAGE, Jing, Wang, Li, Liu, 2026 | https://arxiv.org/abs/2612.11022 | state-guided pixel RL; no wall-clock | related work (sample efficiency) | partial |
| Bigger, Better, Faster (BBF), Schwarzer et al., 2023 | https://arxiv.org/abs/2305.19452 | 10 h on half an A100 (RR8) vs EfficientZero 8.5 h on 4 GPUs + 512 cores | Atari 100k compute context | opened |
| DreamerV3, Hafner, Pasukonis, Ba, Lillicrap, 2023/25 | https://arxiv.org/abs/2301.04104 | Atari 100k 0.1 A100 GPU-days (Table 9) | Atari 100k compute context | opened (PDF) |
| EfficientZero V2, Wang et al. (authors from memory), 2024 | https://arxiv.org/abs/2403.00564 | no Atari wall-clock found | related work | partial |
| SpeedyZero, Mei et al., ICLR 2023 | https://mlanthology.org/iclr/2023/mei2023iclr-speedyzero/ | Atari 100k human-level in 35 min, distributed | wall-clock context | abstract |
| MR.Q, Fujimoto et al., 2025 | https://arxiv.org/abs/2501.16142 | small model, faster than model-based; no Atari timing | related work | partial |
| Beyond The Rainbow, Clark et al. (full author list from memory: check), 2025 | https://arxiv.org/abs/2411.03820 | 200M frames in 12 h on a 4090; IMPALA-style encoder | systems related work | partial |
| RISE, Clark, Evers, Hare, 2025 | https://arxiv.org/abs/2512.20513 | precomputed frozen-encoder features cut walltime 84% | frozen-encoder arm | opened |
| Cleanba, Huang et al., ICLR 2024 | https://arxiv.org/abs/2310.00036 | 1 A100 + 10 CPU Atari; reproducible async | systems related work | snippet |
| DrQ-v2, Yarats, Fergus, Lazaric, Pinto, 2021 | https://arxiv.org/abs/2107.09645 | 96 FPS vs DrQ 28 on V100; custom shift 2x | augmentation cost | opened (8 vs 88 h typo in HTML) |
| RAD, Laskin et al., NeurIPS 2020 | https://arxiv.org/abs/2004.14990 | augmentation time per 100k steps (Table 6, not 5) | augmentation cost | partial |
| V-Simba, Kim et al., RLC 2026 | https://arxiv.org/abs/2608.07870 | pointwise convs + LN encoder, 5.4→4.8 h per 1M steps | encoder design related work | opened |
| SimBa, Lee et al., ICLR 2025 | https://arxiv.org/abs/2410.09754 | architecture-level compute efficiency (state) | related work | snippet |
| SimbaV2, Lee et al., ICML 2025 | https://arxiv.org/abs/2502.15280 | state-only; no pixel results | related work | snippet |
| BRO, Nauman et al., 2024 | https://arxiv.org/abs/2405.16158 | wall-clock vs TD-MPC2 (state) | related work | snippet |
| FlashSAC, Kim et al., RSS 2026 | https://arxiv.org/abs/2604.04539 | vision DMC wall-clock only in figures | related work | partial |
| Gaze on the Prize, Lee et al., 2025 | https://arxiv.org/abs/2510.08442 | PPO iteration: CNN 0.90 s vs ViT-2M 9.00 s on A40 | encoder-cost evidence | partial |
| Mind the GAP!, Sokar, Castro, NeurIPS 2025 | https://arxiv.org/abs/2505.17749 | encoder→dense bottleneck; masked sparsity gives no runtime gain | projection design; sparse-kernel gap | partial |
| In value-based deep RL, a pruned network is a good network, Obando-Ceron, Courville, Castro, ICML 2024 | https://arxiv.org/abs/2402.12479 | 95% sparse Impala +50-60%; Nature CNN little gain; no speed | sparse encoder arm | partial |
| The State of Sparse Training in Deep RL, Graesser, Evci, Elsen, Castro, ICML 2022 | https://arxiv.org/abs/2206.10369 | sparse > dense at equal params; FLOP savings only theoretical | sparse encoder arm | partial |
| A Closer Look at Sparse Training in Deep RL, NeurIPS 2024 | https://neurips.cc/virtual/2024/109144 | RigL in DQN; bias removal | sparse related work | snippet |
| Higher Resolution, Better Generalization (Impoola), Trumpp, Çağatan, Akgün, Caccamo, TMLR 2026 | https://arxiv.org/abs/2605.10546 | 64→112 px ~2.7x training time; GAP encoder 0.9M params | resolution ablation | partial |
| Emergent Sparsity in Frozen Random CNNs, Norton, 2026 | https://arxiv.org/abs/2607.26059 | frozen random CNN Pong +18.7 (c10); 1-3 active FC1 units | frozen-random arm | opened |
| QuaRL, Krishnan et al., TMLR 2022 | https://arxiv.org/abs/1910.01055 | int8 actors 1.5-5.41x end-to-end | low-precision arm | partial |
| Simplicial Embeddings, Obando-Ceron et al., 2025/26 | https://arxiv.org/abs/2510.13704 | pixel Atari PPO gains, runtime-neutral (timed on humanoid only) | projection-layer idea | partial |
| Hausknecht & Stone, Deep Recurrent Q-Learning, 2015 | https://arxiv.org/abs/1507.06527 | LSTM vs frame stack on ALE | frame stack vs MinGRU ablation | memory (via POPGym Arcade snippet) |
| POPGym Arcade, 2025 | https://arxiv.org/abs/2503.01450 | GPU pixel POMDPs; memory vs stacking | frame stack vs recurrence | snippet |

Corrections to earlier notes: RAD's timing table is Table 6; BBF quotes both "about 6 h" (§4)
and "10 h" (§5); JAXtari's object-centric time varies (8/12/17 min); FlashRL README and post 5
disagree on observation size and CNN MACs; ManiSkill3 authors and PQN authors are now verified.
