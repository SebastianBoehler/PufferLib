# Pass 2 verification: numbers in the two pass-2 memos checked against primary sources (2026-12-14)

Scope: every number or strong claim in `research_pass2_sota_wallclock.md` (SOTA memo) and
`research_pass2_interdisciplinary.md` (cross-field memo) that a paper might cite, with priority on the
sources the brief named. Read-only pass; no other file was edited.

**Method.** 48 PDFs were downloaded straight from arXiv (latest version, listed below), plus the
PufferLib 2.0 RLC PDF, and converted with `pdftotext -layout`. Each claim was located by searching
the full text and then reading the passage, table or figure caption around it. That covers the
appendices, so no number below rests on an abstract or a fetch summary unless the row says so.
FlashRL post 5, the FlashRL README, `examples/ale_pong.py` at commit e801768e (via the GitHub API),
the PufferLib 3.0/4.0 blog posts and the Gueguen NeurIPS abstract page were fetched as raw HTML or
text. arXiv "Comments" fields were read for venues. Figure values were read from text labels that
pdftotext extracts (bar or curve labels, captions); plotted curves themselves were not digitised.
Time spent was about 35 minutes of reading.

Versions read: Squint 2602.21203v2, JAXtari 2610.23650v1, MuJoCo Playground 2502.08844v1, Mind the
GAP 2505.17749v2, SBNet 1801.02108v2, Tuteja 2611.17212v1, Pietroń 2011.06295v2, LUT-NN 2302.03213v2,
Lindsey 1901.00945v1, ManiSkill3 2410.00425v2, Craftax 2402.16801v2, NAIT 2203.03078v1, DreamerV3
2301.04104v2, BBF 2305.19452v3, RAD 2004.14990v5, PQN 2407.04811v6, Octax 2510.01764v3, Gaze
2510.08442v3, Impoola 2605.10546v2, BTR 2411.03820v2, RISE 2512.20513v1, Norton 2607.26059v1, ToMe
2210.09461v3, EViT 2202.07800v2; the others were the latest arXiv version as of today.

Verdicts: **confirmed** (the source says this, at the stated setup); **wrong** (correct value
given); **setup differs** (the number is right but the memo's setup, scope or framing is not);
**could not access** / **not checked**.

## 1. Priority sources

| Claim as written in memo | Source + exact location | Verdict | Note |
|---|---|---|---|
| Squint: 16x16 wrist cam, area-downsampled from 128x128, + proprio, SAC, RTX 3090 | Squint §IV "Resolution Squinting"; §V "We only use the wrist camera image and proprioceptive state"; Fig. 1 caption | confirmed | Inputs are image + proprioceptive state |
| Squint: 15 min budget, most tasks < 6 min | Abstract ("most tasks converging in under 6 minutes"); Fig. 1 per-task times 2, 2, 3, 4, 5, 6, 6, 9 min | confirmed | One task takes 9 min |
| Squint: "similar training speed as the SAC state agent" (§VI, Fig. 5) | §VI "Comparison with Visual DAgger"; Fig. 5 (right) | confirmed, setup differs | The sentence sits in the Visual-DAgger comparison: Fig. 5 right plots Squint vs SAC-state vs DAgger (whose curve includes the SAC-expert time). Success rate vs wall time, mean over 8 tasks x 5 seeds. It is a visual curve comparison, with no time-to-threshold number. Cite it as "similar wall-clock learning curves to a state-based SAC agent on 8 ManiSkill3 SO-101 tasks" |
| Squint: compile + CUDA graphs + bf16 ">5x" | §IV "Pytorch Optimizations": "Combined, these optimizations give more than a 5x speedup in training speed." | confirmed | Text claim only. Fig. 7 (left-middle) shows compile and CUDA-graph ablations for **state** SAC; no table gives the 5x for the visual agent |
| Squint: 60% updates / 38% sim+render | Fig. 7 (right) "Training Time Breakdown": Gradient Updates 59.8% (8.8 min), Env Step (Sim + Render) 38.0% (5.6 min), Other 2.1% (0.3 min), 14.7 min total; also §VI text | confirmed | 16x16 renders, 10 Hz control, RTX 3090 |
| Squint "first" claim | §I contributions: "first method to demonstrate zero-shot sim-to-real transfer of a contact-rich stacking policy, trained entirely from scratch with no demonstrations, in under 15 minutes on a single consumer GPU" | confirmed | Narrow "first": stacking, sim-to-real, < 15 min. Not a first for pixel-vs-state speed |
| Squint venue RA-L 2026 | PDF header "Accepted August, 2026"; arXiv comment "Accepted to IEEE RA-L 2026" | confirmed | |
| JAXtari: 84x84 gray, 4-frame stack | §4 setup ("frame skipping, frame stacking, and preprocessing to 84 × 84 grayscale"); App. D list | confirmed | |
| JAXtari: pixel PPO mean 32 min / 100M steps, 2048 envs | App. E.1 "Wall-Clock Throughput to 100M Steps"; Fig. 8 caption ("On average, pixel-based approaches need 32 minutes"); A100 40GB | confirmed | Per-game labels 18-52 min (Pong 18, Montezuma 52); mean of the 15 labels = 31.9. **Includes JAX compile time** (caption). Fixed work, not time-to-score |
| JAXtari: object 8 min (8192 envs), "but paper also says 12 and 17 min" / "OC time inconsistent" | Fig. 9 caption (mean 8 min); App. E.1 text "OC even faster at a maximum of 12min"; §5 main text "under seventeen minutes" | setup differs | Not inconsistent. 8 = mean (labels 3-12 min, mean 7.8), 12 = the slowest game, 17 = a loose upper bound in the main text. Drop "inconsistent" |
| JAXtari: ">= 11M SPS" env | §5 (RQ2) and Fig. 4b: "JAXtari-15 environments reach at least a throughput of 1M steps-per-second compared to a maximum of 360k for ALE-VectorEnv and a maximum of 280k for EnvPool" | **wrong: >= 1M SPS** | The paper also says Pong/Freeway exceed 100M SPS with OC observations (Fig. 4a) and pixel throughput is 5x ALE-VectorEnv/EnvPool on average (Fig. 4b) |
| JAXtari: pixel ~4x object | DERIVED from Fig. 8/9 means (32 / 8) | confirmed as arithmetic | Confound confirmed: 2048 vs 8192 envs, and OC skips rendering (§5). Pong alone is 18 vs 3 min (6x) |
| JAXtari venue NeurIPS 2026 | arXiv comment "Advances in Neural Information Processing Systems (NeurIPS 2026)" | confirmed | The v1 PDF itself is labelled "Preprint." Cite the proceedings version once out |
| FlashRL post 5: ~1 s to +16 point diff, median of 16 seeds, RTX 5090 | Post 5, section "pong.py": "wins with a 16 point difference after about 1 second of training on an RTX 5090 (median point difference of 16 seeds)" | confirmed | 4096 agents x 128 steps x 150 epochs, A2C-style loop, ANVIL2 optimizer, sticky 0.25 |
| FlashRL: 8 s on CPU (Ryzen 5950X) | Post 5, same section | confirmed, setup differs | Different config: 128 agents, 256 steps, 1000 epochs, 64-unit 1-layer net, lr 0.002 |
| FlashRL: rl_games/EnvPool median +6 in 2 min at sticky 0.25 | Post 5, Appendix "Reproducing rl_games" table | confirmed | Author's own reproduction, 16 seeds, RTX 5090, with `max_lr` changed to 1e-2. At sticky 0: median 19, 2/16 seeds reach 20 |
| FlashRL: "100x" | Post 5: "over a 100x speedup over the previous state of the art, at a better score" | confirmed (quote) | 1 s to +16 vs 2 min to +6: different scores, and only the rl_games baseline at sticky 0.25 |
| FlashRL: ~79M steps (150x128x4096, our arithmetic) | DERIVED | confirmed as arithmetic (78.6M) | Post 5 says pong.py runs at "~100M steps/s", so the ~1 s mark is roughly the whole run |
| FlashRL: compile inclusion unstated | Post 5 (flash backend is "JIT compiled") | confirmed | No statement on whether JIT time is in the ~1 s |
| FlashRL: training metric with sampled actions | Post 5 Appendix: "Points are rl_games' own logged metric ... with sampled actions (like FlashRL's)" | confirmed | |
| FlashRL: "no held-out eval" (SOTA memo §c) | Post 5, Appendix "Transfer to Real Atari Pong": seeds 1-3, final nets played greedily (`argmax`) on gymnasium `ALE/Pong-v5`, 32 games: 18.0 / 18.5 / 19.1 vs 18.2 / 18.7 / 19.2 in AtariPong | **wrong** | There *is* a held-out final-policy eval on real ALE, greedy actions, `v5` (sticky 0.25 by default). What is missing is a held-out *time-to-score* curve: the ~1 s figure is still the training metric. Reword the critique accordingly |
| FlashRL: 52x40 gray from RAM, 8x8 DCT, 8 coeffs/patch, 240 values | Post 5 "Where Are the Pixels?!" | confirmed | "Instead of (52×40=)2080 pixel values, only 240 values (6×5 patches × 8 DCT coefficients)" |
| FlashRL: MACs Nature-CNN vs PatchEmbed+MLP | Post 5 table: 9.3M / 24.8M (rollout / training) vs 0.06M / 0.1M | confirmed | |
| FlashRL README: "~1B SPS" flash backend on "RTX 30+" | README "Training" table (Max. Speed ~1B SPS); "RTX 30+" is from the FAQ hardware-support table | setup differs | "RTX 30+" is the minimum GPU for the flash backend, not the measurement GPU. The README gives no hardware or env for ~1B SPS (the cookie env, per the posts) |
| FlashRL README vs post 5 disagree on obs size (120/8400 vs 240/2080) and MACs | README FAQ "Why is there no CNN": "120 DCT coefficients (instead of 8400 pixels)", 7.6M / 21.9M MACs; `examples/ale_pong.py` @ e801768e line 17-18: `pixel_scale=4, patch_size=8, embed_dim=8` | confirmed | The example the README cites uses the post-5 config (2080 px, 240 coeffs), so the README numbers look stale. Cite post 5, not the README |
| FlashRL cookie env 525M-1.59B SPS | Posts 1-4 | not checked | Posts 1-4 were not opened in this pass |
| PufferLib 4.0: 15M SPS standard, >20M small, RTX 5090, "3-5x faster" | puffer.ai/blog/4.0 | confirmed | "up from 3-5M in Puffer 3"; no pixel numbers |
| PufferLib 3.0: up to 4M SPS on RTX 5090; 30 s demo | puffer.ai/blog/3.0 | confirmed | |
| PufferLib 2.0 (RLC 2025): Ocean Pong 3-5 s, Breakout 20-30 s, RTX 4090 | RLJ_RLC_2025_151.pdf, "Versioning Note" | **wrong: these are PufferLib 3.0 numbers on a single RTX 5090** | The paper (pages 1378-1388) puts them in a note about 3.0. Its own 2.0 numbers: PPO demo trains Ocean envs at 300k-1.2M SPS on one RTX 4090 |
| MuJoCo Playground: render 6% / 18%, updates 91% / 57% (Cartpole / Panda) | App. D.3, **Table XI** (derived by the authors from Table X), RTX 4090, 5 runs | confirmed | Full split: physics 0.02 / 0.24, rendering 0.06 / 0.18, inference 0.01 / 0.01, update 0.91 / 0.57. Main text §D: physics + render + inference = 9% / 43%. Render resolution for Table X is not stated in its caption |
| Mind the GAP!: masked sparsity gives no runtime gain | §4 "Efficient" paragraph + Fig. 7 (GPU hours per game vs IQM): "The high runtime observed in sparse methods, despite their low effective density, stems from the fact that sparsity is only simulated with parameter masking" | confirmed, stronger | The paper says sparse methods had *high* runtime, not just no gain. NeurIPS 2025 confirmed (PDF footer). Sparse runs use 90% sparsity following Graesser et al. |
| Mind the GAP!: encoder-to-dense bottleneck | §3, Fig. 1 | confirmed | |
| SBNet: "does not slow down ... at 50-60%" | §5, discussion of Fig. 6 (residual blocks, conv-2, 400x704, road-map masks) | confirmed | GTX 1080Ti, TensorFlow 1.2.1 / cuDNN 6, inference. Batch size not stated |
| SBNet: 3.39x / 2.47x at 90% (synthetic) | **Table 1**: single 3x3 conv, synthetic mask, 90% sparsity; conv-2 400x704x24 = 3.39x, conv-3 200x352x48 = 2.47x | confirmed, setup differs | The same table shows the speedup collapsing on smaller maps: conv-4 100x176x64 = 1.34x, **conv-5 50x88x96 = 0.88x (slower than dense)**. Our 52x40 frames (13x10 conv1 output) are smaller than conv-5. Residual units do better (Table 2: 8.22x at conv-2, 1.64x at conv-5) |
| SBNet: 2.7x full detector | §5: "When using model predicted computation masks, we are able to reach 2.7× speedup"; KITTI: "over 2.6×" | confirmed | Titan XP for full-network benchmark |
| Unstructured sparse conv, Tuteja: A100 break-even ~91-92% (OC 64-128), max 1.65x at 98% | §6.1 + Fig. 5a | confirmed, setup differs | Crossover ~91% (OC 64), ~92% (OC 112, 128); OC 48 / 80 already 1.07x / 1.03x at 90%; 1.65x is OC 80 at 98%. Setup: **weight** sparsity, 3x3 conv, H = W = 256, **N = 32**, IC = 32, CUDA cores, vs PyTorch dense. SC'26 AI-on-HPC workshop confirmed (arXiv comment) |
| Unstructured sparse conv, Pietroń: break-even ~78-90% (V100, batch 128) | §9, Tables 9-14; "batch size is always equal 128"; V100-SXM2-32GB | setup differs | **Weight** sparsity (pruned CSR weights). For 2D image conv, ~90% is the *lowest* level where the sparse kernel wins at all, and then only for some VGG-16 layers (first ~13%, last ~12% in fp32). The ~77-78% figure is a **1D** text CNN (kernel 2: +9% / +11% at 77%, Table 13). For images, say "~90%" |
| Cross-field memo: break-evens "measured on one image or small batches at large resolution" | Tuteja §6.1 (N = 32), Pietroń §9 (N = 128) | **wrong** | Batches were 32 and 128, and both papers sparsify **weights**, not activations. They say nothing direct about an activation-sparse gather path. SBNet (activation masks) is the only relevant one of the three, and its small-map row (0.88x) is the warning |
| LUT-NN: ResNet18 0.555 -> 0.098 GFLOPs | **Table 2** ("Theoretical GFLOPs"), ResNet18 CIFAR-10, (K, V) = (8, 9); (16, 9) gives 0.132 | confirmed | Theoretical, not measured |
| LUT-NN: "real speedup is less than the FLOPs reduction due to the unfriendly support for table lookup in hardware" | §1 (results summary) | confirmed | Measured latency gain 1.3-6.8x vs 5.7-16x FLOPs reduction |
| LUT-NN: CPU only, no GPU numbers | §5 setup: Pixel 6 ARM, Core i7-4790, Xeon Silver 4210 | confirmed | MobiCom '23 confirmed |
| LUT-NN: accuracy +1.98% to -2.42% | §1: "+1.98% (Speech Command) to -2.42% (ImageNet)" | confirmed | |
| LUT-NN: argmin forward, softmax backward, learned temperature | §3.1-3.2, Eq. 5 | confirmed | |
| Lindsey: N_BN = 1, 2, 4 (32 = no bottleneck) | §2-3.1 | confirmed | Retina-net is 2 conv layers 32 -> N_BN; CIFAR-10 classification, not RL |
| Lindsey: deep cortex -> quasi-linear, "keeps the scene (var. expl. 0.9 at N_BN = 1)" | §4 and App. (Fig. 3A): "retinal processing was quasi-linear for the tightest bottleneck (var.expl. = 0.9, NBN = 1)" for the deepest VVS-net (D_VVS = 4) | setup differs | 0.9 is the variance of the *retinal response* explained by a linear model (a linearity score), not scene reconstruction. "Linear and faithful encoder" is the abstract's interpretation |
| Lindsey: accuracy rises with bottleneck width and depth (Fig. 1D) | §2 end: "test accuracy ... increased both with the number of channels in the retinal bottleneck, and with the number of layers in the VVS-net (fig. 1D)" | confirmed | |
| ManiSkill3: PickCube state ~1 min vs RGB ~10 min, RTX 4090 | §V.C "RL Training Speed", Fig. 11 | confirmed, setup differs | RGB = one 128x128 third-person camera **plus proprioception**; "hyperparameters are tuned to achieve the fastest training time in both settings" (so not matched hparams); 5 seeds; "near 100% success" (state) vs "solved" (RGB). Venue not stated on arXiv (title suggests RSS "Demonstrating" track: unverified) |
| Craftax: symbolic "around 10x faster" than pixels (§3.1) | §3.1, last sentence of paragraph | confirmed (quote), unsupported in paper | No pixel throughput is reported anywhere; Table 1 and App. B time only the symbolic envs. Cite as the authors' statement, not a measurement |
| Craftax: Classic-Symbolic 405,618 SPS end-to-end (Table 1) | Table 1 + App. B "Speed Comparison Details" | confirmed | RTX 4090, i9-13900K, 4096 envs, average SPS over the whole PPO run |
| Craftax: PPO 1B steps in 51 min | Abstract ("1 billion environment interactions finishes in under an hour"); §1 ("solved (to within 90% of maximum return) ... in 51 minutes"); App. F.3 | confirmed | ICML 2024 confirmed (PMLR 235) |
| NAIT: fixed DCT + kNN values; one CPU thread; fixed features saturate | §3.2 (DCT-II, first F coefficients); §1 ("In a single thread, NAIT ... 7.2 minutes, where SPR requires 3.5 hours on the same GPU-enabled node"); Table 2 (57 games: NAIT 0.11 h vs SPR 171 h per node, AWS C5d.24xlarge); §5.1 | confirmed | Saturation is stated as an expectation in §5.1 ("will saturate once ..."). AAAI 2022 |
| DreamerV3: 0.1 A100 GPU-days, **Table 9**; EffMuZero 0.6, IRIS 3.5, SPR 0.1 | arXiv v2 (17 Apr 2024): **Table 10** "Evaluation protocols for the Atari 100k benchmark" | **wrong locator: Table 10** | Values confirmed: SimPLe 5.0, EffMuZero 0.6, SPR 0.1, IRIS 3.5, TWM 0.4, Dreamer 0.1. Caption: "Computational resources are converted to A100 GPU days." Table 9 is the per-game score table. The Nature 2025 version was not opened; check its numbering if citing that |
| BBF: "about 6 hours on single GPU" (§4) | §4 Method, end of the BBF description | confirmed | Replay ratio not stated in that sentence |
| BBF: "10 hours with a single CPU and half of an A100" (RR 8, §5) | §5 Analysis, "Computational efficiency" paragraph | confirmed | Same paragraph: EfficientZero ~8.5 h with ~512 CPU cores + 4 GPUs; IRIS half an A100 for a week; SR-SPR (RR 16) 25% of an A100 for ~24 h. Fig. 2 uses A100 GPU-hours per environment |
| RAD: augmentation time per 100k steps is Table 6 | App. H, **Table 6** | confirmed | Extra minutes per 100k training steps, RAD vs PyTorch: crop 31.8 / 33.5, grayscale 15.6 / 51.2, flip 4.9 / 37.0, rotate 46.5 / 62.4; cutout 36.6, cutout-color 45.2, random conv 45.8 (no PyTorch equivalent). Hardware not stated |

## 2. Other numbers in the SOTA memo

| Claim as written in memo | Source + exact location | Verdict | Note |
|---|---|---|---|
| PQN: Atari-10 1 h vs 2.5 h PPO; "GPU type not found" | §5.2; App. C: "performed on a single NVIDIA A40 ... except for the Atari experiments where the environments run on an AMD 7513 32-Core Processor" | confirmed; **GPU found: A40** | +100M frames (30 min) reaches Rainbow median: §5.2, confirmed. **Missed competitor**: Fig. 11, PQN reaches Pong score 20 "in less than 4 minutes" (DQN ~6 h). Fig. 12: with the Dopamine config (sticky actions) PQN needs ~5 h / 800M frames |
| Octax: 350k SPS (8192 envs) vs EnvPool ~25k; 65 min runs, 24 sharing one A100 | §4.2 Fig. 4 (RTX 3090); §4.1 ("averaged 65 minutes each, with 24 experiments running concurrently, ~30,800 SPS across all") | confirmed | ICLR 2026 (PDF header) |
| Gaze on the Prize: CNN 0.90 s/iter (2,120 SPS), ViT-2M 9.00 s (410), DINOv2 ViT-S 3.01 s | Table 3: PushCube PPO, 1024 envs, 4 steps/iter, A40 | confirmed | DINOv2 row is 930 SPS (memo omits it) |
| Impoola: 64 -> 112 px ~2.7x training time; 0.9M vs 4.4M params | §(limitations) "approximately 2.7× longer total training time"; Fig. 24; App. layer tables: 902,352 vs 4,416,720 params | confirmed | A100; params at the default config in the appendix tables. TMLR confirmed (arXiv comment) |
| BTR: 200M frames in 12 h (11.5 h) on RTX 4090; A100 22 h; PQN "2 Hours" in Table A3 | Abstract (< 12 h); App. hardware list ("RTX 4090, i9-13900k ... 11.5 Hours"); Fig. 1 (22 h A100); Table A3 | confirmed | PQN's 2 h is for 400M frames with life information (Table A3 caption). ICML 2025 confirmed |
| RISE: 84% less walltime than LSTM baseline | §5, Fig. 3: "22.9% performance improvement ... and uses 84% less walltime" | confirmed | Atari-5, 200M frames, RTX 4090; the LSTM baseline uses context 20, RISE 160 |
| DrQ-v2: 96 FPS vs DrQ 28 / CURL 16; 2.9 / 8.6 / 86 h | §3 and §5 ("solves easy, medium, and hard tasks within 2.9, 8.6, and 86 hours"); V100 (§4 setup) | confirmed | |
| V-Simba: 5.4 -> 4.8 h per 1M DMC steps, 7.2M -> 5.0M params, RTX 3090 | §1; App. compute note | confirmed | RLC'26 confirmed |
| Agile flight: state ~3 h vs pixels ~1 day (400M steps), Fig. 4 | Fig. 4 caption | confirmed, setup differs | The "pixels" are an 84x84 gate-segmentation mask from a separate detector, and the critic sees privileged state |
| MSPR: state ~3.5 h vs pixels ~4.5 h (App. C.3) | App. C.3 "Computational Cost" | confirmed | RTX 4090 |
| Rendering-free event frames: 17 µs vs 6.9 ms per frame; 40M steps in 34 min (abstract < 30 min) | Abstract; Table I (40M steps, 34 min); rendered baseline 6.9 ms (Isaac + EVIS, results table) | confirmed | 512 envs, 19-21k SPS on one RTX 4090; "< 30 min" is time to converge, 34 min the full run |
| PyBatchRender: 1.6M FPS vs Madrona MJX 403k at 64x64; PPO 30-50k FPS | Results (CartPoleBalance, 64x64, RTX 4090); Discussion | confirmed | The 30-50k PPO figure is cited from MuJoCo Playground |
| PixelBrax: "two orders of magnitude faster" | Abstract; setup: one 40GB A100 + EPYC 7713 | confirmed | Figure-level only |
| SAGE: ~85% of SAC-state return, no wall-clock | §(results), Fig. 11 | confirmed | |
| QuaRL: 1.5-5.41x end-to-end | Abstract; results table (e.g. Acrobot 5.41x, Humanoid Stand 1.51x) | confirmed | Actor-side quantization only |
| Simplicial Embeddings: "no loss in runtime" | Abstract ("without any loss in runtime speed") | confirmed | ICLR 2026 (PDF header). Scope of the timing table not re-checked |
| Pruned network (Obando-Ceron): 95% sparse Impala +50-60% | Abstract/§1: "results in a 50% performance improvement" | confirmed for ~50% | "60%" not found in the text |
| Norton: frozen random CNN Pong +18.7 (c10); 1-3 active FC1 units | Abstract; §3 and the per-seed table: c10 = **11 active neurons, +18.7 ± 0.3**, progressive sticky-action curriculum | **wrong pairing** | 1-3 active neurons is *deterministic* Pong; the +18.7 seed (c10) has 11. Under sticky actions the frozen seeds use 5 / 7 / 11 neurons and reach +14.1 / +18.4 / +18.7. Runs are SB3 and long (c10 variants 1.4-2.9B steps) |
| SpeedyZero 35 min; EfficientZero V2; MR.Q; Cleanba; SimBa/SimbaV2/BRO; FlashSAC | n/a | not checked | Not in the priority list; memo statuses (abstract / snippet / partial) stand |

## 3. Other numbers in the cross-field memo

| Claim as written in memo | Source + exact location | Verdict | Note |
|---|---|---|---|
| Instant-NGP: training "over 8x faster, due to the sparsity of updates" | Fig. 2 caption | confirmed | |
| ToMe: 1.5x training speedup DeiT-S (1552 vs 930 im/s, -0.4 acc, Table 4) | Table 4, ToMe DeiT r13 | confirmed, nit | 1552 vs 930 is *inference* throughput (1.67x); training speed is the separate "1.5×" column; accuracy 79.4 vs 79.8 |
| EViT: +50% throughput at keep 0.7, -0.3 acc; ~20% fewer training GPU-hours ("summary, unverified") | Abstract; **Table 11** (App.): DeiT-S 201 GPU-h vs keep 0.7 160 GPU-h (-20%) | confirmed | Upgrade from "unverified" |
| Querido: 86% fewer pixels (4,800 vs 33,600); Pong 20.06 vs 20.03; SpaceInvaders 596 vs 900 | §5 text; GBAC tables (3 patches, 40x40) | confirmed | |
| Battash: 128 vs 401 GFLOPs vs DMC-Net; HMDB51 66.9 vs 69.6 RGB | Comparison table; ablation table | confirmed | |
| dos Santos: "speed-up ... is outweighed by the increase in the computational cost"; 5.40 vs 3.86 GFLOPs | §VI; Table V (Upsampling-RFA vs ResNet-50) | confirmed | |
| Park & Johnson: up to 39.2% faster training, ViT-Ti | Abstract | confirmed | "mostly from decode" not re-checked |
| Gueguen: 1.77x vs ResNet-50 | NeurIPS 2018 abstract page | confirmed (abstract) | |
| TabConv: -36.5 / -25.8 / -99.4% arithmetic, >= 93%; 11.7 -> 343 MB | Abstract; §5 | confirmed | ResNet-18 on CIFAR-10 / CIFAR-100 / MNIST |
| Delta Networks: 2.2x -> 8x -> 11.9x op savings | §VI (TIDIGITS): 2.2x at 95%, 8x at 98% (delta-trained), 11.9x at 97% (+ L1) | confirmed | Op-count speedups, not GPU time |
| Hu et al. 2:4: end-to-end pretraining 1.18-1.21x, RTX 3090 (Table 11) | Table 11: GPT-2 124M / 350M / 774M = 1.18 / 1.2 / 1.21 | confirmed | Upgrade from "summary" |
| Haziza: FFN up to 1.3x fwd+bwd; backward only along reduction dim | Abstract; §3 | confirmed | |
| SparseTem: 1.57-1.79x vs DeltaCNN-style, 4.72x CRNN, 2x RTX 4090, inference | Abstract; §5 | confirmed | |
| CodecSight: 3.0-5.4x TTFT, up to 4.64 pp loss, "approximate"; keep threshold >= 0.5 | Abstract (up to 5.4x, 4.64 pp); §(design) "Reuse therefore remains approximate" | partly confirmed | The 3.0x lower bound and the ">= 0.5 motion-vector score" threshold were not found in the text search: not verified |
| Megakernel (Qiang 2026): separate kernels with PDL 5.7% faster | Abstract | confirmed | |
| Megakernel blog (Hazy): launch ~2.1 µs, 1.3 µs with graphs; cuSPARSELt blog 1.3-1.6x; A100 datasheet 312 / 624 TOPS | n/a | not checked | Web pages not opened in this pass |
| CATS, Yousefzadeh, Jetfire, TMA paper, Vello, Intel deferred, LBCNN, AdderNet, MarioNette, DCVC, Göransson, PredNet, event2vec, Qin, STTS, DynamicViT, Eventful, ResidualViT, Zhang SAT, Sarma | n/a | not checked | Statuses in the memo stand |

## 4. Corrections CITATIONS.md needs

Section D rows and the pass-2 memos' tables (to be applied by whoever owns those files):

1. **DreamerV3**: GPU-days are in **Table 10** of arXiv v2, not Table 9. Values unchanged. Note "converted to A100 GPU days".
2. **PufferLib 2.0 (RLC 2025)**: the Pong 3-5 s / Breakout 20-30 s figures are **PufferLib 3.0 on an RTX 5090** (paper's "Versioning Note"), not 2.0 on a 4090. Cite them as 3.0.
3. **JAXtari**: environment throughput is **>= 1M SPS** (not 11M); upgrade status to "verified (PDF)"; venue NeurIPS 2026 is confirmed by the arXiv comment. Replace "OC time inconsistent" with "OC mean 8 min, max 12 min (App. E.1); pixel mean 32 min, max 52 min; both include JAX compile".
4. **FlashRL**: remove "no held-out eval". Post 5's appendix evaluates the final greedy policy on real `ALE/Pong-v5` (18.0-19.1, within 0.2 of AtariPong). The held-out gap is time-to-score, not final score. Cite post 5 for obs size and MACs; the README numbers (120 / 8400, 7.6M / 21.9M) do not match `examples/ale_pong.py` at e801768e.
5. **Squint**: upgrade "opus (abstract)" to verified. Add that the input includes proprioception and that "similar training speed as the SAC state agent" is a curve comparison in the Visual-DAgger subsection (Fig. 5 right), not a timed metric.
6. **ManiSkill3**: upgrade to verified (§V.C, Fig. 11). Add "RGB + proprio; hyperparameters tuned separately per setting". Venue is not on arXiv; do not write RSS until checked.
7. **Craftax**: the "~10x faster than pixels" is an unmeasured statement (§3.1); Table 1 is symbolic only.
8. **Mind the GAP!**: upgrade "opus (abstract)" to verified (§4, Fig. 7). The paper reports *higher* runtime for masked sparse methods.
9. **SBNet**: add the small-map caveat. In Table 1 the 90%-sparse single conv runs at 0.88x (slower than dense) on a 50x88 map; our maps are smaller.
10. **Sparse-conv break-even (Tuteja, Pietroń)**: both measure **weight** sparsity at batch 32 / 128. Pietroń's 2D break-even is ~90%; the 78% figure is a 1D text CNN. The cross-field memo's "one image or small batches" framing is wrong and should be dropped.
11. **Lindsey et al.**: "var. expl. 0.9" measures the linearity of the retinal response (deepest VVS-net, N_BN = 1), not scene preservation.
12. **Norton**: +18.7 is seed c10 with **11** active FC1 neurons under sticky actions; 1-3 neurons is deterministic Pong. Pass-1 row ("expert Pong on 2 of 3 seeds") is correct.
13. **PQN**: GPU is an **A40** (App. C), with Atari envs on a 32-core AMD CPU. Add Fig. 11 (Pong score 20 in < 4 min) as a direct Atari-Pong wall-clock competitor; it is missing from the competitor list.
14. **ToMe**: say "1.5x training speed (Table 4); 1552 vs 930 im/s inference".
15. **EViT, Hu et al. 2:4, Tuteja Fig. 5 values**: upgrade from "summary" to verified.
16. **RAD Table 6, BBF 6 h / 10 h, NAIT, Octax, BTR, RISE, DrQ-v2, V-Simba, MSPR, agile flight, event frames, PyBatchRender, Gaze, Impoola, MuJoCo Playground Table XI, LUT-NN, TabConv, Querido, Battash, dos Santos, Delta Networks, SparseTem**: numbers confirmed as written; mark "verified (PDF)".
17. Still unverified after this pass: FlashRL posts 1-4 (cookie SPS), CodecSight 3.0x and the 0.5 threshold, Hazy megakernel blog, cuSPARSELt blog, A100 datasheet, Obando-Ceron "60%", ManiSkill3 venue, DreamerV3 Nature numbering, and every row marked search-only or snippet in the cross-field memo that is not listed above.

## Summary

1. Most numbers hold. Of 87 checked rows, 68 match the primary source as written, 13 are right but need a setup or scope caveat, and 6 are wrong. Confirmed numbers include Squint (60/38 split, >5x, 15 min), MuJoCo Playground Table XI, Craftax Table 1, ManiSkill3 Fig. 11, BBF 6 h / 10 h, RAD Table 6 and NAIT.
2. Clear errors: JAXtari env throughput is >= 1M SPS (not 11M); DreamerV3 GPU-days are Table 10 (not 9); the PufferLib "2.0" Pong/Breakout times are 3.0 on a 5090; Norton's +18.7 seed has 11 neurons, not 1-3; FlashRL does have a held-out greedy eval on real ALE.
3. The sparse-conv break-even story needs rewriting: Tuteja and Pietroń measure weight sparsity at batch 32 / 128, Pietroń's 2D floor is ~90%, and SBNet slows down (0.88x) on maps the size of ours. Cross-minibatch compaction is still unmeasured, but these papers do not bound it.
4. Several "speedups" are statements, not measurements (Craftax 10x, Squint ">5x", Squint "similar to state"), and ManiSkill3's RGB arm uses proprioception and separate hyperparameters. Cite them with that wording.
5. New find: PQN (A40) reaches Pong score 20 in under 4 minutes (Fig. 11), a direct Atari-Pong wall-clock competitor missing from both memos. Items in §4 point 17 remain unverified.
