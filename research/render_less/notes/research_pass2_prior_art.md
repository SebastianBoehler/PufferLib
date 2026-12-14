# Pass 2: adversarial prior-art audit of the encoder candidates (Opus subagent, 2026-12-14)

Read-only research memo. This pass extends the five earlier memos and CITATIONS.md sections A-D; it does not redo them.
Effort: 43 web searches. 35 primary sources were opened through a fetch tool: arXiv abstract pages, plus HTML full text for most.
Long HTML pages came back truncated at about 40k characters. Claims that rest on the fetch tool's summary of a page's tail are marked "(tail summary)".
Status codes in the table: **full** = abstract plus full text (or the relevant section) read; **abs** = abstract page only; **search** = search-result snippet only; **memory** = not checked this session.
Threat level means how likely a reviewer is to say "already done".

## (a) Per candidate

### 1. Sprite-delta exact sparse forward and backward — threat: MEDIUM (was "no prior found")

**Closest prior art**
- **Graham 2014, spatially-sparse CNNs.** Hidden units in regions with no input share a "ground state" that is "generally non-zero because of bias terms". One feature-matrix row holds it for every inactive site. Backprop uses "similar data structures ... in reverse order", and the abstract says the method was used to *train*.
- **Graham & van der Maaten 2017.** The ground state "only needs to be calculated once per forward pass during training", and it "does not necessarily have to be zero". Their regular SC throws the ground state away; their VSC does not dilate and is "not equivalent to regular convolutions" (Messikommer).
- **PrefixFlow 2026 (LLM RL training).** One forward over a shared prefix. Each suffix then trains as an ordinary microbatch and adds its gradient onto the cached prefix K/V, and the prefix is backpropagated once. The justification is linearity of the backward pass in the incoming gradient. The result matches full training within bf16 tolerance (abs 1e-3 + rel 1e-2) and speeds up end to end by 1.9x.

**What overlaps**
- Graham already does "compute the background once per pass, then only the active sites, in training too", for a *spatially constant* background.
- PrefixFlow is the exact gradient trick we planned for the background term: accumulate gradient onto the shared reference, then do one backward, exact up to float tolerance. It just lives in a different architecture.

**What prior work leaves out**
- Delta inference: DeltaCNN uses thresholds, says it needs no retraining, and is inference-only. Skip-Conv's own paper calls its output "an approximation". AEGNN trains synchronously and runs asynchronously only at test time. Messikommer's networks are exact only with respect to the *sparse* network.
- Sparse training on video is approximate: SBP drops random backward paths (10% faster), SpVOS uses Gumbel/STE masks with a dense backward, and RLT drops patches below a τ=0.1 threshold (1.4x faster fine-tuning).
- TorchSparse++ trains exactly, but only on zero-background point clouds.
- SBNet is inference-only. It notes that the gradient of a gather is a scatter and that tile edges overlap.

**What remains new**
- A *spatially varying* reference image (static playfield) shared by the whole minibatch.
- Exactness against the **dense** CNN (not a submanifold variant), including the ReLU masks at reference positions.
- Working with shuffled PPO minibatches.
- Results as RL time-to-score.

Honest framing: "Graham's ground state, generalized to a per-environment reference image, plus a PrefixFlow-style delayed reference backward, applied to pixel RL". That is a systems contribution, not a new principle.

**Experiment that shows the difference**
- (i) Gradient parity: dense vs sparse vs constant-ground-state (Graham) on identical weights. Report max abs/rel error under the PrefixFlow tolerance protocol.
- (ii) Measured active support over training for both the residual-to-background and the residual-to-constant variants.
- (iii) Time-to-target on 3 games against an RLT-style thresholded approximate arm. This shows that exactness matters, or that it does not.

### 2. Rasterize into learned filters (summed-area tables over the weights) — threat: LOW for the exact method, MEDIUM-HIGH for the motivation

**Closest prior art**
- **AlphaStar scatter connections** (AlphaStar Unplugged §4.2): "scatter units into feature planes, i.e. we place the embedding of each unit in its corresponding spatial location". The DI-engine version scatters (B,M,N) entity vectors into a (B,N,H,W) map, in add or cover mode.
- **Grid-glyph embeddings** in NetHack and MiniGrid (memory).
- **Box convolutions** (Burkov & Lempitsky 2018; Zhang et al. 2019). Both take an integral image of the *input* and learn box kernel extents with bilinear-interpolated corners. That is the reverse of our weights-side table.
- **Deferred neural rendering / DRaCoN.** These rasterize learned feature textures into screen space, then run a CNN.
- **YOLaT 2021.** A graph network on vector primitives, without rasterization: 1.3 ms vs 8.2 ms for YOLOv3 on V100, at higher mAP.
- **Object-list RL:** OCAtari and JAXtari. On JAXtari, object PPO takes under 15 min vs under 1 h for pixels per 100M frames (README, as quoted in search).

**What overlaps**
- "Turn the object list into a spatial feature map with learned per-object vectors" is AlphaStar's scatter connection.
- "Skip rendering, learn from primitives" is YOLaT and OCAtari.
- Reviewers will ask why we don't just feed the object list, which JAXtari shows is about 4x faster.

**What remains new**
- No source found sums a table over the *learned conv1 weights*, which gives features that are **exactly** equal to conv1 on the area-sampled render.
- That equality is what enables "train render-less, deploy on real pixels with the same weights" (no scatter-connection or object-list encoder can do this).
- Fixed-point/four-corner backward into the weight table (no prior found).

**Experiment that shows the difference**
- (i) Parity of features against `bpxe_conv_fwd` on rendered frames, at scale 1, 6 and 12.
- (ii) Train via the table path, then evaluate the same weights on rendered pixels and on emulator Atari Pong frames. The score should match; object-list and scatter encoders cannot even be run on pixels.
- (iii) Time-to-target against a JAXtari-style object MLP and an AlphaStar-style scatter encoder at matched tuning.

If (ii) is not the selling point, the idea collapses into "object-centric RL", which is already done.

### 3. Frozen cross-game encoder — threat: HIGH for the idea, LOW-MEDIUM for "chosen for per-step cost, judged by time-to-score"

**Closest prior art**
- **Atari-PB (ICML 2024).** A ResNet-50 pretrained on 10M transitions from 50 games, then frozen, with 10 near-OOD held-out games (Pong among them, per the tail summary). Image methods beat the frozen-random baseline. The paper reports **no wall-clock**.
- **ATC.** Multi-game pretraining hurt 3 of 8 games.
- **VEP (RA-L 2026).** A frozen encoder plus PPO, held-out shooter games, up to 2x reward. No wall-clock.
- **Hansen et al. 2023.** Frozen PVR/MVP/R3M are "advantageous in terms of computational cost", but a from-scratch shallow ConvNet is competitive. Their Table 4 reads PPO 19.4 vs 11.9 s/iteration and inference 1.6 vs 2.7 s/episode. The column mapping is garbled in the extract, so recheck before citing.
- **Norton 2026a/b.** A frozen random Nature CNN gets near trained scores on Pong and Breakout at very long budgets. But on unaltered screens Pong needs ≥8.9x the steps, and no run reached 18 within 50M steps. **Subtracting the mean screen** brought all runs there within 5M. Breakout stays far behind (avg ~20 vs ~230).
- **SEER.** Freezing the encoder mid-training saves FLOPs. Wall-clock gains are "less noticeable" (tail summary).

**What overlaps:** pretrain once, freeze, evaluate on held-out games. All of it is done.

**What remains new**
- Picking the encoder by MACs and bytes per step.
- Measuring held-out *time-to-score*, including pretraining amortized over runs.
- Exploiting freezing for exact caching or sparsity: a frozen conv1 makes sprite-response tables and background activations constant forever.

**Experiment that shows the difference:** leave-one-game-out comparison of four arms (frozen tiny pretrained, frozen random with and without mean subtraction, scratch, fine-tuned). Report time-to-target plus break-even run count. Breakout is the decisive game, because frozen features fail there.

### 4. Learned sparse patch encoder with DCT init — threat: MEDIUM-HIGH

**Closest prior art**
- **FlashRL.** `PatchEmbed.w_embed` is a plain tensor (not an `nn.Parameter` or buffer), and the README says "its static weights (=the DCT basis) need no backward pass". The default model is an MLP, and the frame-difference columns use the same fixed basis.
- **Harmonic networks (Ulicny et al.).** Fixed DCT filters with learned mixing coefficients, so the learned filters lie in the DCT span. They can be compressed by truncating high frequencies.
- **RLT (NeurIPS 2024).** Drops patches whose L1 change is below τ before embedding, so the backward pass also sees fewer tokens. Fine-tuning ran 14.4 h → 10.2 h on 8xH100 with accuracy matched, but it is approximate.
- **ViT patch embedding** (memory).
- **Our own patch arm:** 2.5x faster per step but 2-3x more steps (MILESTONE1.md).

**What overlaps:** the function class (a linear patch embedding), the changed-patch sparsity (FlashRL, RLT), and the frequency parameterization (Harmonic).

**What remains new**
- The exact sparse weight gradient of a learned patch embedding, with a background reference (no prior found).
- DCT init specifically: no paper found initializes free patch filters from DCT. Pan et al. 2024 apply DCT init to attention, not to the patch embedding (search only).

The repo's own evidence is the biggest threat: non-overlapping patches lose sample efficiency.

**Experiment that shows the difference:** at stride 8, compare frozen DCT (FlashRL) vs DCT-init learned vs random-init learned; add overlapping stride-4 patches. Report time-to-target on 3 games. The claim survives only if learned + DCT-init closes the step gap that the patch arm showed.

### 5. Appearance + motion without an RNN — threat: HIGH (already done)

**Closest prior art**
- **Amiranashvili et al. (CoRL 2018).** The pixel image difference "matched or outperformed the image stack input" in all experiments. The LSTM and the stack "hardly improved over the use of a single image" in 2D, and could not solve the 3D tasks.
- **Flare (NeurIPS 2021).** Latent differences beat stacking on DMC (1.9x RAD at 500k steps). The pixel-difference ablation helped less.
- **TSRL.** A parameter-free temporal shift beats stacking on Atari.
- **Karpathy's Pong** uses a frame difference.
- **FlashRL** ships fixed difference embeddings.
- **Grossman & Plancher** is only storage: the differences are decoded back into stacked frames.

**What remains new:** nothing as a method. It is only useful as the cheap no-recurrence ablation, and as a check that MinGRU cost is worth paying.

**Experiment:** difference input + feedforward vs frame stack vs MinGRU, at matched wall-clock.

## (b) New candidate ideas from this pass

1. **Background-subtracted sparse CNN (most actionable).**
   - Idea: feed r = x − x_bg instead of x.
   - Why it is simpler: the input is then truly zero off-sprite, so every layer's off-support value is Graham's spatially constant ground state, computed once per layer. Forward and backward become exact regular sparse conv with one shared row, and no spatially varying reference network is needed.
   - Evidence it should not hurt and may help learning: the ALE Basic features removed a per-game precomputed background (18,000 frames) as early as 2013. Norton found mean-screen subtraction cut Pong steps by ≥10x for frozen encoders.
   - First test, no new kernels: dense CNN on r vs on x, time-to-target, 5 seeds. If it is neutral or positive, candidate 1 collapses to this simpler kernel.
   - Novelty: low as a method, high leverage as engineering.
   - Breakout caveat: destroyed bricks become negative residuals, so refresh the reference per env.
2. **PrefixFlow-style delayed reference backward.**
   - Idea: for candidate 1 with a non-constant reference, accumulate ∂L/∂(reference activations) over the minibatch and run one backward through the reference network.
   - Borrow PrefixFlow's parity protocol (bf16 tolerance, a 200-step drift check) and its finding that gains vanish when the shared part is a small fraction. Measure that fraction (static share of conv FLOPs) first.
3. **Scatter-connection encoder as the honest render-free baseline.**
   - Idea: learned per-sprite embeddings bilinearly splatted at sub-cell positions into a 13x10 map, then the existing conv2.
   - Cheaper than SAT rasterization, but loses pixel deployability. It is the arm reviewers will ask for against candidate 2.
4. **Thresholded approximate delta arm** (RLT/DeltaCNN style, τ on the L1 patch change), as a control. It shows what exactness buys under PPO's non-stationarity, and it is cheap to build on top of candidate 1's gather.

## (c) Citations

| Source (title, authors, year) | Link | Idea it gives us | Where it would go | Checked |
|---|---|---|---|---|
| Spatially-sparse convolutional neural networks, Graham, 2014 | https://arxiv.org/abs/1409.6070 | Non-zero "ground state" shared by inactive sites, computed once; sparse training | Candidate 1 closest prior; new idea 1 | full |
| Submanifold Sparse Convolutional Networks, Graham & van der Maaten, 2017 | https://ar5iv.labs.arxiv.org/html/1706.01307 | Ground state once per forward in training; SC discards it, VSC ≠ dense conv | Candidate 1 related work | full |
| PrefixFlow: Training-Time KV Caching for Schedule-Level Prefix Reuse in LLM RL Training, Li et al., 2026 (ATC 2026) | https://arxiv.org/abs/2606.01143 | Shared-prefix forward once, accumulate grads, one delayed backward; bf16-tolerance parity protocol; 1.9x end to end | Candidate 1 backward design + parity test; new idea 2 | full (tail summary for Sec. 4) |
| Prefix Grouper: Efficient GRPO Training through Shared-Prefix Forward, Liu et al., 2025 | https://arxiv.org/abs/2506.05433 | Proof of identical forward outputs and gradients with shared prefix | Candidate 1 exactness proof template | full |
| DeltaCNN: End-to-End CNN Inference of Sparse Frame Differences in Videos, Parger et al., CVPR 2022 | https://arxiv.org/abs/2203.03996 | Thresholded delta inference, no retraining; only thresholds trained | Candidate 1 "inference-only, approximate" contrast | full (tail summary) |
| Skip-Convolutions for Efficient Video Processing, Habibian et al., CVPR 2021 | https://arxiv.org/abs/2104.11487 | Residual-frame conv with norm/Gumbel gates; output "an approximation" | Candidate 1 contrast | full |
| AEGNN: Asynchronous Event-based Graph Neural Networks, Schaefer, Gehrig, Scaramuzza, CVPR 2022 | https://arxiv.org/abs/2203.17149 | Synchronous training, asynchronous exact inference | Candidate 1 contrast | full |
| Event-based Asynchronous Sparse Convolutional Networks, Messikommer et al., ECCV 2020 | https://arxiv.org/abs/2003.09148 | Asynchronous exact w.r.t. the sparse (not dense) network | Candidate 1 contrast | full (tail summary) |
| TorchSparse++, Tang et al., MICRO 2023 | https://arxiv.org/abs/2311.12862 | Exact sparse conv training on GPUs; dgrad/wgrad share maps; 1.2-1.3x over SpConv v2 | Candidate 1 kernel design | full (tail summary for backward) |
| SBNet: Sparse Blocks Network for Fast Inference, Ren et al., CVPR 2018 | https://arxiv.org/abs/1801.02108 | Gather/scatter blocks; gather gradient = scatter with atomics on overlaps; inference timings only | Candidate 1 kernel design | full |
| Stochastic Backpropagation, Cheng et al., CVPR 2022 | https://arxiv.org/abs/2203.16755 | Approximate sparse backward for video (10% faster) | Candidate 1 contrast | abs |
| Training for temporal sparsity in deep neural networks, Yousefzadeh & Sifalakis, 2021 | https://arxiv.org/abs/2107.07305 | Delta Activation Layer: trains for temporal sparsity, surrogate grads, inference savings | Candidate 1 contrast | full (tail summary) |
| SpVOS: Efficient VOS with Triple Sparse Convolution, Lin, Chen, Yu, IEEE TIP 2023 | https://arxiv.org/abs/2310.15115 | Mixed sparse training, forward-only sparse masks, STE | Candidate 1 contrast | full (tail summary) |
| Don't Look Twice: Run-Length Tokenization, Choudhury et al., NeurIPS 2024 | https://arxiv.org/abs/2411.05222 | Drop static patches (τ=0.1) before the model: fewer tokens in forward and backward; 1.4x fine-tuning | Candidates 1/4 approximate baseline; new idea 4 | full |
| meProp: Sparsified Back Propagation, Sun et al., ICML 2017 | https://arxiv.org/abs/1706.06197 | Top-k gradient sparsification (approximate) | Candidate 1 related work | search |
| SparseProp: Efficient Sparse Backpropagation, Nikdan et al., ICML 2023 | https://arxiv.org/abs/2302.04852 | Sparse *weights* backprop on CPU, not input sparsity | Candidate 1 related work (to dismiss) | search |
| Deep Neural Networks with Box Convolutions, Burkov & Lempitsky, NeurIPS 2018 | https://proceedings.neurips.cc/paper/2018/hash/8e489b4966fe8f703b5be647f1cbae63-Abstract.html | Learned box filters via an integral image of the input | Candidate 2 contrast (input-side table) | abs (PDF body unreadable) |
| Accelerating Large-Kernel Convolution Using Summed-Area Tables, Zhang, Halber, Rusinkiewicz, 2019 | https://arxiv.org/abs/1906.11367 | Bilinear-interpolated SAT corners with closed-form gradients | Candidate 2 fractional-edge backward | full |
| Recognizing Vector Graphics without Rasterization (YOLaT), Jiang et al., NeurIPS 2021 | https://arxiv.org/abs/2111.03281 | Learn on primitives without rasterizing; 1.3 vs 8.2 ms | Candidate 2 related work | full |
| AlphaStar Unplugged, Mathieu et al., 2023 | https://arxiv.org/abs/2308.03526 | Scatter unit embeddings into feature planes | Candidate 2 closest prior; new idea 3 | full (§4.2) |
| DI-engine ScatterConnection source | https://di-engine-docs.readthedocs.io/en/latest/_modules/ding/torch_utils/network/scatter_connection.html | Reference implementation (add/cover) | New idea 3 baseline | full |
| DRaCoN, Raj et al., 2022 | https://arxiv.org/abs/2203.15798 | Differentiable rasterization of learned features, then CNN | Candidate 2 related work | search |
| OCAtari, Delfosse et al., 2023 | https://arxiv.org/abs/2306.08649 | Object-centric PPO on par with pixels | Candidate 2 baseline | search (ledger: opened by astra, fable) |
| JAXtari, Delfosse et al., NeurIPS 2026 | https://arxiv.org/abs/2610.23650 | Object obs <15 min vs pixels <1 h per 100M frames (README) | Candidate 2 baseline; more games | search (ledger: gpt63) |
| Investigating Pre-Training Objectives for Generalization in Vision-Based RL (Atari-PB), Kim et al., ICML 2024 | https://arxiv.org/abs/2406.06037 | Frozen ResNet-50 from 50 games, near/far-OOD held out; no wall-clock | Candidate 3 closest prior | full (tail summary) |
| On Pre-Training for Visuo-Motor Control, Hansen et al., 2023 | https://arxiv.org/abs/2212.05749 | Frozen encoders cut training time, scratch competitive; Table 4 timings | Candidate 3 related work | full (Table 4 header garbled) |
| Value Explicit Pretraining, Lekkala et al., RA-L 2026 | https://arxiv.org/abs/2312.12339 | Frozen encoder + PPO on held-out Atari shooters | Candidate 3 related work | full (tail summary) |
| Emergent Sparsity in Frozen Random CNN Feature Extractors, Norton, 2026 | https://arxiv.org/abs/2607.26059 | Frozen random CNN near trained scores at long budgets; throughput only | Candidate 3 frozen-random arm | full (tail summary) |
| Why Units Die in the Layer After a Frozen Random Encoder, Norton, 2026 | https://arxiv.org/abs/2611.29752 | Mean-screen subtraction: Pong to 18 in <5M vs none in 50M; Breakout gap stays | New idea 1; candidate 3 | full (tail summary for tables) |
| Improving Computational Efficiency in Visual RL via Stored Embeddings (SEER), Chen et al., 2021 | https://arxiv.org/abs/2103.02886 | Freeze mid-training; FLOPs only, wall-clock gains "less noticeable" | Candidate 3 related work | full (tail summary) |
| Multi-Game Decision Transformers, Lee et al., 2022 | https://arxiv.org/abs/2205.15241 | 41-game pretraining, held-out fine-tuning | Candidate 3 related work | search |
| The Arcade Learning Environment, Bellemare et al., JAIR 2013 | https://ar5iv.labs.arxiv.org/html/1207.4708 | Basic/BASS: per-game precomputed background removed before features | New idea 1 precedent | full (§3.1.1) |
| FlashRL README and models.py, codingfisch | https://github.com/codingfisch/flashrl | DCT weights a plain tensor, no backward; MLP default; fixed diff embedding | Candidate 4 baseline | full |
| Harmonic Convolutional Networks based on DCT, Ulicny, Krylov, Dahyot, 2020 | https://arxiv.org/abs/2001.06570 | Learned mixing of fixed DCT filters; truncation compresses | Candidate 4 DCT parameterization | abs |
| DCT-Based Decorrelated Attention for ViTs, Pan et al., 2024 | https://arxiv.org/abs/2405.13901 | DCT init of attention (not patch embed) | Candidate 4 (no DCT patch-init precedent) | search |
| Convolutional Initialization for Data-Efficient ViTs, Zheng, Li, Lucey, 2024 | https://arxiv.org/abs/2401.12511 | Structured init for ViTs (no DCT in abstract) | Candidate 4 related work | abs |
| Playing Atari Space Invaders with Sparse Cosine Optimized Policy Evolution (SCOPE), O'Connor et al., AIIDE 2025 | https://arxiv.org/abs/2508.08526 | Fixed sparse DCT + CMA-ES | Candidate 4 related work | abs |
| Motion Perception in RL with Dynamic Objects, Amiranashvili et al., CoRL 2018 | https://arxiv.org/abs/1901.03162 | Image difference ≥ stack, > LSTM; TinyFlowNet ~1800 pairs/s | Candidate 5 closest prior | full |
| Reinforcement Learning with Latent Flow (Flare), Shang et al., NeurIPS 2021 | https://arxiv.org/abs/2101.01857 | Latent differences beat stacking; pixel-difference variant weaker | Candidate 5 related work | full |
| Temporal Shift Reinforcement Learning, Thomas et al., 2021 | https://arxiv.org/abs/2109.02145 | Parameter-free temporal channel shift beats stacking | Candidate 5 related work | full |
| Differentially Encoded Observation Spaces, Grossman & Plancher, 2023 | https://arxiv.org/abs/2310.01767 | Differences only for storage, decoded to stacks | Candidate 5 (not a motion encoder) | full |
| State-Assisted Guidance for Efficient Visual RL (SAGE), Jing et al., Dec 2026 | https://arxiv.org/abs/2612.11022 | State teacher → pixel student; no wall-clock | Related work (newest pixel-vs-state) | full (tail summary) |
| Squint, Almuzairee & Christensen, 2026 | https://arxiv.org/abs/2602.21203 | Fast visual SAC, no state parity claim | Related work | search (ledger: gpt63) |

Searches that found nothing (useful as negative evidence, not exhaustive):
- exact sparse *training* with a batch-shared non-constant background;
- a summed-area table over CNN *weights* for analytic sprites;
- draw-call streams used as RL observations;
- DCT initialization of learned patch filters;
- a controlled RAM-vs-pixel PPO wall-clock study.
