# Render-less RL: interdisciplinary research review

**Question:** can a pixel-based RL policy reach the same evaluation score in less end-to-end wall-clock time if the simulator renders detail only where it is needed (foveated, cropped or low-res rendering)? We compare time to learn on the same hardware, not renderer FPS.

**Scope of this file:** methods from outside the core RL literature and whether they transfer to the PufferLib Breakout pilot. About 15% of the effort went to the RL cross-check in §6.

**Evidence labels**
- **VERIFIED:** I read the number in the source's own text (paper HTML, abstract or official doc) during this review, either through a full-page fetch or through a search extract quoting the source.
- **VERIFIED-abs:** I confirmed the number only in the abstract or a search extract of the primary source, not in a full read.
- **UNVERIFIED:** the number comes from memory or a secondary source, and I could not confirm it in the primary source.
- **DERIVED:** my own arithmetic. The inputs are stated next to it.

---

## 0. Facts about the pilot code that shape everything below

These come from reading the repo at commit `64e45702`. I changed no code.

- **Ocean Breakout has no pixel observation today.** `compute_observations` in [breakout.h:179](/Users/sebastianboehler/Documents/GitHub/PufferLib/ocean/breakout/breakout.h:179) writes a 118-float state vector (paddle, ball, velocities, brick states). `puf_render` ([breakout.h:583](/Users/sebastianboehler/Documents/GitHub/PufferLib/ocean/breakout/breakout.h:583)) is a raylib window for humans. The pilot must therefore write a new software rasteriser, which makes the "render cost" of every arm a design choice, not a given.
- **A CUDA Breakout already exists.** [breakout.cu](/Users/sebastianboehler/Documents/GitHub/PufferLib/ocean/breakout/breakout.cu) defines `PUF_BACKEND PUF_GPU` with bf16 observations on the device. A GPU rasteriser would remove host-to-device transfer altogether. Any arm whose saving is mainly *transfer* must beat this alternative, not just CPU full-render.
- **Geometry.** The playfield is 576×330. The ball is 32×32, the paddle 62×8, a brick 32×12 ([config/breakout.ini](/Users/sebastianboehler/Documents/GitHub/PufferLib/config/breakout.ini)). At an 84×84 uniform downsample (×6.9 horizontal, ×3.9 vertical), the ball is about 4.7×8 px, the paddle about 9×2 px and a brick about 4.7×3 px (DERIVED). Every task-relevant object stays visible at low resolution. **Uniform low-res is therefore a strong baseline for Breakout,** and foveation may not have much to win (see §5).
- **The baseline is very fast.** The default policy is tiny (`hidden_size = 32`, 4 layers). The PufferLib authors report that Breakout is solved in 20–30 s on one RTX 5090 and that arcade envs train at 2–4M steps/s (VERIFIED-abs: RLC 2025 paper and PufferLib 3.0 blog).
- **Other Ocean envs already render egocentrically.** nmmo3 uses a 7×5 half-window, i.e. 15×11 tiles ([nmmo3.h:2264](/Users/sebastianboehler/Documents/GitHub/PufferLib/ocean/nmmo3/nmmo3.h:2264)). Craftax uses a 9×11 tile view ([craftax/constants.h:5](/Users/sebastianboehler/Documents/GitHub/PufferLib/ocean/craftax/constants.h:5)). "Render only the local window" is already standard practice in this codebase, as symbolic tiles rather than pixels.

---

## 1. Executive summary

1. **Rendering savings only reach wall-clock time through the slowest stage.** In graphics, foveation pays only when the GPU is fill or shading bound. Meta's own docs warn that FFR "may not improve performance in applications with simple shaders" and can be a net loss (VERIFIED). Flat-coloured 2D Breakout sprites are the extreme "simple shader" case, so the render saving is likely to be near zero.
2. **At PufferLib speeds the real costs are the encoder and the transfer, not the render.** A Nature-DQN-style CNN on 84×84×4 is about 9.3M MACs per forward pass (DERIVED). At 1M steps/s that is about 19 TFLOP/s for the forward pass alone, before backward and replay (DERIVED). Raw uint8 84×84×4 frames at 1M steps/s are about 28 GB/s (DERIVED), above practical PCIe Gen4 x16 throughput. Fewer input pixels mainly save encoder FLOPs and transfer bytes.
3. **Most of foveation's gain comes from the fixed version.** On Quest Pro at default resolution, fixed foveation saves 26–36% and eye-tracked foveation 33–45%, a gap of about 7 points. At 1.5× resolution the gap at the top end is about 2 points (VERIFIED via UploadVR's report of Meta's talk). Expect a **fixed** crop plus periphery to capture most of what a learned crop can deliver.
4. **The latency of choosing where to look is tolerable when the target is predictable.** People did not notice 20–40 ms of added eye-tracker latency. 80–150 ms reduced the foveation they accepted. Total system latency of about 50–70 ms was tolerable (VERIFIED-abs, Albert et al. 2017). The RL analogue is to **choose the next crop in the same forward pass that picks the action** (one-step-lagged gaze), so choosing costs no extra forward pass or sync point.
5. **Delta and change-based methods (DeltaCNN, Skip-Convolutions, CBinfer, Mali transaction elimination, event cameras) exploit the same structure Breakout frames have:** mostly static bricks, with only the ball, paddle and occasional brick changing. They report 2.4–8.6× compute savings and 30–99% bandwidth savings, all under the conditions in §3. Applied to transfer, a "dirty-tile" upload is cheap to try. As sparse CNN inference on tiny batched 84×84 GPU inputs it is unlikely to beat dense cuDNN.
6. **Glance-and-focus systems (GFNet, PatchDrop, Kim et al.'s dual-resolution robot policy) show real savings when the full-res input is large relative to what matters.** Kim et al. measured 8.1× fewer MACs and 27.7× less training time than processing the full 1280×720 input, with a much higher success rate (VERIFIED). At Breakout's resolution the ratio of field to object is small, so the upside is bounded.
7. **Low-res-first curricula are the most reliable wall-clock lever in supervised vision.** FixRes found that training at lower resolution and fine-tuning at test resolution can beat training at full resolution (VERIFIED-abs). FFCV and MosaicML use progressive resizing to shorten time-to-accuracy (VERIFIED-abs, with no clean ablation of its share). A **resolution curriculum** is a cheap extra arm.
8. **In active-vision RL, learning is slower even though sample count is the cost being measured.** SUGARL's own limitations note that learning "still proceeds slower than for the agent with full observations" (VERIFIED, from a summary of the paper's text). SUGARL reports no wall-clock or compute cost for the sensory policy. **No paper I found measures active-vision RL against wall-clock time,** so the pilot would be novel there, and the prior for a large win is weak.
9. **The neuroscience is clear but does not carry over directly.** The eye sends about 10 Mbit/s through about 1M ganglion cells (VERIFIED-abs, Koch et al. 2006), so foveation is a *bandwidth* solution, not a sensor-cost solution. The pilot analogue is transfer and encoder bandwidth, not rendering.
10. **The biggest red flag:** if the render is under 5% of loop time and the encoder is not the bottleneck, *no* arm can show more than a few percent of wall-clock gain, whatever its sample efficiency. Before running any learning curves, profile the loop for each arm (render, H2D copy, encoder forward and backward, optimiser, sync).

---

## 2. Field-by-field review

### 2.1 Computer graphics and VR

| Technique | Measured saving | Conditions | Label |
|---|---|---|---|
| Guenter et al. 2012, foveated 3D graphics (3 nested eccentricity layers) | 5–6× graphics speedup, rendering at 1/5–1/6 of full-res cost. The project page says 10–15× fewer pixels shaded. | 1920×1080 desktop display, eye-tracked | VERIFIED-abs |
| Patney et al. 2016, perceptually-based foveated renderer with temporal AA | Up to 70% fewer shades, and coarser shading up to 30° closer to the fovea than Guenter | HMD and desktop, high-speed eye tracker | VERIFIED-abs |
| Meta Quest Pro FFR vs ETFR | FFR saves 26–36% and ETFR 33–45% at default resolution. At 1.5× resolution: FFR 34–43%, ETFR 36–52%. ETFR Level 1 renders the periphery with 4× fewer pixels, Level 3 mostly with 16× fewer. | Meta performance test app. The metric is "performance", not GPU ms. Eye-tracking latency is about 50 ms. | VERIFIED (UploadVR report) |
| Meta FFR docs | "Up to 25% gain" for pixel-intensive apps. An ALU-bound test scene gained 6.5% / 11.5% / 21% at Low / Medium / High. Docs warn there is no gain, or a net loss, with simple shaders. | Quest, tile-based mobile GPU | VERIFIED |
| Sony PSVR2 | FFR about 60%, ETFR about 72% | Vendor claim | UNVERIFIED (vendor) |
| Apple visionOS | A rasterization-rate map from the compositor gives lower-res periphery. Gaze stays private, so dynamic foveation is applied by the system (RealityKit), not by Metal apps. | No public numbers | VERIFIED-abs (Apple docs and forums) |
| DLSS 2.0 (learned temporal upscaling) | Renders ¼–½ of the output pixels. Quality mode gives up to +76% FPS at 1080p/1440p (NVIDIA). Wolfenstein: Youngblood went from 57 to 91 fps (+60%, PC Gamer). Performance mode at 4K gives 2–3× (NVIDIA). | Requires engine motion vectors. Tensor-core reconstruction cost is not free. | VERIFIED-abs (vendor and press) |
| Checkerboard rendering (Dark Souls Remastered) | Frame time fell 12.2 → 9.6 ms (-21%, about 27% faster) at 1800p and saved 3.4 ms at 2160p. At 1080p it saved only 0.6 ms and the developers said they "would not recommend" it. | PS4 Pro and Xbox One X | VERIFIED-abs (QLOC talk via search extract) |
| Mali transaction elimination (per-16×16-tile CRC, skipping writes of unchanged tiles) | 30–80% framebuffer bandwidth in UI, browsing and games. Up to 99% for static content. | Arm's own claims | VERIFIED-abs (Arm) |
| Dirty-rectangle / damage-region rendering | Classic 2D/GUI technique: only redraw and re-upload changed regions | No single benchmark found | qualitative |
| Level of detail; tile-based deferred rendering | Tile-based GPUs keep framebuffer tiles on-chip to avoid DRAM traffic. LOD cuts geometry cost with distance. | Mainly geometry and bandwidth savings | qualitative |
| Gaze-prediction latency | Added 20–40 ms of tracker latency did not change acceptable foveation. 80–150 ms reduced it significantly. Total system latency of 50–70 ms was tolerable. | Albert et al. 2017, user study | VERIFIED-abs |

**Pattern:** every measured saving shrinks at low resolution (checkerboard at 1080p, Meta's "higher resolution, greater savings") and with simple shaders (Meta's net-loss warning). Fixed foveation captures most of the eye-tracked gain.

**Mapping to the pilot:**
- These techniques save **render** work, which is the cost least likely to matter here. A CPU fill of 84×84 bytes, or of a 576×330 canvas with a handful of rectangles, is microsecond-scale. That figure is UNVERIFIED and must be profiled.
- The idea that transfers best is **transaction elimination / dirty tiles applied to the transfer:** send only the changed tiles to the GPU and scatter them into a persistent device-side frame.
- **DLSS-style learned reconstruction** maps to "encoder learns from a low-res input plus motion": a learned upsampler is just a bigger encoder. Applicability is low.
- **Latency tolerance** maps to one-step-lagged gaze: the crop chosen at step *t* is applied at *t+1*, with no extra forward pass.

### 2.2 Neuroscience and vision science

- **Retina and optic-nerve bottleneck.** Koch et al. 2006 estimate 6–13 bits/s per ganglion cell and about 875 kbit/s for about 100k guinea-pig cells, which extrapolates to about 10 Mbit/s for about 1M human ganglion cells (VERIFIED-abs; the human figure is an extrapolation). Foveation in biology is about a *transmission and processing* bottleneck, not about the cost of photoreceptors. The pilot analogue is transfer and encoder bandwidth.
- **Acuity falloff and cortical magnification.** Acuity drops steeply with eccentricity. The log-polar mapping is the standard model of the retina-to-V1 map. I am citing no specific numbers here because I did not verify them.
- **Saccades and active vision.** Humans saccade about 3 times per second, with saccadic suppression during the jump (UNVERIFIED, standard textbook figure). The lesson is that **gaze shifts are discrete and infrequent relative to perception.** Gaze decisions can run at a lower rate than action decisions, for example once every *k* steps.
- **Efficient coding (Barlow 1961) and predictive coding (Rao & Ballard 1999).** Sensory processing reduces redundancy, and cortical units can be read as residual-error detectors that signal what the top-down prediction missed (VERIFIED-abs). The ML equivalents are delta encoding, frame differencing, and transmitting only what changed (see §2.4 and §2.5).
- **Learned retinas in ML.**
  - Cheung, Weiss & Olshausen (ICLR 2017): a learnable sampling lattice trained for attention-based search develops a fovea-like high-acuity centre (VERIFIED-abs). The fovea emerges when the model can translate its glimpse, which is relevant to "learned crop".
  - Log-polar pre-processing: Remmelzwaal & Mishra report shrinking images to about 20% of Cartesian size with MNIST accuracy going from 98.6% to 97.7% (VERIFIED-abs, search extract).
  - Jérémie, Daucé & Perrinet (2024): log-polar input gives comparable accuracy with better scale and rotation robustness (VERIFIED-abs).
  - FovConvNeXt (Killick et al., Glasgow) claims to match a CNN at an equal pixel and FLOP budget (VERIFIED-abs, not full read).
- **Mapping to the pilot:** log-polar or other non-uniform resampling around a fixed centre is a *single-tensor* way to spend an equal pixel budget unevenly. One image goes through one encoder, so the encoder is not duplicated. That is a concrete alternative to "crop + periphery as two streams" (§4, idea 2). Caveat: log-polar breaks the translation equivariance CNNs exploit, and Breakout's important objects (ball, paddle) move across the whole field.

### 2.3 Robotics and active perception

- **Kim, Ohmura & Kuniyoshi (RA-L 2021), gaze-based dual-resolution imitation learning.** This is the closest published analogue of "fixed or learned crop + peripheral view".
  - Inputs: a 128×72 peripheral view of the full stereo image, plus a 142×120 foveal crop around a gaze point predicted from human eye-tracking data, taken from 1280×720.
  - Needle threading success: 81.25%. Peripheral-only: 12.5%. Full 1280×720 without gaze: 0%. Half resolution (640×360): 50% (16 trials each).
  - 7.21 vs 58.3 GMACs per step (8.1× fewer). Training time 7.92 h vs 220 h (27.7×). The authors attribute the gap between the MAC ratio and the time ratio to memory-copy overheads (all VERIFIED).
  - *Key lesson:* the wall-clock saving was **larger than the FLOP saving** because the data-movement overhead shrank too. That is exactly the pilot's hypothesis, but in a regime where full-res is 1280×720 and the target is millimetre-scale.
  - Gaze came from *human* data, not learned by RL.
- **Grimes et al. (TMLR 2023), "Learning to Look by Self-Prediction".** Camera control is rewarded by a predictor's error. An emergent "behavioural fovea" appears, and a foveal camera improves precision further (VERIFIED-abs). No wall-clock numbers.
- **Next-best-view, active camera control (Bajcsy's active perception).** The camera is moved to maximise information gain about a target. The *cost of choosing* (information-gain evaluation over candidate views) is usually the dominant cost and is amortised by heuristics. In the pilot that means cheap saliency heuristics should be compared with learned gaze.
- **ROI processing on embedded hardware.** Change-based inference was designed for static cameras on embedded GPUs; CBinfer measured on a Tegra X1 (§2.5). The general embedded pattern is: cheap detector on low-res, expensive model on ROI crops, which is the same as GFNet (§2.5).
- **Mapping:** robotics shows the dual-resolution architecture works and saves real time when the full input is large. For Breakout the field is small relative to the objects, so expect a smaller ratio.

### 2.4 Signal processing and compression

- **Compressed sensing / single-pixel camera** (Duarte et al. 2008). Sub-Nyquist acquisition with random projections: roughly 200k measurements for a 5 MP-equivalent image, which a review calls a 25× data saving (VERIFIED-abs via review; the ratio is DERIVED). Reconstruction (ℓ1) is expensive.
  - *Mapping:* low. The policy does not need reconstruction, but random projections of a rendered frame still need the full render. A "random projection as encoder" is just a fixed linear layer. Theoretical interest only.
- **ROI / saliency-guided video coding.** Saliency-driven HEVC rate control plus preprocessing lowered bitrate by 6% to about 30% at equal perceived quality (Pelurson et al., VERIFIED-abs). Machine-task-driven importance maps gave at least 7% savings for HEVC at equal detection rate, and up to 29% for VVC (VERIFIED-abs). A patent claims 50–75% (UNVERIFIED, not peer reviewed).
  - *Mapping:* this is the "spend bits where the task needs them" principle. The measured gains are modest (6–30%) even with mature saliency models.
- **Delta coding / frame differencing.** Grossman & Plancher (ICRA 2024) losslessly delta-encode RL replay-buffer images as video. They report up to 14.2× memory reduction (Atari) and 16.7× (DMC) without affecting training, and up to 32% lower latency on DMC by avoiding paging (VERIFIED-abs).
  - *Mapping:* **directly relevant to transfer and memory.** Breakout frames are mostly static, so delta-coded rollout buffers and H2D transfer could cut bytes by a large factor.
- **Event cameras (DVS).** Microsecond timestamps, sub-millisecond latency, about 140 dB dynamic range vs 60 dB, and output only on change (VERIFIED-abs, Gallego et al. survey). In RL, Vemprala et al. report that event-stream representations train policies faster than treating events as images (VERIFIED-abs, no numbers extracted).
  - *Mapping:* an "event" observation (signed frame difference, sparse) is cheap to compute in a simulator, which has the previous frame. It is **natural for Breakout**, where the ball is the main mover. A difference channel can replace part of the frame stack, cutting encoder input channels.

### 2.5 Efficient deep learning

| Method | Saving | Conditions | Label |
|---|---|---|---|
| RAM (Mnih et al. 2014), glimpse network | On 100×100 cluttered MNIST: 14.95% → 10.83% error with 4 → 8 glimpses, vs a 16.51% CNN baseline | Sequential glimpses; computation per glimpse is fixed | VERIFIED-abs |
| GFNet (Glance and Focus, NeurIPS 2020) | A 96×96 patch costs 18% of a 224×224 input. Equal accuracy at 1.4× fewer MAdds (MobileNet-V3) and 3× fewer (ResNet). iPhone XS Max latency 1.3× / 2.9× faster; MobileNet-V3 20% lower latency. | Batch 1, TFLite, single thread. Patch policy cost is not quantified. | VERIFIED |
| PatchDrop (Uzkent & Ermon, CVPR 2020) | RL picks which high-res patches to fetch. Drops about half of patches with minimal accuracy loss. | Satellite and natural images | VERIFIED-abs (repo README) |
| RANet (Yang et al., CVPR 2020) | Low-res sub-network first, higher-res only if not confident | Anytime and budgeted classification. No specific number extracted. | VERIFIED-abs (qualitative) |
| DynamicViT (NeurIPS 2021) | Pruning 66% of tokens gives 31–37% fewer FLOPs, 43–54% higher throughput, -0.2 to -0.5% accuracy | RTX 3090, batch 32, ImageNet | VERIFIED-abs |
| Mixture-of-Depths (2024) | Same loss at a fraction of FLOPs per forward pass, up to 50% faster stepping when sampling. Static graph via top-k. | LMs; batched-inference caveats are informal | VERIFIED-abs |
| Skip-Convolutions (CVPR 2021) | 3–4× lower compute on EfficientDet and HRNet with no accuracy drop. Residual frames are sparse. | Video, gated residuals | VERIFIED-abs |
| CBinfer (2017/2019) | 8.6× average speedup over per-frame cuDNN, about 10× energy efficiency | Static-camera surveillance, Tegra X1 | VERIFIED-abs |
| DeltaCNN (CVPR 2022) | Up to 7× vs cuDNN. Detection 2.5–6.7×. RTX 3090: 2.0× at batch 1, 2.4× at batch 48/24. Matches cuDNN with no sparsity. | Static camera. Only 6% of pixels updated in HRNet. The paper says high-end GPUs need large batches to benefit. | VERIFIED |
| FixRes (Touvron et al. 2019) | Training at 128 and testing at higher resolution is competitive. Halving the crop resolution gives about 3× cheaper evaluation. | ImageNet, ResNet-50 | VERIFIED-abs |
| Progressive resizing (FFCV, MosaicML) | FFCV recipe: 160 → 192 px, matches baselines in about half the time. Resizing's own share is not isolated. | ImageNet | VERIFIED-abs |

**Mapping to the pilot:**
- (a) **Encoder FLOPs scale with input pixels** for convolution layers, so an equal-pixel-budget comparison already equalises most encoder cost. Savings in the pilot come from *budget reduction* relative to full-res. "Choose where to look" helps only if a smaller budget then reaches the same score.
- (b) **Sparse and delta inference** (DeltaCNN and the like) needs static backgrounds and large spatial maps. At 84×84 with a batch of thousands, the dense CNN is already efficient. Gathering and scattering tiles costs more than it saves for small inputs, so applicability is low.
- (c) **Two-stage glance → focus** costs a second encoder pass, which the pilot rules correctly charge.
- (d) **Resolution curricula** (FixRes, progressive resizing) are an *orthogonal* and cheap way to cut early-training encoder cost.

### 2.6 Systems and HPC (Amdahl analysis)

**Transfer bandwidth.** NVIDIA's own example measured about 5.8 GB/s pinned H2D, more than 2× pageable, on an older laptop. A DGX Spark report measured 20.7 GB/s pinned vs 4.1 GB/s pageable, and about 52× slower for many small pageable copies (VERIFIED-abs, NVIDIA blog and forum).
- *Implication:* uint8 84×84×4 frames are 28 KB each. At 1M steps/s that is about 28 GB/s (DERIVED), more than one PCIe link delivers in practice.
- With frame stacking done on the GPU (send 1 new frame, keep a ring buffer), it drops to about 7 GB/s (DERIVED).
- **At PufferLib throughput, pixel transfer is a first-order cost, and pixel budget directly buys wall-clock time.** This is the most plausible mechanism for a win.

**Launch and sync overhead.**
- NVIDIA's CUDA Graphs post measured short kernels at 9.6 µs each launched individually vs 3.4 µs via a graph, with 2.9 µs of actual execution (VERIFIED-abs).
- Graph launch on Ampere with CUDA 12.6 is about 2.5 µs plus about 1 ns per node (VERIFIED-abs).
- *Implication:* an extra "where to look" forward pass adds one more round trip per step: launch, plus D2H of the gaze coordinates, plus the CPU render waiting on them. At a few µs each with roughly 4096 envs batched, that is tolerable per batch. Each sync, however, **serialises** CPU rendering and GPU inference, which PufferLib otherwise overlaps (`async = 1` in breakout.ini). Losing the overlap can cost far more than the kernel time.

**Amdahl.** Let *f* be the share of loop time spent on render plus transfer plus encoder, and *s* the speedup of that share. End-to-end speedup is 1 / ((1 − *f*) + *f*/*s*). For example, with *f* = 0.3 and *s* = 4 (a quarter of the pixels), the speedup is 1.29× (DERIVED). If the arm needs 1.3× more env steps to reach the score, it breaks even.

**Measurement advice:** profile each arm's step into env-step logic, render, H2D, encoder forward, backward and optimiser, and sync stalls. Report *f* for each arm before any learning-curve claims.

### 2.7 Game engines and simulation

- **Large Batch Simulation (Shacklett et al., ICLR 2021).** Reports 19,900 (depth) and 13,300 (RGB) samples/s end-to-end on one RTX 3090 at 64×64. The paper reduced DNN input from 128×128 to 64×64 because higher resolution "increases memory usage, forcing batch size to be decreased and reducing performance."
  - The paper says nearly 60% of runtime goes to DNN inference and learning.
  - The appendix breakdown (from a summary, not checked verbatim) gives roughly 16.1 µs simulation+render, 5.9 µs inference and 16.6 µs learning per frame for the depth setup.
  - Overall status: VERIFIED for the main text, UNVERIFIED for the appendix breakdown.
  - *Lesson:* even in 3D, once rendering is batched, the DNN is the main cost. Resolution was chosen for **DNN batch capacity**, not render cost.
- **Madrona batch renderer (Rosenzweig et al., SIGGRAPH Asia 2024).** 25K frames/s aggregate on an H100 for 1024 views at 128×128 in 7.4M-triangle HSSD scenes. The project blog claims more than 100K frames/s for simple scenes (VERIFIED-abs). Rendering happens in GPU memory with no host transfer, which is the endpoint the pilot's CPU arms compete against.
- **Craftax.** The symbolic observation is used because it runs "around 10x faster" than pixels. Pixel observations are 63×63×3 (Classic) and 110×130×3 (VERIFIED via full-text fetch; no pixel steps-per-second table).
- **JAXAtari.** Its paper says object-centric observations are the native, fastest mode and that pixel observations "require additional rendering functions that impact performance". The "up to 16,000×" speed claim is from the project docs (VERIFIED-abs; vendor claim).
- **Egocentric partial observability** (Neural MMO, Craftax, and in this repo nmmo3 and craftax). The simulator emits only the local window around the agent, so it renders exactly what is observed. This is the cleanest form of "render only what the agent sees". It is a **fixed, agent-centred crop**, with no choosing cost because the agent's position defines it.
- **MineRL / Minecraft chunk culling.** Engine-level frustum and chunk culling renders only visible geometry. I found no RL-specific measurement (UNVERIFIED).
- **Mapping:** the strongest analogue for Breakout is an **agent-centred (paddle-centred) crop**. The paddle is the agent's body, its position follows from the agent's own actions and is visible at low res in the periphery, so the crop costs nothing to place. It is not oracle access to hidden state, because the paddle is plainly visible. Check this against the pilot's "no oracle" rule. The strict version estimates paddle x from the periphery image.

### 2.8 Other relevant lines

- **Human gaze as a prior (Atari-HEAD, AGIL).** A dataset of 117 h of play, 8M actions and 328M gaze samples across 20 games. Using a learned gaze model in imitation learning gave about 115% higher game score. On Alien, 1081.5 → 2296.4 (VERIFIED-abs).
  - *Mapping:* evidence that knowing where to look matters for Atari-like games. It is supervised from human gaze, which is not available or allowed here.
- **Learned patch attention in RL (Tang, Nguyen & Ha, GECCO 2020).** Self-attention "votes" for the top-k patches, and the controller sees only those. Under 4K parameters, the agent scored 914 on CarRacing (VERIFIED-abs). Trained with CMA-ES.
  - *Mapping:* a hard-attention bottleneck reaches competitive scores with tiny controllers, but the attention module still processes all patches. It saves controller compute, not render.
- **Glimpse-based RL on Atari.** Querido et al. (2023) match PPO+LSTM in 2 of 3 games with fewer inputs (VERIFIED-abs). Chen et al. (Frontiers in Neuroscience 2025) train a DQN on Pong with a low-res peripheral image plus an RL-controlled high-res fovea that learns to track the ball (VERIFIED-abs). Pong is the closest game to Breakout in the literature.
- **Multi-fidelity simulation (Cutler, Walsh & How 2014/2015).** The agent moves up and down a chain of simulators of increasing fidelity and cost, limiting samples drawn from the expensive ones (VERIFIED-abs).
  - *Mapping:* rendering fidelity is a fidelity knob. Low-res renders are a cheap simulator, and full-res is expensive. Mixing fidelities during training is a principled schedule for the resolution-curriculum idea.
- **Resolution helps when the encoder can use it.** On Procgen-HD (2026 preprint), a pooling-head encoder (Impoola) gains up to about 18% from scaling resolution and width together. The flatten-head Impala *declines* at higher resolution. Going from 64 to 112 px costs about 2.7× training time (VERIFIED via full-text fetch).
  - *Mapping:* (1) the encoder head interacts with resolution, so keep the encoder architecture fixed and pooling-based across arms; (2) wall-clock cost scales strongly with pixels.

---

## 3. Transfer matrix

R = render, E = encoder, T = transfer (H2D bandwidth and memory), S = samples.

| Technique | Field | Saves | Measured gain (source) | Cost of choosing | Breakout applicability | Why |
|---|---|---|---|---|---|---|
| Fixed foveated rendering / VRS | Graphics | R | 26–36% (Quest FFR); up to 25% (Meta docs); net loss for simple shaders (VERIFIED) | None | **Low** | The render is already trivially cheap |
| Eye-tracked foveation | Graphics | R | 33–45% (Quest ETFR), only about 7 points over FFR (VERIFIED) | Eye tracker; 50–70 ms tolerable (VERIFIED-abs) | Low for the render; **med** as a design lesson | Fixed captures most of the gain |
| Checkerboard / temporal upsampling | Graphics | R | 21–27% at 1800p–2160p; "not recommended" at 1080p (VERIFIED-abs) | Reconstruction pass | Low | Tiny frames; needs a reconstruction network |
| DLSS-style learned upscaling | Graphics / DL | R (moves cost to E) | +60–76% FPS in quality mode (VERIFIED-abs, vendor) | Upscaler network | Low | Adds encoder cost instead of removing it |
| Transaction elimination / dirty tiles | Graphics HW | T (and R) | 30–80% bandwidth, 99% for static content (VERIFIED-abs, Arm) | Per-tile CRC or diff | **High** | Breakout frames are mostly static; cheap on the CPU |
| Egocentric window rendering | Game engines | R, E, T | Craftax symbolic about 10× pixels (VERIFIED) | None: the agent's position defines it | **High** (paddle-centred) | The paddle is the agent's body and visible in the periphery |
| Log-polar / non-uniform resampling | Neuro / DL | E, T | About 20% of pixels with -0.9 pt MNIST accuracy (VERIFIED-abs) | None if the centre is fixed | Med | One tensor at equal budget; breaks translation equivariance |
| Learned retina / glimpse (RAM, Cheung) | Neuro / DL | E | Cluttered MNIST error 16.5% → 10.8% (VERIFIED-abs) | Sequential glimpses, extra passes | Med-low | Learning is slower; sequential passes |
| Dual-resolution fovea + periphery | Robotics | E, T | 8.1× fewer MACs, 27.7× less training time (VERIFIED) | Gaze predicted from human data | Med | Planned arm. Ratios shrink at a 576×330 field. |
| Glance → focus (GFNet) | Efficient DL | E | 1.3–2.9× mobile latency (VERIFIED) | Small policy head plus a second pass | Med-low | Second pass and sync; small field |
| RL patch selection (PatchDrop) | Efficient DL | E, T | About half of patches dropped (VERIFIED-abs) | Policy network on a low-res view | Med-low | Same as GFNet |
| Token pruning (DynamicViT) / MoD | Efficient DL | E | +43–54% throughput (VERIFIED-abs); about 50% faster sampling (VERIFIED-abs) | Router; static k keeps shapes fixed | Low-med | Only with a ViT encoder; static-k lesson is useful |
| Delta / sparse conv (DeltaCNN, Skip-Conv, CBinfer) | Efficient DL | E | 2.4–7× (DeltaCNN), 3–4× (Skip-Conv), 8.6× (CBinfer) (VERIFIED / VERIFIED-abs) | Thresholds, gates, gather/scatter | **Low** for E | Small inputs at large batch; dense cuDNN is already efficient |
| Event / frame-difference observation | Signal processing / neuro | E (fewer channels), T, S? | Faster policy training (qualitative, VERIFIED-abs) | None: the simulator has the last frame | **High** | Cheap; matches Breakout's motion structure |
| Delta-coded rollout buffer | Signal processing | T, memory | 14.2× (Atari), 16.7× (DMC) memory; up to 32% latency (VERIFIED-abs) | Encode and decode | Med-high | Matters if H2D or VRAM limits batch size |
| ROI / saliency video coding | Compression | T | 6–30% bitrate at equal quality (VERIFIED-abs) | Saliency model | Low | Modest gains even with mature saliency |
| Compressed sensing | Signal processing | Sensor | About 25× data reduction with ℓ1 reconstruction (VERIFIED-abs, review) | Reconstruction | Low | Needs the full render anyway |
| Resolution curriculum / FixRes / progressive resizing | Efficient DL | E, T (early training) | Lower training resolution is competitive and about 3× cheaper per halving (VERIFIED-abs) | A schedule | **High** | Cheap, orthogonal, large early savings |
| Multi-fidelity simulation | Robotics / RL | R, E | Fewer expensive-fidelity samples (qualitative, VERIFIED-abs) | A scheduler | Med | Principled version of a curriculum |
| CUDA graphs / pinned memory / fewer syncs | Systems | T, sync | 9.6 → 3.4 µs per short kernel; pinned about 2–5× pageable (VERIFIED-abs) | Engineering only | **High** (as hygiene) | Removes confounds between arms |
| Batch GPU rendering (Madrona) | Game engines | R, T | 25K fps for 1024×128² on H100 in complex scenes (VERIFIED-abs) | None | Med | GPU Breakout already exists, so transfer can be removed entirely |
| Human-gaze prior (AGIL) | HCI / IL | S | +115% IL score (VERIFIED-abs) | Human data | Low | Not allowed: no oracle, no human gaze |

---

## 4. Top 5 ideas to test beyond the planned arms

Each idea has a falsifiable prediction. Equal hardware throughout. Report time-to-score and steps-to-score with rliable-style intervals.

1. **One-step-lagged gaze ("gaze as part of the action").** The policy's single forward pass at *t* outputs the action and the crop location for *t+1*, so there is no extra forward pass or sync. The graphics analogue is ETFR latency tolerance; the biology analogue is saccade planning.
   *Prediction:* compared with same-step learned crop (extra pass plus sync), lagged gaze reaches the target score in ≤ 0.8× the wall-clock time, with a steps-to-score within 10%. Falsified if steps-to-score rises more than 25% or wall-clock is not lower.

2. **Fixed non-uniform resampling, the RL version of fixed foveated rendering.** A single image at equal pixel budget with more rows and columns near the paddle line and coarser rows near the bricks (anisotropic), or a log-polar warp centred at bottom-middle. No choosing cost and one encoder.
   *Prediction:* it matches the best of {fixed crop + periphery, learned crop + periphery} on time-to-score within 10%, as FFR captures most of ETFR's gain. Falsified if the learned-crop arm wins by more than 15% in wall-clock time.

3. **Frame-difference ("event") channel replacing frame stacking.** The observation is [current low-res frame, signed difference to the previous frame] instead of a 4-frame stack. That halves the encoder's first-layer input and the transferred bytes.
   *Prediction:* steps-to-score within 10% of the 4-stack and wall-clock ≥ 15% faster when transfer or encoder is ≥ 30% of the loop. Falsified if steps-to-score worsens more than 20%, or if wall-clock does not improve even though profiling shows *f* ≥ 0.3.

4. **Dirty-tile transfer with a persistent device frame.** The full-resolution "truth" is kept on the GPU. The CPU sends only tiles whose content changed, checked by memcmp or a CRC per 16×16 tile (the Mali transaction-elimination idea). The GPU resamples into any arm's input.
   *Prediction:* H2D bytes per step fall at least 5× vs full frames during normal play (most bricks static). Wall-clock time-to-score improves ≥ 10% **only if** H2D is ≥ 20% of loop time in the full-render arm. Falsified if bytes fall but time does not (sync and scatter overhead dominates), or if bytes fall less than 3×.

5. **Resolution curriculum (multi-fidelity schedule).** Train at a very low uniform resolution (e.g. 21×21 or 42×42) for the first 50% of steps, then switch to the target budget. The encoder must be resolution-agnostic, for example convolution plus global pooling as in Impoola.
   *Prediction:* time-to-score ≤ 0.8× the fixed-resolution arm at the same final budget, because early learning (paddle-tracking) needs little detail. Falsified if the switch causes a performance collapse that costs more than the early savings, measured as the time to regain the pre-switch score.

*Stretch idea:* paddle-centred egocentric crop, with paddle x estimated from the periphery by a cheap non-learned argmax over the paddle-row colour. *Prediction:* it matches learned crop at about zero choosing cost. This is the strongest "no-learning" baseline for any learned gaze; if it wins, learned gaze is not justified for Breakout.

---

## 5. Red flags: why render savings may not become learning-time gains

1. **The render is already near free.** Flat 2D rectangles into a small uint8 buffer cost microseconds (UNVERIFIED until profiled). Meta's docs say foveation brings no gain, or a loss, for simple shaders. *Action:* measure render share per arm. If it is under 5%, only encoder and transfer can matter.
2. **Breakout is not detail-limited.** The ball (32×32 at native) and paddle (62×8) remain several pixels at 84×84 (DERIVED). Uniform low-res may already be optimal, leaving nothing for foveation. *Action:* include a "detail-stressed" variant (e.g. a 4× larger field or an 8×8 ball) to create a regime where foveation *could* help, and report both.
3. **The current Breakout policy is state-based and solves in 20–30 s.** Any pixel arm is orders of magnitude slower than the state baseline. Make sure the comparison stays pixel-vs-pixel and that the absolute scale is reported honestly.
4. **Extra sync points break the CPU/GPU overlap.** PufferLib runs async. A learned crop that must know the gaze before rendering serialises the env and the policy, and that costs more than the kernel time (§2.6).
5. **Nonstationary inputs.** A moving crop changes the input distribution as the gaze policy learns. Active-vision RL learns slower than full observation (SUGARL limitations). Two coupled policies plus a larger action space slow learning: SUGARL's single joint policy did badly, with IQM ratio 0.13–0.22 vs 0.37–0.95 for separated policies (VERIFIED, Table 2a).
6. **Crop position must be observable.** Without the crop coordinates (CoordConv or explicit input), the policy cannot localise objects. Missing this confounds the learned-crop arm.
7. **Equal pixel budget can hide encoder asymmetry.** Two streams (crop + periphery) usually mean two convolution stems with different FLOPs and kernel launches. Equal pixels do not mean equal FLOPs or equal wall-clock. Report FLOPs and measured time per arm.
8. **Batch-size coupling.** Fewer pixels allow larger batches, which changes PPO dynamics (Shacklett chose 64×64 for batch capacity). Hold `minibatch_size` and `total_agents` fixed across arms, or treat them as part of the arm and say so.
9. **The GPU env removes the transfer argument.** If Breakout's CUDA backend renders on the device, H2D disappears, and the arms that win only by cutting transfer have a strong unplanned competitor. Include a GPU-render reference point, or state explicitly why the CPU-render setting is the one of interest.
10. **The literature has no wall-clock evidence.** SUGARL, Querido et al., Chen et al. and RAM report sample or accuracy metrics, not wall-clock. Kim et al. is the only one with training time, and it is imitation learning on 1280×720 inputs. The prior for a large wall-clock win in a small-frame 2D game is weak.

---

## 6. Independent RL cross-check (short)

| Paper | What I could confirm | Relevance |
|---|---|---|
| **SUGARL / Active-Gym** (Shang & Ryoo, NeurIPS 2023) | Atari foveal sizes 20/30/50 with an optional 20×20 peripheral view, made by interpolating the non-foveal part; all inputs resized to 84×84. The sensory action is 16 absolute anchors or relative moves to 4 neighbours. "Higher scores than full observation in 13/26 games at 50×50." Table 2a IQM ratios vs full-obs DQN: 0.475 / 0.810 / 0.805 (abs) and 0.367 / 0.745 / 0.945 (rel). The single joint policy scored 0.13–0.22. **No wall-clock or compute reported.** The limitations say learning is slower than with full observation (VERIFIED; parts from a summary of the HTML). | The closest design to the planned arms. Note the 4×4 anchor grid, which is cheap to choose, and the evidence that learning *where* to look costs samples. |
| **RAM** (Mnih et al. 2014) | Cluttered MNIST 100×100: 4 / 6 / 8 glimpses give 14.95 / 11.58 / 10.83% error vs a 16.51% CNN (VERIFIED-abs) | Origin of the glimpse sensor. Sequential glimpses mean many forward passes. |
| **EnvPool** (Weng et al. 2022) | About 1M Atari frames/s on a DGX-A100 with 256 cores. 14.9× / 19.2× over Python baselines (VERIFIED-abs) | Environment throughput is solved at scale, so learner-side costs dominate. |
| **Large Batch Simulation** (Shacklett et al. 2021) / **Madrona** | See §2.7: 64×64 chosen for DNN batch capacity; DNN about 60% of runtime | Batch GPU rendering makes render cost secondary. |
| **DrQ** (Kostrikov et al. 2020) | Random-shift augmentation regularises Q-learning from pixels and is the best simple transform (VERIFIED-abs). No Atari 100k number extracted. | Random shifts make the encoder robust to small translations, which may help moving-crop arms. Use the same augmentation, or none, across all arms. |

Not cross-checked here: JAXAtari beyond the throughput claims, and rliable. The sibling report covers both.

---

## 7. References

**Graphics and VR**
- Guenter et al., *Foveated 3D Graphics*, SIGGRAPH Asia 2012: https://www.microsoft.com/en-us/research/publication/foveated-3d-graphics
- Patney et al., *Towards Foveated Rendering for Gaze-Tracked VR*, 2016: https://research.nvidia.com/publication/2016-12_towards-foveated-rendering-gaze-tracked-virtual-reality
- Albert et al., *Latency Requirements for Foveated Rendering in VR*, ACM TAP 2017: https://research.nvidia.com/publication/2017-09_latency-requirements-foveated-rendering-virtual-reality
- UploadVR, Quest Pro foveated rendering performance: https://www.uploadvr.com/quest-pro-foveated-rendering-performance/
- Meta, OS fixed foveated rendering docs: https://developers.meta.com/horizon/documentation/native/android/os-fixed-foveated-rendering/
- Meta, Save GPU with Eye Tracked Foveated Rendering: https://developers.meta.com/horizon/blog/save-gpu-with-eye-tracked-foveated-rendering/
- Apple, LayerRenderer foveation capability: https://developer.apple.com/documentation/compositorservices/layerrenderer/capabilities/supportsfoveation
- Microsoft DirectX, Variable Rate Shading: https://devblogs.microsoft.com/directx/variable-rate-shading-a-scalpel-in-a-world-of-sledgehammers/
- NVIDIA, DLSS 2.0: https://www.nvidia.com/en-us/geforce/news/nvidia-dlss-2-0-a-big-leap-in-ai-rendering/ ; PC Gamer test: https://www.pcgamer.com/nvidia-dlss-2-performance-benchmarks-control-wolfenstein-youngblood
- Checkerboard rendering in Dark Souls Remastered (QLOC): https://www.slideshare.net/slideshow/checkerboardrendering-in-dark-souls-remastered/148444255
- Frostbite, 4K Checkerboard in Battlefield 1 and Mass Effect Andromeda: https://www.ea.com/en-us/news/4k-checkerboard-in-battlefield-1-and-mass-effect-andromeda
- Arm, Transaction Elimination: https://arm.com/technologies/graphics-technologies/transaction-elimination ; Arm blog: https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/should-have-gone-to-bandwidth-savers

**Neuroscience and vision science**
- Koch et al., *How Much the Eye Tells the Brain*, Current Biology 2006: https://pmc.ncbi.nlm.nih.gov/articles/PMC1564115
- Rao & Ballard, *Predictive coding in the visual cortex*, Nat. Neurosci. 1999: https://pubmed.ncbi.nlm.nih.gov/10195184/
- Barlow 1961 / efficient coding overview (Simoncelli & Olshausen 2001): https://www.cns.nyu.edu/pub/eero/simoncelli01-reprint.pdf
- Cheung, Weiss & Olshausen, *Emergence of foveal image sampling*, ICLR 2017: https://arxiv.org/abs/1611.09430
- Jérémie, Daucé & Perrinet, *Foveated Retinotopy Improves Classification and Localization in CNNs*: https://arxiv.org/abs/2402.15480
- Remmelzwaal & Mishra, log-polar CNN pre-processing: https://arxiv.org/abs/1911.01141

**Robotics and active perception**
- Kim, Ohmura & Kuniyoshi, *Gaze-based dual resolution deep imitation learning*, RA-L 2021: https://arxiv.org/abs/2102.01295
- Grimes et al., *Learning to Look by Self-Prediction*, TMLR 2023: https://mlanthology.org/tmlr/2023/grimes2023tmlr-learning
- Vemprala, Mian & Kapoor, *Representation Learning for Event-based Visuomotor Policies*, NeurIPS 2021: https://arxiv.org/abs/2103.00806

**Signal processing and compression**
- Duarte et al., *Single-pixel imaging via compressive sampling*, IEEE SPM 2008: https://mdav.ece.gatech.edu/publications/ddtlskb-spm-2008.pdf
- Gallego et al., *Event-based Vision: A Survey*, TPAMI: https://arxiv.org/abs/1904.08405
- Grossman & Plancher, *Differentially Encoded Observation Spaces for Perceptive RL*, ICRA 2024: https://arxiv.org/abs/2310.01767
- Saliency-guided HEVC (Pelurson et al., via IBC): https://ibc.org/download?ac=18624 ; saliency VCM (VVC): https://arxiv.org/pdf/2203.05944.pdf

**Efficient deep learning**
- Mnih et al., *Recurrent Models of Visual Attention*, 2014: https://arxiv.org/abs/1406.6247
- Wang et al., *Glance and Focus* (GFNet), NeurIPS 2020: https://arxiv.org/abs/2010.05300
- Uzkent & Ermon, *Learning When and Where to Zoom with Deep RL*, CVPR 2020: https://arxiv.org/abs/2003.00425
- Yang et al., *Resolution Adaptive Networks*, CVPR 2020: https://arxiv.org/abs/2003.07326
- Rao et al., *DynamicViT*, NeurIPS 2021: https://arxiv.org/abs/2106.02034
- Raposo et al., *Mixture-of-Depths*, 2024: https://arxiv.org/abs/2404.02258
- Habibian et al., *Skip-Convolutions*, CVPR 2021: https://arxiv.org/abs/2104.11487
- Cavigelli et al., *CBinfer*, 2017/2019: https://arxiv.org/abs/1704.04313 , https://arxiv.org/abs/1808.05488
- Parger et al., *DeltaCNN*, CVPR 2022: https://arxiv.org/abs/2203.03996
- Touvron et al., *Fixing the train-test resolution discrepancy* (FixRes), 2019: https://arxiv.org/abs/1906.06423
- Leclerc et al., *FFCV*, CVPR 2023: https://arxiv.org/abs/2306.12517 ; MosaicML progressive resizing: https://docs.mosaicml.com/projects/composer/en/latest/method_cards/progressive_resizing.html
- Tang, Nguyen & Ha, *Neuroevolution of Self-Interpretable Agents*, GECCO 2020: https://arxiv.org/abs/2003.08165
- Trumpp et al., *Higher Resolution, Better Generalization* (Procgen-HD), 2026 preprint: https://arxiv.org/abs/2605.10546

**Systems**
- NVIDIA, *How to Optimize Data Transfers in CUDA C/C++*: https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/
- NVIDIA, *Getting Started with CUDA Graphs*: https://developer.nvidia.com/blog/cuda-graphs ; constant-time graph launch: https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements
- DGX Spark pageable vs pinned forum report: https://forums.developer.nvidia.com/t/dgx-spark-arm64-cuda-13-pathological-slowdown-for-many-small-h2d-copies-from-pageable-cpu-memory-50x-vs-pinned-impacts-pytorch-model-load-patt/354506

**Game engines, simulators and RL systems**
- Shacklett et al., *Large Batch Simulation for Deep RL*, ICLR 2021: https://arxiv.org/abs/2103.07013
- Rosenzweig et al., *High-Throughput Batch Rendering for Embodied AI*, SIGGRAPH Asia 2024: https://madrona-engine.github.io/madrona-renderer.pdf ; blog: https://madrona-engine.github.io/renderer.html
- Matthews et al., *Craftax*, 2024: https://arxiv.org/abs/2402.16801
- JAXAtari / JAXtari: https://jaxatari.readthedocs.io , https://arxiv.org/abs/2610.23650
- Weng et al., *EnvPool*, NeurIPS 2022: https://arxiv.org/abs/2206.10558
- Suarez, *PufferLib 2.0* (RLC 2025): https://rlj.cs.umass.edu/2025/papers/Paper151.html ; PufferLib 3.0 blog: https://puffer.ai/blog.html
- Cutler, Walsh & How, *Reinforcement learning with multi-fidelity simulators*: https://dspace.mit.edu/handle/1721.1/104936

**RL: active vision and attention**
- Shang & Ryoo, *Active Vision RL under Limited Visual Observability* (SUGARL), NeurIPS 2023: https://arxiv.org/abs/2306.00975 ; code: https://github.com/elicassion/sugarl
- Querido, Sardinha & Melo, *Learning to Perceive in Deep Model-Free RL*, 2023: https://arxiv.org/abs/2301.03730
- Chen et al., foveated DQN on Pong, Frontiers in Neuroscience 2025: https://www.frontiersin.org/articles/10.3389/fnins.2025.1547264/full
- Zhang et al., *Atari-HEAD*, AAAI 2020: https://arxiv.org/abs/1903.06754 ; AGIL: https://arxiv.org/abs/1806.03960
- Kostrikov, Yarats & Fergus, *Image Augmentation Is All You Need* (DrQ), ICLR 2021: https://arxiv.org/abs/2004.13649
