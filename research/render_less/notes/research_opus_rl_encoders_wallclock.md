# RL pixel-encoder literature, judged by wall-clock (Opus subagent, 2026-12-14)

Read-only research memo from an Opus subagent, saved in substance. Status codes: Vf = full
text read, Va = abstract/listing seen, Vn = verified earlier in notes/research_gpt63_sota.md,
M = memory (check before citing). Cross-paper wall-clock numbers mix hardware and metrics and
do not rank methods.

**Headline:** no work found measures pixel-encoder speed as single-GPU held-out
time-to-score with trainer and hardware fixed. Across sources: pixels need about the same
steps as state, but cost 2-10x more per step (ManiSkill3 ~10x, Craftax ~10x env-only,
JAXtari ~4x with confounds, ours 2.3-7.9x). The problem is systems + encoder design, not
representation learning.

Checks raised before building:
- The encoder may not be the main cost: Atari pixels ~476 ns/step vs RAM ~72 ns; encoder
  fwd+bwd ~58 ns/sample. Unless update epochs multiply it, rendering, MinGRU and PPO overhead
  matter more. Profile per stage first.
- FlashRL's sparse mask: the cells come from the env's changed-cell list (Fable confirmed in
  source). If the features equal the dense DCT of the rendered frame, the mask is only an
  optimization and leaks nothing; verify with a parity check before claiming either way.
- Arithmetic alone explains only ~5x of FlashRL's 27x per-step gap (our encoder ~0.29M MACs
  fwd vs FlashRL DCT + 240->128->128 MLP ~0.06M even dense); the rest: no encoder backward,
  no dense render, no recurrence, fewer/smaller kernels.

## Methods (compute / sample efficiency / wall-clock evidence)
- Nature DQN CNN: 9.3M MACs at 84x84x4 (Vn); PQN with Nature-style CNN ~1 h / 200M frames.
- IMPALA ResNet: ~54M MACs (Vn); no matched time-to-score vs Nature CNN.
- BBF: ~16x IMPALA; ~10 h on half an A100 per game (Vf).
- DrQ/RAD/DrQ-v2: augmentation nearly free; DrQ-v2 most DMC tasks in 8 h on one GPU (Va).
- CURL/SPR: extra passes; SPR 171 node-hours for 57 games (as quoted by NAIT).
- NAIT (fixed DCT, 289 coeffs + kNN values): 7.2 min/game on one CPU thread vs 3.5 h SPR on
  GPU, different hardware; saturates by design (Vf).
- FlashRL: <= 0.06M MACs, no backward; ~3.5x our steps on Pong; 1.25 s on our A100.
- Blob-PROST, Six neurons: fixed/compressed features competitive on some games, not timed.
- Frozen pretrained (R3M, MVP, VIP, PVR, CLIP): mixed; no time-to-score wins claimed.
- Frozen random CNN (Norton 2026): Pong 2 of 3 seeds to expert (Va).
- ViT in RL: worse than CNN+RAD (Tao 2022, Va).
- Object-centric: OCRL slots expensive; OCAtari/SCoBots/JAXtari true objects free; JAXtari
  object PPO 8 min vs pixel 32 min per 100M steps (batch sizes differ).
- ManiSkill3 state vs RGB: ~1 min vs ~10 min on an RTX 4090 (Va). Squint: 15 min on a 3090.

## Answers
1. Wall-clock SOTA on one GPU: almost nobody measures held-out time-to-score. Papers report
   throughput (EnvPool, Sample Factory, Madrona, PixelBrax), GPU-hours to a fixed budget
   (BBF, PQN, BTR, JAXtari) or hours to train (DrQ-v2, ManiSkill3, Squint). Closest: CuLE
   (time to Pong 18), NAIT (mismatched hardware). Narrow SOTA: FlashRL (~1 s Pong, training
   return, hand-designed features). Systems papers all treat the encoder as a fixed Nature or
   IMPALA CNN. MuJoCo Playground found pixel training bottlenecked on policy updates, not
   rendering (Vn).
2. Pixels match state in samples often (Parisi; CURL/DrQ on DMC; OCRL; ours), in wall-clock
   never by much; FlashRL beats our RAM arm on its metric only without end-to-end pixel
   learning.
3. Left on the road: (a) incremental/sparse computation across frames exists only for
   inference (DeltaCNN, Skip-Conv, CBinfer, Eventful Transformers, Run-Length Tokenization,
   Khachatourian, Ivanov 2023); training is the knot: the weight gradient sum x (x) delta has
   no sparse temporal form and conv1 caches die at each update. (b) Render-aware encoders:
   render-then-conv1 = scatter-add of precomputed sprite response maps (exact except
   overlaps); no RL or graphics paper fuses rasterization with the first layer. (c)
   Compressed-domain inputs: only fixed DCT in RL (NAIT, FlashRL, SCOPE); no policy learns
   from codec motion vectors. (d) Encoder-free learning (Blob-PROST, six neurons, NAIT,
   FlashRL) never compared at matched time-to-score against a tuned learned CNN in one
   trainer. (e) Cross-game universal encoders chosen for low per-step cost: nobody (ATC
   multi-game hurt 3/8; Khan: frozen CLIP matched but expensive; Hansen: scratch competitive;
   Schneider 2024 mixed). Freezing removes the encoder backward and makes caching/render
   fusion exact across updates. (f) Smaller: resolution (Impoola 2026; SEER), encoder-to-dense
   bottleneck (Sokar & Castro 2025).

## Three gaps
A. Exact sparse first layer: conv1 as scatter-adds of learned sprite responses over a cached
   background, tables rebuilt after each update, weight gradient from occupied patches + a
   background term, dense fallback on overlaps, bit-exact parity vs render-then-conv. Answers
   the "fixed transform" objection. Risk: speeds up conv1 only (~38% of our MACs); after ReLU
   conv2 needs DeltaCNN-style deltas (approximate) unless the stem changes.
B. Time-to-score Pareto study of encoders in one native trainer (learned CNN, frozen random
   conv, dense/sparse fixed DCT, learned linear patch, frozen cross-game encoder), identical
   tuning, held-out time-to-score with misses, >= 5 games (JAXtari has 15 GPU-native games).
   Least novel, most publishable; baseline for A and C.
C. Frozen cross-game encoder designed for speed: pretrain a tiny conv/patch encoder on many
   games selecting for MACs and memory traffic, freeze, measure time-to-score on held-out
   games. Risk: ATC capacity loss, NAIT saturation.

Sources are logged in CITATIONS.md section D.
