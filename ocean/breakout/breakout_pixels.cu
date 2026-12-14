// Pixel encoder for -DBREAKOUT_PIXELS (research/render_less baseline).
// Nature-CNN-style stem, kept small: conv 8x8/4 -> ReLU -> conv 4x4/2 -> ReLU ->
// linear -> ReLU, feeding the stock MinGRU core. The convs run as fused
// tensor-core kernels (bpxe_conv_fwd / bpxe_conv_bwd below); -DBPXE_IM2COL
// selects the previous im2col + cuBLAS path (research baseline). proj is cuBLAS.
// No biases (matches the other Ocean nets).
// Input: (B, BPX_H*BPX_W) frame, uint8 widened to precision_t by the trainer
// (values 0..255); scaled by 1/255 inside the first im2col.
// conv1 reads a virtual BPXE_IN_H x BPXE_IN_W input: the frame, zero-padded at
// the bottom and right so both strided convs cover every pixel. Without it the
// valid convs saw only rows 0..51, cols 0..91 of 55x96 and missed the paddle.
//
// Kernel layout:
// - Activations stay in GEMM row layout (NHWC): rows (b, oh, ow) x channels.
//   conv2's im2col columns are ordered (kh, kw, ic) and proj reads the conv2
//   output as (oh, ow, oc). That is a fixed permutation of v1's weights, so the
//   function class and the init distribution are unchanged; no layout kernels.
// - ReLU after conv1 is applied while conv2's im2col loads mm1; its backward
//   mask (mm1 > 0) is applied inside col2im. conv1 activations are never stored.
// - One block per sample: the sample is staged in shared memory, every index is
//   32-bit with compile-time divisors, and global reads/writes are contiguous.
//
// -DBPXE_PATCH=P selects the patch encoder instead: non-overlapping PxP patches
// -> linear embed (BPXE_EMBED channels, default 16) -> ReLU -> linear -> ReLU.
// One learned layer on raw pixels with no overlap, so im2col is a permutation
// (no 4x expansion) and the first layer needs no input gradient. Same kernels,
// minus conv2.
#ifndef BPX_W
#error "breakout_pixels.cu needs BPX_W/BPX_H (breakout_pixels_geom.h): build the env with -DBREAKOUT_PIXELS or -DPONG_PIXELS"
#endif

#ifdef BPXE_PATCH
#ifndef BPXE_EMBED
#define BPXE_EMBED 16
#endif
#define BPXE_IN_H ((BPX_H + BPXE_PATCH - 1) / BPXE_PATCH * BPXE_PATCH)
#define BPXE_IN_W ((BPX_W + BPXE_PATCH - 1) / BPXE_PATCH * BPXE_PATCH)
#define BPXE_C1_OC BPXE_EMBED
#define BPXE_C1_K BPXE_PATCH
#define BPXE_C1_S BPXE_PATCH
#else
// Smallest padded size 8 + 4k >= D with k odd, so conv1 (8/4) and conv2 (4/2)
// both end exactly on the last row/col: 55 x 96 -> 60 x 100 at BPX_SCALE 6.
#define BPXE_PAD(D) (8 + 4 * ((((D) - 8 + 3) / 4) | 1))
#define BPXE_IN_H BPXE_PAD(BPX_H)
#define BPXE_IN_W BPXE_PAD(BPX_W)
#define BPXE_C1_OC 16
#define BPXE_C1_K 8
#define BPXE_C1_S 4
#endif

#define BPXE_C1_IC 1
#define BPXE_C1_OH ((BPXE_IN_H - BPXE_C1_K) / BPXE_C1_S + 1)
#define BPXE_C1_OW ((BPXE_IN_W - BPXE_C1_K) / BPXE_C1_S + 1)
#define BPXE_C1_SPATIAL (BPXE_C1_OH * BPXE_C1_OW)
#define BPXE_C1_COL_W (BPXE_C1_IC * BPXE_C1_K * BPXE_C1_K)

#ifdef BPXE_PATCH
#define BPXE_FLAT (BPXE_C1_OC * BPXE_C1_SPATIAL)
#else
#define BPXE_C2_IC BPXE_C1_OC
#define BPXE_C2_OC 32
#define BPXE_C2_K 4
#define BPXE_C2_S 2
#define BPXE_C2_OH ((BPXE_C1_OH - BPXE_C2_K) / BPXE_C2_S + 1)
#define BPXE_C2_OW ((BPXE_C1_OW - BPXE_C2_K) / BPXE_C2_S + 1)
#define BPXE_C2_SPATIAL (BPXE_C2_OH * BPXE_C2_OW)
#define BPXE_C2_COL_W (BPXE_C2_IC * BPXE_C2_K * BPXE_C2_K)
#define BPXE_FLAT (BPXE_C2_OC * BPXE_C2_SPATIAL)
#define BPXE_COL2_PER (BPXE_C2_SPATIAL * BPXE_C2_COL_W)
#endif

#define BPXE_FRAME (BPX_H * BPX_W)
#define BPXE_TILE_W (BPX_W + 1)  // odd row stride: no smem bank conflicts
#define BPXE_COL1_PER (BPXE_C1_SPATIAL * BPXE_C1_COL_W)
#define BPXE_ACT1_PER (BPXE_C1_SPATIAL * BPXE_C1_OC)

// -DBPXE_BG_SUB (research/render_less design G): the encoder sees
// (frame - background) / 255 instead of frame / 255, with a fixed per-task
// background (bpxe_bg_*.h: the per-pixel mode of training frames). Padding and
// samples past the batch stay 0. Without it, the source is the pre-G source.
#ifdef BPXE_BG_SUB
#ifdef BPXE_PATCH
#error "BPXE_BG_SUB is implemented for the conv encoder only"
#endif
#if defined(PONG_PIXELS)
#include "../pong/bpxe_bg_pong.h"
#else
#include "bpxe_bg_breakout.h"
#endif
static_assert(BPXE_BG_H == BPX_H && BPXE_BG_W == BPX_W, "background is for another frame size");
// Global memory through the read-only cache, not __constant__: a warp reads 32
// consecutive pixels, which __constant__ serves one address at a time (G ran
// 30-37% fewer steps/s that way, jobs 3230558/3230560). Same values either way.
__device__ float bpxe_bg[BPXE_FRAME] = {BPXE_BG_VALUES};
static const float bpxe_bg_host[BPXE_FRAME] = {BPXE_BG_VALUES};
#define BPXE_IN(raw, k) (((raw) - __ldg(&bpxe_bg[k])) * (1.0f / 255.0f))
#define BPXE_IN_MASKED(ok, raw, k) ((ok) ? BPXE_IN(raw, k) : 0.0f)
#else
// Raw build: exactly the pre-G expressions. Masked samples are already loaded as
// 0, yet the masked select changed the raw Breakout arm's training numerics
// (job 3230558 vs 3229892, bisected in jobs 3230566-3230572; likely codegen).
#define BPXE_IN(raw, k) ((raw) * (1.0f / 255.0f))
#define BPXE_IN_MASKED(ok, raw, k) BPXE_IN(raw, k)
#endif

static_assert(BPXE_C1_OH > 0 && BPXE_C1_OW > 0, "frame too small for conv1");
// Full coverage: padded input >= frame, each conv's windows tile its input to
// the last row/col, and the last conv1 window still starts inside the frame.
static_assert(BPXE_IN_H >= BPX_H && BPXE_IN_W >= BPX_W, "padding must not crop");
static_assert((BPXE_IN_H - BPXE_C1_K) % BPXE_C1_S == 0
    && (BPXE_IN_W - BPXE_C1_K) % BPXE_C1_S == 0, "conv1 must reach the last row/col");
static_assert(BPXE_IN_H - BPXE_C1_K < BPX_H && BPXE_IN_W - BPXE_C1_K < BPX_W,
    "a conv1 window lies entirely in padding");
static_assert(BPXE_C1_IC == 1, "bpxe_im2col1 assumes a single input channel");
#ifndef BPXE_PATCH
static_assert(BPXE_C2_OH > 0 && BPXE_C2_OW > 0, "frame too small for conv2");
static_assert((BPXE_C1_OH - BPXE_C2_K) % BPXE_C2_S == 0
    && (BPXE_C1_OW - BPXE_C2_K) % BPXE_C2_S == 0, "conv2 must reach the last row/col");
// col2im gathers at most ceil(K/S)^2 windows per input position.
static_assert(BPXE_C2_K % BPXE_C2_S == 0, "bpxe_col2im2 assumes K divisible by S");
#endif
// Static smem per block (float staging) must stay under the 48 KB default.
static_assert(BPXE_FRAME + BPX_H <= 12288 && BPXE_ACT1_PER <= 12288, "smem tile too big");

// Eight consecutive activations, moved with one 16-byte (bf16) access.
typedef struct __align__(8 * sizeof(precision_t)) {
    precision_t v[8];
} BpxeVec8;
static_assert(BPXE_C1_K == 8, "bpxe_im2col1 writes one 8-wide kernel row per thread");

// col1[b, (oh, ow), (kh, kw)] = in[b, oh*S + kh, ow*S + kw] / 255, 0 in padding.
// One thread per (window, kernel row): 8 outputs, one vector store.
__global__ void __launch_bounds__(BLOCK_SIZE) bpxe_im2col1(
        const precision_t* __restrict__ in, precision_t* __restrict__ col) {
    __shared__ float tile[BPX_H * BPXE_TILE_W];
    const long b = blockIdx.x;
    const precision_t* src = in + b * BPXE_FRAME;
    for (int i = threadIdx.x; i < BPXE_FRAME; i += BLOCK_SIZE) {
        int r = i / BPX_W;
        tile[r * BPXE_TILE_W + (i - r * BPX_W)] = BPXE_IN(to_float(src[i]), i);
    }
    __syncthreads();
    BpxeVec8* dst = (BpxeVec8*)(col + b * BPXE_COL1_PER);
    for (int i = threadIdx.x; i < BPXE_C1_SPATIAL * 8; i += BLOCK_SIZE) {
        int s = i / 8;
        int ih = (s / BPXE_C1_OW) * BPXE_C1_S + i % 8;
        int iw0 = (s % BPXE_C1_OW) * BPXE_C1_S;
        BpxeVec8 r;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int iw = iw0 + k;
            r.v[k] = from_float((ih < BPX_H && iw < BPX_W) ? tile[ih * BPXE_TILE_W + iw] : 0.0f);
        }
        dst[i] = r;
    }
}

#ifndef BPXE_PATCH
static_assert(BPXE_C2_IC % 8 == 0, "conv2 kernels move 8 channels per access");
#define BPXE_C2_V (BPXE_C2_IC / 8)

// col2[b, (oh, ow), (kh, kw, ic)] = relu(mm1[b, (oh*S + kh, ow*S + kw), ic]).
// Each (window, kh, kw) chunk is IC contiguous channels in both layouts, so
// it is copied 8 channels at a time straight from global memory.
__global__ void __launch_bounds__(BLOCK_SIZE) bpxe_im2col2(
        const precision_t* __restrict__ mm1, precision_t* __restrict__ col) {
    const long b = blockIdx.x;
    const BpxeVec8* src = (const BpxeVec8*)(mm1 + b * BPXE_ACT1_PER);
    BpxeVec8* dst = (BpxeVec8*)(col + b * BPXE_COL2_PER);
    for (int i = threadIdx.x; i < BPXE_COL2_PER / 8; i += BLOCK_SIZE) {
        int h = i % BPXE_C2_V;
        int kk = (i / BPXE_C2_V) % (BPXE_C2_K * BPXE_C2_K);
        int s = i / (BPXE_C2_V * BPXE_C2_K * BPXE_C2_K);
        int ih = (s / BPXE_C2_OW) * BPXE_C2_S + kk / BPXE_C2_K;
        int iw = (s % BPXE_C2_OW) * BPXE_C2_S + kk % BPXE_C2_K;
        BpxeVec8 v = src[(ih * BPXE_C1_OW + iw) * BPXE_C2_V + h];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            v.v[k] = from_float(fmaxf(0.0f, to_float(v.v[k])));
        }
        dst[i] = v;
    }
}

// Gather inverse of bpxe_im2col2, masked by conv1's ReLU:
// g1[b, (ih, iw), ic] = (mm1 > 0) * sum over windows covering (ih, iw) of
// gcol2[b, (oh, ow), (kh, kw, ic)]. 8 channels per thread.
__global__ void __launch_bounds__(BLOCK_SIZE) bpxe_col2im2(
        const precision_t* __restrict__ gcol, const precision_t* __restrict__ mm1,
        precision_t* __restrict__ g1) {
    const long b = blockIdx.x;
    const BpxeVec8* gc = (const BpxeVec8*)(gcol + b * BPXE_COL2_PER);
    const BpxeVec8* pre = (const BpxeVec8*)(mm1 + b * BPXE_ACT1_PER);
    BpxeVec8* out = (BpxeVec8*)(g1 + b * BPXE_ACT1_PER);
    constexpr int R = BPXE_C2_K / BPXE_C2_S;
    for (int i = threadIdx.x; i < BPXE_ACT1_PER / 8; i += BLOCK_SIZE) {
        int h = i % BPXE_C2_V;
        int sp = i / BPXE_C2_V;
        int ih = sp / BPXE_C1_OW;
        int iw = sp % BPXE_C1_OW;
        float sum[8] = {0};
        #pragma unroll
        for (int rh = 0; rh < R; rh++) {
            int kh = ih % BPXE_C2_S + rh * BPXE_C2_S;
            int oh = (ih - kh) / BPXE_C2_S;
            if (ih < kh || oh >= BPXE_C2_OH) continue;
            #pragma unroll
            for (int rw = 0; rw < R; rw++) {
                int kw = iw % BPXE_C2_S + rw * BPXE_C2_S;
                int ow = (iw - kw) / BPXE_C2_S;
                if (iw < kw || ow >= BPXE_C2_OW) continue;
                BpxeVec8 g = gc[((oh * BPXE_C2_OW + ow) * BPXE_C2_K * BPXE_C2_K
                    + kh * BPXE_C2_K + kw) * BPXE_C2_V + h];
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    sum[k] += to_float(g.v[k]);
                }
            }
        }
        BpxeVec8 m = pre[i], o;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            o.v[k] = from_float(to_float(m.v[k]) > 0.0f ? sum[k] : 0.0f);
        }
        out[i] = o;
    }
}

// Fused conv1 -> ReLU -> conv2 -> ReLU forward on tensor cores (mma.sync
// m16n8k16 bf16, fp32 accumulate; inline PTX as in ocean/minimal/minimal.cu),
// with no im2col buffers in global memory. One warp per sample: the scaled,
// zero-padded frame and the conv1 activations stay in shared memory; conv1
// is an implicit GEMM (rows = output positions, k = (kh, kw)), conv2 likewise
// (k-step s = (kh, kw) = (s / 4, s % 4) over 16 input channels). Values are
// rounded to bf16 where the im2col path stores them (scaled input, conv
// outputs), so only the fp32 summation order differs from cuBLAS. Writes mm1
// (pre-ReLU, for the backward pass) when non-NULL and flat = relu(conv2).
#define BPXE_ACT_S 20     // act1 row stride (bf16): conflict-free conv2 A loads
#define BPXE_W2_S 132     // W2 row stride (bf16 pairs): conflict-free B loads
#define BPXE_MT1 ((BPXE_C1_SPATIAL + 15) / 16)
#define BPXE_MT2 ((BPXE_C2_SPATIAL + 15) / 16)
// -DBPXE_FREEZE_C1 (research/render_less amendment 18): conv1 is a fixed
// transform. The backward kernel computes only dW2 (no frame staging, gc,
// col2im or dW1) and dW1 is written as 0, so Muon (no weight decay) never moves
// conv1. -DBPXE_C1_DCT (implies it) sets conv1 to the 8 lowest-frequency 8x8
// DCT-II basis functions in zigzag order, each as a +/- pair (16 channels, so
// the ReLU keeps both signs), scaled to the mean norm of a Kaiming-uniform
// filter. Without the flags the source is unchanged.
#ifdef BPXE_C1_DCT
#ifndef BPXE_FREEZE_C1
#define BPXE_FREEZE_C1
#endif
#endif
#ifdef BPXE_FREEZE_C1
#if defined(BPXE_PATCH) || defined(BPXE_IM2COL) || defined(BPXE_SPARSE)
#error "BPXE_FREEZE_C1 is implemented for the fused dense conv encoder only"
#endif
#endif

#ifdef BPXE_SPARSE
// -DBPXE_SPARSE (research/render_less design B, PROTOCOL.md amendment 16): the
// convs skip rows that are exactly zero. This encoder has no conv biases, so a
// conv1 window whose input is all zero (frame == background under BPXE_BG_SUB)
// has mm1 = 0, and backward rows whose ReLU-masked gradient is zero add nothing.
// Exact for any input; only fast when most windows are zero.
#define BPXE_CELL_W (BPXE_IN_W / BPXE_C1_S)
#define BPXE_CELLS ((BPXE_IN_H / BPXE_C1_S) * BPXE_CELL_W)
#define BPXE_SPARSE_WARP_BYTES (BPXE_CELLS + 2 * BPXE_C1_SPATIAL + 16)
static_assert(BPXE_C1_K == 2 * BPXE_C1_S && BPXE_IN_H % BPXE_C1_S == 0 && BPXE_IN_W % BPXE_C1_S == 0,
    "sparse conv1: a window is the 2x2 cells of stride size under it");
static_assert(BPXE_C1_SPATIAL < 32768, "window list is int16");
#else
#define BPXE_SPARSE_WARP_BYTES 0
#endif
#define BPXE_WARP_BYTES (2 * (BPXE_IN_H * BPXE_IN_W + BPXE_C1_SPATIAL * BPXE_ACT_S) + BPXE_SPARSE_WARP_BYTES)
#define BPXE_WARPS_FIT ((49152 - 4 * BPXE_C2_OC * BPXE_W2_S) / BPXE_WARP_BYTES)
#define BPXE_WARPS (BPXE_WARPS_FIT >= 4 ? 4 : BPXE_WARPS_FIT)
static_assert(BPXE_WARPS >= 1, "frame too large for the fused conv smem tile");
static_assert(BPXE_C1_OC == 16 && BPXE_C1_COL_W == 64 && BPXE_C2_COL_W == 256
    && BPXE_C2_OC == 32 && BPXE_IN_W % 2 == 0, "bpxe_conv_fwd tile shapes");

__device__ __forceinline__ unsigned bpxe_pack(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *(unsigned*)&p;
}

__device__ __forceinline__ unsigned bpxe_ld2(const __nv_bfloat16* p) {
    return *(const unsigned*)p;
}

__device__ __forceinline__ void bpxe_mma(float c[4], unsigned a0, unsigned a1, unsigned a2,
        unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bpxe_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Copies frames src[0, total) (consecutive samples) into zero-padded smem
// tiles of BPXE_IN_H x BPXE_IN_W, scaled by 1/255 and rounded to bf16; values
// at or past n are 0 (samples past the batch). BPXE_LD loads per thread are in
// flight before the stores. The padding is never written: zero it once.
#define BPXE_LD 8
__device__ __forceinline__ void bpxe_stage_frames(const precision_t* src, int n, int total,
        __nv_bfloat16* dst, int tid, int nthr) {
    for (int base = tid; base < total; base += nthr * BPXE_LD) {
        float v[BPXE_LD];
        #pragma unroll
        for (int j = 0; j < BPXE_LD; j++) {
            int i = base + j * nthr;
            v[j] = i < n ? to_float(src[i]) : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < BPXE_LD; j++) {
            int i = base + j * nthr;
            if (i < total) {
                int bl = i / BPXE_FRAME, k = i - bl * BPXE_FRAME, r = k / BPX_W;
                dst[bl * BPXE_IN_H * BPXE_IN_W + r * BPXE_IN_W + k - r * BPX_W]
                    = __float2bfloat16(BPXE_IN_MASKED(i < n, v[j], k));
            }
        }
    }
}

#ifdef BPXE_SPARSE
// One frame, as bpxe_stage_frames with n == total == BPXE_FRAME, that also marks
// each stride-sized cell holding a nonzero value (any bit set, so -0 counts).
// cells must be zeroed before; racing lanes store the same value.
__device__ __forceinline__ void bpxe_stage_frame_cells(const precision_t* src,
        __nv_bfloat16* dst, unsigned char* cells, int lane) {
    for (int base = lane; base < BPXE_FRAME; base += 32 * BPXE_LD) {
        float v[BPXE_LD];
        #pragma unroll
        for (int j = 0; j < BPXE_LD; j++) {
            int i = base + j * 32;
            v[j] = i < BPXE_FRAME ? to_float(src[i]) : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < BPXE_LD; j++) {
            int i = base + j * 32;
            if (i < BPXE_FRAME) {
                int r = i / BPX_W, c = i - r * BPX_W;
                __nv_bfloat16 q = __float2bfloat16(BPXE_IN(v[j], i));
                dst[r * BPXE_IN_W + c] = q;
                if (__bfloat16_as_ushort(q)) {
                    cells[(r / BPXE_C1_S) * BPXE_CELL_W + c / BPXE_C1_S] = 1;
                }
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(BPXE_WARPS * 32) bpxe_conv_fwd(
        const precision_t* __restrict__ in, const precision_t* __restrict__ w1,
        const precision_t* __restrict__ w2, precision_t* __restrict__ mm1,
        precision_t* __restrict__ flat, int B) {
    __shared__ unsigned w2s[BPXE_C2_OC * BPXE_W2_S];
    __shared__ __align__(16) __nv_bfloat16 frames[BPXE_WARPS][BPXE_IN_H * BPXE_IN_W];
    __shared__ __align__(16) __nv_bfloat16 acts[BPXE_WARPS][BPXE_C1_SPATIAL * BPXE_ACT_S];
#ifdef BPXE_SPARSE
    __shared__ unsigned char cellss[BPXE_WARPS][BPXE_CELLS];
    __shared__ short wlists[BPXE_WARPS][BPXE_C1_SPATIAL];
#endif
    for (int i = threadIdx.x; i < BPXE_C2_OC * 128; i += blockDim.x) {
        int n = i / 128, k = 2 * (i % 128);
        w2s[n * BPXE_W2_S + k / 2] = bpxe_pack(to_float(w2[n * 256 + k]),
            to_float(w2[n * 256 + k + 1]));
    }
    __syncthreads();
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int g = lane >> 2, t = lane & 3;
    __nv_bfloat16* fr = frames[warp];
    __nv_bfloat16* act = acts[warp];
    for (int i = lane; i < BPXE_IN_H * BPXE_IN_W; i += 32) {
        fr[i] = __float2bfloat16(0.0f);
    }
    // conv1 B fragments (W1 is [16][64]) for all 4 k-steps and both n-tiles.
    unsigned w1f[4][2][2];
    for (int s = 0; s < 4; s++) {
        for (int n = 0; n < 2; n++) {
            const precision_t* r = w1 + (8 * n + g) * 64 + 16 * s + 2 * t;
            w1f[s][n][0] = bpxe_pack(to_float(r[0]), to_float(r[1]));
            w1f[s][n][1] = bpxe_pack(to_float(r[8]), to_float(r[9]));
        }
    }
    for (long b = (long)blockIdx.x * BPXE_WARPS + warp; b < B;
            b += (long)gridDim.x * BPXE_WARPS) {
#ifdef BPXE_SPARSE
        // Mark nonzero cells while staging, list the windows over a marked cell
        // (ascending), and zero the rest: no bias, so their mm1 is exactly 0.
        unsigned char* cells = cellss[warp];
        short* wl = wlists[warp];
        for (int i = lane; i < BPXE_CELLS; i += 32) {
            cells[i] = 0;
        }
        __syncwarp();
        bpxe_stage_frame_cells(in + b * BPXE_FRAME, fr, cells, lane);
        __syncwarp();
        int nact = 0;
        for (int w0 = 0; w0 < BPXE_C1_SPATIAL; w0 += 32) {
            int w = w0 + lane, on = 0;
            if (w < BPXE_C1_SPATIAL) {
                const unsigned char* c0 = cells + (w / BPXE_C1_OW) * BPXE_CELL_W + w % BPXE_C1_OW;
                on = c0[0] | c0[1] | c0[BPXE_CELL_W] | c0[BPXE_CELL_W + 1];
            }
            unsigned m = __ballot_sync(0xffffffffu, on);
            if (on) {
                wl[nact + __popc(m & ((1u << lane) - 1))] = (short)w;
            } else if (w < BPXE_C1_SPATIAL) {
                if (mm1) {
                    uint4* z = (uint4*)(mm1 + (b * BPXE_C1_SPATIAL + w) * 16);
                    z[0] = make_uint4(0, 0, 0, 0);
                    z[1] = make_uint4(0, 0, 0, 0);
                }
                unsigned* za = (unsigned*)(act + w * BPXE_ACT_S);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    za[k] = 0u;
                }
            }
            nact += __popc(m);
        }
        __syncwarp();
        for (int mt = 0; mt < (nact + 15) / 16; mt++) {
            int k0 = mt * 16 + g, k1 = k0 + 8;
            int last = wl[nact - 1];
            int p0 = k0 < nact ? wl[k0] : BPXE_C1_SPATIAL, p1 = k1 < nact ? wl[k1] : BPXE_C1_SPATIAL;
            int q0 = k0 < nact ? p0 : last;
            int q1 = k1 < nact ? p1 : last;
#else
        bpxe_stage_frames(in + b * BPXE_FRAME, BPXE_FRAME, BPXE_FRAME, fr, lane, 32);
        __syncwarp();
        for (int mt = 0; mt < BPXE_MT1; mt++) {
            int p0 = mt * 16 + g, p1 = p0 + 8;
            int q0 = p0 < BPXE_C1_SPATIAL ? p0 : BPXE_C1_SPATIAL - 1;
            int q1 = p1 < BPXE_C1_SPATIAL ? p1 : BPXE_C1_SPATIAL - 1;
#endif
            const __nv_bfloat16* f0 = fr + (q0 / BPXE_C1_OW) * BPXE_C1_S * BPXE_IN_W
                + (q0 % BPXE_C1_OW) * BPXE_C1_S + 2 * t;
            const __nv_bfloat16* f1 = fr + (q1 / BPXE_C1_OW) * BPXE_C1_S * BPXE_IN_W
                + (q1 % BPXE_C1_OW) * BPXE_C1_S + 2 * t;
            float c[2][4] = {};
            for (int s = 0; s < 4; s++) {
                int o = 2 * s * BPXE_IN_W;  // rows kh = 2s (k < 8) and 2s + 1 (k >= 8)
                unsigned a0 = bpxe_ld2(f0 + o), a1 = bpxe_ld2(f1 + o);
                unsigned a2 = bpxe_ld2(f0 + o + BPXE_IN_W), a3 = bpxe_ld2(f1 + o + BPXE_IN_W);
                bpxe_mma(c[0], a0, a1, a2, a3, w1f[s][0][0], w1f[s][0][1]);
                bpxe_mma(c[1], a0, a1, a2, a3, w1f[s][1][0], w1f[s][1][1]);
            }
            for (int n = 0; n < 2; n++) {
                int ch = 8 * n + 2 * t;
                for (int h = 0; h < 2; h++) {
                    int p = h ? p1 : p0;
                    if (p >= BPXE_C1_SPATIAL) {
                        continue;
                    }
                    float v0 = bpxe_round(c[n][2 * h]), v1 = bpxe_round(c[n][2 * h + 1]);
                    if (mm1) {
                        mm1[(b * BPXE_C1_SPATIAL + p) * 16 + ch] = from_float(v0);
                        mm1[(b * BPXE_C1_SPATIAL + p) * 16 + ch + 1] = from_float(v1);
                    }
                    *(unsigned*)(act + p * BPXE_ACT_S + ch) = bpxe_pack(fmaxf(v0, 0.0f),
                        fmaxf(v1, 0.0f));
                }
            }
        }
        __syncwarp();
        for (int mt = 0; mt < BPXE_MT2; mt++) {
            int p0 = mt * 16 + g, p1 = p0 + 8;
            int q0 = p0 < BPXE_C2_SPATIAL ? p0 : BPXE_C2_SPATIAL - 1;
            int q1 = p1 < BPXE_C2_SPATIAL ? p1 : BPXE_C2_SPATIAL - 1;
            const __nv_bfloat16* x0 = act + ((q0 / BPXE_C2_OW) * BPXE_C2_S * BPXE_C1_OW
                + (q0 % BPXE_C2_OW) * BPXE_C2_S) * BPXE_ACT_S + 2 * t;
            const __nv_bfloat16* x1 = act + ((q1 / BPXE_C2_OW) * BPXE_C2_S * BPXE_C1_OW
                + (q1 % BPXE_C2_OW) * BPXE_C2_S) * BPXE_ACT_S + 2 * t;
            float c[4][4] = {};
            for (int s = 0; s < 16; s++) {
                int o = ((s / 4) * BPXE_C1_OW + s % 4) * BPXE_ACT_S;
                unsigned a0 = bpxe_ld2(x0 + o), a1 = bpxe_ld2(x1 + o);
                unsigned a2 = bpxe_ld2(x0 + o + 8), a3 = bpxe_ld2(x1 + o + 8);
                for (int n = 0; n < 4; n++) {
                    const unsigned* wr = w2s + (8 * n + g) * BPXE_W2_S + 8 * s + t;
                    bpxe_mma(c[n], a0, a1, a2, a3, wr[0], wr[4]);
                }
            }
            for (int n = 0; n < 4; n++) {
                int ch = 8 * n + 2 * t;
                for (int h = 0; h < 2; h++) {
                    int p = h ? p1 : p0;
                    if (p >= BPXE_C2_SPATIAL) {
                        continue;
                    }
                    precision_t* o = flat + b * BPXE_FLAT + p * BPXE_C2_OC + ch;
                    o[0] = from_float(fmaxf(bpxe_round(c[n][2 * h]), 0.0f));
                    o[1] = from_float(fmaxf(bpxe_round(c[n][2 * h + 1]), 0.0f));
                }
            }
        }
        __syncwarp();
    }
}

// Fused conv backward: weight gradients of conv2 and conv1 and the conv1
// input gradient in between, on tensor cores, without im2col buffers. A block
// (8 warps) takes BPXE_BT samples per tile: it stages their scaled frames,
// relu(mm1) and g2 (dL/d conv2 output, already ReLU-masked) in smem, then
//   dW2 += g2^T col2   (warp w owns conv2 weight columns 32w..32w+31)
//   gc   = g2 W2       (dL/d col2, rounded to bf16 as the GEMM output was)
//   g1   = (mm1 > 0) * col2im(gc)   (same summation order as bpxe_col2im2)
//   dW1 += g1^T col1   (warp w owns conv1 kernel row w)
// with col1/col2 read implicitly from the frame and relu(mm1) tiles. Blocks
// stride over tiles and keep fp32 partial sums in registers; each writes its
// partials to part[block], and bpxe_wgrad_reduce sums them in block order, so
// the result is deterministic for a fixed grid.
#ifndef BPXE_IM2COL
#define BPXE_G2_S 40
#define BPXE_GC_S 264
#define BPXE_G1_S 24
#define BPXE_BACT_S 24  // relu(mm1) row stride: 16-byte rows for ldmatrix
#define BPXE_R16(n) (((n) + 15) / 16 * 16)
// W2^T staged once per block in smem for gc's B operand (instead of strided
// global loads); -DBPXE_W2T_SMEM=0 turns it off. Row stride 40 bf16 makes the
// 32-bit B loads of a warp hit distinct banks.
#ifndef BPXE_W2T_SMEM
#define BPXE_W2T_SMEM 1
#endif
#define BPXE_W2T_S 40
#if BPXE_W2T_SMEM
#define BPXE_W2T_BYTES (2 * 256 * BPXE_W2T_S)
#else
#define BPXE_W2T_BYTES 0
#endif
#ifdef BPXE_SPARSE
// Sparse: 16 extra g2 rows that stay zero (padding slots of the compacted lists
// point there) and int16 lists: g2 rows with any nonzero (rows2), their compact
// index or -1 (map2), and conv1 rows with relu(mm1) != 0 (rows1); plus chunk masks.
#define BPXE_G2_EXTRA 16
#define BPXE_LIST_BYTES(T) (2 * (BPXE_R16((T) * BPXE_C2_SPATIAL) * 2 + BPXE_R16((T) * BPXE_C1_SPATIAL)) \
    + 8 * (((T) * BPXE_C1_SPATIAL + 31) / 32 + ((T) * BPXE_C2_SPATIAL + 31) / 32) + 64)
#else
#define BPXE_G2_EXTRA 0
#define BPXE_LIST_BYTES(T) 0
#endif
#define BPXE_BWD_BYTES(T) (2 * ((T) * (BPXE_IN_H * BPXE_IN_W + BPXE_C1_SPATIAL * BPXE_BACT_S) \
    + BPXE_R16((T) * BPXE_C2_SPATIAL) * (BPXE_G2_S + BPXE_GC_S) + BPXE_G2_EXTRA * BPXE_G2_S \
    + BPXE_R16((T) * BPXE_C1_SPATIAL) * BPXE_G1_S) + BPXE_W2T_BYTES + BPXE_LIST_BYTES(T))
// Tile smem budget (dynamic smem; above 48 KB the kernel opts in at init).
// Default 48 KB (the earlier static tile) plus the W2^T stage, so the tile
// size is unchanged by it. Larger budgets fit more samples per tile: fewer
// block syncs per sample and less padding in the R16-rounded GEMMs.
#ifndef BPXE_BWD_SMEM
#define BPXE_BWD_SMEM (49152 + BPXE_W2T_BYTES)
#endif
#ifdef BPXE_SPARSE
#define BPXE_BT_FIT(T) (BPXE_BWD_BYTES(T) + 128 <= BPXE_BWD_SMEM)
#else
#define BPXE_BT_FIT(T) (BPXE_BWD_BYTES(T) + 64 <= BPXE_BWD_SMEM)
#endif
#define BPXE_BT (BPXE_BT_FIT(8) ? 8 : BPXE_BT_FIT(6) ? 6 : BPXE_BT_FIT(4) ? 4 \
    : BPXE_BT_FIT(3) ? 3 : BPXE_BT_FIT(2) ? 2 : 1)
#define BPXE_R1 (BPXE_BT * BPXE_C1_SPATIAL)
#define BPXE_R2 (BPXE_BT * BPXE_C2_SPATIAL)
#define BPXE_WPART (BPXE_C1_OC * BPXE_C1_COL_W + BPXE_C2_OC * BPXE_C2_COL_W)
static_assert(BPXE_GC_S % 8 == 0 && BPXE_G1_S % 8 == 0 && BPXE_BACT_S % 8 == 0
    && BPXE_G2_S % 8 == 0, "16-byte smem rows for the vector col2im and ldmatrix");
static_assert(BPXE_BT_FIT(BPXE_BT) && BPXE_BWD_SMEM <= 166912,
    "frame too large for the fused conv backward smem tile (build with -DBPXE_IM2COL)");
#define BPXE_A16(n) (((n) + 15) / 16 * 16)  // byte offsets of the smem carve-up
#define BPXE_O_ACT BPXE_A16(2 * BPXE_BT * BPXE_IN_H * BPXE_IN_W)
#define BPXE_O_G2 (BPXE_O_ACT + BPXE_A16(2 * BPXE_R1 * BPXE_BACT_S))
#define BPXE_G2_ROWS (BPXE_R16(BPXE_R2) + BPXE_G2_EXTRA)
#define BPXE_O_GC (BPXE_O_G2 + BPXE_A16(2 * BPXE_G2_ROWS * BPXE_G2_S))
#define BPXE_O_G1 (BPXE_O_GC + BPXE_A16(2 * BPXE_R16(BPXE_R2) * BPXE_GC_S))
#define BPXE_O_W2T (BPXE_O_G1 + BPXE_A16(2 * BPXE_R16(BPXE_R1) * BPXE_G1_S))
#define BPXE_O_LIST BPXE_A16(BPXE_O_W2T + BPXE_W2T_BYTES)
#define BPXE_BWD_SMEM_USED (BPXE_O_LIST + BPXE_LIST_BYTES(BPXE_BT))
#ifdef BPXE_SPARSE
static_assert(BPXE_BWD_SMEM_USED <= BPXE_BWD_SMEM, "sparse backward tile overflows its smem budget");
#endif

// -DBPXE_BWD_PHASES (research): block 0, thread 0 adds clock64 deltas per
// phase (stage, dW2 + gc, col2im, dW1) to bpxe_phase; encoder_check prints it.
#ifdef BPXE_BWD_PHASES
__device__ unsigned long long bpxe_phase[4];
#define BPXE_MARK(k) do { if (blockIdx.x == 0 && threadIdx.x == 0) { \
    long long now_ = clock64(); bpxe_phase[k] += now_ - tp_; tp_ = now_; } } while (0)
#else
#define BPXE_MARK(k) do { } while (0)
#endif

// ldmatrix: each lane passes one 16-byte smem row address (lanes 8j..8j+7 the
// rows of matrix j); .trans hands out the transposed 8x8 matrices.
__device__ __forceinline__ void bpxe_ldsm4(unsigned r[4], const void* p, int trans) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    }
}

__device__ __forceinline__ void bpxe_ldsm2t(unsigned r[2], const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

__device__ __forceinline__ unsigned bpxe_pk(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return (unsigned)__bfloat16_as_ushort(lo) | ((unsigned)__bfloat16_as_ushort(hi) << 16);
}

#define BPXE_FR_PER ((BPXE_BT * BPXE_FRAME + 255) / 256)
#define BPXE_ACT_PER ((BPXE_R1 * 2 + 255) / 256)
#define BPXE_G2_PER ((BPXE_R2 * 4 + 255) / 256)

// Global loads of one tile into registers (zeros past the batch): frame
// pixels, relu-pending mm1 and g2 (8 channels per 16-byte load).
__device__ __forceinline__ void bpxe_bwd_load(const precision_t* __restrict__ in,
        const precision_t* __restrict__ mm1, const precision_t* __restrict__ g2, long tile,
        int B, precision_t* pf, BpxeVec8* pa, BpxeVec8* pg) {
    long b0 = tile * BPXE_BT;
    int nb = B - b0 < BPXE_BT ? (int)(B - b0) : BPXE_BT;
#ifndef BPXE_FREEZE_C1
    const precision_t* src = in + b0 * BPXE_FRAME;
    #pragma unroll
    for (int j = 0; j < BPXE_FR_PER; j++) {
        int i = threadIdx.x + 256 * j;
        pf[j] = i < nb * BPXE_FRAME ? src[i] : from_float(0.0f);
    }
#endif
    const BpxeVec8* m8 = (const BpxeVec8*)(mm1 + b0 * BPXE_C1_SPATIAL * 16);
    #pragma unroll
    for (int j = 0; j < BPXE_ACT_PER; j++) {
        int i = threadIdx.x + 256 * j;
        pa[j] = i < BPXE_R1 * 2 && i / 2 < nb * BPXE_C1_SPATIAL ? m8[i] : BpxeVec8{};
    }
    const BpxeVec8* q8 = (const BpxeVec8*)(g2 + b0 * BPXE_C2_SPATIAL * 32);
    #pragma unroll
    for (int j = 0; j < BPXE_G2_PER; j++) {
        int i = threadIdx.x + 256 * j;
        pg[j] = i < BPXE_R2 * 4 && i / 4 < nb * BPXE_C2_SPATIAL ? q8[i] : BpxeVec8{};
    }
}

__global__ void __launch_bounds__(256) bpxe_conv_bwd(
        const precision_t* __restrict__ in, const precision_t* __restrict__ mm1,
        const precision_t* __restrict__ g2, const precision_t* __restrict__ w2,
        float* __restrict__ part, int B) {
    extern __shared__ __align__(16) unsigned char bpxe_smem[];
    __nv_bfloat16* fr = (__nv_bfloat16*)bpxe_smem;
    __nv_bfloat16* act = (__nv_bfloat16*)(bpxe_smem + BPXE_O_ACT);
    __nv_bfloat16* g2s = (__nv_bfloat16*)(bpxe_smem + BPXE_O_G2);
    __nv_bfloat16* gc = (__nv_bfloat16*)(bpxe_smem + BPXE_O_GC);
    __nv_bfloat16* g1s = (__nv_bfloat16*)(bpxe_smem + BPXE_O_G1);
    const int FR = BPXE_IN_H * BPXE_IN_W;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int g = lane >> 2, t = lane & 3;
    float d2[2][4][4] = {}, d1[4] = {};
    for (int i = threadIdx.x; i < BPXE_BT * FR; i += 256) {
        fr[i] = __float2bfloat16(0.0f);
    }
    for (int i = threadIdx.x; i < BPXE_G2_ROWS * BPXE_G2_S; i += 256) {
        g2s[i] = __float2bfloat16(0.0f);
    }
#ifdef BPXE_SPARSE
    constexpr int NC1 = (BPXE_R1 + 31) / 32, NC2 = (BPXE_R2 + 31) / 32;
    constexpr int Z2 = BPXE_G2_ROWS - 1;  // a g2s row that is never written
    short* rows2 = (short*)(bpxe_smem + BPXE_O_LIST);
    short* map2 = rows2 + BPXE_R16(BPXE_R2);
    short* rows1 = map2 + BPXE_R16(BPXE_R2);
    unsigned* cmask = (unsigned*)(rows1 + BPXE_R16(BPXE_R1) + (BPXE_R16(BPXE_R1) & 1));
    unsigned* coff = cmask + NC1 + NC2;
    __shared__ int nlist[2];
#endif
#if BPXE_W2T_SMEM
    __nv_bfloat16* w2t = (__nv_bfloat16*)(bpxe_smem + BPXE_O_W2T);
    for (int i = threadIdx.x; i < 32 * 256; i += 256) {
        w2t[(i % 256) * BPXE_W2T_S + i / 256] = __float2bfloat16(to_float(w2[i]));
    }
#endif
    long tiles = (B + BPXE_BT - 1) / BPXE_BT;
#ifdef BPXE_BWD_PHASES
    long long tp_ = clock64();
#endif
    // Software pipeline: the next tile's frames, mm1 and g2 are loaded into
    // registers while this tile computes, so the global-load latency of
    // staging overlaps the tensor-core phases. Values and order are unchanged.
    precision_t pf[BPXE_FR_PER];
    BpxeVec8 pa[BPXE_ACT_PER], pg[BPXE_G2_PER];
    long tile = blockIdx.x;
    if (tile < tiles) {
        bpxe_bwd_load(in, mm1, g2, tile, B, pf, pa, pg);
    }
    for (; tile < tiles; tile += gridDim.x) {
        __syncthreads();
#ifdef BPXE_BWD_PHASES
        tp_ = clock64();
#endif
        // Frames scaled by 1/255 into the zero-padded tiles; relu(mm1); g2.
#ifndef BPXE_FREEZE_C1
        #pragma unroll
        for (int j = 0; j < BPXE_FR_PER; j++) {
            int i = threadIdx.x + 256 * j;
            if (i < BPXE_BT * BPXE_FRAME) {
                int bl = i / BPXE_FRAME, k = i - bl * BPXE_FRAME, r = k / BPX_W;
                fr[bl * FR + r * BPXE_IN_W + k - r * BPX_W]
                    = __float2bfloat16(BPXE_IN_MASKED(tile * BPXE_BT + bl < B, to_float(pf[j]), k));
            }
        }
#endif
        #pragma unroll
        for (int j = 0; j < BPXE_ACT_PER; j++) {
            int i = threadIdx.x + 256 * j;
            if (i < BPXE_R1 * 2) {
                unsigned* d = (unsigned*)(act + (i / 2) * BPXE_BACT_S + 8 * (i % 2));
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    d[k] = bpxe_pack(fmaxf(to_float(pa[j].v[2 * k]), 0.0f),
                        fmaxf(to_float(pa[j].v[2 * k + 1]), 0.0f));
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < BPXE_G2_PER; j++) {
            int i = threadIdx.x + 256 * j;
            if (i < BPXE_R2 * 4) {
                unsigned* d = (unsigned*)(g2s + (i / 4) * BPXE_G2_S + 8 * (i % 4));
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    d[k] = bpxe_pack(to_float(pg[j].v[2 * k]), to_float(pg[j].v[2 * k + 1]));
                }
            }
        }
        __syncthreads();
        if (tile + gridDim.x < tiles) {
            bpxe_bwd_load(in, mm1, g2, tile + gridDim.x, B, pf, pa, pg);
        }
#ifdef BPXE_SPARSE
        // Compact (ascending): chunk c < NC1 covers conv1 rows 32c.., with relu(mm1)
        // nonzero; chunk NC1 + c covers g2 rows 32c.. with any nonzero bit.
        for (int c = warp; c < NC1 + NC2; c += 8) {
            int on = 0;
            if (c < NC1) {
                int r = 32 * c + lane;
                if (r < BPXE_R1) {
                    const uint4* q = (const uint4*)(act + r * BPXE_BACT_S);
                    uint4 x = q[0], y = q[1];
                    on = (x.x | x.y | x.z | x.w | y.x | y.y | y.z | y.w) != 0u;
                }
            } else {
                int r = 32 * (c - NC1) + lane;
                if (r < BPXE_R2) {
                    const uint4* q = (const uint4*)(g2s + r * BPXE_G2_S);
                    uint4 x = q[0], y = q[1], z = q[2], u = q[3];
                    on = (x.x | x.y | x.z | x.w | y.x | y.y | y.z | y.w
                        | z.x | z.y | z.z | z.w | u.x | u.y | u.z | u.w) != 0u;
                }
            }
            unsigned m = __ballot_sync(0xffffffffu, on);
            if (lane == 0) {
                cmask[c] = m;
            }
        }
        __syncthreads();
        if (warp == 0) {  // exclusive prefix of the chunk counts, per list
            for (int l = 0; l < 2; l++) {
                int c0 = l ? NC1 : 0, nc = l ? NC2 : NC1, carry = 0;
                for (int base = 0; base < nc; base += 32) {
                    int v = base + lane < nc ? __popc(cmask[c0 + base + lane]) : 0, inc = v;
                    #pragma unroll
                    for (int d = 1; d < 32; d *= 2) {
                        int o = __shfl_up_sync(0xffffffffu, inc, d);
                        inc += lane >= d ? o : 0;
                    }
                    if (base + lane < nc) {
                        coff[c0 + base + lane] = carry + inc - v;
                    }
                    carry += __shfl_sync(0xffffffffu, inc, 31);
                }
                if (lane == 0) {
                    nlist[l] = carry;
                }
            }
        }
        __syncthreads();
        for (int c = warp; c < NC1 + NC2; c += 8) {
            unsigned m = cmask[c];
            int on = (m >> lane) & 1u, pos = coff[c] + __popc(m & ((1u << lane) - 1));
            if (c < NC1) {
                if (on) {
                    rows1[pos] = (short)(32 * c + lane);
                }
            } else {
                int r = 32 * (c - NC1) + lane;
                if (on) {
                    rows2[pos] = (short)r;
                }
                if (r < BPXE_R2) {
                    map2[r] = on ? (short)pos : (short)-1;
                }
            }
        }
        __syncthreads();
        const int n1 = nlist[0], n2 = nlist[1];
#endif
        BPXE_MARK(0);
        // dW2[oc][n] += sum_r g2[r][oc] col2[r][n]: M = oc, K = r, N = n.
        // A = g2^T: ldmatrix.trans of g2s rows r (lane: row 16 ks + 8 (lane / 16)
        // + lane % 8, oc offset 8 ((lane / 8) % 2)). B = col2 gathered from the
        // act tile: lane l < 16 passes reduction row r = 16 ks + l's 8 channels.
#ifdef BPXE_SPARSE
        // Only g2 rows in rows2; padding slots read the zero row Z2 (A) and row
        // rows2[0] (B, multiplied by zeros).
        for (int ks = 0; ks < (n2 + 15) / 16; ks++) {
            unsigned a[2][4];
            int ka = 16 * ks + 8 * (lane / 16) + lane % 8, ac = 8 * ((lane / 8) % 2);
            int ar = ka < n2 ? rows2[ka] : Z2;
            bpxe_ldsm4(a[0], g2s + ar * BPXE_G2_S + ac, 1);
            bpxe_ldsm4(a[1], g2s + ar * BPXE_G2_S + 16 + ac, 1);
            int kb = 16 * ks + lane % 16;
            int r = rows2[kb < n2 ? kb : 0];
#else
        for (int ks = 0; ks < BPXE_R16(BPXE_R2) / 16; ks++) {
            unsigned a[2][4];
            int ar = 16 * ks + 8 * (lane / 16) + lane % 8, ac = 8 * ((lane / 8) % 2);
            bpxe_ldsm4(a[0], g2s + ar * BPXE_G2_S + ac, 1);
            bpxe_ldsm4(a[1], g2s + ar * BPXE_G2_S + 16 + ac, 1);
            int r = 16 * ks + lane % 16;
            r = r < BPXE_R2 ? r : BPXE_R2 - 1;  // padded rows: g2 is 0 there
#endif
            int bl = r / BPXE_C2_SPATIAL, q = r - bl * BPXE_C2_SPATIAL;
            int base = bl * BPXE_C1_SPATIAL + (q / BPXE_C2_OW) * BPXE_C2_S * BPXE_C1_OW
                + (q % BPXE_C2_OW) * BPXE_C2_S;
            for (int i = 0; i < 4; i++) {
                int n0 = 32 * warp + 8 * i, kk = n0 / 16;
                int o = (kk / 4) * BPXE_C1_OW + kk % 4;
                unsigned b[2];
                bpxe_ldsm2t(b, act + (base + o) * BPXE_BACT_S + n0 % 16);
                bpxe_mma(d2[0][i], a[0][0], a[0][1], a[0][2], a[0][3], b[0], b[1]);
                bpxe_mma(d2[1][i], a[1][0], a[1][1], a[1][2], a[1][3], b[0], b[1]);
            }
        }
#ifndef BPXE_FREEZE_C1
        // gc[r][n] = sum_oc g2[r][oc] W2[oc][n]: M = r, K = oc, N = n.
#ifdef BPXE_SPARSE
        // gc rows in compact order: gc row k is g2 row rows2[k].
        for (int op = warp; op < (n2 + 15) / 16 * 32; op += 8) {
            int r = 16 * (op / 32) + g, n = 8 * (op % 32) + g;
            int ka = 16 * (op / 32) + 8 * ((lane / 8) % 2) + lane % 8;
            int arow = ka < n2 ? rows2[ka] : Z2;
#else
        for (int op = warp; op < BPXE_R16(BPXE_R2) / 16 * 32; op += 8) {
            int r = 16 * (op / 32) + g, n = 8 * (op % 32) + g;
#endif
            float c[4] = {};
            for (int ks = 0; ks < 2; ks++) {
                int k = 16 * ks + 2 * t;
                unsigned a[4];  // A = g2s rows: lane row 16 (op / 32) + 8 ((lane / 8) % 2) + lane % 8
#ifdef BPXE_SPARSE
                bpxe_ldsm4(a, g2s + arow * BPXE_G2_S + 16 * ks + 8 * (lane / 16), 0);
#else
                bpxe_ldsm4(a, g2s + (16 * (op / 32) + 8 * ((lane / 8) % 2) + lane % 8) * BPXE_G2_S
                    + 16 * ks + 8 * (lane / 16), 0);
#endif
#if BPXE_W2T_SMEM
                bpxe_mma(c, a[0], a[1], a[2], a[3], bpxe_ld2(w2t + n * BPXE_W2T_S + k),
                    bpxe_ld2(w2t + n * BPXE_W2T_S + k + 8));
#else
                const precision_t* wc = w2 + n;
                bpxe_mma(c, a[0], a[1], a[2], a[3],
                    bpxe_pack(to_float(wc[k * 256]), to_float(wc[(k + 1) * 256])),
                    bpxe_pack(to_float(wc[(k + 8) * 256]), to_float(wc[(k + 9) * 256])));
#endif
            }
            int col = 8 * (op % 32) + 2 * t;
            *(unsigned*)(gc + r * BPXE_GC_S + col) = bpxe_pack(c[0], c[1]);
            *(unsigned*)(gc + (r + 8) * BPXE_GC_S + col) = bpxe_pack(c[2], c[3]);
        }
        __syncthreads();
        BPXE_MARK(1);
        // col2im, 8 channels per item: one 16-byte gc load per window, summed in
        // the same window order per channel as bpxe_col2im2.
#ifdef BPXE_SPARSE
        // Only conv1 rows in rows1 (g1 is 0 elsewhere), written in compact order;
        // gc rows of zero g2 rows are skipped (they are exactly 0). Padding rows 0.
        for (int i = threadIdx.x; i < (n1 + 15) / 16 * 16 * 2; i += 256) {
            int k = i / 2, h = i % 2;
            float sum[8] = {};
            if (k < n1) {
                int r = rows1[k];
#else
        for (int i = threadIdx.x; i < BPXE_R16(BPXE_R1) * 2; i += 256) {
            int r = i / 2, h = i % 2;
            float sum[8] = {};
            if (r < BPXE_R1) {
#endif
                int bl = r / BPXE_C1_SPATIAL, p = r - bl * BPXE_C1_SPATIAL;
                int ih = p / BPXE_C1_OW, iw = p % BPXE_C1_OW;
                constexpr int R = BPXE_C2_K / BPXE_C2_S;
                for (int rh = 0; rh < R; rh++) {
                    int kh = ih % BPXE_C2_S + rh * BPXE_C2_S;
                    int oh = (ih - kh) / BPXE_C2_S;
                    if (ih < kh || oh >= BPXE_C2_OH) {
                        continue;
                    }
                    for (int rw = 0; rw < R; rw++) {
                        int kw = iw % BPXE_C2_S + rw * BPXE_C2_S;
                        int ow = (iw - kw) / BPXE_C2_S;
                        if (iw < kw || ow >= BPXE_C2_OW) {
                            continue;
                        }
#ifdef BPXE_SPARSE
                        int kr = map2[bl * BPXE_C2_SPATIAL + oh * BPXE_C2_OW + ow];
                        if (kr < 0) {
                            continue;
                        }
                        uint4 q = *(const uint4*)(gc + kr * BPXE_GC_S + (kh * BPXE_C2_K + kw) * 16 + 8 * h);
#else
                        uint4 q = *(const uint4*)(gc + (bl * BPXE_C2_SPATIAL
                            + oh * BPXE_C2_OW + ow) * BPXE_GC_S + (kh * BPXE_C2_K + kw) * 16 + 8 * h);
#endif
                        const __nv_bfloat162* v = (const __nv_bfloat162*)&q;
                        #pragma unroll
                        for (int c = 0; c < 4; c++) {
                            sum[2 * c] += __low2float(v[c]);
                            sum[2 * c + 1] += __high2float(v[c]);
                        }
                    }
                }
                const unsigned* m = (const unsigned*)(act + r * BPXE_BACT_S + 8 * h);
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    __nv_bfloat162 a2 = *(const __nv_bfloat162*)&m[c];
                    sum[2 * c] = __low2float(a2) > 0.0f ? sum[2 * c] : 0.0f;
                    sum[2 * c + 1] = __high2float(a2) > 0.0f ? sum[2 * c + 1] : 0.0f;
                }
            }
            uint4 o;
            o.x = bpxe_pack(sum[0], sum[1]);
            o.y = bpxe_pack(sum[2], sum[3]);
            o.z = bpxe_pack(sum[4], sum[5]);
            o.w = bpxe_pack(sum[6], sum[7]);
#ifdef BPXE_SPARSE
            *(uint4*)(g1s + k * BPXE_G1_S + 8 * h) = o;
#else
            *(uint4*)(g1s + r * BPXE_G1_S + 8 * h) = o;
#endif
        }
        __syncthreads();
        BPXE_MARK(2);
        // dW1[oc][n] += sum_r g1[r][oc] col1[r][n]: M = oc, K = r, N = n = (kh, kw).
#ifdef BPXE_SPARSE
        for (int ks = 0; ks < (n1 + 15) / 16; ks++) {
#else
        for (int ks = 0; ks < BPXE_R16(BPXE_R1) / 16; ks++) {
#endif
            int r0 = 16 * ks + 2 * t;
            unsigned a[4];  // A = g1^T: ldmatrix.trans of g1s rows, as for dW2
            bpxe_ldsm4(a, g1s + (16 * ks + 8 * (lane / 16) + lane % 8) * BPXE_G1_S
                + 8 * ((lane / 8) % 2), 1);
            int pix[4];
            for (int j = 0; j < 4; j++) {
                int r = r0 + (j & 1) + (j >> 1) * 8;
#ifdef BPXE_SPARSE
                r = rows1[r < n1 ? r : 0];  // padded rows: g1 is 0 there
#else
                r = r < BPXE_R1 ? r : BPXE_R1 - 1;  // padded rows: g1 is 0 there
#endif
                int bl = r / BPXE_C1_SPATIAL, p = r - bl * BPXE_C1_SPATIAL;
                pix[j] = bl * FR + ((p / BPXE_C1_OW) * BPXE_C1_S + warp) * BPXE_IN_W
                    + (p % BPXE_C1_OW) * BPXE_C1_S + g;
            }
            bpxe_mma(d1, a[0], a[1], a[2], a[3], bpxe_pk(fr[pix[0]], fr[pix[1]]),
                bpxe_pk(fr[pix[2]], fr[pix[3]]));
        }
        __syncwarp();
#endif
        BPXE_MARK(3);
    }
    float* out = part + (long)blockIdx.x * BPXE_WPART;
    for (int h = 0; h < 2; h++) {
        int oc = g + 8 * h, n = 8 * warp + 2 * t;
        out[oc * 64 + n] = d1[2 * h];
        out[oc * 64 + n + 1] = d1[2 * h + 1];
        for (int m = 0; m < 2; m++) {
            for (int i = 0; i < 4; i++) {
                int n2 = 32 * warp + 8 * i + 2 * t;
                float* o2 = out + BPXE_C1_OC * 64 + (16 * m + oc) * 256 + n2;
                o2[0] = d2[m][i][2 * h];
                o2[1] = d2[m][i][2 * h + 1];
            }
        }
    }
}

__global__ void bpxe_wgrad_reduce(const float* __restrict__ part, int blocks,
        precision_t* __restrict__ dw1, precision_t* __restrict__ dw2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= BPXE_WPART) {
        return;
    }
    float sum = 0.0f;
    for (int c = 0; c < blocks; c++) {
        sum += part[(long)c * BPXE_WPART + i];
    }
    if (i < BPXE_C1_OC * 64) {
        dw1[i] = from_float(sum);
    } else {
        dw2[i - BPXE_C1_OC * 64] = from_float(sum);
    }
}
#endif
#endif

__global__ void bpxe_relu(precision_t* __restrict__ x, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = from_float(fmaxf(0.0f, to_float(x[idx])));
    }
}

// grad *= (out > 0), out is the post-ReLU activation.
__global__ void bpxe_relu_backward(precision_t* __restrict__ grad,
        const precision_t* __restrict__ out, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && to_float(out[idx]) <= 0.0f) {
        grad[idx] = from_float(0.0f);
    }
}

static inline int bpxe_grid(long n) {
    return (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

struct BpxEncoderWeights {
    Prec conv1_w, conv2_w, proj_w;
    int obs_size, hidden, conv_blocks, bwd_blocks;
};

// mm1: conv1 pre-activation rows (B*S1, 16). mm2: conv2 post-ReLU rows
// (B*S2, 32) == flat (B, FLAT). g1/g2: their gradients in the same layout.
struct BpxEncoderActivations {
    Prec in;  // forward input, kept for the backward im2col (as encoder_forward's saved_input)
    Prec col1, mm1, g1;
    Prec col2, mm2, g2;
    Prec out;
    Prec conv1_wgrad, conv2_wgrad, proj_wgrad;
    Float wpart;  // fused backward: per-block fp32 weight-gradient partials
};

static Prec bpx_encoder_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    int B = input.shape[0];

#if !defined(BPXE_PATCH) && !defined(BPXE_IM2COL)
    a->in = input;
    int blocks = (B + BPXE_WARPS - 1) / BPXE_WARPS;
    bpxe_conv_fwd<<<blocks < ew->conv_blocks ? blocks : ew->conv_blocks, BPXE_WARPS * 32, 0,
        stream>>>(input.data, ew->conv1_w.data, ew->conv2_w.data, a->mm1.data, a->mm2.data, B);
    Prec flat = {.data = a->mm2.data, .shape = {B, BPXE_FLAT}};
#else
    bpxe_im2col1<<<B, BLOCK_SIZE, 0, stream>>>(input.data, a->col1.data);
    Prec c1_col = {.data = a->col1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    Prec c1_mm = {.data = a->mm1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    puf_mm(&c1_col, &ew->conv1_w, &c1_mm, stream);

#ifdef BPXE_PATCH
    long n1 = (long)B * BPXE_FLAT;
    bpxe_relu<<<bpxe_grid(n1), BLOCK_SIZE, 0, stream>>>(a->mm1.data, n1);
    Prec flat = {.data = a->mm1.data, .shape = {B, BPXE_FLAT}};
#else
    bpxe_im2col2<<<B, BLOCK_SIZE, 0, stream>>>(a->mm1.data, a->col2.data);
    Prec c2_col = {.data = a->col2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    Prec c2_mm = {.data = a->mm2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    puf_mm(&c2_col, &ew->conv2_w, &c2_mm, stream);
    long n2 = (long)B * BPXE_FLAT;
    bpxe_relu<<<bpxe_grid(n2), BLOCK_SIZE, 0, stream>>>(a->mm2.data, n2);
    Prec flat = {.data = a->mm2.data, .shape = {B, BPXE_FLAT}};
#endif
#endif

    Prec out = {.data = a->out.data, .shape = {B, ew->hidden}};
    puf_mm(&flat, &ew->proj_w, &out, stream);
    bpxe_relu<<<bpxe_grid((long)B * ew->hidden), BLOCK_SIZE, 0, stream>>>(
        a->out.data, (long)B * ew->hidden);
    return out;
}

static void bpx_encoder_backward(void* w, void* activations, Prec grad,
        cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    int B = grad.shape[0];
    int H = ew->hidden;

    bpxe_relu_backward<<<bpxe_grid((long)B * H), BLOCK_SIZE, 0, stream>>>(
        grad.data, a->out.data, (long)B * H);
#ifdef BPXE_PATCH
    // mm1 holds the post-ReLU embedding == flat (B, FLAT); g1 its gradient.
    Prec flat = {.data = a->mm1.data, .shape = {B, BPXE_FLAT}};
    puf_mm_tn(&grad, &flat, &a->proj_wgrad, stream);
    Prec g_flat = {.data = a->g1.data, .shape = {B, BPXE_FLAT}};
    puf_mm_nn(&grad, &ew->proj_w, &g_flat, stream);
    long n1 = (long)B * BPXE_FLAT;
    bpxe_relu_backward<<<bpxe_grid(n1), BLOCK_SIZE, 0, stream>>>(
        a->g1.data, a->mm1.data, n1);
#else
    Prec flat = {.data = a->mm2.data, .shape = {B, BPXE_FLAT}};
    puf_mm_tn(&grad, &flat, &a->proj_wgrad, stream);
    Prec g_flat = {.data = a->g2.data, .shape = {B, BPXE_FLAT}};
    puf_mm_nn(&grad, &ew->proj_w, &g_flat, stream);
    long n2 = (long)B * BPXE_FLAT;
    bpxe_relu_backward<<<bpxe_grid(n2), BLOCK_SIZE, 0, stream>>>(
        a->g2.data, a->mm2.data, n2);

#ifndef BPXE_IM2COL
    long tiles = (B + BPXE_BT - 1) / BPXE_BT;
    int blocks = tiles < ew->bwd_blocks ? (int)tiles : ew->bwd_blocks;
    bpxe_conv_bwd<<<blocks, 256, BPXE_BWD_SMEM_USED, stream>>>(a->in.data, a->mm1.data, a->g2.data,
        ew->conv2_w.data, a->wpart.data, B);
    bpxe_wgrad_reduce<<<bpxe_grid(BPXE_WPART), BLOCK_SIZE, 0, stream>>>(a->wpart.data, blocks,
        a->conv1_wgrad.data, a->conv2_wgrad.data);
#else
    // g2 is already in GEMM row layout (B*S2, OC2).
    Prec g2 = {.data = a->g2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    Prec col2 = {.data = a->col2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    puf_mm_tn(&g2, &col2, &a->conv2_wgrad, stream);
    // col2 is consumed; reuse it for grad wrt col2.
    puf_mm_nn(&g2, &ew->conv2_w, &col2, stream);
    bpxe_col2im2<<<B, BLOCK_SIZE, 0, stream>>>(a->col2.data, a->mm1.data, a->g1.data);
#endif
#endif
#if defined(BPXE_PATCH) || defined(BPXE_IM2COL)
    Prec g1 = {.data = a->g1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    Prec col1 = {.data = a->col1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    puf_mm_tn(&g1, &col1, &a->conv1_wgrad, stream);
#endif
}

static void bpx_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    Prec c1 = {.data = ew->conv1_w.data, .shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    Prec pj = {.data = ew->proj_w.data, .shape = {ew->hidden, BPXE_FLAT}};
    puf_kaiming_init(&c1, sqrtf(2.0f), (*seed)++, stream);
#ifndef BPXE_PATCH
    Prec c2 = {.data = ew->conv2_w.data, .shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    puf_kaiming_init(&c2, sqrtf(2.0f), (*seed)++, stream);
#endif
    puf_kaiming_init(&pj, sqrtf(2.0f), (*seed)++, stream);
#ifdef BPXE_C1_DCT
    // After the random inits, so conv2 and proj get the same seeds as without it.
    static_assert(BPXE_C1_OC == 16 && BPXE_C1_COL_W == 64, "DCT conv1 is 16 x (8x8)");
    const int zz[8][2] = {{0, 0}, {0, 1}, {1, 0}, {2, 0}, {1, 1}, {0, 2}, {0, 3}, {1, 2}};
    const float scale = sqrtf(2.0f) / 8.0f * 8.0f / sqrtf(3.0f);  // Kaiming-uniform filter norm
    float h[16 * 64];
    for (int k = 0; k < 8; k++) {
        int u = zz[k][0], v = zz[k][1];
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++) {
                float cu = u ? sqrtf(2.0f / 8.0f) : sqrtf(1.0f / 8.0f);
                float cv = v ? sqrtf(2.0f / 8.0f) : sqrtf(1.0f / 8.0f);
                float b = cu * cv * cosf((2 * y + 1) * u * 3.14159265f / 16.0f)
                    * cosf((2 * x + 1) * v * 3.14159265f / 16.0f) * scale;
                h[(2 * k) * 64 + y * 8 + x] = b;
                h[(2 * k + 1) * 64 + y * 8 + x] = -b;
            }
    }
    float* buf;
    cudaMalloc(&buf, sizeof(h));
    cudaMemcpyAsync(buf, h, sizeof(h), cudaMemcpyHostToDevice, stream);
    cast<<<grid_size(16 * 64), BLOCK_SIZE, 0, stream>>>(ew->conv1_w.data, buf, 16 * 64);
    cudaStreamSynchronize(stream);
    cudaFree(buf);
#endif
}

// Param and grad registration order must match (conv1, conv2, proj).
static void bpx_encoder_reg_params(void* w, Allocator* alloc) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    ew->conv1_w = {.shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    ew->proj_w = {.shape = {ew->hidden, BPXE_FLAT}};
    alloc_register(alloc, &ew->conv1_w);
#ifndef BPXE_PATCH
    ew->conv2_w = {.shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    alloc_register(alloc, &ew->conv2_w);
#endif
    alloc_register(alloc, &ew->proj_w);
}

static void bpx_encoder_reg_train(void* w, void* activations, Allocator* acts,
        Allocator* grads, int B_TT) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    a->mm1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    a->out = {.shape = {B_TT, ew->hidden}};
    a->conv1_wgrad = {.shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    a->proj_wgrad = {.shape = {ew->hidden, BPXE_FLAT}};
    alloc_register(acts, &a->mm1);
#if defined(BPXE_PATCH) || defined(BPXE_IM2COL)
    a->col1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    a->g1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    alloc_register(acts, &a->col1);
    alloc_register(acts, &a->g1);
#endif
#ifndef BPXE_PATCH
    a->mm2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->g2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->conv2_wgrad = {.shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
#ifdef BPXE_IM2COL
    a->col2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    alloc_register(acts, &a->col2);
#else
    a->wpart = {.shape = {ew->bwd_blocks, BPXE_WPART}};
    alloc_register(acts, &a->wpart);
#endif
    alloc_register(acts, &a->mm2);
    alloc_register(acts, &a->g2);
#endif
    alloc_register(acts, &a->out);
    alloc_register(grads, &a->conv1_wgrad);
#ifndef BPXE_PATCH
    alloc_register(grads, &a->conv2_wgrad);
#endif
    alloc_register(grads, &a->proj_wgrad);
}

static void bpx_encoder_reg_rollout(void* w, void* activations, Allocator* alloc,
        int B) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    a->out = {.shape = {B, ew->hidden}};
#if defined(BPXE_PATCH) || defined(BPXE_IM2COL)
    a->col1 = {.shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    a->mm1 = {.shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    alloc_register(alloc, &a->col1);
    alloc_register(alloc, &a->mm1);
#endif
#ifndef BPXE_PATCH
#ifdef BPXE_IM2COL
    a->col2 = {.shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    alloc_register(alloc, &a->col2);
#endif
    // Fused forward in rollout: mm1 stays unregistered (NULL), only flat is stored.
    a->mm2 = {.shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    alloc_register(alloc, &a->mm2);
#endif
    alloc_register(alloc, &a->out);
}

static void* bpx_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    BpxEncoderWeights* ew = (BpxEncoderWeights*)calloc(1, sizeof(BpxEncoderWeights));
    ew->obs_size = e->in_dim;
    ew->hidden = e->out_dim;
    assert(ew->obs_size == BPX_W * BPX_H);
    int dev, sms;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    // Fused kernels: one resident wave (warps/blocks loop over samples/tiles).
    // The backward grid is fixed per device, so its reduction order is too.
    int per_sm = 1;
#if !defined(BPXE_PATCH) && !defined(BPXE_IM2COL)
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, bpxe_conv_fwd, BPXE_WARPS * 32, 0);
    ew->conv_blocks = per_sm * sms;
    cudaFuncSetAttribute(bpxe_conv_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize,
        BPXE_BWD_SMEM_USED);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, bpxe_conv_bwd, 256, BPXE_BWD_SMEM_USED);
    ew->bwd_blocks = per_sm * sms;
#endif
    return ew;
}

static void create_breakout_pixels_encoder(Encoder* enc) {
    *enc = Encoder{
        .forward = bpx_encoder_forward,
        .backward = bpx_encoder_backward,
        .init_weights = bpx_encoder_init_weights,
        .reg_params = bpx_encoder_reg_params,
        .reg_train = bpx_encoder_reg_train,
        .reg_rollout = bpx_encoder_reg_rollout,
        .create_weights = bpx_encoder_create_weights,
        .in_dim = enc->in_dim, .out_dim = enc->out_dim,
        .activation_size = sizeof(BpxEncoderActivations),
    };
}
