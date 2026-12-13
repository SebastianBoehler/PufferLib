// Pixel encoder for -DBREAKOUT_PIXELS (research/render_less baseline).
// Nature-CNN-style stem, kept small: conv 8x8/4 -> ReLU -> conv 4x4/2 -> ReLU ->
// linear -> ReLU, feeding the stock MinGRU core. im2col + cuBLAS GEMMs.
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
        tile[r * BPXE_TILE_W + (i - r * BPX_W)] = to_float(src[i]) * (1.0f / 255.0f);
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
#define BPXE_WARP_BYTES (2 * (BPXE_IN_H * BPXE_IN_W + BPXE_C1_SPATIAL * BPXE_ACT_S))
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

__global__ void __launch_bounds__(BPXE_WARPS * 32) bpxe_conv_fwd(
        const precision_t* __restrict__ in, const precision_t* __restrict__ w1,
        const precision_t* __restrict__ w2, precision_t* __restrict__ mm1,
        precision_t* __restrict__ flat, int B) {
    __shared__ unsigned w2s[BPXE_C2_OC * BPXE_W2_S];
    __shared__ __align__(16) __nv_bfloat16 frames[BPXE_WARPS][BPXE_IN_H * BPXE_IN_W];
    __shared__ __align__(16) __nv_bfloat16 acts[BPXE_WARPS][BPXE_C1_SPATIAL * BPXE_ACT_S];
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
        const precision_t* src = in + b * BPXE_FRAME;
        for (int i = lane; i < BPXE_IN_H * BPXE_IN_W; i += 32) {
            int r = i / BPXE_IN_W, c = i - r * BPXE_IN_W;
            float v = r < BPX_H && c < BPX_W ? to_float(src[r * BPX_W + c]) * (1.0f / 255.0f) : 0.0f;
            fr[i] = __float2bfloat16(v);
        }
        __syncwarp();
        for (int mt = 0; mt < BPXE_MT1; mt++) {
            int p0 = mt * 16 + g, p1 = p0 + 8;
            int q0 = p0 < BPXE_C1_SPATIAL ? p0 : BPXE_C1_SPATIAL - 1;
            int q1 = p1 < BPXE_C1_SPATIAL ? p1 : BPXE_C1_SPATIAL - 1;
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
    int obs_size, hidden, conv_blocks;
};

// mm1: conv1 pre-activation rows (B*S1, 16). mm2: conv2 post-ReLU rows
// (B*S2, 32) == flat (B, FLAT). g1/g2: their gradients in the same layout.
struct BpxEncoderActivations {
    Prec in;  // forward input, kept for the backward im2col (as encoder_forward's saved_input)
    Prec col1, mm1, g1;
    Prec col2, mm2, g2;
    Prec out;
    Prec conv1_wgrad, conv2_wgrad, proj_wgrad;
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
    // The fused forward kept no im2col buffers: build them for the weight grads.
    bpxe_im2col1<<<B, BLOCK_SIZE, 0, stream>>>(a->in.data, a->col1.data);
    bpxe_im2col2<<<B, BLOCK_SIZE, 0, stream>>>(a->mm1.data, a->col2.data);
#endif
    // g2 is already in GEMM row layout (B*S2, OC2).
    Prec g2 = {.data = a->g2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    Prec col2 = {.data = a->col2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    puf_mm_tn(&g2, &col2, &a->conv2_wgrad, stream);
    // col2 is consumed; reuse it for grad wrt col2.
    puf_mm_nn(&g2, &ew->conv2_w, &col2, stream);
    bpxe_col2im2<<<B, BLOCK_SIZE, 0, stream>>>(a->col2.data, a->mm1.data, a->g1.data);
#endif

    Prec g1 = {.data = a->g1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    Prec col1 = {.data = a->col1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    puf_mm_tn(&g1, &col1, &a->conv1_wgrad, stream);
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
    a->col1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    a->mm1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    a->g1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    a->out = {.shape = {B_TT, ew->hidden}};
    a->conv1_wgrad = {.shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    a->proj_wgrad = {.shape = {ew->hidden, BPXE_FLAT}};
    alloc_register(acts, &a->col1);
    alloc_register(acts, &a->mm1);
    alloc_register(acts, &a->g1);
#ifndef BPXE_PATCH
    a->col2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    a->mm2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->g2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->conv2_wgrad = {.shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    alloc_register(acts, &a->col2);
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
    ew->conv_blocks = 8 * sms;  // fused forward: grid cap, warps loop over samples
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
