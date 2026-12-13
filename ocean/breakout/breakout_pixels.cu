// Pixel encoder for -DBREAKOUT_PIXELS (research/render_less baseline).
// Nature-CNN-style stem, kept small: conv 8x8/4 -> ReLU -> conv 4x4/2 -> ReLU ->
// linear -> ReLU, feeding the stock MinGRU core. im2col + cuBLAS GEMMs, same
// pattern as ocean/nmmo3/nmmo3.cu. No biases (matches the other Ocean nets).
// Input: (B, BPX_H*BPX_W) frame, uint8 widened to precision_t by the trainer
// (values 0..255); scaled by 1/255 inside the first im2col.
// conv1 reads a virtual BPXE_IN_H x BPXE_IN_W input: the frame, zero-padded at
// the bottom and right so both strided convs cover every pixel. Without it the
// valid convs saw only rows 0..51, cols 0..91 of 55x96 and missed the paddle.
#ifndef BPX_W
#error "breakout_pixels.cu needs the CPU env built with -DBREAKOUT_PIXELS (not --cu)"
#endif

#define BPXE_C1_IC 1
#define BPXE_C1_OC 16
#define BPXE_C1_K 8
#define BPXE_C1_S 4
#define BPXE_IN_H 60
#define BPXE_IN_W 100
#define BPXE_C1_OH ((BPXE_IN_H - BPXE_C1_K) / BPXE_C1_S + 1)
#define BPXE_C1_OW ((BPXE_IN_W - BPXE_C1_K) / BPXE_C1_S + 1)
#define BPXE_C1_SPATIAL (BPXE_C1_OH * BPXE_C1_OW)
#define BPXE_C1_COL_W (BPXE_C1_IC * BPXE_C1_K * BPXE_C1_K)

#define BPXE_C2_IC BPXE_C1_OC
#define BPXE_C2_OC 32
#define BPXE_C2_K 4
#define BPXE_C2_S 2
#define BPXE_C2_OH ((BPXE_C1_OH - BPXE_C2_K) / BPXE_C2_S + 1)
#define BPXE_C2_OW ((BPXE_C1_OW - BPXE_C2_K) / BPXE_C2_S + 1)
#define BPXE_C2_SPATIAL (BPXE_C2_OH * BPXE_C2_OW)
#define BPXE_C2_COL_W (BPXE_C2_IC * BPXE_C2_K * BPXE_C2_K)
#define BPXE_FLAT (BPXE_C2_OC * BPXE_C2_SPATIAL)

static_assert(BPXE_C1_OH > 0 && BPXE_C1_OW > 0, "frame too small for conv1");
static_assert(BPXE_C2_OH > 0 && BPXE_C2_OW > 0, "frame too small for conv2");
// Full coverage: padded input >= frame, each conv's windows tile its input to
// the last row/col, and the last conv1 window still starts inside the frame.
static_assert(BPXE_IN_H >= BPX_H && BPXE_IN_W >= BPX_W, "padding must not crop");
static_assert((BPXE_IN_H - BPXE_C1_K) % BPXE_C1_S == 0
    && (BPXE_IN_W - BPXE_C1_K) % BPXE_C1_S == 0, "conv1 must reach the last row/col");
static_assert((BPXE_C1_OH - BPXE_C2_K) % BPXE_C2_S == 0
    && (BPXE_C1_OW - BPXE_C2_K) % BPXE_C2_S == 0, "conv2 must reach the last row/col");
static_assert(BPXE_IN_H - BPXE_C1_K < BPX_H && BPXE_IN_W - BPXE_C1_K < BPX_W,
    "a conv1 window lies entirely in padding");

// col[(b*OH*OW + oh*OW + ow), (ic*K*K + kh*K + kw)] = scale * in[b, ic, ih, iw],
// 0 where (ih, iw) falls outside the H x W input (bottom/right zero padding).
__global__ void bpxe_im2col(const precision_t* __restrict__ in,
        precision_t* __restrict__ col, int B, int IC, int H, int W,
        int K, int S, int OH, int OW, float scale) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int col_w = IC * K * K;
    long total = (long)B * OH * OW * col_w;
    if (idx >= total) {
        return;
    }
    int c = idx % col_w;
    long row = idx / col_w;
    int ow = row % OW;
    int oh = (row / OW) % OH;
    long b = row / ((long)OH * OW);
    int ic = c / (K * K);
    int kh = (c / K) % K;
    int kw = c % K;
    int ih = oh * S + kh;
    int iw = ow * S + kw;
    float v = (ih < H && iw < W) ? to_float(in[((b * IC + ic) * H + ih) * W + iw]) : 0.0f;
    col[idx] = from_float(v * scale);
}

// Gather inverse of bpxe_im2col (no atomics): grad_in[b, ic, ih, iw] =
// sum over (kh, kw) with ih = oh*S + kh, iw = ow*S + kw in range.
__global__ void bpxe_col2im(const precision_t* __restrict__ col,
        precision_t* __restrict__ grad_in, int B, int IC, int H, int W,
        int K, int S, int OH, int OW) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)B * IC * H * W;
    if (idx >= total) {
        return;
    }
    int iw = idx % W;
    int ih = (idx / W) % H;
    int ic = (idx / ((long)W * H)) % IC;
    long b = idx / ((long)W * H * IC);
    int col_w = IC * K * K;
    float sum = 0.0f;
    for (int kh = 0; kh < K; kh++) {
        int t = ih - kh;
        if (t < 0 || t % S != 0) continue;
        int oh = t / S;
        if (oh >= OH) continue;
        for (int kw = 0; kw < K; kw++) {
            int u = iw - kw;
            if (u < 0 || u % S != 0) continue;
            int ow = u / S;
            if (ow >= OW) continue;
            long row = (b * OH + oh) * OW + ow;
            sum += to_float(col[row * col_w + ic * K * K + kh * K + kw]);
        }
    }
    grad_in[idx] = from_float(sum);
}

// GEMM rows (b, s) x OC -> NCHW, optional ReLU.
__global__ void bpxe_rows_to_nchw(const precision_t* __restrict__ src,
        precision_t* __restrict__ dst, int B, int OC, int spatial, int relu) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * OC * spatial) {
        return;
    }
    long b = idx / ((long)OC * spatial);
    int oc = (idx / spatial) % OC;
    int s = idx % spatial;
    float v = to_float(src[(b * spatial + s) * OC + oc]);
    if (relu) {
        v = fmaxf(0.0f, v);
    }
    dst[idx] = from_float(v);
}

__global__ void bpxe_nchw_to_rows(const precision_t* __restrict__ src,
        precision_t* __restrict__ dst, int B, int OC, int spatial) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * OC * spatial) {
        return;
    }
    long b = idx / ((long)OC * spatial);
    int oc = (idx / spatial) % OC;
    int s = idx % spatial;
    dst[(b * spatial + s) * OC + oc] = src[idx];
}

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
    int obs_size, hidden;
};

struct BpxEncoderActivations {
    Prec col1, mm1, conv1_out, conv1_grad;
    Prec col2, mm2, conv2_out, conv2_grad;
    Prec out;
    Prec conv1_wgrad, conv2_wgrad, proj_wgrad;
};

static Prec bpx_encoder_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    int B = input.shape[0];

    long n1 = (long)B * BPXE_C1_SPATIAL * BPXE_C1_COL_W;
    bpxe_im2col<<<bpxe_grid(n1), BLOCK_SIZE, 0, stream>>>(input.data, a->col1.data,
        B, BPXE_C1_IC, BPX_H, BPX_W, BPXE_C1_K, BPXE_C1_S, BPXE_C1_OH, BPXE_C1_OW,
        1.0f / 255.0f);
    Prec c1_col = {.data = a->col1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    Prec c1_mm = {.data = a->mm1.data, .shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    puf_mm(&c1_col, &ew->conv1_w, &c1_mm, stream);
    long o1 = (long)B * BPXE_C1_OC * BPXE_C1_SPATIAL;
    bpxe_rows_to_nchw<<<bpxe_grid(o1), BLOCK_SIZE, 0, stream>>>(a->mm1.data,
        a->conv1_out.data, B, BPXE_C1_OC, BPXE_C1_SPATIAL, 1);

    long n2 = (long)B * BPXE_C2_SPATIAL * BPXE_C2_COL_W;
    bpxe_im2col<<<bpxe_grid(n2), BLOCK_SIZE, 0, stream>>>(a->conv1_out.data,
        a->col2.data, B, BPXE_C2_IC, BPXE_C1_OH, BPXE_C1_OW, BPXE_C2_K, BPXE_C2_S,
        BPXE_C2_OH, BPXE_C2_OW, 1.0f);
    Prec c2_col = {.data = a->col2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    Prec c2_mm = {.data = a->mm2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    puf_mm(&c2_col, &ew->conv2_w, &c2_mm, stream);
    long o2 = (long)B * BPXE_FLAT;
    bpxe_rows_to_nchw<<<bpxe_grid(o2), BLOCK_SIZE, 0, stream>>>(a->mm2.data,
        a->conv2_out.data, B, BPXE_C2_OC, BPXE_C2_SPATIAL, 1);

    Prec flat = {.data = a->conv2_out.data, .shape = {B, BPXE_FLAT}};
    Prec out = {.data = a->out.data, .shape = {B, ew->hidden}};
    puf_mm(&flat, &ew->proj_w, &out, stream);
    bpxe_relu<<<bpxe_grid((long)B * ew->hidden), BLOCK_SIZE, 0, stream>>>(
        a->out.data, (long)B * ew->hidden);
    return out;
}

// dW = rows(grad)^T @ col; col still holds the forward im2col.
static void bpxe_conv_wgrad(precision_t* grad_nchw, precision_t* wgrad,
        precision_t* col, precision_t* mm, int B, int OC, int spatial, int col_w,
        cudaStream_t stream) {
    bpxe_nchw_to_rows<<<bpxe_grid((long)B * OC * spatial), BLOCK_SIZE, 0, stream>>>(
        grad_nchw, mm, B, OC, spatial);
    Prec mm_t = {.data = mm, .shape = {B * spatial, OC}};
    Prec col_t = {.data = col, .shape = {B * spatial, col_w}};
    Prec wg_t = {.data = wgrad, .shape = {OC, col_w}};
    puf_mm_tn(&mm_t, &col_t, &wg_t, stream);
}

static void bpx_encoder_backward(void* w, void* activations, Prec grad,
        cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    int B = grad.shape[0];
    int H = ew->hidden;

    bpxe_relu_backward<<<bpxe_grid((long)B * H), BLOCK_SIZE, 0, stream>>>(
        grad.data, a->out.data, (long)B * H);
    Prec flat = {.data = a->conv2_out.data, .shape = {B, BPXE_FLAT}};
    puf_mm_tn(&grad, &flat, &a->proj_wgrad, stream);
    Prec g_flat = {.data = a->conv2_grad.data, .shape = {B, BPXE_FLAT}};
    puf_mm_nn(&grad, &ew->proj_w, &g_flat, stream);
    bpxe_relu_backward<<<bpxe_grid((long)B * BPXE_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->conv2_grad.data, a->conv2_out.data, (long)B * BPXE_FLAT);

    bpxe_conv_wgrad(a->conv2_grad.data, a->conv2_wgrad.data, a->col2.data,
        a->mm2.data, B, BPXE_C2_OC, BPXE_C2_SPATIAL, BPXE_C2_COL_W, stream);
    // mm2 now holds rows(grad conv2); reuse col2 for grad wrt col2.
    Prec mm2 = {.data = a->mm2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    Prec col2 = {.data = a->col2.data, .shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    puf_mm_nn(&mm2, &ew->conv2_w, &col2, stream);
    long i1 = (long)B * BPXE_C1_OC * BPXE_C1_SPATIAL;
    bpxe_col2im<<<bpxe_grid(i1), BLOCK_SIZE, 0, stream>>>(a->col2.data,
        a->conv1_grad.data, B, BPXE_C2_IC, BPXE_C1_OH, BPXE_C1_OW, BPXE_C2_K,
        BPXE_C2_S, BPXE_C2_OH, BPXE_C2_OW);
    bpxe_relu_backward<<<bpxe_grid(i1), BLOCK_SIZE, 0, stream>>>(
        a->conv1_grad.data, a->conv1_out.data, i1);
    bpxe_conv_wgrad(a->conv1_grad.data, a->conv1_wgrad.data, a->col1.data,
        a->mm1.data, B, BPXE_C1_OC, BPXE_C1_SPATIAL, BPXE_C1_COL_W, stream);
}

static void bpx_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    Prec c1 = {.data = ew->conv1_w.data, .shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    Prec c2 = {.data = ew->conv2_w.data, .shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    Prec pj = {.data = ew->proj_w.data, .shape = {ew->hidden, BPXE_FLAT}};
    puf_kaiming_init(&c1, sqrtf(2.0f), (*seed)++, stream);
    puf_kaiming_init(&c2, sqrtf(2.0f), (*seed)++, stream);
    puf_kaiming_init(&pj, sqrtf(2.0f), (*seed)++, stream);
}

// Param and grad registration order must match (conv1, conv2, proj).
static void bpx_encoder_reg_params(void* w, Allocator* alloc) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    ew->conv1_w = {.shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    ew->conv2_w = {.shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    ew->proj_w = {.shape = {ew->hidden, BPXE_FLAT}};
    alloc_register(alloc, &ew->conv1_w);
    alloc_register(alloc, &ew->conv2_w);
    alloc_register(alloc, &ew->proj_w);
}

static void bpx_encoder_reg_train(void* w, void* activations, Allocator* acts,
        Allocator* grads, int B_TT) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    a->col1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    a->mm1 = {.shape = {B_TT * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    a->conv1_out = {.shape = {B_TT * BPXE_C1_OC * BPXE_C1_SPATIAL}};
    a->conv1_grad = {.shape = {B_TT * BPXE_C1_OC * BPXE_C1_SPATIAL}};
    a->col2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    a->mm2 = {.shape = {B_TT * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->conv2_out = {.shape = {B_TT * BPXE_FLAT}};
    a->conv2_grad = {.shape = {B_TT * BPXE_FLAT}};
    a->out = {.shape = {B_TT, ew->hidden}};
    a->conv1_wgrad = {.shape = {BPXE_C1_OC, BPXE_C1_COL_W}};
    a->conv2_wgrad = {.shape = {BPXE_C2_OC, BPXE_C2_COL_W}};
    a->proj_wgrad = {.shape = {ew->hidden, BPXE_FLAT}};
    alloc_register(acts, &a->col1); alloc_register(acts, &a->mm1);
    alloc_register(acts, &a->conv1_out); alloc_register(acts, &a->conv1_grad);
    alloc_register(acts, &a->col2); alloc_register(acts, &a->mm2);
    alloc_register(acts, &a->conv2_out); alloc_register(acts, &a->conv2_grad);
    alloc_register(acts, &a->out);
    alloc_register(grads, &a->conv1_wgrad);
    alloc_register(grads, &a->conv2_wgrad);
    alloc_register(grads, &a->proj_wgrad);
}

static void bpx_encoder_reg_rollout(void* w, void* activations, Allocator* alloc,
        int B) {
    BpxEncoderWeights* ew = (BpxEncoderWeights*)w;
    BpxEncoderActivations* a = (BpxEncoderActivations*)activations;
    a->col1 = {.shape = {B * BPXE_C1_SPATIAL, BPXE_C1_COL_W}};
    a->mm1 = {.shape = {B * BPXE_C1_SPATIAL, BPXE_C1_OC}};
    a->conv1_out = {.shape = {B * BPXE_C1_OC * BPXE_C1_SPATIAL}};
    a->col2 = {.shape = {B * BPXE_C2_SPATIAL, BPXE_C2_COL_W}};
    a->mm2 = {.shape = {B * BPXE_C2_SPATIAL, BPXE_C2_OC}};
    a->conv2_out = {.shape = {B * BPXE_FLAT}};
    a->out = {.shape = {B, ew->hidden}};
    alloc_register(alloc, &a->col1); alloc_register(alloc, &a->mm1);
    alloc_register(alloc, &a->conv1_out);
    alloc_register(alloc, &a->col2); alloc_register(alloc, &a->mm2);
    alloc_register(alloc, &a->conv2_out);
    alloc_register(alloc, &a->out);
}

static void* bpx_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    BpxEncoderWeights* ew = (BpxEncoderWeights*)calloc(1, sizeof(BpxEncoderWeights));
    ew->obs_size = e->in_dim;
    ew->hidden = e->out_dim;
    assert(ew->obs_size == BPX_W * BPX_H);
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
