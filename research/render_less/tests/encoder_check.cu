// Breakout/Pong pixel encoder: correctness vs a double-precision CPU reference, pixel
// coverage, and a forward / forward+backward benchmark at trainer batch sizes.
//
// Built by scripts/baseline_job.sh (same nvcc flags as the trainer, minus
// -DPUFFERLIB_BUILD_MAIN and -DPUFFER_BREAKOUT so this file picks the encoder):
// Usage: encoder_check check            (B = 16 and 17; exit 1 on failure)
//        encoder_check bench B_ROLL B_TRAIN [iters]
#include "../../../src/pufferl.cu"
#include "../../../ocean/breakout/breakout_pixels.cu"

#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(2); } } while (0)

static const int HID = 32;  // config/breakout.ini hidden_size
static const int OH1 = BPXE_C1_OH, OW1 = BPXE_C1_OW, OC1 = BPXE_C1_OC;
#ifndef BPXE_PATCH
static const int OH2 = BPXE_C2_OH, OW2 = BPXE_C2_OW, OC2 = BPXE_C2_OC;
#endif

// Weight layouts: conv2 cols (kh, kw, ic), proj input (oh, ow, oc).
#ifndef BPXE_PATCH
static inline int c2col(int kh, int kw, int ic) { return (kh * 4 + kw) * OC1 + ic; }
static inline int flatidx(int oh, int ow, int oc) { return (oh * OW2 + ow) * OC2 + oc; }
#endif

struct Enc {
    Encoder e;
    BpxEncoderWeights* w;
    BpxEncoderActivations* a;
    Allocator pa = {}, aa = {}, ga = {};
};

static void enc_create(Enc* E, int B, uint64_t seed) {
    E->e = {};
    E->e.in_dim = BPX_W * BPX_H;
    E->e.out_dim = HID;
    create_breakout_pixels_encoder(&E->e);
    E->w = (BpxEncoderWeights*)E->e.create_weights(&E->e);
    E->e.reg_params(E->w, &E->pa);
    alloc_create(&E->pa);
    E->e.init_weights(E->w, &seed, 0);
    E->a = (BpxEncoderActivations*)calloc(1, E->e.activation_size);
    E->e.reg_train(E->w, E->a, &E->aa, &E->ga, B);
    alloc_create(&E->aa);
    alloc_create(&E->ga);
    CK(cudaDeviceSynchronize());
}

static void enc_destroy(Enc* E) {
    cudaFree(E->pa.mem); cudaFree(E->aa.mem); cudaFree(E->ga.mem);
    free(E->pa.regs); free(E->aa.regs); free(E->ga.regs);
    free(E->w); free(E->a);
}

static std::vector<double> d2h(const precision_t* p, long n) {
    std::vector<precision_t> t(n);
    CK(cudaMemcpy(t.data(), p, n * sizeof(precision_t), cudaMemcpyDeviceToHost));
    std::vector<double> r(n);
    for (long i = 0; i < n; i++) r[i] = (double)to_float(t[i]);
    return r;
}

static void h2d(precision_t* p, const std::vector<float>& v) {
    std::vector<precision_t> t(v.size());
    for (size_t i = 0; i < v.size(); i++) t[i] = from_float(v[i]);
    CK(cudaMemcpy(p, t.data(), t.size() * sizeof(precision_t), cudaMemcpyHostToDevice));
}

static uint64_t bpxt_rng = 0x9E3779B97F4A7C15ull;
static inline uint32_t rnd() {
    bpxt_rng ^= bpxt_rng << 13; bpxt_rng ^= bpxt_rng >> 7; bpxt_rng ^= bpxt_rng << 17;
    return (uint32_t)(bpxt_rng >> 11);
}
static inline float urand() { return (rnd() & 0xFFFFFF) / 16777216.0f; }

static double relerr(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        num = fmax(num, fabs(got[i] - ref[i]));
        den = fmax(den, fabs(ref[i]));
    }
    return den > 0 ? num / den : num;
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return (aa > 0 && bb > 0) ? ab / sqrt(aa * bb) : (aa == bb ? 1.0 : 0.0);
}

// Background of the frame as the encoder subtracts it (BPXE_BG_SUB), 0 when the
// renderer already subtracted it (RENDER_BG_SUB), else a flat 19.
#if defined(RENDER_BG_SUB) && !defined(ATARI_PONG_PIXELS)
// The renderer's table, to subtract from raw dumped frames in the bench.
#if defined(PONG_PIXELS)
#include "../../../ocean/pong/bpxe_bg_pong.h"
#else
#include "../../../ocean/breakout/bpxe_bg_breakout.h"
#endif
static const float render_bg_host[BPX_W * BPX_H] = {BPXE_BG_VALUES};
#endif
static float bg_at(int i) {
#if defined(BPXE_BG_SUB)
    return bpxe_bg_host[i];
#elif defined(RENDER_BG_SUB)
    (void)i;
    return 0.0f;
#else
    (void)i;
    return 19.0f;
#endif
}

// sparse_input: the background plus 1-4 random sprites (rectangles of one gray
// level) per frame, so most conv1 windows see exactly zero after subtraction,
// as in training (M1: 13-48% active). Otherwise random gray levels everywhere.
static void make_input(std::vector<float>& x, int B, int sparse_input) {
    const int F = BPX_W * BPX_H;
    if (!sparse_input) {
        for (auto& v : x) v = (float)(rnd() % 256);
        return;
    }
    for (int b = 0; b < B; b++) {
        float* f = &x[(long)b * F];
        for (int i = 0; i < F; i++) f[i] = bg_at(i);
        int ns = 1 + rnd() % 4;
        for (int k = 0; k < ns; k++) {
            int h = 1 + rnd() % 4, w = 1 + rnd() % 3;
            int r0 = rnd() % (BPX_H - h + 1), c0 = rnd() % (BPX_W - w + 1);
#ifdef RENDER_BG_SUB
            float v = (float)((int)(rnd() % 511) - 255);  // frame - background: either sign
#else
            float v = (float)(rnd() % 256);
#endif
            for (int r = r0; r < r0 + h; r++)
                for (int c = c0; c < c0 + w; c++) f[r * BPX_W + c] = v;
        }
    }
}

static int check(int B, int sparse_input) {
    Enc E;
    enc_create(&E, B, 1234);
    const int F = BPX_W * BPX_H;

    // Input: random gray levels (dense), or background + sprites (sparse).
    std::vector<float> x(B * F);
    make_input(x, B, sparse_input);
    precision_t* x_d;
    CK(cudaMalloc(&x_d, x.size() * sizeof(precision_t)));
    h2d(x_d, x);
    std::vector<double> xin = d2h(x_d, x.size());  // as the GPU sees it

    const int K1 = BPXE_C1_K, S1 = BPXE_C1_S, KK = K1 * K1;
    std::vector<double> W1 = d2h(E.w->conv1_w.data, OC1 * KK);
#ifndef BPXE_PATCH
    std::vector<double> W2 = d2h(E.w->conv2_w.data, OC2 * 256);
#endif
    std::vector<double> P = d2h(E.w->proj_w.data, (long)HID * BPXE_FLAT);

    Prec in = {.data = x_d, .shape = {B, F}};
    Prec out = E.e.forward(E.w, E.a, in, 0);
    CK(cudaDeviceSynchronize());
    std::vector<double> y = d2h(out.data, (long)B * HID);

    std::vector<float> g(B * HID);
    for (auto& v : g) v = urand() * 2.0f - 1.0f;
    precision_t* g_d;
    CK(cudaMalloc(&g_d, g.size() * sizeof(precision_t)));
    h2d(g_d, g);
    std::vector<double> gin = d2h(g_d, g.size());
    Prec gp = {.data = g_d, .shape = {B, HID}};
    E.e.backward(E.w, E.a, gp, 0);
    CK(cudaDeviceSynchronize());
    std::vector<double> dW1 = d2h(E.a->conv1_wgrad.data, OC1 * KK);
#ifndef BPXE_PATCH
    std::vector<double> dW2 = d2h(E.a->conv2_wgrad.data, OC2 * 256);
#endif
    std::vector<double> dP = d2h(E.a->proj_wgrad.data, (long)HID * BPXE_FLAT);
    // Determinism: a second forward + backward gives bit-identical gradients.
    E.e.forward(E.w, E.a, in, 0);
    E.e.backward(E.w, E.a, gp, 0);
    CK(cudaDeviceSynchronize());
    int nondet = d2h(E.a->conv1_wgrad.data, OC1 * KK) != dW1
#ifndef BPXE_PATCH
        || d2h(E.a->conv2_wgrad.data, OC2 * 256) != dW2
#endif
        || d2h(E.a->proj_wgrad.data, (long)HID * BPXE_FLAT) != dP;
    printf("check: repeat forward+backward %s\n", nondet ? "DIFFERS" : "bit-identical");

    // CPU reference in double precision on the same (rounded) inputs and
    // weights, rounding to precision_t wherever the GPU stores a value: the
    // scaled input (im2col), each GEMM output, and the col2im sum. Accumulation
    // inside each sum is exact here vs fp32 on the GPU. Applies to v1 and v2.
    auto rp = [](double v) { return (double)to_float(from_float((float)v)); };
    std::vector<double> a1(B * OH1 * OW1 * OC1), a2(B * BPXE_FLAT), yr(B * HID);
    auto X = [&](int b, int r, int c) {
        if (r >= BPX_H || c >= BPX_W) return 0.0;
#ifdef BPXE_BG_SUB
        return rp(((float)xin[(long)b * F + r * BPX_W + c] - bpxe_bg_host[r * BPX_W + c])
            * (1.0f / 255.0f));
#else
        return rp((float)xin[(long)b * F + r * BPX_W + c] * (1.0f / 255.0f));
#endif
    };
    {   // conv1 windows whose (subtracted) input is not all zero
        long act = 0;
        for (int b = 0; b < B; b++)
            for (int oh = 0; oh < OH1; oh++)
                for (int ow = 0; ow < OW1; ow++) {
                    int on = 0;
                    for (int kh = 0; kh < K1 && !on; kh++)
                        for (int kw = 0; kw < K1 && !on; kw++)
                            on = X(b, oh * S1 + kh, ow * S1 + kw) != 0.0;
                    act += on;
                }
        printf("check: %s input, %.1f%% of conv1 windows nonzero\n", sparse_input ? "sparse" : "dense",
            100.0 * act / ((double)B * OH1 * OW1));
    }
    auto A1 = [&](int b, int r, int c, int k) -> double& {
        return a1[((b * OH1 + r) * OW1 + c) * OC1 + k];
    };
    for (int b = 0; b < B; b++)
        for (int oh = 0; oh < OH1; oh++)
            for (int ow = 0; ow < OW1; ow++)
                for (int oc = 0; oc < OC1; oc++) {
                    double s = 0;
                    for (int kh = 0; kh < K1; kh++)
                        for (int kw = 0; kw < K1; kw++)
                            s += W1[oc * KK + kh * K1 + kw] * X(b, oh * S1 + kh, ow * S1 + kw);
                    A1(b, oh, ow, oc) = fmax(0.0, rp(s));
                }
#ifdef BPXE_PATCH
    a2 = a1;  // patch encoder: the post-ReLU embedding (oh, ow, oc) is the flat input
#else
    for (int b = 0; b < B; b++)
        for (int oh = 0; oh < OH2; oh++)
            for (int ow = 0; ow < OW2; ow++)
                for (int oc = 0; oc < OC2; oc++) {
                    double s = 0;
                    for (int kh = 0; kh < 4; kh++)
                        for (int kw = 0; kw < 4; kw++)
                            for (int ic = 0; ic < OC1; ic++)
                                s += W2[oc * 256 + c2col(kh, kw, ic)]
                                    * A1(b, oh * 2 + kh, ow * 2 + kw, ic);
                    a2[(long)b * BPXE_FLAT + flatidx(oh, ow, oc)] = fmax(0.0, rp(s));
                }
#endif
    for (int b = 0; b < B; b++)
        for (int h = 0; h < HID; h++) {
            double s = 0;
            for (int f = 0; f < BPXE_FLAT; f++) s += P[(long)h * BPXE_FLAT + f] * a2[(long)b * BPXE_FLAT + f];
            yr[b * HID + h] = fmax(0.0, rp(s));
        }
    // backward
    std::vector<double> go(B * HID), dPr((long)HID * BPXE_FLAT, 0), ga2(B * BPXE_FLAT, 0);
    std::vector<double> dW1r(OC1 * KK, 0), ga1(a1.size(), 0);
    for (int i = 0; i < B * HID; i++) go[i] = yr[i] > 0 ? gin[i] : 0.0;
    for (int b = 0; b < B; b++)
        for (int h = 0; h < HID; h++)
            for (int f = 0; f < BPXE_FLAT; f++) {
                dPr[(long)h * BPXE_FLAT + f] += go[b * HID + h] * a2[(long)b * BPXE_FLAT + f];
                ga2[(long)b * BPXE_FLAT + f] += go[b * HID + h] * P[(long)h * BPXE_FLAT + f];
            }
    for (auto& v : dPr) v = rp(v);
    for (int i = 0; i < B * BPXE_FLAT; i++) ga2[i] = a2[i] > 0 ? rp(ga2[i]) : 0.0;
#ifdef BPXE_PATCH
    ga1 = ga2;
#else
    std::vector<double> dW2r(OC2 * 256, 0), gcol2((long)B * OH2 * OW2 * 256, 0);
    // gcol2[b, (oh, ow), col] = sum_oc ga2 * W2[oc, col]; dW2 = sum ga2 * col2
    for (int b = 0; b < B; b++)
        for (int oh = 0; oh < OH2; oh++)
            for (int ow = 0; ow < OW2; ow++)
                for (int oc = 0; oc < OC2; oc++) {
                    double gv = ga2[(long)b * BPXE_FLAT + flatidx(oh, ow, oc)];
                    if (gv == 0) continue;
                    double* gc = &gcol2[((long)b * OH2 * OW2 + oh * OW2 + ow) * 256];
                    for (int kh = 0; kh < 4; kh++)
                        for (int kw = 0; kw < 4; kw++)
                            for (int ic = 0; ic < OC1; ic++) {
                                int col = c2col(kh, kw, ic);
                                dW2r[oc * 256 + col] += gv * A1(b, oh * 2 + kh, ow * 2 + kw, ic);
                                gc[col] += gv * W2[oc * 256 + col];
                            }
                }
    for (auto& v : dW2r) v = rp(v);
    for (auto& v : gcol2) v = rp(v);
    // col2im (sum over covering windows, rounded once), then conv1 ReLU mask
    for (int b = 0; b < B; b++)
        for (int oh = 0; oh < OH2; oh++)
            for (int ow = 0; ow < OW2; ow++) {
                const double* gc = &gcol2[((long)b * OH2 * OW2 + oh * OW2 + ow) * 256];
                for (int kh = 0; kh < 4; kh++)
                    for (int kw = 0; kw < 4; kw++)
                        for (int ic = 0; ic < OC1; ic++)
                            ga1[((b * OH1 + oh * 2 + kh) * OW1 + ow * 2 + kw) * OC1 + ic]
                                += gc[c2col(kh, kw, ic)];
            }
    for (size_t i = 0; i < a1.size(); i++) ga1[i] = a1[i] > 0 ? rp(ga1[i]) : 0.0;
#endif
    for (int b = 0; b < B; b++)
        for (int oh = 0; oh < OH1; oh++)
            for (int ow = 0; ow < OW1; ow++)
                for (int oc = 0; oc < OC1; oc++) {
                    double gv = ga1[((b * OH1 + oh) * OW1 + ow) * OC1 + oc];
                    if (gv == 0) continue;
                    for (int kh = 0; kh < K1; kh++)
                        for (int kw = 0; kw < K1; kw++)
                            dW1r[oc * KK + kh * K1 + kw] += gv * X(b, oh * S1 + kh, ow * S1 + kw);
                }
    for (auto& v : dW1r) v = rp(v);
#ifdef BPXE_FREEZE_C1
    // Frozen conv1: the kernel must write dW1 = 0 exactly (the rest is unchanged).
    int dw1_nonzero = 0;
    for (double v : dW1) dw1_nonzero += v != 0.0;
    printf("check: frozen conv1, %d/%d dW1 entries nonzero (must be 0)\n", dw1_nonzero, (int)dW1.size());
    dW1 = dW1r;  // excluded from the reference comparison below
#endif

#ifdef PRECISION_FLOAT
    const double tol = 1e-4, cos_min = 0.999999;
#else
    // Remaining bf16 differences: a stored value can round one ulp (2^-8)
    // differently when fp32 accumulation order differs, and that can flip a
    // ReLU near zero.
    const double tol = 2e-2, cos_min = 0.999;
#endif
#ifdef BPXE_PATCH
    double e2 = 0, c2 = 1;  // no conv2
#else
    double e2 = relerr(dW2, dW2r), c2 = cosine(dW2, dW2r);
#endif
    double e_y = relerr(y, yr), e1 = relerr(dW1, dW1r), ep = relerr(dP, dPr);
    double c_y = cosine(y, yr), c1 = cosine(dW1, dW1r), cp = cosine(dP, dPr);
    int fails = 0;
    printf("check[%s,%s] B=%d max|err|/max|ref|: out %.2e  dW1 %.2e  dW2 %.2e  dProj %.2e  (tol %.0e)\n",
#ifdef BPXE_PATCH
        "patch",
#else
        "v2",
#endif
        USE_BF16 ? "bf16" : "fp32", B, e_y, e1, e2, ep, tol);
    printf("check: cosine(GPU, ref): out %.7f  dW1 %.7f  dW2 %.7f  dProj %.7f  (min %g)\n",
        c_y, c1, c2, cp, cos_min);
    for (double e : {e_y, e1, e2, ep}) fails += !(e < tol);
    for (double c : {c_y, c1, c2, cp}) fails += !(c > cos_min);
    // Sanity: reference outputs are not all zero (dead ReLUs would hide bugs).
    int nz = 0;
    for (double v : yr) nz += v > 0;
    printf("check: %d/%d reference outputs > 0\n", nz, B * HID);
    fails += nondet;
    fails += nz < B * HID / 8;
#ifdef BPXE_FREEZE_C1
    fails += dw1_nonzero != 0;
#endif

    // Coverage: a single-pixel change anywhere in the frame must reach mm1.
    // Probe the four corners, the Breakout paddle rows (source y 312-319, the
    // rows the first encoder missed; interior rows for Pong) and the right and
    // bottom edges, at any frame scale.
#ifdef BPX_SCALE
    int row_a = 312 / BPX_SCALE, row_b = 319 / BPX_SCALE;
#else
    int row_a = BPX_H / 3, row_b = 2 * BPX_H / 3;
#endif
    int probes[][2] = {{0, 0}, {0, BPX_W - 1}, {BPX_H - 1, 0}, {BPX_H - 1, BPX_W - 1},
                       {row_a, BPX_W / 2}, {row_b, BPX_W / 10},
                       {BPX_H / 2, BPX_W - 1}, {BPX_H - 1, BPX_W - 3}};
    long n1 = (long)B * BPXE_C1_SPATIAL * BPXE_C1_OC;
    int unseen = 0;
    for (auto& pr : probes) {
        assert(pr[0] >= 0 && pr[0] < BPX_H && pr[1] >= 0 && pr[1] < BPX_W);
        std::vector<float> x0(F, 19.0f), xp(F, 19.0f);
        xp[pr[0] * BPX_W + pr[1]] = 255.0f;
        double diff = 0;
        std::vector<double> m[2];
        for (int t = 0; t < 2; t++) {
            std::vector<float> xx((long)B * F, 19.0f);
            for (int i = 0; i < F; i++) xx[i] = (t ? xp : x0)[i];
            h2d(x_d, xx);
            E.e.forward(E.w, E.a, in, 0);
            CK(cudaDeviceSynchronize());
            m[t] = d2h(E.a->mm1.data, n1);
        }
        for (long i = 0; i < n1; i++) diff += fabs(m[1][i] - m[0][i]);
        if (!(diff > 0)) { unseen++; printf("coverage: pixel (%d,%d) does not reach conv1\n", pr[0], pr[1]); }
    }
    printf("coverage: %d/%zu probe pixels unseen\n", unseen,
        sizeof(probes) / sizeof(probes[0]));
    fails += unseen;

    cudaFree(x_d); cudaFree(g_d);
    enc_destroy(&E);
    return fails;
}

static int bench(int B_roll, int B_train, int iters) {
    Enc E;
    enc_create(&E, B_train, 1);
    const int F = BPX_W * BPX_H;
    std::vector<float> x((long)B_train * F);
    for (auto& v : x) v = (float)(rnd() % 256);
    // BPXE_BENCH_DUMP: real training frames from a PUF_OBS_DUMP file (records:
    // int64 {magic, epoch, step, T, A, D, prec bytes}, T*A*D obs, T*A terminals),
    // the latest B_train frames, repeated if the file holds fewer.
    if (const char* dump = getenv("BPXE_BENCH_DUMP")) {
        FILE* fp = fopen(dump, "rb");
        if (!fp) { fprintf(stderr, "bench: cannot open %s\n", dump); return 1; }
        std::vector<long> offs; long T = 0, A = 0;
        for (;;) {
            long long h[7];
            long off = ftell(fp);
            if (fread(h, sizeof(h), 1, fp) != 1) break;
            if (h[0] != 0x4455504f || h[5] != F || h[6] != (long long)sizeof(precision_t)) {
                fprintf(stderr, "bench: bad dump record (D=%lld, prec=%lld)\n", h[5], h[6]); return 1;
            }
            T = h[3]; A = h[4]; offs.push_back(off);
            fseek(fp, (long)(T * A * F + T * A) * (long)sizeof(precision_t), SEEK_CUR);
        }
        std::vector<precision_t> rec((size_t)T * A * F);
        long got = 0;
        for (long k = (long)offs.size() - 1; k >= 0 && got < B_train; k--) {
            fseek(fp, offs[k] + 7 * 8, SEEK_SET);
            if (fread(rec.data(), sizeof(precision_t), rec.size(), fp) != rec.size()) break;
            for (long i = 0; i < T * A && got < B_train; i++, got++)
                for (int j = 0; j < F; j++) x[got * F + j] = to_float(rec[i * F + j]);
        }
        fclose(fp);
#ifdef RENDER_BG_SUB
#ifdef ATARI_PONG_PIXELS
        fprintf(stderr, "bench: no host background for Atari dumps\n"); return 1;
#else
        // Dumps hold raw frames; the renderer would have written frame - background.
        for (long i = 0; i < got; i++)
            for (int j = 0; j < F; j++) x[i * F + j] -= render_bg_host[j];
#endif
#endif
        for (long i = got; i < B_train && got > 0; i++)
            for (int j = 0; j < F; j++) x[i * F + j] = x[(i % got) * F + j];
        long act = 0, tot = 0;  // conv1 windows that differ from the background
        for (long b = 0; b < B_train; b++)
            for (int oh = 0; oh < OH1; oh++)
                for (int ow = 0; ow < OW1; ow++, tot++) {
                    int on = 0;
                    for (int kh = 0; kh < BPXE_C1_K && !on; kh++)
                        for (int kw = 0; kw < BPXE_C1_K && !on; kw++) {
                            int r = oh * BPXE_C1_S + kh, c = ow * BPXE_C1_S + kw;
                            if (r < BPX_H && c < BPX_W)
                                on = x[b * F + r * BPX_W + c] != bg_at(r * BPX_W + c);
                        }
                    act += on;
                }
        printf("bench: %ld frames from %s (%zu records), %.1f%% of conv1 windows differ from the background\n",
            got, dump, offs.size(), 100.0 * act / tot);
    }
    precision_t *x_d, *g_d;
    CK(cudaMalloc(&x_d, x.size() * sizeof(precision_t)));
    CK(cudaMalloc(&g_d, (long)B_train * HID * sizeof(precision_t)));
    h2d(x_d, x);
    std::vector<float> g((long)B_train * HID);
    for (auto& v : g) v = urand() - 0.5f;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    auto timeit = [&](int B, bool bwd) {
        Prec in = {.data = x_d, .shape = {B, F}};
        Prec gp = {.data = g_d, .shape = {B, HID}};
        for (int i = 0; i < 5; i++) {
            E.e.forward(E.w, E.a, in, 0);
            if (bwd) E.e.backward(E.w, E.a, gp, 0);
        }
        CK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        for (int i = 0; i < iters; i++) {
            E.e.forward(E.w, E.a, in, 0);
            if (bwd) E.e.backward(E.w, E.a, gp, 0);
        }
        cudaEventRecord(t1);
        CK(cudaEventSynchronize(t1));
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        return ms / iters;
    };
    h2d(g_d, g);
    float f_roll = timeit(B_roll, false);
    float f_train = timeit(B_train, false);
    float fb_train = timeit(B_train, true);
    printf("bench[%s,%s] rollout fwd B=%d: %.3f ms (%.1f ns/sample) | train fwd B=%d: %.3f ms | "
        "train fwd+bwd B=%d: %.3f ms (%.1f ns/sample)\n",
        "v2",
        USE_BF16 ? "bf16" : "fp32", B_roll, f_roll, f_roll * 1e6 / B_roll,
        B_train, f_train, B_train, fb_train, fb_train * 1e6 / B_train);
#ifdef BPXE_BWD_PHASES
    unsigned long long ph[4];
    CK(cudaMemcpyFromSymbol(ph, bpxe_phase, sizeof(ph)));
    double tot = (double)(ph[0] + ph[1] + ph[2] + ph[3]);
    printf("bwd phases (block 0 clocks): stage %.1f%% | dW2+gc %.1f%% | col2im %.1f%% | dW1 %.1f%% "
        "| total %.3g clk, BT %d\n", 100 * ph[0] / tot, 100 * ph[1] / tot, 100 * ph[2] / tot,
        100 * ph[3] / tot, tot, BPXE_BT);
#endif
    cudaFree(x_d); cudaFree(g_d);
    enc_destroy(&E);
    return 0;
}

int main(int argc, char** argv) {
    cublas_init_handle();
    if (argc >= 2 && !strcmp(argv[1], "check")) {
        // B = 17 leaves a partial warp group in the fused forward.
        int fails = check(16, 0) + check(17, 0);
#if defined(BPXE_BG_SUB) || defined(RENDER_BG_SUB)
        // Background + sprites: exercises the sparse paths (and partial tiles).
        fails += check(16, 1) + check(33, 1);
#endif
        printf("RESULT: %s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "bench"))
        return bench(atoi(argv[2]), atoi(argv[3]), argc >= 5 ? atoi(argv[4]) : 20);
    fprintf(stderr, "usage: %s check | bench B_ROLL B_TRAIN [iters]\n", argv[0]);
    return 2;
}
