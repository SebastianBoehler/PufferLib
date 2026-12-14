// GPU Pong (ocean/pong/pong.cu) vs the CPU env (pong.h) on the same actions:
// replays the stock trace from pong_parity record and requires, at every
// step for every env, bit-identical state, rewards, terminals and (stock) obs
// equal to the CPU float obs rounded to bf16, then bit-identical final logs.
// With -DPONG_PIXELS it also requires every frame to hash equal to the CPU
// rasterizer's (pong_parity replay ... hashes). 129 GPU envs run so the
// launch has partial blocks; envs 0..63 are checked. Must run on Linux/glibc
// (the trace's serve directions come from glibc rand_r).
// Usage: pong_gpu_check <trace> [hashes] | pong_gpu_check bench
#include "ocean/pong/pong.cu"
#include <stdint.h>
#include <vector>

#define NUM_ENVS 64
#define NUM_STEPS 20000
#define GPU_ENVS 129

typedef struct {  // = pong_parity.c StepRec
    float paddle_yl, paddle_yr, ball_x, ball_y, ball_vx, ball_vy;
    uint32_t score_l, score_r, rng;
    int32_t tick, n_bounces;
    float action, reward, terminal;
    float obs[8];
} StepRec;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(2); } } while (0)

static uint32_t fnv1a(const void* p, size_t n, uint32_t h) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static uint16_t rne_bf16(float f) {  // independent of cuda_bf16.h; obs are finite
    uint32_t u = bits(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

typedef struct {
    Env* envs;
    obs_t* obs;
    float *act, *rew, *term;
} Gpu;

static Gpu make_gpu(int n) {
    static Ini ini;
    memset(&ini, 0, sizeof(ini));
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/pong.ini");
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    Gpu g;
    CK(cudaMalloc(&g.obs, (size_t)n * OBS_SIZE * sizeof(obs_t)));
    CK(cudaMalloc(&g.act, n * sizeof(float)));
    CK(cudaMalloc(&g.rew, n * sizeof(float)));
    CK(cudaMalloc(&g.term, n * sizeof(float)));
    CK(cudaMemset(g.act, 0, n * sizeof(float)));
    g.envs = puf_vec_create(n, cfg, g.obs, g.act, g.rew, g.term);
    puf_reset(g.envs);
    CK(cudaDeviceSynchronize());
    return g;
}

// Frame of env i as uint8; counts values that are not integers in 0..255.
#if defined(PONG_PIXELS) && defined(RENDER_BG_SUB)
static const float render_bg_host[OBS_SIZE] = {BPXE_BG_VALUES};  // pong.cu's table
#endif
static uint32_t frame_hash(const obs_t* o, long* nonint) {
    unsigned char f[OBS_SIZE];
    for (int p = 0; p < OBS_SIZE; p++) {
#if defined(PONG_PIXELS) && defined(RENDER_BG_SUB)
        // The env wrote frame - background; the hash is of the frame.
        float v = __bfloat162float(o[p]) + render_bg_host[p];
#else
        float v = __bfloat162float(o[p]);
#endif
        if (v != (float)(int)v || v < 0 || v > 255) (*nonint)++;
        f[p] = (unsigned char)v;
    }
    return fnv1a(f, OBS_SIZE, 2166136261u);
}

static int check(const char* trace_path, const char* hash_path) {
    FILE* f = fopen(trace_path, "rb");
    if (!f) { perror(trace_path); return 1; }
    FILE* hf = hash_path ? fopen(hash_path, "rb") : NULL;
#ifdef PONG_PIXELS
    if (!hf) { fprintf(stderr, "pixel build needs the frame hashes\n"); return 1; }
#endif
    Gpu g = make_gpu(GPU_ENVS);
    std::vector<Env> h(GPU_ENVS);
    std::vector<obs_t> o((size_t)GPU_ENVS * OBS_SIZE);
    std::vector<float> a(GPU_ENVS), rew(GPU_ENVS), term(GPU_ENVS);
    std::vector<StepRec> want(NUM_ENVS);
    long bad = 0, obs_bad = 0, frame_bad = 0, nonint = 0, frames = 0;
    long won = 0, lost = 0, episodes = 0, vy_max = 0;
    long first = -1;
    const char* first_field = "";
    float vmax = g_pong.cfg.ball_max_speed_y;
    if (hf) {
        CK(cudaMemcpy(o.data(), g.obs, o.size() * sizeof(obs_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < NUM_ENVS; i++) {
            uint32_t wh;
            if (fread(&wh, 4, 1, hf) != 1) { fprintf(stderr, "hashes too short\n"); return 1; }
            frame_bad += frame_hash(&o[(size_t)i * OBS_SIZE], &nonint) != wh;
            frames++;
        }
    }
    for (int t = 0; t < NUM_STEPS; t++) {
        if (fread(want.data(), sizeof(StepRec), NUM_ENVS, f) != NUM_ENVS) {
            fprintf(stderr, "trace too short\n");
            return 1;
        }
        for (int i = 0; i < GPU_ENVS; i++) a[i] = want[i % NUM_ENVS].action;
        CK(cudaMemcpy(g.act, a.data(), GPU_ENVS * sizeof(float), cudaMemcpyHostToDevice));
        puf_step(g.envs);
        CK(cudaGetLastError());
        CK(cudaMemcpy(h.data(), g.envs, GPU_ENVS * sizeof(Env), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.data(), g.obs, o.size() * sizeof(obs_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rew.data(), g.rew, GPU_ENVS * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(term.data(), g.term, GPU_ENVS * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < NUM_ENVS; i++) {
            const Env& e = h[i];
            const StepRec& w = want[i];
            const char* field = NULL;
            if (bits(e.paddle_yl) != bits(w.paddle_yl)) field = "paddle_yl";
            else if (bits(e.paddle_yr) != bits(w.paddle_yr)) field = "paddle_yr";
            else if (bits(e.ball_x) != bits(w.ball_x)) field = "ball_x";
            else if (bits(e.ball_y) != bits(w.ball_y)) field = "ball_y";
            else if (bits(e.ball_vx) != bits(w.ball_vx)) field = "ball_vx";
            else if (bits(e.ball_vy) != bits(w.ball_vy)) field = "ball_vy";
            else if (e.score_l != w.score_l || e.score_r != w.score_r) field = "score";
            else if (e.rng != w.rng) field = "rng";
            else if (e.tick != w.tick) field = "tick";
            else if (bits(rew[i]) != bits(w.reward)) field = "reward";
            else if (bits(term[i]) != bits(w.terminal)) field = "terminal";
            if (field) {
                bad++;
                if (first < 0) { first = (long)t * NUM_ENVS + i; first_field = field; }
            }
            const obs_t* oi = &o[(size_t)i * OBS_SIZE];
#ifdef PONG_PIXELS
            uint32_t wh;
            if (fread(&wh, 4, 1, hf) != 1) { fprintf(stderr, "hashes too short\n"); return 1; }
            frame_bad += frame_hash(oi, &nonint) != wh;
            frames++;
#else
            for (int k = 0; k < 8; k++) {
                uint16_t got;
                memcpy(&got, &oi[k], 2);
                if (got != rne_bf16(w.obs[k])) { obs_bad++; break; }
            }
#endif
            won += w.reward > 0;
            lost += w.reward < 0;
            episodes += w.terminal > 0;
            vy_max += fabsf(w.ball_vy) == vmax;
        }
    }
    long log_bad = 0;
    for (int i = 0; i < NUM_ENVS; i++) {
        Log wl;
        if (fread(&wl, sizeof(Log), 1, f) != 1) { fprintf(stderr, "trace has no logs\n"); return 1; }
        log_bad += memcmp(&wl, &h[i].log, sizeof(Log)) != 0;
    }
    fclose(f);
    if (hf) fclose(hf);
    long recs = (long)NUM_ENVS * NUM_STEPS;
    printf("gpu==cpu sim: %ld/%ld step records differ (first at %ld, field %s)\n",
        bad, recs, first, first_field);
#ifdef PONG_PIXELS
    printf("gpu==cpu frames: %ld/%ld frames differ, %ld non-integer or out-of-range values "
        "(%dx%d, PPX_SCALE %d)\n", frame_bad, frames, nonint, PPX_W, PPX_H, PPX_SCALE);
#else
    printf("gpu==cpu obs: %ld/%ld obs differ from the CPU float obs rounded to bf16\n",
        obs_bad, recs);
#endif
    printf("gpu==cpu logs: %ld/%d envs differ\n", log_bad, NUM_ENVS);
    printf("coverage: points won %ld, lost %ld, episodes %ld, steps at |vy| max %ld\n",
        won, lost, episodes, vy_max);
    int ok = bad == 0 && obs_bad == 0 && frame_bad == 0 && nonint == 0 && log_bad == 0
        && won > 0 && lost > 0 && episodes > 0 && vy_max > 0;
    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}

// Warm step-kernel time (sim + obs) at trainer batch sizes, CUDA events.
static int bench(void) {
    int sizes[2] = {1024, 4096};
    for (int s = 0; s < 2; s++) {
        int n = sizes[s];
        Gpu g = make_gpu(n);
        std::vector<float> a(n);
        uint32_t lcg = 1;
        for (int i = 0; i < n; i++) {
            lcg = lcg * 1664525u + 1013904223u;
            a[i] = (float)((lcg >> 16) % 3);
        }
        CK(cudaMemcpy(g.act, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        for (int t = 0; t < 100; t++) puf_step(g.envs);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        int steps = 2000;
        CK(cudaEventRecord(e0));
        for (int t = 0; t < steps; t++) puf_step(g.envs);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        printf("bench: %d envs, %.2f us/step, %.2f ns/env-step (obs %d bf16)\n",
            n, 1e3f * ms / steps, 1e6f * ms / ((float)steps * n), OBS_SIZE);
        puf_close(g.envs);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) return bench();
    if (argc >= 2) return check(argv[1], argc >= 3 ? argv[2] : NULL);
    fprintf(stderr, "usage: pong_gpu_check <trace> [hashes] | pong_gpu_check bench\n");
    return 1;
}
