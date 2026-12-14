// GPU Atari Pong (ocean/atari_pong/atari_pong.cu, FlashRL's header) vs the
// same header compiled for the host, on the same random actions: requires at
// every step for envs 0..63 bit-identical game state (EnvRam), rewards and
// terminals, and bit-identical final logs. Obs: the RAM build requires equal
// bf16 bits; the pixel build (-DATARI_PONG_PIXELS) compares frames and allows
// only differences from FMA contraction (nvcc fuses the multiply-adds of
// pixel_at, the host compiler does not): max |d| <= 1 gray level in bf16 and
// < 0.1% of pixels. The pixel build also requires the box-cell frames the step
// kernel keeps to equal a dense GPU render of the same states bit for bit (all
// 129 envs, every checked step). 129 GPU envs run so the launch has partial blocks.
// Usage: atari_pong_check check | atari_pong_check bench
#include "ocean/atari_pong/atari_pong.cu"
#include <stdint.h>
#include <vector>

#define NUM_ENVS 64
#define NUM_STEPS 20000
#define GPU_ENVS 129

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(2); } } while (0)

typedef struct {
    Env* envs;
    obs_t* obs;
    float *act, *rew, *term;
} Gpu;

static Gpu make_gpu(int n) {
    static Ini ini;
    memset(&ini, 0, sizeof(ini));
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/atari_pong.ini");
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

// Host reference obs for env e, in the GPU's bf16 encoding.
static void host_obs(Env* e, float* out) {
#ifdef ATARI_PONG_PIXELS
    PixelCtx px = pixel_ctx(&e->ram.obs);
    for (int i = 0; i < OBS_SIZE; i++) {
#ifdef RENDER_BG_SUB
        // Frame minus the static background, in float, rounded once (atari_pong.cu).
        float g = (pixel_at(px, 0, i / IMG_W, i % IMG_W) + 1.0f) * 127.5f;
        float b = (pixel_at(background_ctx(-1, -1), 0, i / IMG_W, i % IMG_W) + 1.0f) * 127.5f;
        out[i] = __bfloat162float(__float2bfloat16(g - b));
#else
        out[i] = __bfloat162float(__float2bfloat16((pixel_at(px, 0, i / IMG_W, i % IMG_W) + 1.0f) * 127.5f));
#endif
    }
#else
    float o[N_RAW_OBS];
    env_ram_obs(&g_apong.cfg, &e->ram.obs, 0, o);
    for (int i = 0; i < N_RAW_OBS; i++) {
        out[i] = __bfloat162float(__float2bfloat16(o[i]));
    }
#endif
}

static int check(void) {
    Gpu g = make_gpu(GPU_ENVS);
    std::vector<Env> host(NUM_ENVS), dev(NUM_ENVS);
    CK(cudaMemcpy(host.data(), g.envs, NUM_ENVS * sizeof(Env), cudaMemcpyDeviceToHost));
    std::vector<float> act(GPU_ENVS), rew(GPU_ENVS), term(GPU_ENVS), href(OBS_SIZE);
    std::vector<obs_t> obs((size_t)NUM_ENVS * OBS_SIZE);
    long state_bad = 0, rew_bad = 0, term_bad = 0, obs_bad = 0, obs_n = 0;
    long points = 0, games = 0, hits = 0;
    float obs_maxd = 0;
    int first_bad = -1;
    long dense_bad = 0, dense_n = 0;
#ifdef ATARI_PONG_PIXELS
    obs_t* dense_d;
    CK(cudaMalloc(&dense_d, (size_t)GPU_ENVS * OBS_SIZE * sizeof(obs_t)));
    std::vector<uint16_t> dense_h((size_t)GPU_ENVS * OBS_SIZE), boxes_h(dense_h.size());
#endif
    uint32_t lcg = 12345;
    for (int t = 0; t < NUM_STEPS; t++) {
        for (int i = 0; i < GPU_ENVS; i++) {
            lcg = lcg * 1664525u + 1013904223u;
            act[i] = (float)((lcg >> 16) % 3);
        }
        CK(cudaMemcpy(g.act, act.data(), GPU_ENVS * sizeof(float), cudaMemcpyHostToDevice));
        puf_step(g.envs);
        CK(cudaMemcpy(dev.data(), g.envs, NUM_ENVS * sizeof(Env), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rew.data(), g.rew, GPU_ENVS * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(term.data(), g.term, GPU_ENVS * sizeof(float), cudaMemcpyDeviceToHost));
        int check_obs = t < 2000 || t % 10 == 0;  // frames are large; every step early, then 1 in 10
        if (check_obs) {
            CK(cudaMemcpy(obs.data(), g.obs, obs.size() * sizeof(obs_t), cudaMemcpyDeviceToHost));
#ifdef ATARI_PONG_PIXELS
            apong_dense_kernel<<<apong_grid(GPU_ENVS), APONG_BLOCK>>>(g.envs, dense_d, GPU_ENVS);
            CK(cudaMemcpy(dense_h.data(), dense_d, dense_h.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(boxes_h.data(), g.obs, boxes_h.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t p = 0; p < dense_h.size(); p++) dense_bad += dense_h[p] != boxes_h[p];
            dense_n += dense_h.size();
#endif
        }
        for (int i = 0; i < NUM_ENVS; i++) {
            float r, d;
            int prev_vel_col_sign = host[i].ram.obs.ball_vel_col > 0;
            apong_step(&g_apong.cfg, &host[i], act[i], &r, &d);
            hits += host[i].ram.obs.ball_phase == 0 && (host[i].ram.obs.ball_vel_col > 0) != prev_vel_col_sign
                && host[i].ram.obs.ball_vel_col != 0;
            points += r != 0;
            games += d != 0;
            int bad = memcmp(&host[i].ram, &dev[i].ram, sizeof(EnvRam)) != 0
                || host[i].nstep != dev[i].nstep || host[i].ep_length != dev[i].ep_length;
            state_bad += bad;
            rew_bad += r != rew[i];
            term_bad += d != term[i];
            if ((bad || r != rew[i] || d != term[i]) && first_bad < 0) first_bad = t;
            if (check_obs) {
                host_obs(&host[i], href.data());
                for (int p = 0; p < OBS_SIZE; p++) {
                    float dv = fabsf(__bfloat162float(obs[(size_t)i * OBS_SIZE + p]) - href[p]);
                    obs_bad += dv != 0;
                    obs_maxd = fmaxf(obs_maxd, dv);
                }
                obs_n += OBS_SIZE;
            }
        }
    }
    int logs_bad = 0;
    for (int i = 0; i < NUM_ENVS; i++) {
        logs_bad += memcmp(&host[i].log, &dev[i].log, sizeof(Log)) != 0;
    }
    long n = (long)NUM_ENVS * NUM_STEPS;
    printf("gpu==host state: %ld/%ld step records differ (first at %d), rewards %ld, terminals %ld\n",
        state_bad, n, first_bad, rew_bad, term_bad);
    printf("gpu==host obs: %ld/%ld values differ, max |d| %.4f (OBS_SIZE %d%s)\n",
        obs_bad, obs_n, obs_maxd, OBS_SIZE,
#ifdef ATARI_PONG_PIXELS
        ", pixels"
#else
        ", RAM"
#endif
        );
    printf("gpu==host logs: %d/%d differ\n", logs_bad, NUM_ENVS);
    printf("coverage: %ld points, %ld games, %ld paddle hits over %d envs x %d steps\n",
        points, games, hits, NUM_ENVS, NUM_STEPS);
#ifdef ATARI_PONG_PIXELS
    printf("gpu boxes==dense: %ld/%ld values differ\n", dense_bad, dense_n);
    int obs_ok = obs_maxd <= 1.0f && obs_bad * 1000 < obs_n && dense_bad == 0 && dense_n > 0;
#else
    int obs_ok = obs_bad == 0;
#endif
    int ok = state_bad == 0 && rew_bad == 0 && term_bad == 0 && logs_bad == 0 && obs_ok
        && games > NUM_ENVS && hits > 0;
    puf_close(g.envs);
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
    if (argc >= 2 && strcmp(argv[1], "check") == 0) return check();
    fprintf(stderr, "usage: atari_pong_check check | atari_pong_check bench\n");
    return 1;
}
