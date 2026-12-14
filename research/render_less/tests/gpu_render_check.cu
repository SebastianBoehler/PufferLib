// GPU pixel renderer (breakout.cu, -DBREAKOUT_PIXELS) vs the CPU rasterizer on
// the same env states: frames must be byte-identical (with -DRENDER_BG_SUB,
// after adding the background the env subtracted back). Drives the GPU env with
// a mix of random and ball-tracking actions (so bricks break and episodes
// reset), checks every step's frames for all envs, and times the render kernel.
// Built by scripts/baseline_job.sh: nvcc this file + gcc cpu_ref_render.c.
// Usage: gpu_render_check [num_envs] [steps]
#include "ocean/breakout/breakout.cu"
#include <vector>
#ifdef RENDER_BG_SUB
static const float render_bg_host[OBS_SIZE] = {BPXE_BG_VALUES};  // breakout.cu's table
#endif

extern "C" {
int cpu_ref_init(void);
void cpu_ref_render(const float* st, const unsigned int* mask, unsigned char* out);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(2); } } while (0)

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 512;
    int steps = argc > 2 ? atoi(argv[2]) : 3000;
    static Ini ini;
    memset(&ini, 0, sizeof(ini));
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/breakout.ini");
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    int nb = cpu_ref_init();

    obs_t* obs; float *act, *rew, *term;
    CK(cudaMalloc(&obs, (size_t)n * OBS_SIZE * sizeof(obs_t)));
    CK(cudaMalloc(&act, n * sizeof(float)));
    CK(cudaMalloc(&rew, n * sizeof(float)));
    CK(cudaMalloc(&term, n * sizeof(float)));
    Env* envs = puf_vec_create(n, cfg, obs, act, rew, term);
    puf_reset(envs);
    CK(cudaDeviceSynchronize());
    printf("gpu env: %d envs, %d bricks, obs %dx%d (%d bf16 values)\n", n, nb, BPX_W, BPX_H, OBS_SIZE);

    std::vector<Env> h(n);
    std::vector<obs_t> o((size_t)n * OBS_SIZE);
    std::vector<float> a(n), hterm(n);
    std::vector<unsigned char> ref(OBS_SIZE);
    uint32_t lcg = 12345u;
    long frames = 0, bad_frames = 0, bad_px = 0, episodes = 0, destroyed_seen = 0;
    int maxd = 0; long first_bad = -1;
    for (int t = 0; t <= steps; t++) {
        CK(cudaMemcpy(h.data(), envs, n * sizeof(Env), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.data(), obs, o.size() * sizeof(obs_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hterm.data(), term, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) {
            const Env& e = h[i];
            float st[5] = {e.paddle_x, e.paddle_y, e.paddle_width, e.ball_x, e.ball_y};
            cpu_ref_render(st, e.brick_mask, ref.data());
            frames++;
            int bad = 0;
            for (int p = 0; p < OBS_SIZE; p++) {
#ifdef RENDER_BG_SUB
                // The env wrote frame - background; adding it back must give the CPU frame.
                float gv = __bfloat162float(o[(size_t)i * OBS_SIZE + p]) + render_bg_host[p];
                int g = (int)gv;
                if (gv != (float)g) g = -1000;
#else
                int g = (int)__bfloat162float(o[(size_t)i * OBS_SIZE + p]);
#endif
                int d = abs(g - (int)ref[p]);
                if (d) { bad = 1; bad_px++; if (d > maxd) maxd = d; }
            }
            if (bad) { bad_frames++; if (first_bad < 0) first_bad = (long)t * n + i; }
            for (int w = 0; w < BREAKOUT_GPU_BRICK_WORDS; w++) destroyed_seen += __builtin_popcount(e.brick_mask[w]);
            if (t > 0 && hterm[i] > 0) episodes++;
            // half the envs track the ball (with noise), half act randomly
            lcg = lcg * 1664525u + 1013904223u;
            float center = e.paddle_x + 0.5f * e.paddle_width;
            float target = e.ball_x + 16.0f;
            if (i % 2 == 0 && (lcg >> 24) > 20)
                a[i] = target < center - 4.0f ? 1.0f : (target > center + 4.0f ? 2.0f : 0.0f);
            else
                a[i] = (float)((lcg >> 16) % 3);
        }
        if (t == steps) break;
        CK(cudaMemcpy(act, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        puf_step(envs);
        CK(cudaGetLastError());
    }
    printf("gpu==cpu render: %ld/%ld frames differ (first at %ld), %ld px, max |d|=%d; "
        "episodes ended=%ld, mean destroyed bricks per frame=%.1f\n",
        bad_frames, frames, first_bad, bad_px, maxd, episodes, (double)destroyed_seen / frames);

    // Render kernel timing at trainer batch size.
    int nt = 4096;
    obs_t* obs2; float *a2, *r2, *t2;
    CK(cudaMalloc(&obs2, (size_t)nt * OBS_SIZE * sizeof(obs_t)));
    CK(cudaMalloc(&a2, nt * sizeof(float))); CK(cudaMalloc(&r2, nt * sizeof(float)));
    CK(cudaMalloc(&t2, nt * sizeof(float)));
    CK(cudaMemset(a2, 0, nt * sizeof(float)));
    Env* e2 = puf_vec_create(nt, cfg, obs2, a2, r2, t2);
    puf_reset(e2);
    for (int i = 0; i < 50; i++) puf_step(e2);
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    CK(cudaDeviceSynchronize());
    cudaEventRecord(ev0);
    for (int i = 0; i < 200; i++) gpu_bpx_render(0, nt, 0);
    cudaEventRecord(ev1); CK(cudaEventSynchronize(ev1));
    float ms_r; cudaEventElapsedTime(&ms_r, ev0, ev1);
    cudaEventRecord(ev0);
    for (int i = 0; i < 200; i++) puf_step(e2);
    cudaEventRecord(ev1); CK(cudaEventSynchronize(ev1));
    float ms_s; cudaEventElapsedTime(&ms_s, ev0, ev1);
    printf("bench: render kernel %.3f ms per call at %d envs (%.1f ns/env); "
        "step+render %.3f ms (%.1f ns/env)\n", ms_r / 200, nt, ms_r / 200 * 1e6 / nt,
        ms_s / 200, ms_s / 200 * 1e6 / nt);
    int ok = bad_frames == 0 && frames > 0 && episodes > 0;
    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
