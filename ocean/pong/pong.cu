// CUDA Pong: standalone env source for --cu builds, a port of pong.h. Same
// state, actions, rewards, logs and observations as the CPU env, bit for bit
// on Linux (research/render_less/tests/pong_gpu_check.cu replays a CPU trace).
// Obs are bf16; pufferl casts to train precision when they differ.
// -DPONG_PIXELS: grayscale frames (pong_pixels_geom.h) rendered in the step
// kernel, byte-identical to the CPU rasterizer in pong_pixels.h.
#ifndef PUFFER_PONG_GPU_CU
#define PUFFER_PONG_GPU_CU

#define PUF_BACKEND PUF_GPU

#include <assert.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "../env_seed.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef __nv_bfloat16 obs_t;
#include "pufferenv.h"

#define ACT_SIZES {3}
#define NUM_ATNS 1
#ifdef PONG_PIXELS
#include "pong_pixels_geom.h"
#define PONG_LANES 32  // one warp per env: lane 0 simulates, all lanes render
#else
#define OBS_SIZE 8
#define PONG_LANES 1
#endif
#define PONG_BLOCK 256

struct Log {
    float perf;
    float score;
    float episode_return;
    float episode_length;
    float n;
};

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "n", log->n);
}

typedef struct PongConfig {
    float width;
    float height;
    float paddle_width;
    float paddle_height;
    float ball_width;
    float ball_height;
    float paddle_speed;
    float ball_initial_speed_x;
    float ball_initial_speed_y;
    float ball_max_speed_y;
    float ball_speed_y_increment;
    float min_paddle_y;
    float max_paddle_y;
    unsigned int max_score;
    int frameskip;
    int continuous;
} PongConfig;

// Log first and the trainer-facing fields as in the CPU Env contract.
typedef struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    float paddle_yl;
    float paddle_yr;
    float ball_x;
    float ball_y;
    float ball_vx;
    float ball_vy;
    unsigned int score_l;
    unsigned int score_r;
    int tick;
    unsigned int rng;
} Env;

__constant__ PongConfig d_pcfg;

// pong.h: ball_vy sign = rand_r(&rng) & 1. glibc rand_r takes three LCG steps
// and its low output bit is bit 16 of the last state.
__device__ static void pong_reset_round(Env* e) {
    const PongConfig* c = &d_pcfg;
    e->paddle_yl = c->height / 2 - c->paddle_height / 2;
    e->paddle_yr = c->height / 2 - c->paddle_height / 2;
    e->ball_x = c->width / 5;
    e->ball_y = c->height / 2 - c->ball_height / 2;
    e->ball_vx = c->ball_initial_speed_x;
    unsigned int x = e->rng;
    for (int i = 0; i < 3; i++) {
        x = x * 1103515245u + 12345u;
    }
    e->rng = x;
    e->ball_vy = ((x >> 16) & 1 ? 1.0f : -1.0f) * c->ball_initial_speed_y;
    e->tick = 0;
}

__device__ static void pong_add_log(Env* e) {
    float score = (float)e->score_r - (float)e->score_l;
    e->log.episode_length += e->tick;
    e->log.episode_return += score;
    e->log.score += score;
    e->log.perf += (float)e->score_r / ((float)e->score_l + (float)e->score_r);
    e->log.n += 1;
}

// pong.h puf_step: frameskip sub-frames, a point ends the step. Products that
// feed an add use _rn intrinsics so nvcc cannot fuse them into an FMA.
__device__ static void pong_step(Env* e, float act, float* reward, float* terminal) {
    const PongConfig* c = &d_pcfg;
    e->tick += 1;
    *reward = 0;
    *terminal = 0;
    float dir = 0;
    if (c->continuous) {
        dir = act;
    } else if (act == 1.0f) {
        dir = 1;
    } else if (act == 2.0f) {
        dir = -1;
    }
    for (int i = 0; i < c->frameskip; i++) {
        e->paddle_yr = __fadd_rn(e->paddle_yr, __fmul_rn(c->paddle_speed, dir));
        float opp = e->ball_y - (e->paddle_yl + c->paddle_height / 2);
        opp = fminf(fmaxf(opp, -c->paddle_speed), c->paddle_speed);
        e->paddle_yl += opp;
        e->paddle_yr = fminf(fmaxf(e->paddle_yr, c->min_paddle_y), c->max_paddle_y);
        e->paddle_yl = fminf(fmaxf(e->paddle_yl, c->min_paddle_y), c->max_paddle_y);
        e->ball_x += e->ball_vx;
        e->ball_y += e->ball_vy;
        if (e->ball_y < 0 || e->ball_y + c->ball_height > c->height) {
            e->ball_vy = -e->ball_vy;
        }
        int point = 0;
        if (e->ball_x < 0) {
            if (e->ball_y + c->ball_height > e->paddle_yl
                    && e->ball_y < e->paddle_yl + c->paddle_height) {
                e->ball_vx = -e->ball_vx;
            } else {
                e->score_r += 1;
                *reward = 1;
                point = 1;
            }
        }
        if (!point && e->ball_x + c->ball_width > c->width) {
            if (e->ball_y + c->ball_height > e->paddle_yr
                    && e->ball_y < e->paddle_yr + c->paddle_height) {
                e->ball_vx = -e->ball_vx;
                e->ball_vy = __fadd_rn(e->ball_vy, __fmul_rn(c->ball_speed_y_increment, dir));
                e->ball_vy = fminf(fmaxf(e->ball_vy, -c->ball_max_speed_y), c->ball_max_speed_y);
                if (fabsf(e->ball_vy) < 0.01) {
                    e->ball_vy = c->ball_speed_y_increment;
                }
                e->ball_x = fminf(fmaxf(e->ball_x, 0), c->width - c->ball_width);
                e->ball_y = fminf(fmaxf(e->ball_y, 0), c->height - c->ball_height);
            } else {
                e->score_l += 1;
                *reward = -1;
                point = 1;
            }
        }
        if (point) {
            if (e->score_l == c->max_score || e->score_r == c->max_score) {
                *terminal = 1;
                pong_add_log(e);
                e->score_l = 0;
                e->score_r = 0;
            }
            pong_reset_round(e);
            return;
        }
    }
}

#ifdef PONG_PIXELS
// -DRENDER_BG_SUB (research/render_less amendment 17): every pixel is written
// as frame - background, with the per-pixel table design G subtracted inside the
// encoder (bpxe_bg_pong.h, a flat PPX_BG). Both are integers in 0..255, so the
// difference is exact in bf16 and the raw encoder's obs / 255 equals G's input
// bit for bit. Without the flag PPX_OUT is the plain write, token for token.
#ifdef RENDER_BG_SUB
#ifdef BPXE_BG_SUB
#error "RENDER_BG_SUB and BPXE_BG_SUB would subtract the background twice"
#endif
#include "bpxe_bg_pong.h"
static_assert(BPXE_BG_H == PPX_H && BPXE_BG_W == PPX_W, "background is for another frame size");
__device__ float ppx_render_bg[OBS_SIZE] = {BPXE_BG_VALUES};
#define PPX_OUT(i, v) __float2bfloat16((v) - __ldg(&ppx_render_bg[i]))
#else
#define PPX_OUT(i, v) __float2bfloat16(v)
#endif

// pong_pixels.h ppx_cov with the same float operations in the same order.
__device__ static float ppx_cov_gpu(int px, int py, float x0, float y0, float x1, float y1) {
    float lx = px * PPX_SCALE, hx = lx + PPX_SCALE;
    float ly = py * PPX_SCALE, hy = ly + PPX_SCALE;
    lx = x0 > lx ? x0 : lx;
    hx = x1 < hx ? x1 : hx;
    ly = y0 > ly ? y0 : ly;
    hy = y1 < hy ? y1 : hy;
    if (hx <= lx || hy <= ly) {
        return 0;
    }
    return __fmul_rn(__fsub_rn(hx, lx), __fsub_rn(hy, ly)) / (PPX_SCALE * PPX_SCALE);
}

// pong_pixels.h ppx_render: pixels inside the CPU's per-object pixel boxes get
// the full sum (same order: left, minus left∩ball, right, minus right∩ball,
// ball); all others are background. Lanes stride the row-major frame.
__device__ static void pong_observe(const Env* e, obs_t* obs, int lane) {
    const PongConfig* c = &d_pcfg;
    float pw = c->paddle_width, ph = c->paddle_height;
    float r[3][5] = {
        {0, e->paddle_yl, pw, e->paddle_yl + ph, PPX_LEFT},
        {pw + c->width, e->paddle_yr, 2 * pw + c->width, e->paddle_yr + ph, PPX_RIGHT},
        {pw + e->ball_x, e->ball_y, pw + e->ball_x + c->ball_width,
            e->ball_y + c->ball_height, PPX_BALL},
    };
    float* b = r[2];
    float in[2][4];
    int box[3][4];
    for (int p = 0; p < 2; p++) {
        in[p][0] = fmaxf(r[p][0], b[0]);
        in[p][1] = fmaxf(r[p][1], b[1]);
        in[p][2] = fminf(r[p][2], b[2]);
        in[p][3] = fminf(r[p][3], b[3]);
    }
    for (int k = 0; k < 3; k++) {
        box[k][0] = (int)fmaxf(0, floorf(r[k][0] / PPX_SCALE));
        box[k][1] = (int)fmaxf(0, floorf(r[k][1] / PPX_SCALE));
        box[k][2] = (int)fminf(PPX_W, ceilf(r[k][2] / PPX_SCALE));
        box[k][3] = (int)fminf(PPX_H, ceilf(r[k][3] / PPX_SCALE));
    }
    for (int i = lane; i < OBS_SIZE; i += PONG_LANES) {
        int py = i / PPX_W, px = i - py * PPX_W;
        float v = PPX_BG;
        int hit = 0;
        for (int k = 0; k < 3; k++) {
            hit |= px >= box[k][0] && px < box[k][2] && py >= box[k][1] && py < box[k][3];
        }
        if (hit) {
            for (int p = 0; p < 2; p++) {
                float d = r[p][4] - PPX_BG;
                v = __fadd_rn(v, __fmul_rn(d, ppx_cov_gpu(px, py,
                    r[p][0], r[p][1], r[p][2], r[p][3])));
                v = __fsub_rn(v, __fmul_rn(d, ppx_cov_gpu(px, py,
                    in[p][0], in[p][1], in[p][2], in[p][3])));
            }
            v = __fadd_rn(v, __fmul_rn(PPX_BALL - PPX_BG, ppx_cov_gpu(px, py,
                b[0], b[1], b[2], b[3])));
            v = __fadd_rn(v, 0.5f);
            v = (float)(unsigned char)(v < 255 ? v : 255);
        }
        obs[i] = PPX_OUT(i, v);
    }
}
#else
// pong.h compute_observations, rounded to bf16 as pufferl's cast rounds the
// CPU env's float obs. Score features are unsigned division, as in pong.h.
__device__ static void pong_observe(const Env* e, obs_t* obs, int lane) {
    const PongConfig* c = &d_pcfg;
    float range = c->max_paddle_y - c->min_paddle_y;
    obs[0] = __float2bfloat16((e->paddle_yl - c->min_paddle_y) / range);
    obs[1] = __float2bfloat16((e->paddle_yr - c->min_paddle_y) / range);
    obs[2] = __float2bfloat16(e->ball_x / c->width);
    obs[3] = __float2bfloat16(e->ball_y / c->height);
    obs[4] = __float2bfloat16((e->ball_vx + c->ball_initial_speed_x)
        / (2 * c->ball_initial_speed_x));
    obs[5] = __float2bfloat16((e->ball_vy + c->ball_max_speed_y) / (2 * c->ball_max_speed_y));
    obs[6] = __float2bfloat16(e->score_l / c->max_score);
    obs[7] = __float2bfloat16(e->score_r / c->max_score);
}
#endif

// PONG_LANES threads per env. No early return before __syncwarp: a partial
// warp would deadlock.
__global__ void pong_reset_kernel(Env* envs, obs_t* obs, float* rewards, float* terminals,
        int n) {
    int thr = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = thr / PONG_LANES, lane = thr - idx * PONG_LANES;
    if (idx < n && lane == 0) {
        Env* e = &envs[idx];
        pong_reset_round(e);
        e->score_l = 0;
        e->score_r = 0;
        rewards[idx] = 0;
        terminals[idx] = 0;
    }
    __syncwarp();
    if (idx < n) {
        pong_observe(&envs[idx], obs + (long)idx * OBS_SIZE, lane);
    }
}

__global__ void pong_step_kernel(Env* __restrict__ envs, const float* __restrict__ actions,
        obs_t* __restrict__ obs, float* __restrict__ rewards, float* __restrict__ terminals,
        int n) {
    int thr = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = thr / PONG_LANES, lane = thr - idx * PONG_LANES;
    if (idx < n && lane == 0) {
        pong_step(&envs[idx], actions[(long)idx * NUM_ATNS], &rewards[idx], &terminals[idx]);
    }
    __syncwarp();
    if (idx < n) {
        pong_observe(&envs[idx], obs + (long)idx * OBS_SIZE, lane);
    }
}

typedef struct PongClient {
    float x_pad;
    Texture2D ball;
} PongClient;

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    PongConfig cfg;
    PongClient* client;
} g_pong;

static int pong_grid(int n) {
    return (n * PONG_LANES + PONG_BLOCK - 1) / PONG_BLOCK;
}

// Trainer create: device Env array with rng = env index, as the CPU vec init.
Env* puf_vec_create(int n, Dict* kw, obs_t* observations, float* actions, float* rewards,
        float* terminals) {
    PongConfig* c = &g_pong.cfg;
    *c = (PongConfig){
        .width = dict_get(kw, "width"),
        .height = dict_get(kw, "height"),
        .paddle_width = dict_get(kw, "paddle_width"),
        .paddle_height = dict_get(kw, "paddle_height"),
        .ball_width = dict_get(kw, "ball_width"),
        .ball_height = dict_get(kw, "ball_height"),
        .paddle_speed = dict_get(kw, "paddle_speed"),
        .ball_initial_speed_x = dict_get(kw, "ball_initial_speed_x"),
        .ball_initial_speed_y = dict_get(kw, "ball_initial_speed_y"),
        .ball_max_speed_y = dict_get(kw, "ball_max_speed_y"),
        .ball_speed_y_increment = dict_get(kw, "ball_speed_y_increment"),
        .max_score = (unsigned int)dict_get(kw, "max_score"),
        .frameskip = (int)dict_get(kw, "frameskip"),
        .continuous = (int)dict_get(kw, "continuous"),
    };
    c->min_paddle_y = -c->paddle_height / 2;
    c->max_paddle_y = c->height - c->paddle_height / 2;
#ifdef PONG_PIXELS
    assert(c->width + 2 * c->paddle_width == PPX_SRC_W && c->height == PPX_SRC_H
        && "PONG_PIXELS frame size is compiled for the default pong.ini geometry");
#endif
    cudaMemcpyToSymbol(d_pcfg, c, sizeof(PongConfig));
    Env* host = (Env*)calloc(n, sizeof(Env));
    unsigned int env_seed = puf_env_seed();
    for (int i = 0; i < n; i++) {
        host[i].rng = puf_env_stream(env_seed, i, i);
        host[i].num_agents = 1;
    }
    cudaMalloc((void**)&g_pong.envs, n * sizeof(Env));
    cudaMemcpy(g_pong.envs, host, n * sizeof(Env), cudaMemcpyHostToDevice);
    free(host);
    g_pong.n = n;
    g_pong.observations = observations;
    g_pong.actions = actions;
    g_pong.rewards = rewards;
    g_pong.terminals = terminals;
    return g_pong.envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_pong.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env* env) {
    pong_reset_kernel<<<pong_grid(g_pong.n), PONG_BLOCK, 0, g_pong.stream>>>(
        g_pong.envs, g_pong.observations, g_pong.rewards, g_pong.terminals, g_pong.n);
}

void puf_step(Env* env) {
    pong_step_kernel<<<pong_grid(g_pong.n), PONG_BLOCK, 0, g_pong.stream>>>(
        g_pong.envs, g_pong.actions, g_pong.observations, g_pong.rewards, g_pong.terminals,
        g_pong.n);
}

void puf_close(Env* env) {
    if (g_pong.client) {
        UnloadTexture(g_pong.client->ball);
        CloseWindow();
        free(g_pong.client);
        g_pong.client = NULL;
    }
    cudaFree(g_pong.envs);
    g_pong.envs = NULL;
}

// Copies env 0 to the host and draws it as pong.h does.
void puf_render(Env* env) {
    cudaStreamSynchronize(g_pong.stream);
    Env h;
    cudaMemcpy(&h, g_pong.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    PongConfig* c = &g_pong.cfg;
    if (!g_pong.client) {
        g_pong.client = (PongClient*)calloc(1, sizeof(PongClient));
        g_pong.client->x_pad = 3 * c->paddle_width;
        InitWindow(c->width + 2 * g_pong.client->x_pad, c->height, "PufferLib Pong (GPU)");
        SetTargetFPS(60 / (c->frameskip > 0 ? c->frameskip : 1));
        g_pong.client->ball = LoadTexture("resources/shared/puffers_128.png");
    }
    float pad = g_pong.client->x_pad;
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});
    DrawRectangle(pad - c->paddle_width, c->height - h.paddle_yl - c->paddle_height,
        c->paddle_width, c->paddle_height, (Color){255, 0, 0, 255});
    DrawRectangle(c->width + pad, c->height - h.paddle_yr - c->paddle_height,
        c->paddle_width, c->paddle_height, (Color){0, 255, 255, 255});
    DrawTexturePro(g_pong.client->ball,
        (Rectangle){(h.ball_vx > 0) ? 0.0f : 128.0f, 0, 128, 128},
        (Rectangle){pad + h.ball_x, c->height - h.ball_y - c->ball_height,
            c->ball_width, c->ball_height},
        (Vector2){0, 0}, 0, WHITE);
    DrawText(TextFormat("%i", h.score_l), c->width / 2 + pad - 50, 10, 30,
        (Color){0, 187, 187, 255});
    DrawText(TextFormat("%i", h.score_r), c->width / 2 + pad + 50, 10, 30,
        (Color){0, 187, 187, 255});
    EndDrawing();
    puf_web_vsync();
}

#endif
