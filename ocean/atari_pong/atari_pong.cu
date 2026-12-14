// CUDA env wrapping FlashRL's ROM-exact Atari 2600 Pong (flashrl/README.md):
// the game code is FlashRL's header, unchanged; this file adds PufferLib's GPU
// env contract (puf_vec_create / puf_step / Log) around it. One thread per env
// steps the game; -DATARI_PONG_PIXELS renders FlashRL's area-exact grayscale
// frame (pixel_scale APX_SCALE, default 4: 52x40) with a warp per env. Steps
// redraw only the header's box cells (ball, paddles, scores: every cell that can
// differ from the static background) over the previous frame, after restoring
// the previous step's boxes to the background; reset draws the full frame.
// -DAPONG_DENSE_RENDER restores the old full redraw on every step.
// Obs are bf16: the 8 RAM features as FlashRL computes them, or pixels as gray
// levels 0..255 ((pixel_at + 1) * 127.5; the encoder scales by 1/255).
#ifndef PUFFER_ATARI_PONG_GPU_CU
#define PUFFER_ATARI_PONG_GPU_CU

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

// FlashRL's header: core.h first (its helpers), then the env with every
// function __host__ __device__, as flashrl/env/common.h compiles it. raylib's
// WHITE macro would rename the header's palette enum, so it is set aside.
#include "flashrl/core.h"
#ifdef ATARI_PONG_PIXELS
#ifndef APX_SCALE
#define APX_SCALE 4
#endif
#define USE_PIXELS 1
#define PIXEL_SCALE APX_SCALE
#define IMG_C 1
#define IMG_H (FRAME_H / PIXEL_SCALE)
#define IMG_W (FRAME_W / PIXEL_SCALE)
#define DENSE_PIXELS 0
#define USE_PATCHES 0  // flashrl/env/common.h's default: scores drawn as box cells, no overlays
#else
#define USE_PIXELS 0
#endif
#pragma push_macro("WHITE")
#undef WHITE
#define inline __device__ __host__ inline
#include "flashrl/atari_pong/atari_pong.h"
#undef inline
#pragma pop_macro("WHITE")

#define ACT_SIZES {3}
#define NUM_ATNS 1
#ifdef ATARI_PONG_PIXELS
#define OBS_SIZE (IMG_H * IMG_W)
#define BPX_W IMG_W
#define BPX_H IMG_H
#define APONG_LANES 32
#else
#define OBS_SIZE N_RAW_OBS
#define APONG_LANES 1
#endif
#define APONG_BLOCK 256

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

// Log first and the trainer-facing fields as in the CPU Env contract.
typedef struct Env {
    Log log;
    Agent agents[1];
    int num_agents;
    int tag;
    int boundary_reached;
    EnvRam ram;
    unsigned int rng;  // env index: the seed of its random stream
    unsigned int nstep;
    float ep_return;
    int ep_length;
#ifdef ATARI_PONG_PIXELS
    int box_n;                          // cells the last frame drew in boxes
    int box_idx[MAX_SPARSE_PIXEL_OBS];  // their pixel indices
#endif
} Env;

__constant__ EnvConfig d_acfg;

// FlashRL draws rand[0] per env and step from torch.rand; here a counter hash
// of (env, step) with the same 24-bit resolution tick_rand reads.
__host__ __device__ static float apong_rand(unsigned int index, unsigned int step) {
    unsigned int h = index * 0x9E3779B9u ^ (step + 1) * 0x85EBCA6Bu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h >> 8) * (1.0f / 16777216.0f);
}

// One agent step: FlashRL's env_step (frameskip ticks, sticky actions, reset
// at game over), plus PufferLib's episode log. points_diff is the score.
__host__ __device__ static void apong_step(EnvConfig* c, Env* e, float act, float* reward,
        float* terminal) {
    float rand = apong_rand(e->rng, e->nstep);
    e->nstep += 1;
    signed char done = 0;
    float metric = 0;
    env_step(c, &e->ram, &act, &rand, reward, &done, &metric);
    e->ep_return += *reward;
    e->ep_length += 1;
    *terminal = done;
    if (done) {
        e->log.score += metric;
        e->log.perf += metric > 0;
        e->log.episode_return += e->ep_return;
        e->log.episode_length += e->ep_length;
        e->log.n += 1;
        e->ep_return = 0;
        e->ep_length = 0;
    }
}

#ifdef ATARI_PONG_PIXELS
// -DRENDER_BG_SUB (research/render_less amendment 17): every pixel is written
// as its gray level minus the static background's (d_apong_bgf, filled by
// apong_bg_kernel), in float, then rounded to bf16 once. Cells outside the box
// cells equal the background bit for bit, so they are exactly 0. Without the
// flag APX_OUT is the plain write, token for token.
#ifdef RENDER_BG_SUB
__device__ float d_apong_bgf[OBS_SIZE];
#define APX_OUT(i, v) __float2bfloat16(__fsub_rn(v, __ldg(&d_apong_bgf[i])))
#else
#define APX_OUT(i, v) __float2bfloat16(v)
#endif
#endif

__device__ static void apong_observe(Env* e, obs_t* obs, int lane) {
#ifdef ATARI_PONG_PIXELS
    PixelCtx px = pixel_ctx(&e->ram.obs);
    for (int i = lane; i < OBS_SIZE; i += APONG_LANES) {
        float v = pixel_at(px, 0, i / IMG_W, i % IMG_W);
        obs[i] = APX_OUT(i, (v + 1.0f) * 127.5f);
    }
#else
    float o[N_RAW_OBS];
    env_ram_obs(&d_acfg, &e->ram.obs, 0, o);
    for (int i = 0; i < N_RAW_OBS; i++) {
        obs[i] = __float2bfloat16(o[i]);
    }
#endif
}

#ifdef ATARI_PONG_PIXELS
// The static background (no paddles, ball or digits) in obs encoding: all 0
// under RENDER_BG_SUB, where d_apong_bgf keeps its gray levels.
__device__ obs_t d_apong_bg[OBS_SIZE];

__global__ void apong_bg_kernel(void) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < OBS_SIZE) {
        float v = pixel_at(background_ctx(-1, -1), 0, i / IMG_W, i % IMG_W);
#ifdef RENDER_BG_SUB
        float g = (v + 1.0f) * 127.5f;
        d_apong_bgf[i] = g;
        d_apong_bg[i] = __float2bfloat16(__fsub_rn(g, g));
#else
        d_apong_bg[i] = __float2bfloat16((v + 1.0f) * 127.5f);
#endif
    }
}

// Whole warp (32 lanes of one env). Full frame, then record its box cells.
__device__ static void apong_observe_full(Env* e, obs_t* obs, int lane, float* vals) {
    apong_observe(e, obs, lane);
    int n = env_sparse_pixel_obs_warp(&d_acfg, &e->ram.obs, 0, lane, e->box_idx, vals,
        MAX_SPARSE_PIXEL_OBS);
    if (lane == 0) {
        e->box_n = n;
    }
    __syncwarp();
}

// Whole warp. Last frame's box cells back to the background, then this frame's
// box cells: equal to apong_observe bit for bit (cells outside the boxes get
// only zero coverage terms there), checked by atari_pong_check.
__device__ static void apong_observe_boxes(Env* e, obs_t* obs, int lane, float* vals) {
#ifdef APONG_DENSE_RENDER
    apong_observe_full(e, obs, lane, vals);
#else
    int n_old = e->box_n;
    for (int j = lane; j < n_old; j += APONG_LANES) {
        int i = e->box_idx[j];
        obs[i] = d_apong_bg[i];
    }
    __syncwarp();
    int n = env_sparse_pixel_obs_warp(&d_acfg, &e->ram.obs, 0, lane, e->box_idx, vals,
        MAX_SPARSE_PIXEL_OBS);
    for (int j = lane; j < n; j += APONG_LANES) {
        obs[e->box_idx[j]] = APX_OUT(e->box_idx[j], (vals[j] + 1.0f) * 127.5f);
    }
    if (lane == 0) {
        e->box_n = n;
    }
    __syncwarp();
#endif
}

// Dense render of every env's current state into out (for the bit-identity check).
__global__ void apong_dense_kernel(Env* envs, obs_t* out, int n) {
    int thr = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = thr / APONG_LANES, lane = thr - idx * APONG_LANES;
    if (idx < n) {
        apong_observe(&envs[idx], out + (long)idx * OBS_SIZE, lane);
    }
}
#endif

// APONG_LANES threads per env. No early return before __syncwarp: a partial
// warp would deadlock.
__global__ void apong_reset_kernel(Env* envs, obs_t* obs, float* rewards, float* terminals,
        int n) {
    int thr = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = thr / APONG_LANES, lane = thr - idx * APONG_LANES;
    if (idx < n && lane == 0) {
        Env* e = &envs[idx];
        float rand = 0;
        env_reset(&d_acfg, &e->ram, &rand);
        e->ep_return = 0;
        e->ep_length = 0;
        rewards[idx] = 0;
        terminals[idx] = 0;
    }
    __syncwarp();
#ifdef ATARI_PONG_PIXELS
    __shared__ float vals[APONG_BLOCK / APONG_LANES][MAX_SPARSE_PIXEL_OBS];
    if (idx < n) {
        apong_observe_full(&envs[idx], obs + (long)idx * OBS_SIZE, lane,
            vals[threadIdx.x / APONG_LANES]);
    }
#else
    if (idx < n) {
        apong_observe(&envs[idx], obs + (long)idx * OBS_SIZE, lane);
    }
#endif
}

__global__ void apong_step_kernel(Env* __restrict__ envs, const float* __restrict__ actions,
        obs_t* __restrict__ obs, float* __restrict__ rewards, float* __restrict__ terminals,
        int n) {
    int thr = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = thr / APONG_LANES, lane = thr - idx * APONG_LANES;
    if (idx < n && lane == 0) {
        EnvConfig c = d_acfg;
        apong_step(&c, &envs[idx], actions[(long)idx * NUM_ATNS], &rewards[idx], &terminals[idx]);
    }
    __syncwarp();
#ifdef ATARI_PONG_PIXELS
    __shared__ float vals[APONG_BLOCK / APONG_LANES][MAX_SPARSE_PIXEL_OBS];
    if (idx < n) {
        apong_observe_boxes(&envs[idx], obs + (long)idx * OBS_SIZE, lane,
            vals[threadIdx.x / APONG_LANES]);
    }
#else
    if (idx < n) {
        apong_observe(&envs[idx], obs + (long)idx * OBS_SIZE, lane);
    }
#endif
}

static struct {
    Env* envs;
    int n;
    obs_t* observations;
    float* actions;
    float* rewards;
    float* terminals;
    cudaStream_t stream;
    EnvConfig cfg;
    int window;
} g_apong;

static int apong_grid(int n) {
    return (n * APONG_LANES + APONG_BLOCK - 1) / APONG_BLOCK;
}

static EnvConfig apong_config(Dict* kw) {
    EnvConfig c = {
        .frameskip_min = (int)dict_get(kw, "frameskip_min"),
        .frameskip_max = (int)dict_get(kw, "frameskip_max"),
        .repeat_action_probability = dict_get(kw, "repeat_action_probability"),
        .win_score = (int)dict_get(kw, "win_score"),
    };
    assert(c.frameskip_min >= 1 && c.frameskip_min < c.frameskip_max && c.win_score < 100);
    return c;
}

// Trainer create: device Env array, env i hashes its randoms from index i.
Env* puf_vec_create(int n, Dict* kw, obs_t* observations, float* actions, float* rewards,
        float* terminals) {
    g_apong.cfg = apong_config(kw);
    cudaMemcpyToSymbol(d_acfg, &g_apong.cfg, sizeof(EnvConfig));
#ifdef ATARI_PONG_PIXELS
    static_assert(APONG_LANES == 32, "box rendering uses one full warp per env");
    apong_bg_kernel<<<(OBS_SIZE + 255) / 256, 256>>>();
#endif
    Env* host = (Env*)calloc(n, sizeof(Env));
    unsigned int env_seed = puf_env_seed();
    for (int i = 0; i < n; i++) {
        host[i].rng = puf_env_stream(env_seed, i, i);
        host[i].num_agents = 1;
    }
    cudaMalloc((void**)&g_apong.envs, n * sizeof(Env));
    cudaMemcpy(g_apong.envs, host, n * sizeof(Env), cudaMemcpyHostToDevice);
    free(host);
    g_apong.n = n;
    g_apong.observations = observations;
    g_apong.actions = actions;
    g_apong.rewards = rewards;
    g_apong.terminals = terminals;
    return g_apong.envs;
}

void puf_bind_stream(cudaStream_t stream) {
    g_apong.stream = stream;
}

void puf_init(Env* env, Dict*) {
    env->num_agents = 1;
}

void puf_reset(Env* env) {
    apong_reset_kernel<<<apong_grid(g_apong.n), APONG_BLOCK, 0, g_apong.stream>>>(
        g_apong.envs, g_apong.observations, g_apong.rewards, g_apong.terminals, g_apong.n);
}

void puf_step(Env* env) {
    apong_step_kernel<<<apong_grid(g_apong.n), APONG_BLOCK, 0, g_apong.stream>>>(
        g_apong.envs, g_apong.actions, g_apong.observations, g_apong.rewards,
        g_apong.terminals, g_apong.n);
}

void puf_close(Env* env) {
    if (g_apong.window) {
        CloseWindow();
        g_apong.window = 0;
    }
    cudaFree(g_apong.envs);
    g_apong.envs = NULL;
}

// Copies env 0 to the host and draws FlashRL's shapes (shape_at) at 3x.
void puf_render(Env* env) {
    cudaStreamSynchronize(g_apong.stream);
    Env h;
    cudaMemcpy(&h, g_apong.envs, sizeof(Env), cudaMemcpyDeviceToHost);
    const int s = 3;
    if (!g_apong.window) {
        InitWindow(FRAME_W * s, FRAME_H * s, "PufferLib Atari Pong (FlashRL env, GPU)");
        SetTargetFPS(15);
        g_apong.window = 1;
    }
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    PixelCtx c;
    memset(&c, 0, sizeof(c));
    float paddle_rows[2] = {h.ram.obs.paddle_row_left, paddle_row_right(h.ram.obs.paddle_rom_y_right)};
    for (int side = 0; side < 2; side++) {
        int top = (int)(paddle_rows[side] + .5f) - PADDLE_H / 2;
        c.paddle_row0[side] = maxi(top, FIELD_ROW0);
        c.paddle_row1[side] = mini(top + PADDLE_H, FIELD_ROW1);
        c.score[side] = h.ram.obs.score[side];
    }
    float row = h.ram.obs.ball_row, col = h.ram.obs.ball_col;
    float row_max = h.ram.obs.ball_phase > 0 ? FIELD_ROW0 : FIELD_ROW1;
    for (int p = 0; p < 3; p++) {
        c.ball[p][0] = clampf(row, FIELD_ROW0, row_max);
        c.ball[p][1] = clampf(row + BALL_H, FIELD_ROW0, row_max);
        c.ball[p][2] = col;
        c.ball[p][3] = col + BALL_W;
    }
    BeginDrawing();
    for (int r = 0; r < FRAME_H; r++) {
        for (int q = 0; q < FRAME_W; q++) {
            const float* rgb = palette(shape_at(c, r, q));
            DrawRectangle(q * s, r * s, s, s,
                (Color){(unsigned char)rgb[0], (unsigned char)rgb[1], (unsigned char)rgb[2], 255});
        }
    }
    EndDrawing();
    puf_web_vsync();
}

#endif
