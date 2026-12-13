// Pong pixel-obs parity and frame checks (research/render_less).
//
// Build twice from the same source (see run_pong_parity.sh):
//   stock : records a scripted action trace with the full sim state per step
//   pixels: -DPONG_PIXELS replays the recorded actions, checks the sim state
//           matches bit for bit, then checks the frame: every byte written,
//           post-point and post-episode frames equal the reset frame, paddle
//           and ball interiors at their exact gray level, and an independent
//           supersampled reference.
// Also a single-thread microbenchmark of puf_step (sim + obs write).
//
// The stock trace (with float obs and the final per-env logs) and the pixel
// build's per-frame hashes are also the reference for the GPU env
// (pong_gpu_check.cu).
//
// Usage: pong_parity record <trace> | pong_parity replay <trace> <frame_dir> [hashes]
//        | pong_parity bench
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pong.h"

#define NUM_ENVS 64
#define NUM_STEPS 20000

typedef struct {
    float paddle_yl, paddle_yr, ball_x, ball_y, ball_vx, ball_vy;
    uint32_t score_l, score_r, rng;
    int32_t tick, n_bounces;
    float action, reward, terminal;
    float obs[8];  // stock build only (record); zero in the pixel build
} StepRec;

static uint32_t fnv1a(const void* p, size_t n, uint32_t h) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}

typedef struct {
    Env env;
    obs_t* obs;
    float action, reward, terminal;
} Slot;

static Dict* load_env_cfg(void) {
    static Ini ini;
    memset(&ini, 0, sizeof(ini));
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/pong.ini");
    return puf_ini_section(&ini, "env", 0);
}

static void make_envs(Slot* s, int n, Dict* cfg) {
    for (int i = 0; i < n; i++) {
        memset(&s[i].env, 0, sizeof(Env));
        s[i].obs = (obs_t*)calloc(OBS_SIZE, sizeof(obs_t));
        s[i].env.rng = i;  // same as the trainer's vec init
        puf_init(&s[i].env, cfg);
        Agent* a = &s[i].env.agents[0];
        a->observations = s[i].obs;
        a->actions = &s[i].action;
        a->rewards = &s[i].reward;
        a->terminals = &s[i].terminal;
        puf_reset(&s[i].env);
    }
}

static void fill_rec(StepRec* r, Env* e, float action, float reward, float terminal) {
    memset(r, 0, sizeof(*r));
#ifndef PONG_PIXELS
    memcpy(r->obs, e->agents[0].observations, sizeof(r->obs));
#endif
    r->paddle_yl = e->paddle_yl;
    r->paddle_yr = e->paddle_yr;
    r->ball_x = e->ball_x;
    r->ball_y = e->ball_y;
    r->ball_vx = e->ball_vx;
    r->ball_vy = e->ball_vy;
    r->score_l = e->score_l;
    r->score_r = e->score_r;
    r->rng = e->rng;
    r->tick = e->tick;
    r->n_bounces = e->n_bounces;
    r->action = action;
    r->reward = reward;
    r->terminal = terminal;
}

// Scripted controllers (stock build only; the tracker reads sim state to get
// rallies and both players scoring, the pixel build only replays actions).
static float script_action(int env_idx, int t, Env* e, uint32_t* lcg) {
    *lcg = *lcg * 1664525u + 1013904223u;
    uint32_t r = *lcg >> 8;
    switch (env_idx % 4) {
    case 0:  // uniform random
        return (float)(r % 3);
    case 1:  // sticky random: hold an action for 1..16 steps
        return (float)(((t + env_idx) / (1 + (env_idx % 16))) % 3);
    default: {  // track the ball (action 1 moves paddle_yr up in y), noisy on case 3
        float paddle_c = e->paddle_yr + e->paddle_height * 0.5f;
        float ball_c = e->ball_y + e->ball_height * 0.5f;
        if ((env_idx % 4) == 3 && r % 6 == 0) return (float)(r % 3);
        if (ball_c > paddle_c + 8.0f) return 1.0f;
        if (ball_c < paddle_c - 8.0f) return 2.0f;
        return 0.0f;
    }
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#ifndef PONG_PIXELS
static int record(const char* path) {
    Dict* cfg = load_env_cfg();
    Slot* s = (Slot*)calloc(NUM_ENVS, sizeof(Slot));
    make_envs(s, NUM_ENVS, cfg);
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    uint32_t lcg[NUM_ENVS];
    for (int i = 0; i < NUM_ENVS; i++) lcg[i] = 12345u + 7919u * i;
    long episodes = 0, wins = 0, losses = 0;
    uint32_t h = 2166136261u;
    for (int t = 0; t < NUM_STEPS; t++) {
        for (int i = 0; i < NUM_ENVS; i++) {
            s[i].action = script_action(i, t, &s[i].env, &lcg[i]);
            float act = s[i].action;
            puf_step(&s[i].env);
            StepRec r;
            fill_rec(&r, &s[i].env, act, s[i].reward, s[i].terminal);
            fwrite(&r, sizeof(r), 1, f);
            h = fnv1a(&r, sizeof(r), h);
            episodes += s[i].terminal > 0;
            wins += s[i].reward > 0;
            losses += s[i].reward < 0;
        }
    }
    for (int i = 0; i < NUM_ENVS; i++) {
        fwrite(&s[i].env.log, sizeof(Log), 1, f);
    }
    fclose(f);
    printf("record: envs=%d steps=%d episodes=%ld points_won=%ld points_lost=%ld trace_hash=%08x\n",
        NUM_ENVS, NUM_STEPS, episodes, wins, losses, h);
    return 0;
}
#else
// Independent reference: SSxSS point samples per output pixel, painter's order
// (bg, left paddle, right paddle, ball), in game coordinates. A float edge is
// misplaced by <= 1/(2*SS) pixel, so <= 236/256 levels per edge at SS 128.
#define REF_SS 128
static int inside(float x, float y, float x0, float y0, float w, float h) {
    return x >= x0 && x < x0 + w && y >= y0 && y < y0 + h;
}

static void ref_render(Env* e, unsigned char* out) {
    float pw = e->paddle_width, ph = e->paddle_height;
    for (int py = 0; py < PPX_H; py++) {
        for (int px = 0; px < PPX_W; px++) {
            double acc = 0.0;
            for (int sy = 0; sy < REF_SS; sy++) {
                float y = (py + (sy + 0.5f) / REF_SS) * PPX_SCALE;
                for (int sx = 0; sx < REF_SS; sx++) {
                    float fx = (px + (sx + 0.5f) / REF_SS) * PPX_SCALE;
                    float x = fx - pw;  // game x: the frame starts one paddle left of 0
                    int v = PPX_BG;
                    if (fx < PPX_SRC_W && y < PPX_SRC_H) {
                        if (inside(x, y, -pw, e->paddle_yl, pw, ph)) v = PPX_LEFT;
                        if (inside(x, y, e->width, e->paddle_yr, pw, ph)) v = PPX_RIGHT;
                        if (inside(x, y, e->ball_x, e->ball_y, e->ball_width, e->ball_height))
                            v = PPX_BALL;
                    }
                    acc += v;
                }
            }
            out[py * PPX_W + px] = (unsigned char)(acc / (REF_SS * REF_SS) + 0.5);
        }
    }
}

static void write_pgm(const char* dir, const char* name, const unsigned char* img) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.pgm", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P5\n%d %d\n255\n", PPX_W, PPX_H);
    fwrite(img, 1, OBS_SIZE, f);
    fclose(f);
}

// Output pixel (px, py) lies fully inside the frame-space rect [x0, x1) x [y0, y1).
static int pixel_inside(float x0, float y0, float x1, float y1, int px, int py) {
    return px * PPX_SCALE >= x0 && (px + 1) * PPX_SCALE <= x1
        && py * PPX_SCALE >= y0 && (py + 1) * PPX_SCALE <= y1;
}

static int pixel_overlaps(float x0, float y0, float x1, float y1, int px, int py) {
    return x0 < (px + 1) * PPX_SCALE && x1 > px * PPX_SCALE
        && y0 < (py + 1) * PPX_SCALE && y1 > py * PPX_SCALE;
}

static int replay(const char* path, const char* frame_dir, const char* hash_path) {
    Dict* cfg = load_env_cfg();
    Slot* s = (Slot*)calloc(NUM_ENVS, sizeof(Slot));
    make_envs(s, NUM_ENVS, cfg);
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    printf("pixels: %dx%d (scale %d) = %d bytes/obs, uint8, 1 channel, row-major [y][x]\n",
        PPX_W, PPX_H, PPX_SCALE, OBS_SIZE);

    // Reset frame: paddles centred, ball at width/5. Independent of rng (only
    // ball_vy is random), and the same after a point (scores are not drawn).
    Slot fresh;
    make_envs(&fresh, 1, cfg);
    unsigned char reset_frame[OBS_SIZE];
    memcpy(reset_frame, fresh.obs, OBS_SIZE);
    write_pgm(frame_dir, "reset", reset_frame);

    long state_mismatch = 0, first_bad = -1, init_bad = 0;
    long point_checked = 0, point_bad = 0, episodes = 0;
    long stale_bad = 0, cover_bad = 0, layout_checked = 0, layout_bad = 0;
    long ref_frames = 0, ref_px_diff1 = 0;
    double ref_abs_sum = 0;
    int ref_max = 0, dumped = 0;
    FILE* hf = hash_path ? fopen(hash_path, "wb") : NULL;
    for (int i = 0; i < NUM_ENVS; i++) {
        if (memcmp(s[i].obs, reset_frame, OBS_SIZE) != 0) init_bad++;
        uint32_t fh = fnv1a(s[i].obs, OBS_SIZE, 2166136261u);
        if (hf) fwrite(&fh, sizeof(fh), 1, hf);
    }
    uint32_t h = 2166136261u;
    unsigned char a[OBS_SIZE], b[OBS_SIZE], ref[OBS_SIZE];
    for (int t = 0; t < NUM_STEPS; t++) {
        for (int i = 0; i < NUM_ENVS; i++) {
            StepRec want, got;
            if (fread(&want, sizeof(want), 1, f) != 1) {
                fprintf(stderr, "trace too short\n");
                return 1;
            }
            s[i].action = want.action;
            puf_step(&s[i].env);
            Env* e = &s[i].env;
            fill_rec(&got, e, want.action, s[i].reward, s[i].terminal);
            memcpy(got.obs, want.obs, sizeof(got.obs));
            h = fnv1a(&got, sizeof(got), h);
            uint32_t fh = fnv1a(s[i].obs, OBS_SIZE, 2166136261u);
            if (hf) fwrite(&fh, sizeof(fh), 1, hf);
            if (memcmp(&got, &want, sizeof(got)) != 0) {
                if (first_bad < 0) first_bad = (long)t * NUM_ENVS + i;
                state_mismatch++;
            }
            // Every step: the obs is the render of the final sub-frame state
            // (puf_step renders once, after the frameskip loop).
            ppx_render(e, a);
            if (memcmp(a, s[i].obs, OBS_SIZE) != 0) stale_bad++;
            // A point (or episode end) resets the round: frame == reset frame.
            if (s[i].reward != 0) {
                point_checked++;
                episodes += s[i].terminal > 0;
                if (memcmp(s[i].obs, reset_frame, OBS_SIZE) != 0) point_bad++;
            }
            // Sampled heavier checks: every 97th step of every 5th env.
            if (i % 5 != 0 || t % 97 != 0) continue;
            memset(a, 0x00, OBS_SIZE); ppx_render(e, a);
            memset(b, 0xFF, OBS_SIZE); ppx_render(e, b);
            if (memcmp(a, b, OBS_SIZE) != 0) cover_bad++;
            // Interiors: a pixel fully inside a paddle and not touched by the
            // ball has exactly the paddle level; fully inside the ball, 255.
            float pw = e->paddle_width, ph = e->paddle_height;
            float bx0 = pw + e->ball_x, by0 = e->ball_y;
            float bx1 = bx0 + e->ball_width, by1 = by0 + e->ball_height;
            float rects[2][4] = {
                {0, e->paddle_yl, pw, e->paddle_yl + ph},
                {pw + e->width, e->paddle_yr, 2 * pw + e->width, e->paddle_yr + ph},
            };
            for (int py = 0; py < PPX_H; py++) {
                for (int px = 0; px < PPX_W; px++) {
                    int want_v = -1;
                    for (int k = 0; k < 2; k++)
                        if (pixel_inside(rects[k][0], rects[k][1], rects[k][2], rects[k][3], px, py)
                            && !pixel_overlaps(bx0, by0, bx1, by1, px, py))
                            want_v = k == 0 ? PPX_LEFT : PPX_RIGHT;
                    if (pixel_inside(bx0, by0, bx1, by1, px, py)) want_v = PPX_BALL;
                    if (want_v < 0) continue;
                    layout_checked++;
                    if (a[py * PPX_W + px] != want_v) layout_bad++;
                }
            }
            if (t % (97 * 16) == 0) {
                ref_render(e, ref);
                ref_frames++;
                for (int p = 0; p < OBS_SIZE; p++) {
                    int d = abs((int)ref[p] - (int)a[p]);
                    ref_abs_sum += d;
                    if (d > ref_max) ref_max = d;
                    ref_px_diff1 += d > 1;
                }
                if (dumped < 6 && t > 0) {
                    char name[64];
                    snprintf(name, sizeof(name), "frame_env%02d_t%05d", i, t);
                    write_pgm(frame_dir, name, a);
                    dumped++;
                }
            }
        }
    }
    fclose(f);
    if (hf) fclose(hf);
    long ref_px = ref_frames * OBS_SIZE;
    double ref_mean = ref_px ? ref_abs_sum / ref_px : 0.0;
    printf("replay: envs=%d steps=%d episodes=%ld trace_hash=%08x\n",
        NUM_ENVS, NUM_STEPS, episodes, h);
    printf("sim parity: %ld/%ld step records differ (first at %ld)\n",
        state_mismatch, (long)NUM_ENVS * NUM_STEPS, first_bad);
    printf("initial frames: %ld/%d differ from the reset frame\n", init_bad, NUM_ENVS);
    printf("obs == render(final state): %ld/%ld frames differ\n",
        stale_bad, (long)NUM_ENVS * NUM_STEPS);
    printf("point/episode -> reset frame: %ld/%ld differ\n", point_bad, point_checked);
    printf("write coverage: %ld sampled frames depend on prior buffer contents\n", cover_bad);
    printf("interiors: %ld/%ld paddle/ball interior pixels wrong\n", layout_bad, layout_checked);
    printf("vs %dx%d supersampled reference: %ld frames, mean |d|=%.4f, max |d|=%d, px |d|>1: %.4f%%\n",
        REF_SS, REF_SS, ref_frames, ref_mean, ref_max,
        ref_px ? 100.0 * ref_px_diff1 / ref_px : 0.0);
    // Two float edges in one pixel: <= 2 * 236/256 levels, plus rounding.
    int ref_ok = ref_frames > 0 && ref_max <= 3 && ref_mean < 0.05;
    printf("reference tolerance (max<=3, mean<0.05): %s\n", ref_ok ? "ok" : "FAIL");
    int ok = state_mismatch == 0 && init_bad == 0 && stale_bad == 0 && point_bad == 0
        && point_checked > 0 && cover_bad == 0 && layout_bad == 0 && layout_checked > 0 && ref_ok;
    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}
#endif

static int bench(void) {
    Dict* cfg = load_env_cfg();
    const int n = 256, steps = 4000;
    Slot* s = (Slot*)calloc(n, sizeof(Slot));
    make_envs(s, n, cfg);
    uint32_t lcg[256];
    for (int i = 0; i < n; i++) lcg[i] = 1u + i;
    for (int t = 0; t < 200; t++)
        for (int i = 0; i < n; i++) {
            s[i].action = script_action(i, t, &s[i].env, &lcg[i]);
            puf_step(&s[i].env);
        }
    double t0 = now_s();
    for (int t = 0; t < steps; t++)
        for (int i = 0; i < n; i++) {
            s[i].action = script_action(i, t, &s[i].env, &lcg[i]);
            puf_step(&s[i].env);
        }
    double ns_step = (now_s() - t0) * 1e9 / ((double)n * steps);
    double t1 = now_s();
    for (int t = 0; t < steps; t++)
        for (int i = 0; i < n; i++) compute_observations(&s[i].env);
    double ns_obs = (now_s() - t1) * 1e9 / ((double)n * steps);
#ifdef PONG_PIXELS
    const char* mode = "pixels";
#else
    const char* mode = "stock";
#endif
    printf("bench[%s]: obs_bytes=%zu  puf_step=%.1f ns/agent-step (frameskip %d)  "
        "obs_write_only=%.1f ns\n", mode, OBS_SIZE * sizeof(obs_t), ns_step,
        s[0].env.frameskip, ns_obs);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) return bench();
#ifndef PONG_PIXELS
    if (argc >= 3 && strcmp(argv[1], "record") == 0) return record(argv[2]);
#else
    if (argc >= 4 && strcmp(argv[1], "replay") == 0)
        return replay(argv[2], argv[3], argc >= 5 ? argv[4] : NULL);
#endif
    fprintf(stderr, "usage: record <trace> (stock) | replay <trace> <dir> [hashes] (pixels) | bench\n");
    return 1;
}
