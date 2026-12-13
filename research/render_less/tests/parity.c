// Breakout pixel-obs parity and layout checks (research/render_less).
//
// Build twice from the same source (see run_parity.sh):
//   stock : records a scripted action trace with the full sim state per step
//   pixels: -DBREAKOUT_PIXELS replays the recorded actions, checks the sim state
//           matches bit for bit, then checks the frame (coverage, layout, resets,
//           reference supersampler, crop == direct-window render).
// Also a single-thread microbenchmark of puf_step (sim + obs write), and, in
// the pixel build, of the full render alone. The pixel build renders
// incrementally (dirty regions) unless built with -DBPX_FULL_RENDER; replay
// checks every step's incremental frame against a stateless full render.
//
// Usage: parity record <trace> | parity replay <trace> <frame_dir> | parity bench
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "breakout.h"

#define NUM_ENVS 64
#define NUM_STEPS 20000

typedef struct {
    float paddle_x, paddle_width, ball_x, ball_y, ball_vx, ball_vy, ball_speed;
    int32_t score, num_balls, balls_fired, tick, hits;
    uint32_t brick_hash;
    float action, reward, terminal;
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
    puf_ini_load_file(&ini, "config/breakout.ini");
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
    r->paddle_x = e->paddle_x;
    r->paddle_width = e->paddle_width;
    r->ball_x = e->ball_x;
    r->ball_y = e->ball_y;
    r->ball_vx = e->ball_vx;
    r->ball_vy = e->ball_vy;
    r->ball_speed = e->ball_speed;
    r->score = e->score;
    r->num_balls = e->num_balls;
    r->balls_fired = e->balls_fired;
    r->tick = e->tick;
    r->hits = e->hits;
    r->brick_hash = fnv1a(e->brick_states, e->num_bricks * sizeof(float), 2166136261u);
    r->action = action;
    r->reward = reward;
    r->terminal = terminal;
}

// Scripted controllers (stock build only; reads sim state to get long rallies
// and brick hits, but the pixel build only replays the recorded actions).
static float script_action(int env_idx, int t, Env* e, uint32_t* lcg) {
    *lcg = *lcg * 1664525u + 1013904223u;
    uint32_t r = *lcg >> 8;
    switch (env_idx % 4) {
    case 0:  // uniform random
        return (float)(r % 3);
    case 1:  // sticky random: hold an action for 1..16 steps
        return (float)(((t + env_idx) / (1 + (env_idx % 16))) % 3);
    default: {  // track the ball, with noise on case 3
        float paddle_c = e->paddle_x + e->paddle_width * 0.5f;
        float ball_c = e->ball_x + e->ball_width * 0.5f;
        if ((env_idx % 4) == 3 && r % 10 == 0) return (float)(r % 3);
        if (ball_c < paddle_c - 4.0f) return LEFT;
        if (ball_c > paddle_c + 4.0f) return RIGHT;
        return 0.0f;
    }
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#ifndef BREAKOUT_PIXELS
static int record(const char* path) {
    Dict* cfg = load_env_cfg();
    Slot* s = (Slot*)calloc(NUM_ENVS, sizeof(Slot));
    make_envs(s, NUM_ENVS, cfg);
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    uint32_t lcg[NUM_ENVS];
    for (int i = 0; i < NUM_ENVS; i++) lcg[i] = 12345u + 7919u * i;
    long episodes = 0, bricks = 0;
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
            bricks += s[i].reward > 0;
        }
    }
    fclose(f);
    printf("record: envs=%d steps=%d episodes=%ld brick_hits=%ld trace_hash=%08x\n",
        NUM_ENVS, NUM_STEPS, episodes, bricks, h);
    return 0;
}
#else
// Independent reference: SSxSS point samples per output pixel, painter's order
// (bg, paddle, ball, bricks), bricks looked up from the grid formula.
// REF_SS is the smallest multiple of BPX_SCALE >= 96 (96 at scales 6, 8, 12,
// 16, 24; 100 at 20): a whole number of samples per source unit puts
// integer-coordinate edges (bricks, paddle y) exactly between samples, so only
// float edges (ball, paddle x) carry sampling error.
#define REF_SS ((96 + BPX_SCALE - 1) / BPX_SCALE * BPX_SCALE)
static void ref_render(Env* e, unsigned char* out) {
    for (int py = 0; py < BPX_H; py++) {
        for (int px = 0; px < BPX_W; px++) {
            double acc = 0.0;
            for (int sy = 0; sy < REF_SS; sy++) {
                float y = (py + (sy + 0.5f) / REF_SS) * BPX_SCALE;
                for (int sx = 0; sx < REF_SS; sx++) {
                    float x = (px + (sx + 0.5f) / REF_SS) * BPX_SCALE;
                    int v = BPX_BG;
                    if (x >= BPX_SRC_W || y >= BPX_SRC_H) {  // padding past the game area
                        acc += v;
                        continue;
                    }
                    if (x >= e->paddle_x && x < e->paddle_x + e->paddle_width
                        && y >= e->paddle_y && y < e->paddle_y + e->paddle_height)
                        v = BPX_PADDLE;
                    if (x >= e->ball_x && x < e->ball_x + e->ball_width
                        && y >= e->ball_y && y < e->ball_y + e->ball_height)
                        v = BPX_BALL;
                    int col = (int)floorf(x / e->brick_width);
                    int row = (int)floorf((y - Y_OFFSET) / e->brick_height);
                    if (row >= 0 && row < e->brick_rows && col >= 0 && col < e->brick_cols
                        && e->brick_states[row * e->brick_cols + col] != 1.0f)
                        v = BPX_BRICK[row % 6];
                    acc += v;
                }
            }
            out[py * BPX_W + px] = (unsigned char)(acc / (REF_SS * REF_SS) + 0.5);
        }
    }
}

static void write_pgm(const char* dir, const char* name, const unsigned char* img,
        int w, int h) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.pgm", dir, name);
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P5\n%d %d\n255\n", w, h);
    fwrite(img, 1, (size_t)w * h, f);
    fclose(f);
}

static int ball_overlaps_pixel(Env* e, int px, int py) {
    float x0 = px * BPX_SCALE, y0 = py * BPX_SCALE;
    float x1 = x0 + BPX_SCALE, y1 = y0 + BPX_SCALE;
    return e->ball_x < x1 && e->ball_x + e->ball_width > x0
        && e->ball_y < y1 && e->ball_y + e->ball_height > y0;
}

// Output pixel (px, py) lies fully inside the rect: its value is exactly the
// rect's level (scale 6 places every brick and paddle centre pixel so).
static int pixel_inside(float x, float y, float w, float h, int px, int py) {
    return px * BPX_SCALE >= x && (px + 1) * BPX_SCALE <= x + w
        && py * BPX_SCALE >= y && (py + 1) * BPX_SCALE <= y + h;
}

static int replay(const char* path, const char* frame_dir) {
    Dict* cfg = load_env_cfg();
    Slot* s = (Slot*)calloc(NUM_ENVS, sizeof(Slot));
    make_envs(s, NUM_ENVS, cfg);
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    printf("pixels: %dx%d (scale %d) = %d bytes/obs, uint8, 1 channel, row-major [y][x]\n",
        BPX_W, BPX_H, BPX_SCALE, OBS_SIZE);

    // Reference post-reset frame (independent of rng: ball launches on the
    // first step after a reset).
    Slot fresh;
    make_envs(&fresh, 1, cfg);
    unsigned char reset_frame[OBS_SIZE];
    memcpy(reset_frame, fresh.obs, OBS_SIZE);
    write_pgm(frame_dir, "reset", reset_frame, BPX_W, BPX_H);

    long state_mismatch = 0, first_bad = -1, reset_checked = 0, reset_bad = 0;
    long cover_bad = 0, layout_checked = 0, layout_bad = 0;
    long crop_checked = 0, crop_bad = 0;
    long dirty_checked = 0, dirty_bad = 0, dirty_first_bad = -1;
    long ref_frames = 0, ref_px_diff1 = 0, ref_px_diff8 = 0;
    double ref_abs_sum = 0;
    int ref_max = 0;
    long episodes = 0;
    long init_bad = 0;
    for (int i = 0; i < NUM_ENVS; i++) {
        if (memcmp(s[i].obs, reset_frame, OBS_SIZE) != 0) init_bad++;
    }
    uint32_t h = 2166136261u;
    unsigned char a[OBS_SIZE], b[OBS_SIZE], ref[OBS_SIZE], win[OBS_SIZE];
    uint32_t lcg = 99u;
    int dumped = 0;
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
            h = fnv1a(&got, sizeof(got), h);
            if (memcmp(&got, &want, sizeof(got)) != 0) {
                if (first_bad < 0) first_bad = (long)t * NUM_ENVS + i;
                state_mismatch++;
            }
            // 0) every step: the incrementally (dirty-region) updated obs equals
            // a stateless full render of the same state, byte for byte.
            bpx_render(e, a);
            dirty_checked++;
            if (memcmp(a, s[i].obs, OBS_SIZE) != 0) {
                if (dirty_first_bad < 0) dirty_first_bad = (long)t * NUM_ENVS + i;
                dirty_bad++;
            }
            if (s[i].terminal > 0) {
                // Stock Breakout resets inside the frameskip loop and keeps
                // stepping the remaining sub-frames, so the post-terminal frame
                // is a fresh episode a few frames in: full brick wall, score 0,
                // 5 balls, and a frame equal to the reset frame across the
                // brick band except where the ball is or was in the reset frame
                // (at scale 20 the band's last row reaches the ball's start).
                episodes++;
                reset_checked++;
                int bad = e->score != 0 || e->num_balls != 5;
                for (int k = 0; k < e->num_bricks; k++) bad |= e->brick_states[k] != 0.0f;
                int band0 = Y_OFFSET / BPX_SCALE;
                int band1 = (Y_OFFSET + e->brick_rows * e->brick_height + BPX_SCALE - 1) / BPX_SCALE;
                for (int py = band0; py < band1 && !bad; py++)
                    for (int px = 0; px < BPX_W; px++)
                        if (!ball_overlaps_pixel(e, px, py) && !ball_overlaps_pixel(&fresh.env, px, py)
                            && s[i].obs[py * BPX_W + px] != reset_frame[py * BPX_W + px])
                            bad = 1;
                reset_bad += bad;
            }
            // Sampled heavier checks: every 97th step of every 5th env (covers
            // all four scripted controllers).
            if (i % 5 != 0 || t % 97 != 0) continue;
            // 1) every byte written by the renderer, independent of old buffer.
            memset(a, 0x00, OBS_SIZE); bpx_render(e, a);
            memset(b, 0xFF, OBS_SIZE); bpx_render(e, b);
            if (memcmp(a, b, OBS_SIZE) != 0 || memcmp(a, s[i].obs, OBS_SIZE) != 0)
                cover_bad++;
            // 2) layout: brick centres and paddle centre land where expected.
            for (int k = 0; k < e->num_bricks; k++) {
                int px = (int)((e->brick_x[k] + e->brick_width * 0.5f) / BPX_SCALE);
                int py = (int)((e->brick_y[k] + e->brick_height * 0.5f) / BPX_SCALE);
                if (ball_overlaps_pixel(e, px, py) || !pixel_inside(e->brick_x[k],
                        e->brick_y[k], e->brick_width, e->brick_height, px, py))
                    continue;
                unsigned char want_v = e->brick_states[k] == 1.0f
                    ? BPX_BG : BPX_BRICK[(k / e->brick_cols) % 6];
                // A centre pixel inside the brick must equal exactly the
                // brick's gray level (alive) or the background (destroyed).
                layout_checked++;
                if (a[py * BPX_W + px] != want_v) layout_bad++;
            }
            {
                int px = (int)((e->paddle_x + e->paddle_width * 0.5f) / BPX_SCALE);
                int py = (int)((e->paddle_y + e->paddle_height * 0.5f) / BPX_SCALE);
                if (!ball_overlaps_pixel(e, px, py) && pixel_inside(e->paddle_x, e->paddle_y,
                        e->paddle_width, e->paddle_height, px, py)) {
                    layout_checked++;
                    if (a[py * BPX_W + px] != BPX_PADDLE)
                        layout_bad++;
                }
            }
            // 3) crop of the full frame == direct render of the same window.
            for (int k = 0; k < 4; k++) {
                lcg = lcg * 1664525u + 1013904223u;
                int ww = 4 + (lcg >> 8) % (BPX_W - 4);
                lcg = lcg * 1664525u + 1013904223u;
                int wh = 4 + (lcg >> 8) % (BPX_H - 4);
                lcg = lcg * 1664525u + 1013904223u;
                int wx = (lcg >> 8) % (BPX_W - ww + 1);
                lcg = lcg * 1664525u + 1013904223u;
                int wy = (lcg >> 8) % (BPX_H - wh + 1);
                bpx_render_window(e, win, wx, wy, ww, wh);
                crop_checked++;
                for (int y = 0; y < wh; y++) {
                    if (memcmp(win + y * ww, a + (wy + y) * BPX_W + wx, ww) != 0) {
                        crop_bad++;
                        break;
                    }
                }
            }
            // 4) independent supersampled reference (sparser: costly).
            if (t % (97 * 32) == 0) {
                ref_render(e, ref);
                ref_frames++;
                for (int p = 0; p < OBS_SIZE; p++) {
                    int d = abs((int)ref[p] - (int)a[p]);
                    ref_abs_sum += d;
                    if (d > ref_max) ref_max = d;
                    ref_px_diff1 += d > 1;
                    ref_px_diff8 += d > 8;
                }
                if (dumped < 8 && t > 0 && i % 4 >= 2) {
                    char name[64];
                    snprintf(name, sizeof(name), "frame_env%02d_t%05d", i, t);
                    write_pgm(frame_dir, name, a, BPX_W, BPX_H);
                    dumped++;
                }
            }
        }
    }
    fclose(f);
    long ref_px = ref_frames * OBS_SIZE;
    printf("replay: envs=%d steps=%d episodes=%ld trace_hash=%08x\n",
        NUM_ENVS, NUM_STEPS, episodes, h);
    printf("sim parity: %ld/%ld step records differ (first at %ld)\n",
        state_mismatch, (long)NUM_ENVS * NUM_STEPS, first_bad);
    printf("initial frames: %ld/%d differ from the reference post-reset frame\n",
        init_bad, NUM_ENVS);
#ifdef BPX_FULL_RENDER
    printf("dirty==full render: n/a (BPX_FULL_RENDER build), %ld/%ld frames differ\n",
        dirty_bad, dirty_checked);
#else
    printf("dirty==full render: %ld/%ld frames differ (first at %ld)\n",
        dirty_bad, dirty_checked, dirty_first_bad);
#endif
    printf("terminal->reset: %ld/%ld fail (state reset + brick band == reset frame)\n",
        reset_bad, reset_checked);
    printf("write coverage: %ld sampled frames depend on prior buffer contents\n", cover_bad);
    printf("layout: %ld/%ld brick/paddle centre checks failed\n", layout_bad, layout_checked);
    printf("crop==direct window: %ld/%ld windows differ\n", crop_bad, crop_checked);
    printf("vs %dx%d supersampled reference: %ld frames, mean |d|=%.4f, max |d|=%d, "
        "px |d|>1: %.4f%%, px |d|>8: %.4f%%\n", REF_SS, REF_SS, ref_frames,
        ref_px ? ref_abs_sum / ref_px : 0.0, ref_max,
        ref_px ? 100.0 * ref_px_diff1 / ref_px : 0.0,
        ref_px ? 100.0 * ref_px_diff8 / ref_px : 0.0);
    // Reference tolerance: a float edge is misplaced by <= 1/(2*SS) pixel per
    // axis: <= 236/192 ~ 1.2 levels per edge (x2 at a corner), plus rounding.
    double ref_mean = ref_px ? ref_abs_sum / ref_px : 0.0;
    int ref_ok = ref_frames > 0 && ref_max <= 3 && ref_mean < 0.05;
    printf("reference tolerance (max<=3, mean<0.05): %s\n", ref_ok ? "ok" : "FAIL");
    int ok = state_mismatch == 0 && init_bad == 0 && reset_bad == 0 && cover_bad == 0
        && layout_bad == 0 && crop_bad == 0 && ref_ok && dirty_bad == 0;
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
    // warm-up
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
    double dt = now_s() - t0;
    double ns_step = dt * 1e9 / ((double)n * steps);
#ifdef BREAKOUT_PIXELS
#ifdef BPX_FULL_RENDER
    const char* mode = "pixels-full";
#else
    const char* mode = "pixels-dirty";
#endif
    double t1 = now_s();
    for (int t = 0; t < steps; t++)
        for (int i = 0; i < n; i++) bpx_render(&s[i].env, s[i].obs);
    double ns_render = (now_s() - t1) * 1e9 / ((double)n * steps);
#else
    const char* mode = "stock";
    double t1 = now_s();
    for (int t = 0; t < steps; t++)
        for (int i = 0; i < n; i++) compute_observations(&s[i].env);
    double ns_render = (now_s() - t1) * 1e9 / ((double)n * steps);
#endif
#if defined(BREAKOUT_PIXELS) && !defined(BPX_FULL_RENDER)
    // puf_step renders incrementally here; the timed loop above is a full
    // render, so sim + dirty render = puf_step (compare with pixels-full).
    printf("bench[%s]: obs_bytes=%zu  puf_step=%.1f ns/agent-step (frameskip %d)  "
        "full_render_only=%.1f ns\n", mode, OBS_SIZE * sizeof(obs_t),
        ns_step, s[0].env.frameskip, ns_render);
#else
    printf("bench[%s]: obs_bytes=%zu  puf_step=%.1f ns/agent-step (frameskip %d)  "
        "obs_write_only=%.1f ns  => sim~%.1f ns\n", mode, OBS_SIZE * sizeof(obs_t),
        ns_step, s[0].env.frameskip, ns_render, ns_step - ns_render);
#endif
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) return bench();
#ifndef BREAKOUT_PIXELS
    if (argc >= 3 && strcmp(argv[1], "record") == 0) return record(argv[2]);
#else
    if (argc >= 4 && strcmp(argv[1], "replay") == 0) return replay(argv[2], argv[3]);
#endif
    fprintf(stderr, "usage: record <trace> (stock) | replay <trace> <dir> (pixels) | bench\n");
    return 1;
}
