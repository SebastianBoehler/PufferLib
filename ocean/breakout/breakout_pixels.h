// Headless pixel observation for Breakout. Opt-in: compile with -DBREAKOUT_PIXELS.
// Included by breakout.h after struct Env; never touches raylib or the display
// renderer, and reads only the state the display renderer draws (paddle, ball,
// bricks). The policy gets this frame and nothing else: no coordinates,
// velocities, score or ball count.
//
// Rasterizer: exact area-weighted average of the display scene over each
// BPX_SCALE x BPX_SCALE block of source pixels, for axis-aligned rectangles at
// float coordinates. Draw order matches the display renderer (background,
// paddle, ball, bricks), so bricks occlude the ball and the ball occludes the
// paddle; occluded areas are subtracted analytically (all intersections are
// rectangles). Bricks never overlap each other or the paddle in this env.
// Each output pixel depends only on its own block, so rendering any
// pixel-aligned window gives the same bytes as cropping the full frame, which
// the direct-crop follow-up relies on.
//
// Gray levels are the Rec. 601 luma of the display colors (ball sprite -> 255).
#ifndef PUFFER_BREAKOUT_PIXELS_H
#define PUFFER_BREAKOUT_PIXELS_H

#ifndef BPX_SCALE
#define BPX_SCALE 6
#endif
// Source frame size is fixed at compile time because OBS_SIZE is. The default
// config is 576 x 330; bpx_render asserts the env matches.
#ifndef BPX_SRC_W
#define BPX_SRC_W 576
#endif
#ifndef BPX_SRC_H
#define BPX_SRC_H 330
#endif
#define BPX_W ((BPX_SRC_W + BPX_SCALE - 1) / BPX_SCALE)
#define BPX_H ((BPX_SRC_H + BPX_SCALE - 1) / BPX_SCALE)
#define OBS_SIZE (BPX_W * BPX_H)

#define BPX_BG 19
#define BPX_PADDLE 179
#define BPX_BALL 255
// RED, ORANGE, YELLOW, GREEN, SKYBLUE, BLUE (raylib) -> luma.
static const unsigned char BPX_BRICK[6] = {99, 171, 222, 139, 172, 99};

typedef struct { float x0, y0, x1, y1; } BpxRect;

// Plain comparisons instead of fminf/fmaxf/ceilf: without -ffast-math gcc
// lowers those to libm calls, which made the inner loop ~6x slower.
static inline float bpx_min(float a, float b) { return a < b ? a : b; }
static inline float bpx_max(float a, float b) { return a > b ? a : b; }

static inline BpxRect bpx_isect(BpxRect a, BpxRect b) {
    BpxRect r = {bpx_max(a.x0, b.x0), bpx_max(a.y0, b.y0),
        bpx_min(a.x1, b.x1), bpx_min(a.y1, b.y1)};
    return r;
}

// acc += w * (area of r inside each output pixel) / (pixel area), over the
// window [wx0, wx0+ww) x [wy0, wy0+wh) of output pixels (row-major acc).
// Coverage is separable: per-column x overlap times per-row y overlap.
static inline void bpx_add(float* acc, int wx0, int wy0, int ww, int wh,
        BpxRect r, float w) {
    const float s = (float)BPX_SCALE;
    const float inv_s = 1.0f / s;
    r.x0 = bpx_max(r.x0, 0.0f);
    r.y0 = bpx_max(r.y0, 0.0f);
    r.x1 = bpx_min(r.x1, (float)BPX_SRC_W);
    r.y1 = bpx_min(r.y1, (float)BPX_SRC_H);
    if (!(r.x1 > r.x0 && r.y1 > r.y0)) return;
    int px0 = (int)(r.x0 * inv_s), px1 = (int)(r.x1 * inv_s);
    if (px1 * s < r.x1) px1++;
    int py0 = (int)(r.y0 * inv_s), py1 = (int)(r.y1 * inv_s);
    if (py1 * s < r.y1) py1++;
    if (px0 < wx0) px0 = wx0;
    if (py0 < wy0) py0 = wy0;
    if (px1 > wx0 + ww) px1 = wx0 + ww;
    if (py1 > wy0 + wh) py1 = wy0 + wh;
    if (px1 <= px0 || py1 <= py0) return;
    float ox[BPX_W];
    for (int px = px0; px < px1; px++) {
        float cx0 = px * s;
        ox[px - px0] = bpx_min(r.x1, cx0 + s) - bpx_max(r.x0, cx0);
    }
    const float k = w * inv_s * inv_s;
    for (int py = py0; py < py1; py++) {
        float cy0 = py * s;
        float wy = k * (bpx_min(r.y1, cy0 + s) - bpx_max(r.y0, cy0));
        float* row = acc + (py - wy0) * ww + (px0 - wx0);
        for (int i = 0; i < px1 - px0; i++) {
            row[i] += wy * ox[i];
        }
    }
}

// Mark output rows (window-relative) that rectangle r touches.
static inline void bpx_mark_rows(unsigned char* touched, int wy0, int wh, BpxRect r) {
    const float inv_s = 1.0f / (float)BPX_SCALE;
    r.y0 = bpx_max(r.y0, 0.0f);
    r.y1 = bpx_min(r.y1, (float)BPX_SRC_H);
    if (!(r.y1 > r.y0) || !(r.x1 > r.x0) || r.x1 <= 0.0f || r.x0 >= (float)BPX_SRC_W) return;
    int py0 = (int)(r.y0 * inv_s), py1 = (int)(r.y1 * inv_s);
    if (py1 * (float)BPX_SCALE < r.y1) py1++;
    if (py0 < wy0) py0 = wy0;
    if (py1 > wy0 + wh) py1 = wy0 + wh;
    for (int py = py0; py < py1; py++) touched[py - wy0] = 1;
}

// Render the output-pixel window (wx0, wy0, ww, wh) of the frame into dst
// (ww*wh bytes, row-major). The full observation is (0, 0, BPX_W, BPX_H).
// Rows no object touches are plain background (memset); only touched rows go
// through the float accumulator. This changes no output byte.
static inline void bpx_render_window(Breakout* env, unsigned char* dst,
        int wx0, int wy0, int ww, int wh) {
    float acc[BPX_W * BPX_H];
    unsigned char touched[BPX_H] = {0};
    assert(ww > 0 && wh > 0 && ww <= BPX_W && wh <= BPX_H);
    const float bg = (float)BPX_BG;
    BpxRect ball = {env->ball_x, env->ball_y,
        env->ball_x + env->ball_width, env->ball_y + env->ball_height};
    BpxRect pad = {env->paddle_x, env->paddle_y,
        env->paddle_x + env->paddle_width, env->paddle_y + env->paddle_height};
    bpx_mark_rows(touched, wy0, wh, ball);
    bpx_mark_rows(touched, wy0, wh, pad);
    for (int row = 0; row < env->brick_rows; row++) {
        int alive = 0;
        for (int col = 0; col < env->brick_cols && !alive; col++)
            alive = env->brick_states[row * env->brick_cols + col] != 1.0f;
        if (!alive) continue;
        float y = env->brick_y[row * env->brick_cols];
        BpxRect band = {0.0f, y, (float)BPX_SRC_W, y + env->brick_height};
        bpx_mark_rows(touched, wy0, wh, band);
    }
    for (int r = 0; r < wh; r++) {
        if (!touched[r]) continue;
        float* a = acc + r * ww;
        for (int i = 0; i < ww; i++) a[i] = bg;
    }
    // Paddle, minus the part the ball covers.
    bpx_add(acc, wx0, wy0, ww, wh, pad, BPX_PADDLE - bg);
    bpx_add(acc, wx0, wy0, ww, wh, bpx_isect(pad, ball), -(BPX_PADDLE - bg));
    // Ball; brick-covered parts are removed below.
    bpx_add(acc, wx0, wy0, ww, wh, ball, BPX_BALL - bg);
    for (int row = 0; row < env->brick_rows; row++) {
        for (int col = 0; col < env->brick_cols; col++) {
            int idx = row * env->brick_cols + col;
            if (env->brick_states[idx] == 1.0f) continue;
            float x = env->brick_x[idx], y = env->brick_y[idx];
            BpxRect br = {x, y, x + env->brick_width, y + env->brick_height};
            bpx_add(acc, wx0, wy0, ww, wh, br, BPX_BRICK[row % 6] - bg);
            BpxRect hid = bpx_isect(br, ball);
            if (hid.x1 > hid.x0 && hid.y1 > hid.y0) {
                bpx_add(acc, wx0, wy0, ww, wh, hid, -(BPX_BALL - bg));
            }
        }
    }
    for (int r = 0; r < wh; r++) {
        unsigned char* d = dst + r * ww;
        if (!touched[r]) {
            memset(d, BPX_BG, ww);
            continue;
        }
        const float* a = acc + r * ww;
        for (int i = 0; i < ww; i++) {
            float v = bpx_min(bpx_max(a[i], 0.0f), 255.0f);
            d[i] = (unsigned char)(v + 0.5f);
        }
    }
}

static inline void bpx_render(Breakout* env, unsigned char* obs) {
    assert(env->width == BPX_SRC_W && env->height == BPX_SRC_H
        && "BREAKOUT_PIXELS: env width/height must match BPX_SRC_W/H");
    bpx_render_window(env, obs, 0, 0, BPX_W, BPX_H);
}

#endif
