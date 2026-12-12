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

static inline BpxRect bpx_isect(BpxRect a, BpxRect b) {
    BpxRect r = {fmaxf(a.x0, b.x0), fmaxf(a.y0, b.y0),
        fminf(a.x1, b.x1), fminf(a.y1, b.y1)};
    return r;
}

// acc += w * (area of r inside each output pixel) / (pixel area), over the
// window [wx0, wx0+ww) x [wy0, wy0+wh) of output pixels (row-major acc).
static inline void bpx_add(float* acc, int wx0, int wy0, int ww, int wh,
        BpxRect r, float w) {
    const float s = (float)BPX_SCALE;
    const float inv_area = 1.0f / (s * s);
    if (r.x0 < 0.0f) r.x0 = 0.0f;
    if (r.y0 < 0.0f) r.y0 = 0.0f;
    if (r.x1 > (float)BPX_SRC_W) r.x1 = (float)BPX_SRC_W;
    if (r.y1 > (float)BPX_SRC_H) r.y1 = (float)BPX_SRC_H;
    if (r.x1 <= r.x0 || r.y1 <= r.y0) return;
    int px0 = (int)(r.x0 / s), px1 = (int)ceilf(r.x1 / s);
    int py0 = (int)(r.y0 / s), py1 = (int)ceilf(r.y1 / s);
    if (px0 < wx0) px0 = wx0;
    if (py0 < wy0) py0 = wy0;
    if (px1 > wx0 + ww) px1 = wx0 + ww;
    if (py1 > wy0 + wh) py1 = wy0 + wh;
    for (int py = py0; py < py1; py++) {
        float cy0 = py * s;
        float oy = fminf(r.y1, cy0 + s) - fmaxf(r.y0, cy0);
        if (oy <= 0.0f) continue;
        float* row = acc + (py - wy0) * ww - wx0;
        float wy = w * oy * inv_area;
        for (int px = px0; px < px1; px++) {
            float cx0 = px * s;
            float ox = fminf(r.x1, cx0 + s) - fmaxf(r.x0, cx0);
            if (ox <= 0.0f) continue;
            row[px] += wy * ox;
        }
    }
}

// Render the output-pixel window (wx0, wy0, ww, wh) of the frame into dst
// (ww*wh bytes, row-major). The full observation is (0, 0, BPX_W, BPX_H).
static inline void bpx_render_window(Breakout* env, unsigned char* dst,
        int wx0, int wy0, int ww, int wh) {
    float acc[BPX_W * BPX_H];
    assert(ww > 0 && wh > 0 && ww * wh <= BPX_W * BPX_H);
    for (int i = 0; i < ww * wh; i++) acc[i] = (float)BPX_BG;
    const float bg = (float)BPX_BG;
    BpxRect ball = {env->ball_x, env->ball_y,
        env->ball_x + env->ball_width, env->ball_y + env->ball_height};
    BpxRect pad = {env->paddle_x, env->paddle_y,
        env->paddle_x + env->paddle_width, env->paddle_y + env->paddle_height};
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
    for (int i = 0; i < ww * wh; i++) {
        float v = acc[i];
        v = v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v);
        dst[i] = (unsigned char)(v + 0.5f);
    }
}

static inline void bpx_render(Breakout* env, unsigned char* obs) {
    assert(env->width == BPX_SRC_W && env->height == BPX_SRC_H
        && "BREAKOUT_PIXELS: env width/height must match BPX_SRC_W/H");
    bpx_render_window(env, obs, 0, 0, BPX_W, BPX_H);
}

#endif
