// Opt-in headless pixel observations for Ocean Pong (-DPONG_PIXELS,
// research/render_less). The scene is three rectangles: left paddle, right
// paddle, ball. The frame covers the field plus one paddle width on each side
// (x in [-paddle_width, width + paddle_width), y in [0, height)), box-filtered
// by PPX_SCALE with exact area coverage, painter's order paddles then ball.
// No score digits: the policy sees only paddles and ball.
#include <assert.h>
#include <string.h>
#ifndef PPX_SCALE
#define PPX_SCALE 10
#endif
// Source size is fixed at compile time because OBS_SIZE is. Default config:
// width 500 + 2 * paddle_width 20 = 540, height 640.
#define PPX_SRC_W 540
#define PPX_SRC_H 640
#define PPX_W ((PPX_SRC_W + PPX_SCALE - 1) / PPX_SCALE)
#define PPX_H ((PPX_SRC_H + PPX_SCALE - 1) / PPX_SCALE)
#define OBS_SIZE (PPX_W * PPX_H)
// The pixel encoder (ocean/breakout/breakout_pixels.cu) reads the frame size
// from BPX_W / BPX_H.
#define BPX_W PPX_W
#define BPX_H PPX_H

// Display colors (pong.h puf_render) -> Rec. 601 luma. The ball sprite is
// drawn as a solid white square.
#define PPX_BG 19
#define PPX_LEFT 76
#define PPX_RIGHT 179
#define PPX_BALL 255

// Fraction of output pixel (px, py) covered by [x0, x1) x [y0, y1), source units.
// Plain comparisons, not fminf/fmaxf: without -ffast-math gcc can emit those
// as libm calls (the gcc build rendered 15x slower than clang's).
static float ppx_cov(int px, int py, float x0, float y0, float x1, float y1) {
    float lx = px * PPX_SCALE, hx = lx + PPX_SCALE;
    float ly = py * PPX_SCALE, hy = ly + PPX_SCALE;
    lx = x0 > lx ? x0 : lx;
    hx = x1 < hx ? x1 : hx;
    ly = y0 > ly ? y0 : ly;
    hy = y1 < hy ? y1 : hy;
    if (hx <= lx || hy <= ly) {
        return 0;
    }
    return (hx - lx) * (hy - ly) / (PPX_SCALE * PPX_SCALE);
}

// Writes every byte of dst. Pixels outside the three object boxes are
// background, so only those boxes are evaluated.
static void ppx_render(Pong* env, unsigned char* dst) {
    assert(env->width + 2 * env->paddle_width == PPX_SRC_W && env->height == PPX_SRC_H
        && "PONG_PIXELS frame size is compiled for the default pong.ini geometry");
    float pw = env->paddle_width, ph = env->paddle_height;
    float r[3][5] = {
        {0, env->paddle_yl, pw, env->paddle_yl + ph, PPX_LEFT},
        {pw + env->width, env->paddle_yr, 2 * pw + env->width, env->paddle_yr + ph, PPX_RIGHT},
        {pw + env->ball_x, env->ball_y, pw + env->ball_x + env->ball_width,
            env->ball_y + env->ball_height, PPX_BALL},
    };
    float* b = r[2];
    float i[2][4];  // paddle intersect ball (empty boxes give zero coverage)
    for (int p = 0; p < 2; p++) {
        i[p][0] = fmaxf(r[p][0], b[0]);
        i[p][1] = fmaxf(r[p][1], b[1]);
        i[p][2] = fminf(r[p][2], b[2]);
        i[p][3] = fminf(r[p][3], b[3]);
    }
    memset(dst, PPX_BG, OBS_SIZE);
    for (int k = 0; k < 3; k++) {
        int px0 = (int)fmaxf(0, floorf(r[k][0] / PPX_SCALE));
        int py0 = (int)fmaxf(0, floorf(r[k][1] / PPX_SCALE));
        int px1 = (int)fminf(PPX_W, ceilf(r[k][2] / PPX_SCALE));
        int py1 = (int)fminf(PPX_H, ceilf(r[k][3] / PPX_SCALE));
        for (int py = py0; py < py1; py++) {
            for (int px = px0; px < px1; px++) {
                // Same value whichever box reaches this pixel first.
                float v = PPX_BG;
                for (int p = 0; p < 2; p++) {
                    float d = r[p][4] - PPX_BG;
                    v += d * ppx_cov(px, py, r[p][0], r[p][1], r[p][2], r[p][3]);
                    v -= d * ppx_cov(px, py, i[p][0], i[p][1], i[p][2], i[p][3]);
                }
                v += (PPX_BALL - PPX_BG) * ppx_cov(px, py, b[0], b[1], b[2], b[3]);
                v += 0.5f;
                dst[py * PPX_W + px] = (unsigned char)(v < 255 ? v : 255);
            }
        }
    }
}
