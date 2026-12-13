// Pixel-observation geometry and gray levels for -DBREAKOUT_PIXELS, shared by
// the CPU rasterizer (breakout_pixels.h) and the GPU env (breakout.cu).
// Plain macros only, so it is valid C and CUDA C++.
#ifndef PUFFER_BREAKOUT_PIXELS_GEOM_H
#define PUFFER_BREAKOUT_PIXELS_GEOM_H

#ifndef BPX_SCALE
#define BPX_SCALE 6
#endif
// Source frame size is fixed at compile time because OBS_SIZE is. The default
// config is 576 x 330; the renderers assert the env matches.
#ifndef BPX_SRC_W
#define BPX_SRC_W 576
#endif
#ifndef BPX_SRC_H
#define BPX_SRC_H 330
#endif
#define BPX_W ((BPX_SRC_W + BPX_SCALE - 1) / BPX_SCALE)
#define BPX_H ((BPX_SRC_H + BPX_SCALE - 1) / BPX_SCALE)
#define BPX_OBS_SIZE (BPX_W * BPX_H)

#define BPX_BG 19
#define BPX_PADDLE 179
#define BPX_BALL 255
// RED, ORANGE, YELLOW, GREEN, SKYBLUE, BLUE (raylib) -> Rec. 601 luma.
#define BPX_BRICK_LEVELS {99, 171, 222, 139, 172, 99}

#endif
