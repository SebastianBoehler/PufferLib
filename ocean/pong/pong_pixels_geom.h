// Pixel-observation geometry and gray levels for -DPONG_PIXELS, shared by the
// CPU rasterizer (pong_pixels.h) and the GPU env (pong.cu). Plain macros only.
#ifndef PUFFER_PONG_PIXELS_GEOM_H
#define PUFFER_PONG_PIXELS_GEOM_H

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

#endif
