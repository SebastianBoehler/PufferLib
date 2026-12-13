// CPU half of gpu_render_check: renders a GPU env state with the CPU
// rasterizer (breakout_pixels.h). Built as C with -DBREAKOUT_PIXELS and linked
// into gpu_render_check (CUDA C++, so its Env type and functions don't clash).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "breakout.h"

static Env g_env;
static unsigned char g_obs[OBS_SIZE];
static float g_act, g_rew, g_term;

int cpu_ref_init(void) {
    static Ini ini;
    memset(&ini, 0, sizeof(ini));
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/breakout.ini");
    Dict* cfg = puf_ini_section(&ini, "env", 0);
    memset(&g_env, 0, sizeof(g_env));
    g_env.rng = 1;
    puf_init(&g_env, cfg);
    g_env.agents[0].observations = g_obs;
    g_env.agents[0].actions = &g_act;
    g_env.agents[0].rewards = &g_rew;
    g_env.agents[0].terminals = &g_term;
    puf_reset(&g_env);
    return g_env.num_bricks;
}

// st = {paddle_x, paddle_y, paddle_width, ball_x, ball_y}; mask bit set = destroyed.
void cpu_ref_render(const float* st, const unsigned int* mask, unsigned char* out) {
    g_env.paddle_x = st[0];
    g_env.paddle_y = st[1];
    g_env.paddle_width = st[2];
    g_env.ball_x = st[3];
    g_env.ball_y = st[4];
    for (int k = 0; k < g_env.num_bricks; k++)
        g_env.brick_states[k] = ((mask[k >> 5] >> (k & 31)) & 1u) ? 1.0f : 0.0f;
    bpx_render(&g_env, out);
}
