// Opt-in per-run env streams for the render-less evals (research/render_less,
// PROTOCOL.md amendment 15). The GPU envs seed env i's RNG from i alone, so eval
// episodes replay the training envs' streams. With PUF_ENV_SEED set to a nonzero
// value, env i's stream is a hash of (seed, i) instead. Unset or 0: the old
// stream, unchanged.
#ifndef PUF_ENV_SEED_H
#define PUF_ENV_SEED_H
#include <stdlib.h>

static unsigned int puf_env_seed(void) {
    const char* s = getenv("PUF_ENV_SEED");
    return s ? (unsigned int)strtoul(s, NULL, 10) : 0u;
}

// legacy: the env's own stream for index i. Never 0 when seed != 0.
static unsigned int puf_env_stream(unsigned int seed, unsigned int i, unsigned int legacy) {
    if (seed == 0u) return legacy;
    unsigned int x = seed * 0x9E3779B9u + (i + 1u) * 0x85EBCA6Bu;
    x ^= x >> 16; x *= 0x7FEB352Du;
    x ^= x >> 15; x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x ? x : 1u;
}
#endif
