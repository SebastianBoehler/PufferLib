#!/bin/bash
# Local (macOS or Linux, no GPU) checks for the opt-in Pong pixel obs.
#   1. stock build unchanged: preprocessed pong.h identical to the pinned commit
#   2. sim parity + frame checks per PPX_SCALE (pong_parity.c)
#   3. single-thread microbench: stock vs pixel puf_step
# Usage: research/render_less/tests/run_pong_parity.sh [OUT_DIR]   (run from repo root)
#        SCALES="10 16" selects the frame scales (default 10 16; empty = record only).
#        KEEP_TRACE=1 keeps build/trace.bin and build/hashes_s<scale>.bin, the
#        reference for the GPU env check (pong_gpu_check.cu).
set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
PIN=${PIN:-64e45702080a4fd60873ba0fbd0de6f08a16520b}
OUT=${1:-research/render_less/results/pong_parity_$(uname -s)_$(date -u +%Y%m%dT%H%M%SZ)}
SCALES=${SCALES-10 16}
mkdir -p "$OUT/build"
if [ "$(uname -s)" = "Darwin" ]; then
    RL=raylib-5.5_macos
    LD=(-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL)
else
    RL=raylib-5.5_linux_amd64
    LD=(-L/usr/lib64 -Wl,-rpath-link,/usr/lib64 -l:libGL.so.1 -ldl -lpthread)
fi
CC=${CC:-clang}
INC=(-I. -Isrc -Iocean/pong -Ivendor -I$RL/include)
OPT=(-O2 -std=gnu11 -Wno-unused-function -DPLATFORM_DESKTOP)

{
echo "# pong parity run $(date -u +%FT%TZ)"
echo "host: $(uname -a)"
echo "cc: $($CC --version | head -1)"
echo "pinned upstream: $PIN"
echo "HEAD: $(git rev-parse HEAD 2>/dev/null || cat COMMIT.txt 2>/dev/null | head -1)"
echo
echo "## 1. stock build unchanged (preprocessed pong.h, default flags)"
mkdir -p "$OUT/build/pin/ocean/pong"
if [ -f PIN_pong.h ]; then
    cp PIN_pong.h "$OUT/build/pin/ocean/pong/pong.h"
else
    git show "$PIN:ocean/pong/pong.h" > "$OUT/build/pin/ocean/pong/pong.h"
fi
for v in pin cur; do
    if [ $v = pin ]; then H="$OUT/build/pin/ocean/pong/pong.h"; else H=ocean/pong/pong.h; fi
    $CC -E -P "${INC[@]}" -DPLATFORM_DESKTOP -include "$H" -x c /dev/null \
        | sed -E 's/"[^"]*pong\.h", [0-9]+/"pong.h", L/' > "$OUT/build/pre_$v.norm"
done
if cmp -s "$OUT/build/pre_pin.norm" "$OUT/build/pre_cur.norm"; then
    echo "stock obs path: identical to pinned upstream (modulo assert __FILE__/__LINE__)"
else
    echo "stock obs path: DIFFERS from pinned upstream"
    diff "$OUT/build/pre_pin.norm" "$OUT/build/pre_cur.norm" | head || true
    echo "RESULT: FAIL (stock obs path changed)"
    exit 1
fi
echo
echo "## 2. sim parity and frame checks"
$CC "${OPT[@]}" "${INC[@]}" research/render_less/tests/pong_parity.c $RL/lib/libraylib.a \
    "${LD[@]}" -lm -o "$OUT/build/pong_stock"
"$OUT/build/pong_stock" record "$OUT/build/trace.bin"
fail=0
for sc in $SCALES; do
    echo "### PPX_SCALE=$sc"
    mkdir -p "$OUT/frames_s$sc"
    $CC "${OPT[@]}" "${INC[@]}" -DPONG_PIXELS -DPPX_SCALE=$sc research/render_less/tests/pong_parity.c \
        $RL/lib/libraylib.a "${LD[@]}" -lm -o "$OUT/build/pong_pixels_s$sc"
    "$OUT/build/pong_pixels_s$sc" replay "$OUT/build/trace.bin" "$OUT/frames_s$sc" \
        "$OUT/build/hashes_s$sc.bin" || fail=1
done
echo
echo "## 3. single-thread microbench (256 envs x 4000 steps after 200 warm-up)"
"$OUT/build/pong_stock" bench
for sc in $SCALES; do "$OUT/build/pong_pixels_s$sc" bench; done
echo
if [ $fail = 0 ]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
} 2>&1 | tee "$OUT/parity.log"
if [ "${KEEP_TRACE:-0}" != 1 ]; then rm -f "$OUT/build/trace.bin" "$OUT"/build/hashes_s*.bin; fi
echo "log: $OUT/parity.log"
grep -q '^RESULT: PASS$' "$OUT/parity.log"
