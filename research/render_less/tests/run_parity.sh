#!/bin/bash
# Local (macOS or Linux, no GPU) checks for the opt-in Breakout pixel obs.
#   1. stock build unchanged: preprocessed breakout.h identical to the pinned commit
#   2. sim parity: pixel build replays the stock build's scripted action trace
#   3. frame checks: coverage, layout, resets, crop==direct window, reference
#   4. single-thread microbench: stock vs pixel puf_step (full and dirty-region
#      rendering), full render alone
# Usage: research/render_less/tests/run_parity.sh [OUT_DIR]   (run from repo root)
set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
PIN=${PIN:-64e45702080a4fd60873ba0fbd0de6f08a16520b}
OUT=${1:-research/render_less/results/parity_$(uname -s)_$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT/frames" "$OUT/build"
if [ "$(uname -s)" = "Darwin" ]; then
    RL=raylib-5.5_macos
    LD=(-framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL)
else
    RL=raylib-5.5_linux_amd64
    LD=(-L/usr/lib64 -Wl,-rpath-link,/usr/lib64 -l:libGL.so.1 -ldl -lpthread)
fi
CC=${CC:-clang}
INC=(-I. -Isrc -Iocean/breakout -Ivendor -I$RL/include)
OPT=(-O2 -std=gnu11 -Wno-unused-function -DPLATFORM_DESKTOP)

{
echo "# parity run $(date -u +%FT%TZ)"
echo "host: $(uname -a)"
echo "cc: $($CC --version | head -1)"
echo "pinned upstream: $PIN"
echo "HEAD: $(git rev-parse HEAD 2>/dev/null || cat COMMIT.txt 2>/dev/null | head -1)"
echo
echo "## 1. stock build unchanged (preprocessed breakout.h, default flags)"
mkdir -p "$OUT/build/pin/ocean/breakout"
# Staged cluster trees have no .git; submit_galvani.sh writes PIN_breakout.h.
if [ -f PIN_breakout.h ]; then
    cp PIN_breakout.h "$OUT/build/pin/ocean/breakout/breakout.h"
else
    git show "$PIN:ocean/breakout/breakout.h" > "$OUT/build/pin/ocean/breakout/breakout.h"
fi
for v in pin cur; do
    if [ $v = pin ]; then H="$OUT/build/pin/ocean/breakout/breakout.h"; else H=ocean/breakout/breakout.h; fi
    for prec in "" "-Dfrom_float=x -Dprecision_t=unsigned_short"; do
        $CC -E -P "${INC[@]}" -DPLATFORM_DESKTOP $prec -include "$H" -x c /dev/null \
            > "$OUT/build/pre_${v}${prec:+_bf16}.i"
    done
done
# The only allowed difference is __FILE__/__LINE__ inside assert() messages.
for f in "$OUT"/build/pre_*.i; do
    sed -E 's/"[^"]*breakout\.h", [0-9]+/"breakout.h", L/' "$f" > "${f%.i}.norm"
done
for pair in "pin cur float" "pin_bf16 cur_bf16 bf16(native-train)"; do
    set -- $pair
    if cmp -s "$OUT/build/pre_$1.norm" "$OUT/build/pre_$2.norm"; then
        echo "$3 obs path: identical to pinned upstream (modulo assert __FILE__/__LINE__)"
    else
        echo "$3 obs path: DIFFERS from pinned upstream"
        diff "$OUT/build/pre_$1.norm" "$OUT/build/pre_$2.norm" | head || true
        echo "RESULT: FAIL (stock obs path changed)"
        exit 1
    fi
done
echo
echo "## 2-3. sim parity and frame checks"
$CC "${OPT[@]}" "${INC[@]}" research/render_less/tests/parity.c $RL/lib/libraylib.a "${LD[@]}" -lm \
    -o "$OUT/build/parity_stock"
$CC "${OPT[@]}" "${INC[@]}" -DBREAKOUT_PIXELS research/render_less/tests/parity.c \
    $RL/lib/libraylib.a "${LD[@]}" -lm -o "$OUT/build/parity_pixels"
$CC "${OPT[@]}" "${INC[@]}" -DBREAKOUT_PIXELS -DBPX_FULL_RENDER research/render_less/tests/parity.c \
    $RL/lib/libraylib.a "${LD[@]}" -lm -o "$OUT/build/parity_pixels_full"
"$OUT/build/parity_stock" record "$OUT/build/trace.bin"
"$OUT/build/parity_pixels" replay "$OUT/build/trace.bin" "$OUT/frames"
echo
echo "## 4. single-thread microbench (256 envs x 4000 steps after 200 warm-up)"
"$OUT/build/parity_stock" bench
"$OUT/build/parity_pixels_full" bench
"$OUT/build/parity_pixels" bench
} 2>&1 | tee "$OUT/parity.log"
rm -f "$OUT/build/trace.bin"
echo "log: $OUT/parity.log"
