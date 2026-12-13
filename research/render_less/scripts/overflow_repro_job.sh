#!/bin/bash
# transpose_102 past 2^31 elements on unmodified upstream PufferLib (the pin):
# 1. upstream's grid_size + transpose_102, extracted verbatim, vs two fixes;
# 2. upstream's trainer on craftax_classic (1345 obs, its 8192 agents) at
#    horizon 128 (under 2^31) and 256 (over; inside default.ini's sweep range),
#    plain and under compute-sanitizer, then with each fix applied.
# Submit: UPSTREAM_ENVS=craftax_classic JOB_SCRIPT=overflow_repro_job.sh submit_galvani.sh overflow
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
UP="$SRC/upstream"
OUT="$STAGE/results"
mkdir -p "$OUT"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    echo "upstream pin: $(cat "$SRC/PIN.txt")  sha256 src/pufferl.cu: $(sha256sum "$UP/src/pufferl.cu" | cut -c1-16)"
    "$CUDA_HOME/bin/nvcc" --version | tail -1
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)

# 1. Kernel test on upstream's own code.
awk '/^int grid_size\(int N\) \{/,/^\}/' "$UP/src/pufferl.cu" > "$OUT/upstream_transpose.h"
awk '/^__global__ void transpose_102\(precision_t\* dst/,/^\}/' "$UP/src/pufferl.cu" >> "$OUT/upstream_transpose.h"
cat "$OUT/upstream_transpose.h"
"$CUDA_HOME/bin/nvcc" -ccbin "$CXX" -O2 -arch=sm_$CC_CAP -I"$OUT" \
    "$SRC/research/render_less/tests/transpose_overflow_check.cu" -o "$STAGE/transpose_overflow_check"
log "kernel test"
"$STAGE/transpose_overflow_check" 2>&1 | tee "$OUT/transpose_overflow_check.log"

# 2. Upstream trainer, unmodified and with each fix.
source "$SRC/research/render_less/scripts/nvcc_build.sh"
build() {  # tree name
    cd "$1"
    ln -sfn "$SRC/raylib-5.5_linux_amd64" raylib-5.5_linux_amd64
    NVCC_ENV=craftax_classic NVCC_ENV_HEADER=ocean/craftax_classic/craftax_classic.h nvcc_build "$2" \
        src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_CRAFTAX_CLASSIC || { log "build $2 FAILED"; tail -20 "$OUT/build_$2.log"; exit 1; }
    log "built $2 in $1"
}
build "$UP" puffer_upstream
for fix in long 2d; do
    cp -r "$UP" "$UP-$fix"
    (cd "$UP-$fix" && patch -p1 < "$SRC/research/render_less/patches/transpose_$fix.patch")
    build "$UP-$fix" "puffer_$fix"
done
run() {  # tree binary horizon tag [sanitizer]
    local tree=$1 bin=$2 h=$3 tag=$4 san=${5:-}
    cd "$tree"
    local steps=$((2 * 8192 * h)) rc=0  # two epochs
    local pre=()
    [ -n "$san" ] && pre=("$CUDA_HOME/bin/compute-sanitizer" --tool memcheck --leak-check no --print-limit 20)
    timeout 1500 "${pre[@]}" "./$bin" train --vec.total_agents=8192 --train.horizon=$h \
        --train.total_timesteps=$steps > "$OUT/$tag.log" 2>&1 || rc=$?
    log "$tag: rc=$rc ($bin, horizon $h, $steps steps${san:+, compute-sanitizer})"
    grep -aE "Invalid|invalid|Error|error|assert|ERROR SUMMARY|transpose" "$OUT/$tag.log" | head -12 | tee -a "$OUT/run.log" || true
}
run "$UP" puffer_upstream 128 upstream_h128
run "$UP" puffer_upstream 256 upstream_h256
run "$UP" puffer_upstream 128 upstream_h128_sanitizer san
run "$UP" puffer_upstream 256 upstream_h256_sanitizer san
for fix in long 2d; do
    run "$UP-$fix" "puffer_$fix" 256 "${fix}_h256"
    run "$UP-$fix" "puffer_$fix" 256 "${fix}_h256_sanitizer" san
done
log "done"
