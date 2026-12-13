#!/bin/bash
# Pixel-baseline smoke run + profile on one NVIDIA GPU (research/render_less).
# Submit with research/render_less/scripts/submit_galvani.sh, or run directly on
# a GPU node: baseline_job.sh STAGE_DIR
#
# STAGE_DIR must contain source/ (repo subset at a known commit). Needs CUDA
# (CUDA_HOME, default /usr/local/cuda-12.8), a host C++ compiler (CXX), NCCL
# (NCCL_DIR with include/ and lib/libnccl.so.2) and nsys (optional).
#
# Steps (all on the same GPU/CPU allocation):
#   0. hardware/software record
#   1. build stock (state obs) and pixel binaries (dirty-region and always-full
#      renderer) from the same tree
#   2. CPU parity suite (sim parity, frame checks, microbench) on this node
#   3. training: stock state-obs reference, pixel baseline (async=1, stock hypers)
#   4. serial (async=0) runs of both, for a non-overlapping time breakdown
#   5. nsys timeline of a short pixel run (if nsys is available)
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT/logs" "$OUT/ckpt" "$OUT/nsys"
cd "$SRC"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
SEEDS=${SEEDS:-"73 74 75"}
PX_STEPS=${PX_STEPS:-55000000}
STOCK_STEPS=${STOCK_STEPS:-55000000}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
# Env workers use explicit omp num_threads(vec.num_threads); don't cap OpenMP.
export OPENBLAS_NUM_THREADS=1
unset OMP_NUM_THREADS

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }

# 0. record
{
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}  partition: ${SLURM_JOB_PARTITION:-none}"
    echo "cpus_allocated: ${SLURM_CPUS_PER_TASK:-?}  nproc: $(nproc)  affinity: $(taskset -cp $$ | sed 's/.*: //')"
    echo "threads_per_core: $(lscpu | awk -F: '/Thread\(s\) per core/{gsub(/ /,"",$2);print $2}')"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    lscpu | grep -E 'Model name|Socket|Core\(s\)|Thread\(s\)|NUMA node\(s\)|MHz' || true
    echo "nvcc: $("$CUDA_HOME/bin/nvcc" --version | tail -2 | head -1)"
    echo "cxx: $("$CXX" --version | head -1)"
    cat "$SRC/COMMIT.txt"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)
PREC=""
if [ "$CC_CAP" -lt 80 ]; then PREC="-DPRECISION_FLOAT"; fi
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} | head -1)
# Small GPUs (e.g. 11 GB RTX 2080 Ti, fp32): the 96x55 pixel rollout + im2col
# buffers at 4096 agents / minibatch 65536 do not fit. Shrink both stock and
# pixel runs identically so they stay comparable on that hardware.
TRAIN_EXTRA=${TRAIN_EXTRA:-}
EVAL_EPISODES=${EVAL_EPISODES:-2048}
if [ -z "$TRAIN_EXTRA" ] && [ "$GPU_MEM" -lt 20000 ]; then
    TRAIN_EXTRA="--vec.total_agents=2048 --train.minibatch_size=16384"
    # Post-train eval builds a second trainer without freeing the first: OOM at 11 GB.
    EVAL_EPISODES=0
fi
echo "arch=sm_$CC_CAP precision=${PREC:-bf16} gpu_mem_mib=$GPU_MEM train_extra='${TRAIN_EXTRA}'" >> "$OUT/hardware.txt"

# 1. build
source "$SRC/research/render_less/scripts/nvcc_build.sh"
build() {  # name extra_flags  -> ./puffer_<name>
    local name=$1; shift
    nvcc_build "puffer_$name" src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT $PREC "$@"
}
log "build start"
t0=$(date +%s)
build stock & p1=$!
build pixels -DBREAKOUT_PIXELS & p2=$!
build pixels_full -DBREAKOUT_PIXELS -DBPX_FULL_RENDER & p3=$!
# GPU env (build.sh --cu): simulation and observations stay on the device.
NVCC_ENV_HEADER=ocean/breakout/breakout.cu build stock_cu & p4=$!
NVCC_ENV_HEADER=ocean/breakout/breakout.cu build pixels_cu -DBREAKOUT_PIXELS & p5=$!
wait $p1 || { log "stock build FAILED"; tail -30 "$OUT/build_puffer_stock.log"; exit 1; }
wait $p2 || { log "pixel build FAILED"; tail -30 "$OUT/build_puffer_pixels.log"; exit 1; }
wait $p3 || { log "pixel full-render build FAILED"; tail -30 "$OUT/build_puffer_pixels_full.log"; exit 1; }
wait $p4 || { log "stock GPU-env build FAILED"; tail -30 "$OUT/build_puffer_stock_cu.log"; exit 1; }
wait $p5 || { log "pixel GPU-env build FAILED"; tail -30 "$OUT/build_puffer_pixels_cu.log"; exit 1; }
log "build ok in $(( $(date +%s) - t0 ))s"
sha256sum puffer_stock puffer_pixels puffer_pixels_full puffer_stock_cu puffer_pixels_cu > "$OUT/build-sha256.txt"

# 2. CPU parity on this node
log "parity suite"
CC="${CC_PARITY:-gcc}" PIN=$(cat PIN.txt) bash research/render_less/tests/run_parity.sh "$OUT/parity" \
    > "$OUT/parity_stdout.log" 2>&1 || log "parity suite returned $?"
grep -E 'RESULT|bench\[|identical|DIFFERS|dirty==' "$OUT/parity/parity.log" | tee -a "$OUT/run.log" || true
if ! grep -q 'RESULT: PASS' "$OUT/parity/parity.log" || grep -qE 'DIFFERS|RESULT: FAIL' "$OUT/parity/parity.log"; then
    log "parity suite did not pass; skipping training"
    exit 1
fi

# 2b. pixel encoder: correctness vs CPU reference, coverage, benchmark
ENC_TEST=research/render_less/tests/encoder_check.cu
if [ -f "$ENC_TEST" ]; then
    log "encoder check/bench"
    read B_ROLL B_TRAIN < <(echo "$TRAIN_EXTRA" | awk '{
        r=4096; t=65536
        for (i=1;i<=NF;i++) { split($i,kv,"="); if (kv[1]=="--vec.total_agents") r=kv[2];
            if (kv[1]=="--train.minibatch_size") t=kv[2] }
        print r, t }')
    ENC_PX="-DBREAKOUT_PIXELS"
    nvcc_build enc_v2 "$ENC_TEST" $ENC_PX $PREC & e1=$!
    e3=""
    if [ -z "$PREC" ]; then nvcc_build enc_v2_fp32 "$ENC_TEST" $ENC_PX -DPRECISION_FLOAT & e3=$!; fi
    enc_fail=0
    for p in $e1 $e3; do wait $p || { log "encoder build FAILED (pid $p)"; enc_fail=1; }; done
    {
        for b in ${e3:+enc_v2_fp32} enc_v2; do
            [ -x "./$b" ] || { echo "$b: not built"; continue; }
            echo "== $b check"; rc=0; "./$b" check || rc=$?; echo "rc=$rc"
            [ "$rc" = 0 ] || echo "CHECK FAILED: $b"
        done
        for b in enc_v2; do
            [ -x "./$b" ] || continue
            echo "== $b bench"; rc=0; "./$b" bench "$B_ROLL" "$B_TRAIN" 20 || rc=$?; echo "rc=$rc"
        done
    } > "$OUT/encoder_check.log" 2>&1
    grep -E 'RESULT|bench\[|check\[|not built|FAILED|CUDA' "$OUT/encoder_check.log" | tee -a "$OUT/run.log" || true
    # Every check binary must build and pass; one PASS must not cover for another's failure.
    if [ "$enc_fail" = 1 ] || grep -qE 'RESULT: FAIL|CHECK FAILED|not built' "$OUT/encoder_check.log"; then
        log "encoder check did not pass; skipping training"
        exit 1
    fi
fi

# 2c. GPU pixel renderer (breakout.cu) vs CPU rasterizer: byte-identical frames
GPU_RENDER_TEST=research/render_less/tests/gpu_render_check.cu
if [ -f "$GPU_RENDER_TEST" ]; then
    log "gpu render check"
    "${CC_PARITY:-gcc}" -O2 -std=gnu11 -Wno-unused-function -DPLATFORM_DESKTOP -DBREAKOUT_PIXELS \
        -I. -Isrc -Iocean/breakout -Ivendor -Iraylib-5.5_linux_amd64/include \
        -c research/render_less/tests/cpu_ref_render.c -o cpu_ref_render.o \
        > "$OUT/build_cpu_ref_render.log" 2>&1 || log "cpu_ref_render build FAILED"
    nvcc_build gpu_render_check "$GPU_RENDER_TEST" -DBREAKOUT_PIXELS cpu_ref_render.o \
        || { log "gpu_render_check build FAILED; skipping training"; exit 1; }
    rc=0; ./gpu_render_check 512 3000 > "$OUT/gpu_render_check.log" 2>&1 || rc=$?
    grep -E 'gpu==cpu|bench:|RESULT|CUDA' "$OUT/gpu_render_check.log" | tee -a "$OUT/run.log" || true
    if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/gpu_render_check.log"; then
        log "gpu render check did not pass; skipping training"
        exit 1
    fi
fi

# 3/4. training runs. agent step = one policy decision = frameskip (3) sim frames.
train() {  # bin run_id steps async seed [extra...]
    local bin=$1 id=$2 steps=$3 async=$4 seed=$5; shift 5
    log "train $id (steps=$steps async=$async seed=$seed)"
    local t0=$(date +%s.%N)
    timeout "$RUN_TIMEOUT" "./$bin" train --base.run_id="$id" --base.seed="$seed" \
        --base.async="$async" --train.total_timesteps="$steps" \
        --base.log_dir="$OUT/logs" --base.checkpoint_dir="$OUT/ckpt" \
        --base.eval_episodes="$EVAL_EPISODES" --sweep.downsample=64 $TRAIN_EXTRA "$@" \
        > "$OUT/logs/$id.stdout" 2>&1
    local rc=$?
    local t1=$(date +%s.%N)
    echo "$id rc=$rc wall_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')" | tee -a "$OUT/run.log"
}
set +e
# STOCK_RUNS=0 skips the state-obs reference; THREAD_SWEEP="" skips the sweep;
# CPU_PX_RUNS=0 skips the CPU-env pixel runs; CU_RUNS=0 skips the GPU-env runs.
for s in $SEEDS; do
    [ "${STOCK_RUNS:-1}" = 1 ] && train puffer_stock "stock-async-s$s" "$STOCK_STEPS" 1 "$s"
    [ "${CPU_PX_RUNS:-1}" = 1 ] && train puffer_pixels "pixels-async-s$s" "$PX_STEPS" 1 "$s"
done
# GPU env (no CPU rollout workers, so no async pipelining; full-horizon graphs).
if [ "${CU_RUNS:-1}" = 1 ]; then
    for s in $SEEDS; do
        train puffer_stock_cu "stockcu-s$s" "$STOCK_STEPS" 0 "$s"
        train puffer_pixels_cu "pixelscu-s$s" "$PX_STEPS" 0 "$s"
    done
fi
first=$(echo $SEEDS | awk '{print $1}')
[ "${STOCK_RUNS:-1}" = 1 ] && train puffer_stock "stock-sync-s$first" 20000000 0 "$first"
train puffer_pixels "pixels-sync-s$first" 20000000 0 "$first"
# Same run with the always-full renderer (byte-identical frames): isolates the
# wall-time effect of dirty-region rendering.
train puffer_pixels_full "pixelsfull-sync-s$first" 20000000 0 "$first"
# CPU sensitivity: env workers vs. wall time (serial mode, short).
for th in ${THREAD_SWEEP-4 8 15}; do
    train puffer_pixels "pixels-sync-th$th-s$first" 10000000 0 "$first" --vec.num_threads="$th"
done

# 5. nsys timeline (short)
NSYS=$(command -v nsys || ls -d /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys \
    /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)
if [ -n "$NSYS" ]; then
    "$NSYS" --version > "$OUT/nsys/version.txt"
    for spec in "puffer_pixels 0 pixels-async0" "puffer_pixels 1 pixels-async1" "puffer_pixels_cu 0 pixelscu"; do
        read -r bin mode name <<< "$spec"
        [ -x "./$bin" ] || continue
        log "nsys $name"
        timeout 600 "$NSYS" profile --force-overwrite=true --trace=cuda,nvtx,osrt \
            --sample=cpu --cpuctxsw=none --capture-range=cudaProfilerApi --cuda-graph-trace=node \
            --capture-range-end=stop --kill=none -o "$OUT/nsys/$name" \
            "./$bin" train --base.profile=1 --base.seed=$first --base.async=$mode \
            --base.run_id="nsys-$name" --train.total_timesteps=8000000 \
            --base.log_dir="$OUT/nsys" --base.checkpoint_dir="$OUT/ckpt" \
            --base.eval_episodes=0 $TRAIN_EXTRA > "$OUT/nsys/$name.log" 2>&1
        "$NSYS" stats --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum,cuda_gpu_mem_time_sum \
            --format csv -o "$OUT/nsys/$name" "$OUT/nsys/$name.nsys-rep" \
            > /dev/null 2>&1 || true
    done
else
    echo "nsys unavailable" > "$OUT/nsys/error.txt"
fi
rm -rf "$OUT/ckpt"
log "done"
