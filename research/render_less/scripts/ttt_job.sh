#!/bin/bash
# Time-to-target on held-out eval episodes (protocol: research/render_less/PROTOCOL.md).
# Submit with JOB_SCRIPT=ttt_job.sh research/render_less/scripts/submit_galvani.sh ttt
#
# For every seed x horizon x arm: train with checkpoints every CKPT_EPOCHS epochs
# and no post-train eval, then score checkpoints with `puffer eval` on
# EVAL_EPISODES episodes from a different seed. ttt.py turns the scores plus the
# dashboard uptime into time/steps to the target.
#
# Arms (GPU env, --cu): stockcu = state obs; pixelscu = pixels at BPX_SCALE 6
# (55x96); pixelscuN = pixels at BPX_SCALE N (e.g. pixelscu12 = 28x48);
# patchcuN = BPX_SCALE N with the 8x8 patch encoder (-DBPXE_PATCH=8).
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT/logs" "$OUT/evals" "$OUT/ckpt"
cd "$SRC"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
SEEDS=${SEEDS:-"73 74 75 76 77"}
HORIZONS=${HORIZONS:-"55000000 200000000"}
CKPT_EPOCHS=${CKPT_EPOCHS:-20}       # 20 x 4096 agents x 32 steps = 2.6M steps
EVAL_EPISODES=${EVAL_EPISODES:-256}
EVAL_AGENTS=${EVAL_AGENTS:-256}   # episodes run ~14k steps, so eval time is latency-bound
EVAL_STRIDE=${EVAL_STRIDE:-4}        # coarse pass over every 4th checkpoint, then refine
TARGET=${TARGET:-800}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
ARMS=${ARMS:-"stockcu pixelscu"}
arm_flags() {
    case "$1" in
        stockcu) echo "" ;;
        pixelscu) echo "-DBREAKOUT_PIXELS" ;;
        pixelscu[0-9]*) echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${1#pixelscu}" ;;
        patchcu[0-9]*) echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${1#patchcu} -DBPXE_PATCH=8" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
unset OMP_NUM_THREADS

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    lscpu | grep -E 'Model name' || true
    cat "$SRC/COMMIT.txt"
    echo "seeds=$SEEDS horizons=$HORIZONS ckpt_epochs=$CKPT_EPOCHS eval_episodes=$EVAL_EPISODES"
    echo "eval_agents=$EVAL_AGENTS eval_stride=$EVAL_STRIDE target=$TARGET arms=$ARMS"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)
[ "$CC_CAP" -ge 80 ] || { log "needs bf16 (sm_80+)"; exit 1; }

source "$SRC/research/render_less/scripts/nvcc_build.sh"
log "build start"
pids=()
for name in $ARMS; do
    flags=$(arm_flags "$name")
    NVCC_ENV_HEADER=ocean/breakout/breakout.cu nvcc_build "puffer_$name" src/pufferl.cu \
        -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT $flags & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { log "build FAILED (see $OUT/build_puffer_*.log)"; exit 1; }; done
log "build ok"

# Gates, per pixel arm (its own -D flags): the GPU renderer matches the CPU
# rasterizer byte for byte, and the encoder matches its CPU reference.
for name in $ARMS; do
    flags=$(arm_flags "$name")
    case "$flags" in *BREAKOUT_PIXELS*) ;; *) continue ;; esac
    "${CC_PARITY:-gcc}" -O2 -std=gnu11 -Wno-unused-function -DPLATFORM_DESKTOP $flags \
        -I. -Isrc -Iocean/breakout -Ivendor -Iraylib-5.5_linux_amd64/include \
        -c research/render_less/tests/cpu_ref_render.c -o "cpu_ref_$name.o" \
        > "$OUT/build_cpu_ref_$name.log" 2>&1 || { log "cpu_ref_render build FAILED ($name)"; exit 1; }
    nvcc_build "gpu_render_check_$name" research/render_less/tests/gpu_render_check.cu $flags \
        "cpu_ref_$name.o" || { log "gpu_render_check build FAILED ($name)"; exit 1; }
    nvcc_build "encoder_check_$name" research/render_less/tests/encoder_check.cu $flags \
        || { log "encoder_check build FAILED ($name)"; exit 1; }
    rc=0; "./gpu_render_check_$name" 512 3000 > "$OUT/gpu_render_check_$name.log" 2>&1 || rc=$?
    grep -E 'gpu==cpu|bench:|RESULT' "$OUT/gpu_render_check_$name.log" | sed "s/^/$name: /" \
        | tee -a "$OUT/run.log" || true
    if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/gpu_render_check_$name.log"; then
        log "gpu render check did not pass ($name); stopping"; exit 1
    fi
    rc=0; "./encoder_check_$name" check > "$OUT/encoder_check_$name.log" 2>&1 || rc=$?
    grep -E 'check|RESULT' "$OUT/encoder_check_$name.log" | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
    if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/encoder_check_$name.log"; then
        log "encoder check did not pass ($name); stopping"; exit 1
    fi
done

set +e
failed=0
runs=()
for s in $SEEDS; do
    for h in $HORIZONS; do
        for name in $ARMS; do
            id="$name-h$((h / 1000000))M-s$s"
            log "train $id"
            t0=$(date +%s.%N)
            timeout "$RUN_TIMEOUT" "./puffer_$name" train --base.run_id="$id" --base.seed="$s" \
                --base.async=0 --train.total_timesteps="$h" \
                --base.checkpoint_interval="$CKPT_EPOCHS" --base.eval_episodes=0 \
                --base.log_dir="$OUT/logs" --base.checkpoint_dir="$OUT/ckpt" --sweep.downsample=64 \
                > "$OUT/logs/$id.stdout" 2>&1
            rc=$?
            echo "$id rc=$rc wall_s=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')" \
                | tee -a "$OUT/run.log"
            if [ "$rc" = 0 ]; then runs+=("$name|$id|$s"); else failed=1; fi
        done
    done
done

# Score checkpoints on held-out episodes (eval seed = train seed + 1000).
# Coarse pass over every EVAL_STRIDE-th checkpoint plus the last; then the
# checkpoints before the first coarse pass, in order, until one reaches TARGET.
evalc() {  # bin ckpt seed csv
    local line
    line=$(timeout 600 "./$1" eval "$2" --headless --base.eval_episodes="$EVAL_EPISODES" \
        --base.eval_agents="$EVAL_AGENTS" --train.minibatch_size=$((EVAL_AGENTS * 32)) \
        --base.seed="$3" 2>&1 | grep CUDA_EVAL | tail -1)
    local step=$(basename "$2" .bin)
    local score=$(echo "$line" | sed -n 's/.*score=\([-0-9.]*\).*/\1/p')
    echo "$((10#$step)),${score:-nan}" >> "$4"
    echo "${score:-nan}"
}
for r in "${runs[@]}"; do
    IFS='|' read -r name id s <<< "$r"
    mapfile -t ck < <(ls "$OUT/ckpt/breakout/$id"/*.bin 2>/dev/null | sort)
    csv="$OUT/evals/$id.csv"; echo "step,score" > "$csv"
    n=${#ck[@]}
    [ "$n" -gt 0 ] || { log "no checkpoints for $id"; failed=1; continue; }
    log "eval $id ($n checkpoints)"
    first=-1
    for ((i = EVAL_STRIDE - 1; i < n; i += EVAL_STRIDE)); do
        sc=$(evalc "puffer_$name" "${ck[$i]}" $((s + 1000)) "$csv")
        if [ "$first" -lt 0 ] && awk -v a="$sc" -v t="$TARGET" 'BEGIN{exit !(a >= t)}'; then first=$i; fi
    done
    [ $(( (n - 1) % EVAL_STRIDE )) = $((EVAL_STRIDE - 1)) ] || evalc "puffer_$name" "${ck[$((n - 1))]}" $((s + 1000)) "$csv" > /dev/null
    if [ "$first" -ge 0 ]; then
        for ((i = first - EVAL_STRIDE + 1; i < first; i++)); do
            [ "$i" -ge 0 ] || continue
            sc=$(evalc "puffer_$name" "${ck[$i]}" $((s + 1000)) "$csv")
            awk -v a="$sc" -v t="$TARGET" 'BEGIN{exit !(a >= t)}' && break
        done
    fi
done
rm -rf "$OUT/ckpt"
log "done (failed=$failed)"
exit $failed
