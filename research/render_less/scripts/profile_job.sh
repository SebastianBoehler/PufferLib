#!/bin/bash
# nsys kernel profile of each arm's training loop (research/render_less).
# Submit with JOB_SCRIPT=profile_job.sh research/render_less/scripts/submit_galvani.sh profile
#
# Builds and gates ARMS (arms.sh), then per arm one short training run under
# nsys (capture = the trainer's profile window, --base.profile=1) with the
# arm's base/train args, and exports kernel / API / memcpy summaries as CSV.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT/logs" "$OUT/nsys" "$OUT/ckpt"
cd "$SRC"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
ARMS=${ARMS:-"stockcu pixelscu12-tuned"}
PROFILE_STEPS=${PROFILE_STEPS:-20000000}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
unset OMP_NUM_THREADS

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    lscpu | grep -E 'Model name' || true
    cat "$SRC/COMMIT.txt"
    echo "arms=$ARMS profile_steps=$PROFILE_STEPS"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)

source "$SRC/research/render_less/scripts/arms.sh"
build_and_gate $ARMS

NSYS=$(command -v nsys || ls -d /usr/local/cuda*/bin/nsys /opt/nvidia/nsight-systems*/bin/nsys \
    /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1 || true)
[ -n "$NSYS" ] || { log "nsys unavailable"; exit 1; }
"$NSYS" --version > "$OUT/nsys/version.txt"
for name in $ARMS; do
    log "nsys $name"
    timeout 900 "$NSYS" profile --force-overwrite=true --trace=cuda,nvtx,osrt \
        --sample=cpu --cpuctxsw=none --capture-range=cudaProfilerApi --cuda-graph-trace=node \
        --capture-range-end=stop --kill=none -o "$OUT/nsys/$name" \
        "./puffer_$name" train --base.profile=1 --base.seed=73 $(arm_base_args "$name") \
        --base.run_id="nsys-$name" --train.total_timesteps="$PROFILE_STEPS" \
        --base.log_dir="$OUT/logs" --base.checkpoint_dir="$OUT/ckpt" \
        --base.eval_episodes=0 $(arm_args "$name") > "$OUT/nsys/$name.log" 2>&1 \
        || log "nsys $name rc=$?"
    "$NSYS" stats --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum,cuda_gpu_mem_time_sum \
        --format csv -o "$OUT/nsys/$name" "$OUT/nsys/$name.nsys-rep" > /dev/null 2>&1 || true
    # Per-launch trace (grid/block dims, order) to attribute same-named GEMMs.
    "$NSYS" stats --force-export=true --report cuda_gpu_trace --format csv \
        -o "$OUT/nsys/$name" "$OUT/nsys/$name.nsys-rep" > /dev/null 2>&1 \
        && gzip -f "$OUT/nsys/${name}_cuda_gpu_trace.csv" || true
done
# Encoder component benchmark per pixel arm: rollout fwd at the arm's agent
# count, train fwd and fwd+bwd at its minibatch (encoder_check, built by the gates).
for name in $ARMS; do
    [ -x "./encoder_check_$name" ] || continue
    args=" $(arm_args "$name") "
    agents=$(echo "$args" | sed -n 's/.*--vec.total_agents=\([0-9]*\).*/\1/p')
    mb=$(echo "$args" | sed -n 's/.*--train.minibatch_size=\([0-9]*\).*/\1/p')
    "./encoder_check_$name" bench "${agents:-4096}" "${mb:-65536}" 50 2>&1 | sed "s/^/$name: /" \
        | tee -a "$OUT/run.log" || true
done
rm -rf "$OUT/ckpt" "$OUT"/nsys/*.sqlite
log "done"
