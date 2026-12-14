#!/bin/bash
# Time-to-target on held-out eval episodes (protocol: research/render_less/PROTOCOL.md).
# Submit with JOB_SCRIPT=ttt_job.sh research/render_less/scripts/submit_galvani.sh ttt
#
# For every seed x horizon x arm: train with checkpoints every CKPT_EPOCHS epochs
# and no post-train eval, then score checkpoints with `puffer eval` on
# EVAL_EPISODES episodes from a different seed. ttt.py turns the scores plus the
# dashboard uptime into time/steps to the target.
#
# Arms: see arms.sh.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
# Checkpoints go to node-local disk: saves to the shared filesystem stalled
# training for 50-390 ms at times, which the checkpoint clock would charge.
CKPT=${CKPT_ROOT:-${TMPDIR:-/tmp}/render_less_ckpt_${SLURM_JOB_ID:-$$}}
mkdir -p "$OUT/logs" "$OUT/evals" "$CKPT"
cd "$SRC"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
SEEDS=${SEEDS:-"73 74 75 76 77"}
HORIZONS=${HORIZONS:-"55000000 200000000"}
CKPT_EPOCHS=${CKPT_EPOCHS:-20}       # 20 x 4096 agents x 32 steps = 2.6M steps
CKPT_STEPS=${CKPT_STEPS:-}           # if set: checkpoint every ~CKPT_STEPS steps for every arm
EVAL_EPISODES=${EVAL_EPISODES:-256}
EVAL_AGENTS=${EVAL_AGENTS:-256}   # episodes run ~14k steps, so eval time is latency-bound
EVAL_STRIDE=${EVAL_STRIDE:-4}        # coarse pass over every 4th checkpoint, then refine
TARGET=${TARGET:-800}
RUN_TIMEOUT=${RUN_TIMEOUT:-900}
ARMS=${ARMS:-"stockcu pixelscu"}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
unset OMP_NUM_THREADS

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    lscpu | grep -E 'Model name' || true
    cat "$SRC/COMMIT.txt"
    echo "seeds=$SEEDS horizons=$HORIZONS ckpt_epochs=$CKPT_EPOCHS ckpt_steps=$CKPT_STEPS eval_episodes=$EVAL_EPISODES"
    echo "eval_agents=$EVAL_AGENTS eval_stride=$EVAL_STRIDE target=$TARGET arms=$ARMS"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)
[ "$CC_CAP" -ge 80 ] || { log "needs bf16 (sm_80+)"; exit 1; }

source "$SRC/research/render_less/scripts/arms.sh"
build_and_gate $ARMS
for name in $ARMS; do
    log "$name: total_agents=$(arm_value "$name" vec total_agents) horizon=$(arm_value "$name" train horizon) checkpoint every $(arm_ckpt_epochs "$name") epochs"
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
            # Atari Pong (FlashRL head-to-head): log every epoch for FlashRL's metric.
            if [[ $name == apong* ]]; then export PUF_EPOCH_LOG=1; else unset PUF_EPOCH_LOG; fi
            timeout "$RUN_TIMEOUT" "./puffer_$name" train --base.run_id="$id" --base.seed="$s" \
                $(arm_base_args "$name") --train.total_timesteps="$h" \
                --base.checkpoint_interval="$(arm_ckpt_epochs "$name")" --base.eval_episodes=0 \
                --base.log_dir="$OUT/logs" --base.checkpoint_dir="$CKPT" --sweep.downsample=64 \
                $(arm_args "$name") > "$OUT/logs/$id.stdout" 2>&1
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
# EVAL_DISJOINT=1 (amendment 15): evals also give the envs their own streams
# (PUF_ENV_SEED = eval seed; training never sets it, so training is unchanged).
# The first seed is then also scored the old way into evals_legacy/, which must
# stay byte-identical to earlier jobs.
EVAL_DISJOINT=${EVAL_DISJOINT:-0}
evalc() {  # bin ckpt seed csv env_seed
    local line
    line=$(env ${5:+PUF_ENV_SEED=$5} timeout 600 "./$1" eval "$2" --headless $(arm_args "${1#puffer_}") \
        --base.eval_episodes="$EVAL_EPISODES" \
        --base.eval_agents="$EVAL_AGENTS" --train.minibatch_size=$((EVAL_AGENTS * 32)) \
        --base.seed="$3" 2>&1 | grep CUDA_EVAL | tail -1)
    local step=$(basename "$2" .bin)
    local score=$(echo "$line" | sed -n 's/.*score=\([-0-9.]*\).*/\1/p')
    echo "$((10#$step)),${score:-nan}" >> "$4"
    echo "${score:-nan}"
}
eval_run() {  # name id seed csv env_seed
    local name=$1 id=$2 s=$3 csv=$4 es=$5 i sc first=-1
    echo "step,score" > "$csv"
    local n=${#ck[@]}
    for ((i = EVAL_STRIDE - 1; i < n; i += EVAL_STRIDE)); do
        sc=$(evalc "puffer_$name" "${ck[$i]}" $((s + 1000)) "$csv" "$es")
        if [ "$first" -lt 0 ] && awk -v a="$sc" -v t="$TARGET" 'BEGIN{exit !(a >= t)}'; then first=$i; fi
    done
    if [ $(( (n - 1) % EVAL_STRIDE )) != $((EVAL_STRIDE - 1)) ]; then
        sc=$(evalc "puffer_$name" "${ck[$((n - 1))]}" $((s + 1000)) "$csv" "$es")
        # Only the final checkpoint passed: refine the interval before it too.
        if [ "$first" -lt 0 ] && awk -v a="$sc" -v t="$TARGET" 'BEGIN{exit !(a >= t)}'; then first=$((n - 1)); fi
    fi
    if [ "$first" -ge 0 ]; then
        for ((i = first - EVAL_STRIDE + 1; i < first; i++)); do
            [ "$i" -ge 0 ] || continue
            sc=$(evalc "puffer_$name" "${ck[$i]}" $((s + 1000)) "$csv" "$es")
            awk -v a="$sc" -v t="$TARGET" 'BEGIN{exit !(a >= t)}' && break
        done
    fi
}
first_seed=${SEEDS%% *}
for r in "${runs[@]}"; do
    IFS='|' read -r name id s <<< "$r"
    mapfile -t ck < <(ls "$CKPT/$(arm_env "$name")/$id"/*.bin 2>/dev/null | sort)
    [ "${#ck[@]}" -gt 0 ] || { log "no checkpoints for $id"; failed=1; continue; }
    if [ "$EVAL_DISJOINT" = 1 ]; then
        log "eval $id (${#ck[@]} checkpoints, disjoint env streams)"
        eval_run "$name" "$id" "$s" "$OUT/evals/$id.csv" $((s + 1000))
        if [ "$s" = "$first_seed" ]; then
            mkdir -p "$OUT/evals_legacy"
            log "eval $id (legacy env streams)"
            eval_run "$name" "$id" "$s" "$OUT/evals_legacy/$id.csv" ""
        fi
    else
        log "eval $id (${#ck[@]} checkpoints)"
        eval_run "$name" "$id" "$s" "$OUT/evals/$id.csv" ""
    fi
done
rm -rf "$CKPT"
log "done (failed=$failed)"
exit $failed
