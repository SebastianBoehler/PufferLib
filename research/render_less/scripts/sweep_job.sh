#!/bin/bash
# Protein hyperparameter sweep per arm, cost = training uptime (PufferLib's
# built-in `sweep` mode), then sweep_best.py picks the fastest config that
# reached the score. Tuning only: claims come from ttt_job.sh on seeds 73-77
# with the picked config (configs/<arm>-tuned.args).
# Submit: JOB_SCRIPT=sweep_job.sh ARMS="stockcu pixelscu12" submit_galvani.sh sweep
#
# Same sweep space for every arm of a task: config/default.ini + the env's ini
# [sweep.*] sections, except env.frameskip, which is pinned at the ini value
# (it changes the game: 3 on Breakout, 8 on Pong). Each arm gets the same
# number of trials; the cost cap scales with the arm's untuned time to target.
# Trials train with seed 1, outside the evaluation seeds 73-77.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT/logs" "$OUT/ckpt"
cd "$SRC"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
ARMS=${ARMS:-"stockcu pixelscu12"}
SWEEP_RUNS=${SWEEP_RUNS:-150}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
unset OMP_NUM_THREADS
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
max_cost() {  # seconds: ~5x the arm's untuned best median time to target
    case "${1%%-*}" in
        stockcu) echo 10 ;;
        pongcu) echo 3 ;;
        pongpx*) echo 10 ;;
        pixelscu16) echo 17 ;;
        apongcu) echo 5 ;;      # amendment 11: untuned run took 2 s to 20M steps
        apongpx*) echo 20 ;;    # ~1e8 steps at the untuned 4.1M steps/s, x0.8  # amendment 10: ~7x its best (2.38 s), as stockcu's 10 s is ~7x 1.49 s
        *) echo 60 ;;
    esac
}
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    cat "$SRC/COMMIT.txt"
    echo "arms=$ARMS sweep_runs=$SWEEP_RUNS"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)

source "$SRC/research/render_less/scripts/arms.sh"
build_and_gate $ARMS

# Pin frameskip: drop its sweep section from this staged copy only.
for ini in config/breakout.ini config/pong.ini; do
    awk '/^\[sweep\.env\.frameskip\]/{skip=1; next} /^\[/{skip=0} !skip' "$ini" > ini.tmp && mv ini.tmp "$ini"
    grep -q 'sweep.env.frameskip' "$ini" && { log "frameskip still swept ($ini)"; exit 1; }
done
# At the pin, config/pong.ini has vf_coef = 5 but default.ini sweeps it over
# [0.1, 4], and `puffer sweep` refuses a default outside its range. Widen the
# range to [0.1, 5] for Pong (both arms) so the untuned config is the start.
printf '\n[sweep.train.vf_coef]\ndistribution = uniform\nmin = 0.1\nmax = 5.0\nscale = auto\n' >> config/pong.ini
for env in $(for n in $ARMS; do arm_env "$n"; done | sort -u); do
    log "sweep space ($env): $(grep -ho '^\[sweep\.[a-z_]*\.[a-z_]*\]' config/default.ini config/$env.ini | sort -u | tr '\n' ' ')"
done

set +e
for name in $ARMS; do
    log "sweep $name (runs=$SWEEP_RUNS max_cost=$(max_cost "$name"))"
    timeout 5400 "./puffer_$name" sweep $(arm_base_args "$name") --base.eval_episodes=0 --base.seed=1 \
        --base.log_dir="$OUT/logs/$name" --base.checkpoint_dir="$OUT/ckpt" \
        --sweep.max_runs="$SWEEP_RUNS" --sweep.max_suggestion_cost="$(max_cost "$name")" \
        --sweep.gpus=1 > "$OUT/sweep_$name.log" 2>&1
    log "sweep $name rc=$? runs=$(grep -c '^sweep run=' "$OUT/sweep_$name.log")"
    rm -rf "$OUT/ckpt"
done
log "done"
