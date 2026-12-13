#!/bin/bash
# FlashRL's own Pong runner (blog/appendix/run_flashrl.py, 16 seeds) on our node.
# Setup (CPU job, downloads): JOB_SCRIPT=flashrl_job.sh FLASHRL_MODE=setup PARTITION=cpu-galvani \
#     RES="-c 8 --mem=32G" submit_galvani.sh flashrl-setup
# Run (GPU job):              JOB_SCRIPT=flashrl_job.sh FLASHRL_MODE=run submit_galvani.sh flashrl
# The venv lives outside the stage dir and is reused; FlashRL is pinned by commit.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
OUT="$STAGE/results"
mkdir -p "$OUT"
ROOT=$(dirname "$STAGE")
VENV="$ROOT/flashrl-venv"
FLASHRL_COMMIT=e801768e7707054bd55eb9eb6b46f630fc5f1733
FRL="$ROOT/flashrl-$FLASHRL_COMMIT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
setup() {
    # System python3.11 (FlashRL needs >= 3.10); the uv-built 3.12 has no working ensurepip.
    PY=${PY:-/usr/bin/python3.11}
    [ -d "$FRL" ] || { git clone -q https://github.com/codingfisch/flashrl.git "$FRL" && git -C "$FRL" checkout -q "$FLASHRL_COMMIT"; }
    [ -x "$VENV/bin/pip" ] || { rm -rf "$VENV"; "$PY" -m venv "$VENV"; }
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q "$FRL"
    "$VENV/bin/pip" freeze > "$OUT/pip_freeze.txt"
    log "setup done: $(git -C "$FRL" rev-parse HEAD)"
}
case "${FLASHRL_MODE:-run}" in
setup)
    setup
    ;;
trainpy)
    # Cross-check of flashrl_ram.py: FlashRL's own train.py with its RAM config.
    export FLASHRL_ARCH=${FLASHRL_ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)}
    cd "$FRL"
    for seed in 1 2 3; do
        log "train.py --env AtariPong -c ram --seed $seed"
        "$VENV/bin/python" train.py --env AtariPong -c ram --seed $seed -b flash -ek use_pixels=False frameskip=4 device=cuda --play_time none \
            --plots none --log "$OUT/trainpy_ram_s$seed" > "$OUT/trainpy_ram_s$seed.txt" 2>&1 || log "rc=$?"
        tail -c 600 "$OUT/trainpy_ram_s$seed.txt" | tr '\r' '\n' | tail -3 | tee -a "$OUT/run.log"
    done
    ;;
run)
    # The CPU queue can be slow: a run job sets up the venv itself when it is missing.
    [ -x "$VENV/bin/pip" ] && [ -d "$FRL" ] || setup
    {
        echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
        echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
        lscpu | grep -E 'Model name' || true
        echo "flashrl: $(git -C "$FRL" rev-parse HEAD)"
        "$VENV/bin/python" -c 'import torch; print("torch", torch.__version__, torch.version.cuda)'
    } > "$OUT/hardware.txt" 2>&1
    cat "$OUT/hardware.txt"
    # FlashRL's native-arch check wants sm_86+ (RTX 30 series); the A100 is sm_80,
    # which has the bf16 mma and cp.async its kernels use. FlashRL's own
    # FLASHRL_ARCH knob builds for a named arch and skips that check; its code is
    # unchanged. sm_80 is below what FlashRL's author supports: a deviation.
    export FLASHRL_ARCH=${FLASHRL_ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)}
    echo "FLASHRL_ARCH=$FLASHRL_ARCH" | tee -a "$OUT/hardware.txt"
    cd "$FRL/blog/appendix"
    # A first run JIT-compiles FlashRL's kernels; its times are excluded by the runner (t0 after setup).
    for i in 1 2; do
        log "run_flashrl.py pass $i"
        "$VENV/bin/python" run_flashrl.py 2>&1 | tee "$OUT/run_flashrl_pass$i.txt"
    done
    # Its RAM config (AtariPong.CONFIGS['ram']) with the same loop and clock (our script).
    cd "$FRL"
    for i in 1 2; do
        log "flashrl_ram.py pass $i"
        "$VENV/bin/python" "$STAGE/source/research/render_less/scripts/flashrl_ram.py" 2>&1 \
            | tee "$OUT/flashrl_ram_pass$i.txt"
    done
    log "done"
    ;;
esac
