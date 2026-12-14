#!/bin/bash
# Encoder kernel variants: build encoder_check per (arm, extra flags), run the
# correctness check, then the component bench at the arm's rollout batch and
# minibatch. Submit: JOB_SCRIPT=kernel_bench_job.sh KB_VARIANTS="..." submit_galvani.sh kbench
# KB_VARIANTS: space-separated arm:FLAG=VAL+FLAG=VAL:agents:minibatch entries.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT"
cd "$SRC"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
export LD_LIBRARY_PATH="$NCCL_DIR/lib:$CUDA_HOME/lib64:${TOOLCHAIN_LIB:-}:${LD_LIBRARY_PATH:-}"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/run.log"; }
{
    echo "date_utc: $(date -u +%FT%TZ)  host: $(hostname)  slurm_job: ${SLURM_JOB_ID:-none}"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
    cat "$SRC/COMMIT.txt"
    echo "variants=$KB_VARIANTS"
} > "$OUT/hardware.txt" 2>&1
cat "$OUT/hardware.txt"
CC_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0} | head -1 | tr -d .)
source "$SRC/research/render_less/scripts/arms.sh"
source "$SRC/research/render_less/scripts/nvcc_build.sh"
i=0
for v in $KB_VARIANTS; do
    IFS=: read -r arm extra agents mb <<< "$v"
    i=$((i + 1))
    flags="$(arm_flags "$arm") $(echo "$extra" | tr '+' '\n' | sed '/^$/d; s/^/-D/' | tr '\n' ' ')"
    env=$(arm_env "$arm")
    hdr=""; [ "$env" = atari_pong ] && hdr=ocean/atari_pong/atari_pong.cu
    name="kb${i}_$arm"
    NVCC_ENV=$env NVCC_ENV_HEADER=${hdr:-ocean/$env/$env.h} nvcc_build "$name" \
        research/render_less/tests/encoder_check.cu $flags || { log "$name build FAILED: $flags"; continue; }
    rc=0; "./$name" check > "$OUT/$name.log" 2>&1 || rc=$?
    log "$name [$flags] check rc=$rc: $(grep -c 'RESULT: PASS' "$OUT/$name.log") PASS"
    grep -E 'max\|err|cosine|bit-identical' "$OUT/$name.log" | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
    if [ -n "${KB_NCU:-}" ]; then  # Nsight Compute on the named kernels (e.g. bpxe_conv_bwd|bpxe_conv_fwd)
        NCU=$(command -v ncu || ls "$CUDA_HOME"/bin/ncu /usr/local/cuda*/bin/ncu 2>/dev/null | head -1 || true)
        if [ -n "$NCU" ]; then
            "$NCU" --kernel-name "regex:${KB_NCU}" --launch-skip 10 --launch-count 2 --set full \
                "./$name" bench "$agents" "$mb" 20 > "$OUT/${name}_ncu.txt" 2>&1 || log "ncu $name rc=$?"
            grep -E "Duration|Throughput|Stall|Warp Cycles|Occupancy|Registers|Shared Memory|Bank|Issue|Eligible|ERR" \
                "$OUT/${name}_ncu.txt" | head -60 | sed "s/^/$name ncu: /" | tee -a "$OUT/run.log" || true
        else
            log "ncu unavailable"
        fi
    fi
    for rep in 1 2 3; do
        "./$name" bench "$agents" "$mb" 100 2>&1 | sed "s/^/$name [$extra] rep$rep: /" | tee -a "$OUT/run.log" || true
    done
    # KB_REAL=1: the same bench on real training frames (M1's PUF_OBS_DUMP files,
    # job 3230547, in the stage root), so sparse kernels see real sparsity.
    if [ "${KB_REAL:-0}" = 1 ]; then
        case "$arm" in
            pongpx*) d=pongpxcu16-c3 ;; pixels*) d=pixelscu16-c1 ;; apongpx*) d=apongpxcu4-c1 ;; *) d="" ;;
        esac
        dump="$(dirname "$STAGE")/dumps-3230547-$d.dump"
        if [ -n "$d" ] && [ -f "$dump" ]; then
            for rep in 1 2 3; do
                BPXE_BENCH_DUMP="$dump" "./$name" bench "$agents" "$mb" 100 2>&1 \
                    | sed "s/^/$name [$extra] real rep$rep: /" | tee -a "$OUT/run.log" || true
            done
        else
            log "$name: no dump for real frames ($dump)"
        fi
    fi
done
log "done"
