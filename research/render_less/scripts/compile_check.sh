#!/bin/bash
# Compile-only check of the pixel trainer and encoder test (no GPU needed), plus
# the CPU parity suite with gcc, for a CPU Slurm node. Usage (via submit_galvani.sh JOB_SCRIPT=compile_check.sh): STAGE_DIR
set -uo pipefail
STAGE=$(cd "$1" && pwd)
SRC="$STAGE/source"
OUT="$STAGE/results"
mkdir -p "$OUT"
cd "$SRC"
CUDA_HOME=${CUDA_HOME:-/mnt/lustre/work/gehler/gfh527/render-less/cudaenv}
CUDA_INC=${CUDA_INC:-$CUDA_HOME/targets/x86_64-linux/include}
CXX=${CXX:-g++}
NCCL_DIR=${NCCL_DIR:?set NCCL_DIR}
NVCC_COMPILE_ONLY=1
NVCC_THREADS=${SLURM_CPUS_PER_TASK:-1}
source research/render_less/scripts/nvcc_build.sh
ENC=research/render_less/tests/encoder_check.cu
V1=('-DBPX_ENC_FILE="breakout_pixels_v1.cu"' -DBPX_LAYOUT_V1)
fail=0
run() {  # label cap name src flags...
    local cap=$1 name=$2; shift 2
    CC_CAP=$cap
    local t0=$(date +%s)
    if nvcc_build "$name" "$@"; then r=ok; else r=FAIL; fail=1; fi
    echo "$name sm_$cap: $r ($(( $(date +%s) - t0 ))s)"
    [ "$r" = FAIL ] && grep -E 'error|Error' "$OUT/build_$name.log" | head -20
}
{
    cat COMMIT.txt
    run 80 pixels_sm80 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT -DBREAKOUT_PIXELS
    run 80 enc_v2_sm80 "$ENC" -DBREAKOUT_PIXELS
    run 80 enc_v2_fp32_sm80 "$ENC" -DBREAKOUT_PIXELS -DPRECISION_FLOAT
    run 80 enc_v1_sm80 "$ENC" -DBREAKOUT_PIXELS "${V1[@]}"
    run 75 pixels_sm75 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT -DBREAKOUT_PIXELS -DPRECISION_FLOAT
    run 80 pixels_full_sm80 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT -DBREAKOUT_PIXELS -DBPX_FULL_RENDER
    run 80 stock_sm80 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT
    NVCC_ENV_HEADER=ocean/breakout/breakout.cu run 80 stock_cu_sm80 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT
    NVCC_ENV_HEADER=ocean/breakout/breakout.cu run 80 pixels_cu_sm80 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT -DBREAKOUT_PIXELS
    NVCC_ENV_HEADER=ocean/breakout/breakout.cu run 75 pixels_cu_sm75 src/pufferl.cu -DPUFFERLIB_BUILD_MAIN -DPUFFER_BREAKOUT -DBREAKOUT_PIXELS -DPRECISION_FLOAT
    run 80 gpu_render_check research/render_less/tests/gpu_render_check.cu -DBREAKOUT_PIXELS
    echo "== CPU parity suite (gcc, this node)"
    if CC="${CC_PARITY:-gcc}" PIN=$(cat PIN.txt) bash research/render_less/tests/run_parity.sh "$OUT/parity" \
        > "$OUT/parity_stdout.log" 2>&1; then :; else fail=1; fi
    grep -E 'RESULT|dirty==|bench\[|identical|DIFFERS' "$OUT/parity/parity.log" || fail=1
    grep -q 'RESULT: PASS' "$OUT/parity/parity.log" || fail=1
    echo "RESULT: $([ $fail = 0 ] && echo PASS || echo FAIL)"
} 2>&1 | tee "$OUT/compile_check.log"
rm -f ./*.o
