# Sourced by baseline_job.sh and compile_check.sh: one nvcc invocation with the
# trainer's flags and libraries. Needs CUDA_HOME, CXX, NCCL_DIR, CC_CAP, OUT and
# the repo subset as cwd. Optional: CUDA_INC (extra CUDA include dir, e.g. a
# conda env's targets/x86_64-linux/include), NVCC_COMPILE_ONLY=1 (no link),
# NVCC_THREADS (default 4), NVCC_ENV_HEADER (default ocean/breakout/breakout.h;
# ocean/breakout/breakout.cu selects the GPU env, like build.sh --cu),
# NVCC_ENV (default breakout: env name, config/<env>.ini, include dir).
nvcc_build() {  # name source flags...  -> ./name (or name.o), log in $OUT/build_<name>.log
    local name=$1 src=$2; shift 2
    local tail_args=(raylib-5.5_linux_amd64/lib/libraylib.a
        -L"$CUDA_HOME/lib64" -L"$CUDA_HOME/lib64/stubs" -L"$NCCL_DIR/lib" -L/usr/lib64
        -lcudart -l:libnccl.so.2 -lnvidia-ml -lcublas -lcusolver -lcurand
        -lgomp -l:libGL.so.1 -lm -ldl -Xlinker=-lpthread
        -Xlinker=-rpath-link -Xlinker=/usr/lib64 -o "$name")
    if [ "${NVCC_COMPILE_ONLY:-0}" = 1 ]; then tail_args=(-c -o "$name.o"); fi
    local inc=()
    if [ -n "${CUDA_INC:-}" ]; then inc=(-I"$CUDA_INC" -I"$CUDA_INC/cccl"); fi
    "$CUDA_HOME/bin/nvcc" -ccbin "$CXX" -O2 --threads "${NVCC_THREADS:-4}" -arch=sm_$CC_CAP -std=c++17 \
        -I. -Isrc -Iocean/${NVCC_ENV:-breakout} -Iocean/breakout -Ivendor -Iraylib-5.5_linux_amd64/include \
        -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" "${inc[@]}" -I"$NCCL_DIR/include" \
        -DENV_NAME=${NVCC_ENV:-breakout} "-DPUFFER_ENV_NAME=\"${NVCC_ENV:-breakout}\"" \
        "-DENV_HEADER=\"${NVCC_ENV_HEADER:-ocean/${NVCC_ENV:-breakout}/${NVCC_ENV:-breakout}.h}\"" \
        "$@" \
        -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp -Xcompiler=-Wno-narrowing \
        -Xcompiler=-Wno-unreachable-code \
        --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
        "$src" "${tail_args[@]}" \
        > "$OUT/build_$name.log" 2>&1
}
