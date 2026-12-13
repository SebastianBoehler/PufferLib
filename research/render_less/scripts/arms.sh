# Sourced by ttt_job.sh and sweep_job.sh: arm names -> build flags, build, and
# the per-pixel-arm gates. Needs SRC, OUT, CC_CAP, CUDA_HOME, CXX, NCCL_DIR, a
# log() function, and the repo subset as cwd.
#
# Arms (GPU env, --cu): stockcu = state obs; pixelscu = pixels at BPX_SCALE 6
# (55x96); pixelscuN = pixels at BPX_SCALE N (e.g. pixelscu12 = 28x48);
# patchcuN = BPX_SCALE N with the 8x8 patch encoder (-DBPXE_PATCH=8).
# Pong (CPU env, no GPU env upstream): pong = state obs; pongpxN = pixels at
# PPX_SCALE N (pongpx10 = 54x64, pongpx16 = 34x40), same CNN encoder.
# A suffix after '-' (e.g. pixelscu12-tuned) keeps the build and adds the train
# arguments in research/render_less/configs/<arm>.args (no total_timesteps: the
# horizon grid sets it).
arm_flags() {
    case "${1%%-*}" in
        stockcu) echo "" ;;
        pixelscu) echo "-DBREAKOUT_PIXELS" ;;
        pixelscu[0-9]*) b=${1%%-*}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu}" ;;
        patchcu[0-9]*) b=${1%%-*}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#patchcu} -DBPXE_PATCH=8" ;;
        pong) echo "" ;;
        pongpx[0-9]*) b=${1%%-*}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpx}" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

arm_env() {  # env name (config/<env>.ini, checkpoint dir)
    case "$1" in pong*) echo pong ;; *) echo breakout ;; esac
}

arm_header() {  # breakout arms use the GPU env (--cu); pong has only the CPU env
    case "$1" in pong*) echo ocean/pong/pong.h ;; *) echo ocean/breakout/breakout.cu ;; esac
}

arm_base_args() {  # the GPU env does not support async; the CPU env uses the default (async)
    case "$1" in pong*) echo "" ;; *) echo "--base.async=0" ;; esac
}

arm_args() {  # extra train arguments for a suffixed arm, one per line in the file
    local f="research/render_less/configs/$1.args"
    [ -f "$f" ] && grep -v '^#' "$f" | tr '\n' ' '
    return 0
}

build_and_gate() {  # arms...
    source "$SRC/research/render_less/scripts/nvcc_build.sh"
    log "build start"
    pids=()
    for name in $*; do
        flags=$(arm_flags "$name")
        env=$(arm_env "$name")
        NVCC_ENV=$env NVCC_ENV_HEADER=$(arm_header "$name") nvcc_build "puffer_$name" src/pufferl.cu \
            -DPUFFERLIB_BUILD_MAIN -DPUFFER_${env^^} $flags & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || { log "build FAILED (see $OUT/build_puffer_*.log)"; exit 1; }; done
    log "build ok"

    # Gates, per pixel arm (its own -D flags): the GPU renderer matches the CPU
    # rasterizer byte for byte, and the encoder matches its CPU reference.
    for name in $*; do
        flags=$(arm_flags "$name")
        case "$flags" in
            *PONG_PIXELS*)
                # CPU renderer: sim parity, frame checks vs a supersampled
                # reference, stock pong.h unchanged; then the encoder.
                rc=0; SCALES=${flags##*PPX_SCALE=} CC=${CC_PARITY:-gcc} bash research/render_less/tests/run_pong_parity.sh \
                    "$OUT/pong_parity_$name" > "$OUT/pong_parity_$name.log" 2>&1 || rc=$?
                grep -E 'stock obs path|sim parity|interiors|reference|bench|RESULT' "$OUT/pong_parity_$name.log" \
                    | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
                [ "$rc" = 0 ] || { log "pong parity did not pass ($name); stopping"; exit 1; }
                NVCC_ENV=pong nvcc_build "encoder_check_$name" research/render_less/tests/encoder_check.cu $flags \
                    || { log "encoder_check build FAILED ($name)"; exit 1; }
                rc=0; "./encoder_check_$name" check > "$OUT/encoder_check_$name.log" 2>&1 || rc=$?
                grep -E 'check|RESULT' "$OUT/encoder_check_$name.log" | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
                if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/encoder_check_$name.log"; then
                    log "encoder check did not pass ($name); stopping"; exit 1
                fi
                continue ;;
            *BREAKOUT_PIXELS*) ;;
            *) continue ;;
        esac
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
}
