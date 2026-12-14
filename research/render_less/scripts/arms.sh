# Sourced by ttt_job.sh and sweep_job.sh: arm names -> build flags, build, and
# the per-pixel-arm gates. Needs SRC, OUT, CC_CAP, CUDA_HOME, CXX, NCCL_DIR, a
# log() function, and the repo subset as cwd.
#
# Arms (GPU env, --cu): stockcu = state obs; pixelscu = pixels at BPX_SCALE 6
# (55x96); pixelscuN = pixels at BPX_SCALE N (e.g. pixelscu12 = 28x48);
# patchcuN = BPX_SCALE N with the 8x8 patch encoder (-DBPXE_PATCH=8).
# pixelsi2cN = pixelscuN with the previous im2col + cuBLAS conv forward
# (-DBPXE_IM2COL), the baseline for the fused tensor-core forward.
# Pong, CPU env (pong.h): pong = state obs; pongpxN = pixels at PPX_SCALE N
# (pongpx10 = 54x64, pongpx16 = 34x40), same CNN encoder. Pong, GPU env
# (pong.cu, ours): pongcu = state obs; pongpxcuN = pixels rendered on the GPU.
# Atari Pong, GPU env wrapping FlashRL's header (ocean/atari_pong): apongcu =
# its 8 RAM features; apongpxcuN = its frame at pixel_scale N (4 = 52x40).
# A "bg" suffix on a pixel build (pixelscu16bg, pongpxcu16bg) adds -DBPXE_BG_SUB:
# the encoder sees frame minus a fixed background (design G). "bgsp" adds -DBPXE_SPARSE
# on top (design B: the convs skip exactly-zero rows). A "dense" suffix on
# apongpxcuN keeps the old full-frame redraw every step (-DAPONG_DENSE_RENDER).
# An "rg" suffix (pixelscu16rg, pongpxcu16rg, apongpxcu4rg) adds -DRENDER_BG_SUB: the
# renderer writes frame minus the background and the encoder is the raw one
# (amendment 17); "rgsp" adds -DBPXE_SPARSE on top. "rgfz" adds -DBPXE_FREEZE_C1
# (conv1 frozen at its random init) and "rgfd" -DBPXE_C1_DCT (conv1 a fixed DCT
# bank), amendment 18.
# A suffix after '-' (e.g. pixelscu12-tuned) keeps the build and adds the train
# arguments in research/render_less/configs/<arm>.args (no total_timesteps: the
# horizon grid sets it).
arm_flags() {
    case "${1%%-*}" in
        stockcu) echo "" ;;
        pixelscu) echo "-DBREAKOUT_PIXELS" ;;
        pixelscu[0-9]*rgfz) b=${1%%-*}; b=${b%rgfz}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DRENDER_BG_SUB -DBPXE_FREEZE_C1" ;;
        pixelscu[0-9]*rgfd) b=${1%%-*}; b=${b%rgfd}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DRENDER_BG_SUB -DBPXE_C1_DCT" ;;
        pixelscu[0-9]*rgsp) b=${1%%-*}; b=${b%rgsp}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DRENDER_BG_SUB -DBPXE_SPARSE" ;;
        pixelscu[0-9]*rg) b=${1%%-*}; b=${b%rg}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DRENDER_BG_SUB" ;;
        pixelscu[0-9]*bgsp) b=${1%%-*}; b=${b%bgsp}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DBPXE_BG_SUB -DBPXE_SPARSE" ;;
        pixelscu[0-9]*bg) b=${1%%-*}; b=${b%bg}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu} -DBPXE_BG_SUB" ;;
        pixelscu[0-9]*) b=${1%%-*}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelscu}" ;;
        pixelsi2c[0-9]*) b=${1%%-*}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#pixelsi2c} -DBPXE_IM2COL" ;;
        patchcu[0-9]*) b=${1%%-*}; echo "-DBREAKOUT_PIXELS -DBPX_SCALE=${b#patchcu} -DBPXE_PATCH=8" ;;
        pong|pongcu) echo "" ;;
        pongpxcu[0-9]*rgfz) b=${1%%-*}; b=${b%rgfz}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DRENDER_BG_SUB -DBPXE_FREEZE_C1" ;;
        pongpxcu[0-9]*rgfd) b=${1%%-*}; b=${b%rgfd}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DRENDER_BG_SUB -DBPXE_C1_DCT" ;;
        pongpxcu[0-9]*rgsp) b=${1%%-*}; b=${b%rgsp}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DRENDER_BG_SUB -DBPXE_SPARSE" ;;
        pongpxcu[0-9]*rg) b=${1%%-*}; b=${b%rg}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DRENDER_BG_SUB" ;;
        pongpxcu[0-9]*bgsp) b=${1%%-*}; b=${b%bgsp}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DBPXE_BG_SUB -DBPXE_SPARSE" ;;
        pongpxcu[0-9]*bg) b=${1%%-*}; b=${b%bg}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu} -DBPXE_BG_SUB" ;;
        pongpxcu[0-9]*) b=${1%%-*}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpxcu}" ;;
        pongpx[0-9]*) b=${1%%-*}; echo "-DPONG_PIXELS -DPPX_SCALE=${b#pongpx}" ;;
        apongcu) echo "" ;;
        apongpxcu[0-9]*rg) b=${1%%-*}; b=${b%rg}; echo "-DATARI_PONG_PIXELS -DAPX_SCALE=${b#apongpxcu} -DRENDER_BG_SUB" ;;
        apongpxcu[0-9]*dense) b=${1%%-*}; b=${b%dense}; echo "-DATARI_PONG_PIXELS -DAPX_SCALE=${b#apongpxcu} -DAPONG_DENSE_RENDER" ;;
        apongpxcu[0-9]*) b=${1%%-*}; echo "-DATARI_PONG_PIXELS -DAPX_SCALE=${b#apongpxcu}" ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

arm_env() {  # env name (config/<env>.ini, checkpoint dir)
    case "$1" in apong*) echo atari_pong ;; pong*) echo pong ;; *) echo breakout ;; esac
}

arm_gpu_env() {  # 0/1: arm runs a GPU env (--cu)
    case "$1" in apong*|pongcu*|pongpxcu*) echo 1 ;; pong*) echo 0 ;; *) echo 1 ;; esac
}

arm_header() {
    case "$1" in
        apong*) echo ocean/atari_pong/atari_pong.cu ;;
        pongcu*|pongpxcu*) echo ocean/pong/pong.cu ;;
        pong*) echo ocean/pong/pong.h ;;
        *) echo ocean/breakout/breakout.cu ;;
    esac
}

arm_base_args() {  # GPU env arms: async=0 unless GPU_ASYNC=1; CPU env: default (async)
    if [ "$(arm_gpu_env "$1")" = 1 ]; then echo "--base.async=${GPU_ASYNC:-0}"; fi
}

ini_value() {  # file section key: value of key in [section], empty if absent
    awk -v s="[$2]" -v k="$3" '/^\[/{in_s = ($1 == s)} in_s && $1 == k && $2 == "=" {v = $3} END{print v}' "$1"
}

arm_value() {  # arm section key: the arm's args file, then config/<env>.ini, then default.ini
    local f="research/render_less/configs/$1.args" v=""
    [ -f "$f" ] && v=$(grep -v '^#' "$f" | sed -n "s/^--$2\.$3=//p" | tail -1)
    [ -n "$v" ] || v=$(ini_value "config/$(arm_env "$1").ini" "$2" "$3")
    [ -n "$v" ] || v=$(ini_value config/default.ini "$2" "$3")
    echo "$v"
}

arm_ckpt_epochs() {  # epochs per checkpoint: CKPT_STEPS / steps per epoch, else CKPT_EPOCHS
    if [ -n "${CKPT_STEPS:-}" ]; then
        awk -v c="$CKPT_STEPS" -v a="$(arm_value "$1" vec total_agents)" -v h="$(arm_value "$1" train horizon)" \
            'BEGIN{e = int(c / (a * h) + 0.5); print (e < 1 ? 1 : e)}'
    else
        echo "$CKPT_EPOCHS"
    fi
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
        if [ "$(arm_header "$name")" = ocean/pong/pong.cu ]; then
            # GPU Pong vs the CPU env: the CPU harness records a trace (and, for
            # pixels, its frame hashes); the GPU env replays it bit for bit.
            sc=""; case "$flags" in *PPX_SCALE=*) sc=${flags##*PPX_SCALE=}; sc=${sc%% *} ;; esac
            rc=0; KEEP_TRACE=1 SCALES="$sc" CC=${CC_PARITY:-gcc} bash research/render_less/tests/run_pong_parity.sh \
                "$OUT/pong_parity_$name" > "$OUT/pong_parity_$name.log" 2>&1 || rc=$?
            grep -E 'stock obs path|record:|sim parity|interiors|reference|RESULT' "$OUT/pong_parity_$name.log" \
                | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
            [ "$rc" = 0 ] || { log "pong parity did not pass ($name); stopping"; exit 1; }
            NVCC_ENV=pong nvcc_build "pong_gpu_check_$name" research/render_less/tests/pong_gpu_check.cu $flags \
                || { log "pong_gpu_check build FAILED ($name)"; exit 1; }
            hashes=""; [ -n "$sc" ] && hashes="$OUT/pong_parity_$name/build/hashes_s$sc.bin"
            rc=0; "./pong_gpu_check_$name" "$OUT/pong_parity_$name/build/trace.bin" $hashes \
                > "$OUT/pong_gpu_check_$name.log" 2>&1 || rc=$?
            "./pong_gpu_check_$name" bench >> "$OUT/pong_gpu_check_$name.log" 2>&1 || true
            rm -f "$OUT/pong_parity_$name"/build/*.bin
            grep -E 'gpu==cpu|coverage|bench:|RESULT' "$OUT/pong_gpu_check_$name.log" | sed "s/^/$name: /" \
                | tee -a "$OUT/run.log" || true
            if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/pong_gpu_check_$name.log"; then
                log "pong gpu check did not pass ($name); stopping"; exit 1
            fi
        fi
        if [ "$(arm_header "$name")" = ocean/atari_pong/atari_pong.cu ]; then
            # Our GPU build of FlashRL's header vs its host build, same actions.
            NVCC_ENV=atari_pong nvcc_build "atari_pong_check_$name" research/render_less/tests/atari_pong_check.cu \
                $flags || { log "atari_pong_check build FAILED ($name)"; exit 1; }
            rc=0; "./atari_pong_check_$name" check > "$OUT/atari_pong_check_$name.log" 2>&1 || rc=$?
            "./atari_pong_check_$name" bench >> "$OUT/atari_pong_check_$name.log" 2>&1 || true
            grep -E 'gpu==host|gpu boxes|coverage|bench:|RESULT' "$OUT/atari_pong_check_$name.log" | sed "s/^/$name: /" \
                | tee -a "$OUT/run.log" || true
            if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/atari_pong_check_$name.log"; then
                log "atari pong check did not pass ($name); stopping"; exit 1
            fi
            case "$flags" in *ATARI_PONG_PIXELS*) ;; *) continue ;; esac
            NVCC_ENV=atari_pong NVCC_ENV_HEADER=ocean/atari_pong/atari_pong.cu nvcc_build "encoder_check_$name" \
                research/render_less/tests/encoder_check.cu $flags || { log "encoder_check build FAILED ($name)"; exit 1; }
            rc=0; "./encoder_check_$name" check > "$OUT/encoder_check_$name.log" 2>&1 || rc=$?
            grep -E 'check|RESULT' "$OUT/encoder_check_$name.log" | sed "s/^/$name: /" | tee -a "$OUT/run.log" || true
            if [ "$rc" != 0 ] || ! grep -q 'RESULT: PASS' "$OUT/encoder_check_$name.log"; then
                log "encoder check did not pass ($name); stopping"; exit 1
            fi
            continue
        fi
        case "$flags" in
            *PONG_PIXELS*)
                # CPU renderer: sim parity, frame checks vs a supersampled
                # reference, stock pong.h unchanged; then the encoder.
                sc=${flags##*PPX_SCALE=}; sc=${sc%% *}
                rc=0; SCALES=$sc CC=${CC_PARITY:-gcc} bash research/render_less/tests/run_pong_parity.sh \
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
