#!/bin/bash
# Stage the current commit on Galvani and submit baseline_job.sh (1 A100).
# Usage: research/render_less/scripts/submit_galvani.sh [TAG] [extra sbatch args]
# Env: PARTITION, TIME, RES (sbatch resources), JOB_SCRIPT (default baseline_job.sh),
#      SEEDS, PX_STEPS, STOCK_STEPS, STOCK_RUNS, RUN_TIMEOUT, THREAD_SWEEP,
#      HORIZONS, CKPT_EPOCHS, ARMS (ttt_job.sh)
# Reuses the CUDA 12.8 host toolchain + NCCL wheel staged earlier for a
# PufferLib 5 build on Galvani (TOOL dir below); nothing is downloaded.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
HOST=${HOST:-mlcloud-galvani}
ROOT=${ROOT:-/mnt/lustre/work/gehler/gfh527/render-less}
TOOL=${TOOL:-/mnt/lustre/work/gehler/gfh527/flightrl-puffer5.pmbvox}
PARTITION=${PARTITION:-a100-galvani}
TAG=${1:-baseline}; shift || true
COMMIT=$(git rev-parse --short=12 HEAD)
if [ -n "$(git status --porcelain -- src ocean config research/render_less/tests research/render_less/scripts)" ]; then
    echo "commit your changes first (job records the commit)" >&2; exit 1
fi
STAGE="$ROOT/$TAG-$COMMIT-$(date -u +%Y%m%dT%H%M%SZ)"
TMP=$(mktemp -d)
git archive --format=tar HEAD src vendor config ocean/env_seed.h ocean/breakout ocean/pong ocean/atari_pong research/render_less | tar -x -C "$TMP"
git rev-parse HEAD > "$TMP/COMMIT.txt"
echo "branch: $(git rev-parse --abbrev-ref HEAD)" >> "$TMP/COMMIT.txt"
echo "64e45702080a4fd60873ba0fbd0de6f08a16520b" > "$TMP/PIN.txt"
git show "$(cat "$TMP/PIN.txt"):ocean/breakout/breakout.h" > "$TMP/PIN_breakout.h"
git show "$(cat "$TMP/PIN.txt"):ocean/pong/pong.h" > "$TMP/PIN_pong.h"
if [ -n "${UPSTREAM_ENVS:-}" ]; then  # unmodified upstream tree at the pin, for repro jobs
    mkdir -p "$TMP/upstream"
    git archive --format=tar "$(cat "$TMP/PIN.txt")" src vendor config build.sh \
        $(for e in $UPSTREAM_ENVS; do echo "ocean/$e"; done) | tar -x -C "$TMP/upstream"
fi
ssh "$HOST" "umask 077; mkdir -p '$STAGE/source'"
rsync -a "$TMP/" "$HOST:$STAGE/source/"
rm -rf "$TMP"
ssh "$HOST" "cp -r '$TOOL/source/raylib-5.5_linux_amd64' '$STAGE/source/' && cd '$STAGE' && \
  sbatch -J rl-px-$TAG -p $PARTITION ${RES:---gres=gpu:1 -c 16 --mem=96G} -t ${TIME:-01:15:00} \
    -o '$STAGE/slurm-%j.log' $* \
    --export=ALL,CXX='$TOOL/toolchain/bin/x86_64-conda-linux-gnu-g++',CC_PARITY='$TOOL/toolchain/bin/x86_64-conda-linux-gnu-gcc',TOOLCHAIN_LIB='$TOOL/toolchain/lib',NCCL_DIR='$TOOL/nccl/nvidia/nccl',SEEDS='${SEEDS:-73}',PX_STEPS='${PX_STEPS:-55000000}',RUN_TIMEOUT='${RUN_TIMEOUT:-900}',THREAD_SWEEP='${THREAD_SWEEP-4 8 15}',STOCK_RUNS='${STOCK_RUNS:-1}',STOCK_STEPS='${STOCK_STEPS:-55000000}',CU_RUNS='${CU_RUNS:-1}',CPU_PX_RUNS='${CPU_PX_RUNS:-1}',HORIZONS='${HORIZONS:-55000000 200000000}',CKPT_EPOCHS='${CKPT_EPOCHS:-20}',CKPT_STEPS='${CKPT_STEPS:-}',ARMS='${ARMS:-stockcu pixelscu}',TARGET='${TARGET:-800}',EVAL_STRIDE='${EVAL_STRIDE:-4}',GPU_ASYNC='${GPU_ASYNC:-0}',FLASHRL_MODE='${FLASHRL_MODE:-run}',PROFILE_STEPS='${PROFILE_STEPS:-20000000}',KB_VARIANTS='${KB_VARIANTS:-}',KB_NCU='${KB_NCU:-}',SPARSITY='${SPARSITY:-0}',EVAL_DISJOINT='${EVAL_DISJOINT:-0}',KB_REAL='${KB_REAL:-0}' \
    --wrap 'bash $STAGE/source/research/render_less/scripts/${JOB_SCRIPT:-baseline_job.sh} $STAGE'"
echo "staged: $HOST:$STAGE"
