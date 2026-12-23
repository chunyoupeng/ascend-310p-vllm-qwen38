#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-host TP4 profile; ljsan2 uses 8004, ljsan4 uses 8000.
set -euo pipefail
export ROOT=${ROOT:-/home/models/muse-vision-tp4-r2}
export NAME=${NAME:-muse-glimmer-tp4-r2}
export PORT=${PORT:?Set the existing backend port explicitly}
export MAX_LEN=172032 MUSE_KV_BYTES=5200000000 BATCH_TOKENS=4096 MAX_NUM_SEQS=4
export MUSE_DFLASH2_BLOCK_SIZE=8 PREFIX=1 MUSE_VECTOR_POLICY=norm
export ENABLE_VISION=1 MUSE_VIT_TP_MLP=1 MM_VIDEO_LIMIT=0
export MUSE_PREFILL_MODE=stagger MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1
exec bash "$ROOT/muse_glimmer/scripts/launch_prod_muse.sh"
