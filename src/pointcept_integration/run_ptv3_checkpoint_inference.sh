#!/usr/bin/env bash
set -euo pipefail

# Evaluate any pretrained or reconstruction-adapted PTv3+PPT checkpoint using
# the Pointcept test-time inference pipeline on OCC3D exported meshes.

PROJECT_ROOT="${PROJECT_ROOT:-/home/lodestargpu/Gautam/occ3d}"
POINTCEPT_ROOT="${POINTCEPT_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1-clean}"
INPUT_ROOT="${INPUT_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_occ3d50}"
POINTCEPT_SPLIT="${POINTCEPT_SPLIT:-test}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_head_occ3d50/model/model_best.pth}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_checkpoint_test_occ3d50}"
NUM_WORKERS="${NUM_WORKERS:-2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PTV3_DISABLE_FLASH="${PTV3_DISABLE_FLASH:-1}"

for path in \
  "$PROJECT_ROOT/pointcept_integration/run_ptv3_pretrained.sh" \
  "$POINTCEPT_ROOT" \
  "$INPUT_ROOT/$POINTCEPT_SPLIT" \
  "$CHECKPOINT"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

printf '\nEvaluate PTv3+PPT checkpoint on OCC3D export\n'
printf '  Input root: %s/%s\n' "$INPUT_ROOT" "$POINTCEPT_SPLIT"
printf '  Checkpoint: %s\n' "$CHECKPOINT"
printf '  Output:     %s\n\n' "$RUN_ROOT"

PROJECT_ROOT="$PROJECT_ROOT" \
POINTCEPT_ROOT="$POINTCEPT_ROOT" \
INPUT_ROOT="$INPUT_ROOT" \
POINTCEPT_SPLIT="$POINTCEPT_SPLIT" \
RUN_ROOT="$RUN_ROOT" \
CHECKPOINT="$CHECKPOINT" \
NUM_WORKERS="$NUM_WORKERS" \
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
PTV3_DISABLE_FLASH="$PTV3_DISABLE_FLASH" \
bash "$PROJECT_ROOT/pointcept_integration/run_ptv3_pretrained.sh"
