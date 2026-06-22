#!/usr/bin/env bash
set -euo pipefail

# Optional Pointcept PTv3+PPT ScanNet20 inference on OCC3D reconstructed meshes.
# Activate the separate pointcept-v151 environment before running this script.

PROJECT_ROOT="${PROJECT_ROOT:-/home/lodestargpu/Gautam/occ3d}"
POINTCEPT_ROOT="${POINTCEPT_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1-clean}"
INPUT_ROOT="${INPUT_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_occ3d50}"
POINTCEPT_SPLIT="${POINTCEPT_SPLIT:-test}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_run_occ3d50_pretrained}"
CHECKPOINT="${CHECKPOINT:-$POINTCEPT_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth}"
CONFIG="${CONFIG:-$POINTCEPT_ROOT/configs/scannet/semseg-pt-v3m1-1-ppt-extreme.py}"
NUM_WORKERS="${NUM_WORKERS:-4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PTV3_DISABLE_FLASH="${PTV3_DISABLE_FLASH:-0}"
SPLIT_DIR="$INPUT_ROOT/$POINTCEPT_SPLIT"

for path in "$PROJECT_ROOT" "$POINTCEPT_ROOT" "$SPLIT_DIR" "$CHECKPOINT" "$CONFIG"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

if ! compgen -G "$SPLIT_DIR/*.pth" > /dev/null; then
  echo "ERROR: no Pointcept .pth files found in: $SPLIT_DIR" >&2
  echo "Export OCC3D meshes first:" >&2
  echo "  python pointcept_integration/export_ptv3_inputs.py --split splits/test_8.txt --pointcept-split test --mesh-source single_poisson_trimmed" >&2
  exit 4
fi

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$POINTCEPT_ROOT:${PYTHONPATH:-}"
cd "$POINTCEPT_ROOT"
mkdir -p "$RUN_ROOT"

OPTIONS=(
  "save_path=$RUN_ROOT"
  "weight=$CHECKPOINT"
  "data.test.data_root=$INPUT_ROOT"
  "data.test.split=$POINTCEPT_SPLIT"
  "num_worker=$NUM_WORKERS"
  "batch_size_test=1"
)

if [[ "$PTV3_DISABLE_FLASH" == "1" ]]; then
  OPTIONS+=("model.backbone.enable_flash=False")
fi

printf '\nRunning optional Pointcept PTv3+PPT pretrained inference\n'
printf '  Project:   %s\n' "$PROJECT_ROOT"
printf '  Pointcept: %s\n' "$POINTCEPT_ROOT"
printf '  Input:     %s/%s\n' "$INPUT_ROOT" "$POINTCEPT_SPLIT"
printf '  Output:    %s\n' "$RUN_ROOT"
printf '  Weight:    %s\n' "$CHECKPOINT"
printf '  GPU:       %s\n\n' "$CUDA_VISIBLE_DEVICES"

python -B tools/test.py \
  --config-file "$CONFIG" \
  --num-gpus 1 \
  --options "${OPTIONS[@]}"

printf '\nPredictions should be in:\n  %s/result/<scene>_pred.npy\n' "$RUN_ROOT"
