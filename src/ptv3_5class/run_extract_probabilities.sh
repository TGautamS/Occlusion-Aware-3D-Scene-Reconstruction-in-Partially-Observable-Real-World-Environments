#!/usr/bin/env bash
set -euo pipefail

# Optional frozen PTv3+PPT probability extraction for OCC3D 50-scene exports.
# Activate conda environment pointcept-v151 before running.

PROJECT_ROOT="${PROJECT_ROOT:-/home/lodestargpu/Gautam/occ3d}"
POINTCEPT_ROOT="${POINTCEPT_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1-clean}"
INPUT_ROOT="${INPUT_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_occ3d50}"
INPUT_SPLIT="${INPUT_SPLIT:-test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/ptv3_5class/probabilities_occ3d50}"
OUTPUT_SPLIT="${OUTPUT_SPLIT:-$INPUT_SPLIT}"
CHECKPOINT="${CHECKPOINT:-$POINTCEPT_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth}"
CONFIG_TEMPLATE="$PROJECT_ROOT/ptv3_5class/configs/semseg-ptv3-ppt-prob-4rot.py"
CONFIG="$POINTCEPT_ROOT/configs/scannet/occ3d-semseg-ptv3-ppt-prob-4rot.py"
EXTRACTOR="$PROJECT_ROOT/ptv3_5class/extract_ptv3_probabilities.py"
NUM_WORKERS="${NUM_WORKERS:-2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PTV3_DISABLE_FLASH="${PTV3_DISABLE_FLASH:-1}"
FORCE="${FORCE:-0}"

for path in "$PROJECT_ROOT" "$POINTCEPT_ROOT" "$INPUT_ROOT/$INPUT_SPLIT" "$CHECKPOINT" "$CONFIG_TEMPLATE" "$EXTRACTOR"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$CONFIG")" "$OUTPUT_ROOT/$OUTPUT_SPLIT" "$OUTPUT_ROOT/log_${OUTPUT_SPLIT}"
cp "$CONFIG_TEMPLATE" "$CONFIG"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$POINTCEPT_ROOT:$PROJECT_ROOT:${PYTHONPATH:-}"
export PTV3_PROB_ROOT="$OUTPUT_ROOT"
export PTV3_PROB_SPLIT="$OUTPUT_SPLIT"
export PTV3_PROB_FORCE="$FORCE"

OPTIONS=(
  "save_path=$OUTPUT_ROOT/log_${OUTPUT_SPLIT}"
  "weight=$CHECKPOINT"
  "data.test.data_root=$INPUT_ROOT"
  "data.test.split=$INPUT_SPLIT"
  "num_worker=$NUM_WORKERS"
  "batch_size_test=1"
)

if [[ "$PTV3_DISABLE_FLASH" == "1" ]]; then
  OPTIONS+=("model.backbone.enable_flash=False")
fi

printf '\nFrozen PTv3 probability extraction\n'
printf '  Input:      %s/%s\n' "$INPUT_ROOT" "$INPUT_SPLIT"
printf '  Output:     %s/%s\n' "$OUTPUT_ROOT" "$OUTPUT_SPLIT"
printf '  Checkpoint: %s\n\n' "$CHECKPOINT"

cd "$POINTCEPT_ROOT"
python -B "$EXTRACTOR" \
  --config-file "$CONFIG" \
  --num-gpus 1 \
  --options "${OPTIONS[@]}"
