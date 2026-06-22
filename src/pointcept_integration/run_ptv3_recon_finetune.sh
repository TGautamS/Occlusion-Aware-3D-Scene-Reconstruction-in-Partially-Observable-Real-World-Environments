#!/usr/bin/env bash
set -euo pipefail

# Optional staged reconstruction-domain adaptation for Pointcept PTv3+PPT.
# Activate conda environment pointcept-v151 before running.
# This is not part of the main geometry + SegFormer KPI path.

PROJECT_ROOT="${PROJECT_ROOT:-/home/lodestargpu/Gautam/occ3d}"
POINTCEPT_ROOT="${POINTCEPT_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1-clean}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_occ3d50}"
STAGE="${STAGE:-head}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
NUM_WORKERS="${NUM_WORKERS:-2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
ENABLE_AMP="${ENABLE_AMP:-True}"
BACKBONE_LR_SCALE="${BACKBONE_LR_SCALE:-0.1}"

case "$STAGE" in
  head)
    EPOCHS="${EPOCHS:-12}"
    LR="${LR:-0.0005}"
    RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_head_occ3d50}"
    INIT_CHECKPOINT="${INIT_CHECKPOINT:-$POINTCEPT_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth}"
    ;;
  decoder)
    EPOCHS="${EPOCHS:-6}"
    LR="${LR:-0.0002}"
    RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_decoder_occ3d50}"
    INIT_CHECKPOINT="${INIT_CHECKPOINT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_head_occ3d50/model/model_best.pth}"
    ;;
  all)
    EPOCHS="${EPOCHS:-5}"
    LR="${LR:-0.00005}"
    RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_all_occ3d50}"
    INIT_CHECKPOINT="${INIT_CHECKPOINT:-$PROJECT_ROOT/outputs/pointcept_ptv3_recon_ft_decoder_occ3d50/model/model_best.pth}"
    ;;
  *)
    echo "Unsupported STAGE=$STAGE. Choose head, decoder, or all." >&2
    exit 2
    ;;
esac

TRAIN_ENTRY="$PROJECT_ROOT/pointcept_integration/train_ptv3_reconstruction.py"
CONFIG_TEMPLATE="$PROJECT_ROOT/pointcept_integration/configs/semseg-pt-v3m1-1-ppt-recon-ft.py"
CONFIG_DST="$POINTCEPT_ROOT/configs/scannet/occ3d-semseg-pt-v3m1-1-ppt-recon-ft.py"

for path in "$PROJECT_ROOT" "$POINTCEPT_ROOT" "$DATA_ROOT/train" "$DATA_ROOT/val" "$INIT_CHECKPOINT" "$TRAIN_ENTRY" "$CONFIG_TEMPLATE"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

TRAIN_COUNT=$(find "$DATA_ROOT/train" -maxdepth 1 -type f -name '*.pth' | wc -l)
VAL_COUNT=$(find "$DATA_ROOT/val" -maxdepth 1 -type f -name '*.pth' | wc -l)
if [[ "$TRAIN_COUNT" -lt 1 || "$VAL_COUNT" -lt 1 ]]; then
  echo "Training or validation .pth files are missing." >&2
  echo "train count: $TRAIN_COUNT" >&2
  echo "val count:   $VAL_COUNT" >&2
  exit 3
fi

if [[ -d "$RUN_ROOT" && -n "$(find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Run directory already contains files: $RUN_ROOT" >&2
  echo "Move it aside or set a new RUN_ROOT before re-running." >&2
  exit 4
fi
mkdir -p "$RUN_ROOT"
mkdir -p "$(dirname "$CONFIG_DST")"
cp "$CONFIG_TEMPLATE" "$CONFIG_DST"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$POINTCEPT_ROOT:$PROJECT_ROOT:${PYTHONPATH:-}"

printf '\nOptional PTv3+PPT reconstruction-domain fine-tuning\n'
printf '  Project root:       %s\n' "$PROJECT_ROOT"
printf '  Pointcept root:     %s\n' "$POINTCEPT_ROOT"
printf '  Data root:          %s\n' "$DATA_ROOT"
printf '  Train scenes:       %s\n' "$TRAIN_COUNT"
printf '  Validation scenes:  %s\n' "$VAL_COUNT"
printf '  Stage:              %s\n' "$STAGE"
printf '  Initial checkpoint: %s\n' "$INIT_CHECKPOINT"
printf '  Output:             %s\n' "$RUN_ROOT"
printf '  Epochs:             %s\n' "$EPOCHS"
printf '  Batch size:         %s\n' "$BATCH_SIZE"
printf '  Head/PPT max LR:    %s\n' "$LR"
printf '  Backbone LR scale:  %s\n' "$BACKBONE_LR_SCALE"
printf '  GPU:                %s\n\n' "$CUDA_VISIBLE_DEVICES"

cd "$POINTCEPT_ROOT"
python -B "$TRAIN_ENTRY" \
  --config-file "$CONFIG_DST" \
  --num-gpus 1 \
  --options \
    "save_path=$RUN_ROOT" \
    "weight=$INIT_CHECKPOINT" \
    "resume=False" \
    "seed=42" \
    "data.train.data_root=$DATA_ROOT" \
    "data.val.data_root=$DATA_ROOT" \
    "data.test.data_root=$DATA_ROOT" \
    "recon_finetune_stage=$STAGE" \
    "recon_backbone_lr_scale=$BACKBONE_LR_SCALE" \
    "recon_freeze_norms=True" \
    "batch_size=$BATCH_SIZE" \
    "batch_size_val=1" \
    "num_worker=$NUM_WORKERS" \
    "epoch=$EPOCHS" \
    "eval_epoch=$EPOCHS" \
    "enable_amp=$ENABLE_AMP" \
    "optimizer.lr=$LR" \
    "model.backbone.enable_flash=False"

printf '\nTraining finished.\n'
printf '  Best checkpoint: %s/model/model_best.pth\n' "$RUN_ROOT"
printf '  Last checkpoint: %s/model/model_last.pth\n' "$RUN_ROOT"
printf '  Log:             %s/train.log\n' "$RUN_ROOT"
