#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/lodestargpu/Gautam/occ3d}"
SCANNET_ROOT="${SCANNET_ROOT:-$REPO_ROOT/scannet/scans}"

cd "$REPO_ROOT"

python training/prepare_scannet6_masks.py \
  --scannet-root "$SCANNET_ROOT" \
  --splits splits/train_20.txt splits/val_5.txt \
  --frame-stride 1

python training/train_segformer_scannet6.py \
  --scannet-root "$SCANNET_ROOT" \
  --train-split splits/train_20.txt \
  --val-split splits/val_5.txt \
  --model nvidia/segformer-b4-finetuned-ade-512-512 \
  --output-dir checkpoints/segformer_scannet6_b4 \
  --image-size 512 \
  --train-frame-stride 10 \
  --val-frame-stride 10 \
  --epochs 30 \
  --batch-size 4 \
  --grad-accum 2 \
  --lr 6e-5 \
  --num-workers 4
