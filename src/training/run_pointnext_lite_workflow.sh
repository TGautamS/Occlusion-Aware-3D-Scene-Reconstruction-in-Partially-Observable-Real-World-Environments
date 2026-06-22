#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/lodestargpu/Gautam/occ3d}"
SCANNET_ROOT="${SCANNET_ROOT:-$REPO_DIR/scannet/scans}"

cd "$REPO_DIR"

# Optional PointNeXt-lite experiment workflow.
# This is not part of the main geometry + SegFormer reproducibility path.

# 1) Export kNN local blocks from reconstructed baseline meshes.
python training/export_pointnext_lite_blocks.py \
  --scannet-root "$SCANNET_ROOT" \
  --train-split splits/train_34.txt \
  --val-split splits/val_8.txt \
  --test-split splits/test_8.txt \
  --out-root outputs/pointnext_lite_blocks \
  --source baseline_mesh \
  --num-points 2048 \
  --blocks-train 96 \
  --blocks-eval 24 \
  --seed 42

# 2) Train dependency-light PointNeXt-style local aggregation network.
python training/train_pointnext_lite_semantics.py \
  --data-root outputs/pointnext_lite_blocks \
  --output-dir checkpoints/pointnext_lite_scannet6 \
  --epochs 80 \
  --batch-size 6 \
  --lr 0.001 \
  --width 96 \
  --depth 5 \
  --k 16 \
  --num-workers 4

# 3) Evaluate on held-out test scenes.
python experiments/pointnext_lite/run_pointnext_lite_test.py \
  --checkpoint checkpoints/pointnext_lite_scannet6/best.pth \
  --split splits/test_8.txt \
  --mesh-source baseline_sparse_only \
  --num-points 2048 \
  --votes-per-point 3.0 \
  --batch-blocks 8 \
  --summary-json outputs/pointnext_lite_summary.json
