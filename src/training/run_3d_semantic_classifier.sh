#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/lodestargpu/Gautam/occ3d}"
SCANNET_ROOT="${SCANNET_ROOT:-$REPO_DIR/scannet/scans}"

cd "$REPO_DIR"

python training/train_3d_semantic_classifier.py \
  --scannet-root "$SCANNET_ROOT" \
  --train-split splits/train_20.txt \
  --val-split splits/val_5.txt \
  --output-dir checkpoints/semantic3d_extra_trees \
  --train-source gt_mesh \
  --model-type extra_trees \
  --max-samples-per-class-scene 8000 \
  --n-estimators 300 \
  --max-depth 32 \
  --min-samples-leaf 2 \
  --n-jobs -1

python run_3d_semantic_classifier_test15.py \
  --model checkpoints/semantic3d_extra_trees/model.joblib \
  --split splits/test_15.txt \
  --mesh-source baseline_sparse_only \
  --summary-json outputs/semantic3d_test15_summary.json
