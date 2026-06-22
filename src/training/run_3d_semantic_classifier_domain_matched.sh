#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/lodestargpu/Gautam/occ3d}"
SCANNET_ROOT="${SCANNET_ROOT:-$REPO_DIR/scannet/scans}"

cd "$REPO_DIR"

# Domain-matched training:
#   Train on reconstructed baseline meshes from the train scenes, with labels
#   assigned by nearest ScanNet GT 3D labels. This better matches the test-time
#   mesh distribution than training directly on clean GT meshes.
python training/train_3d_semantic_classifier.py \
  --scannet-root "$SCANNET_ROOT" \
  --train-split splits/train_20.txt \
  --val-split splits/val_5.txt \
  --output-dir checkpoints/semantic3d_extra_trees_baseline_mesh \
  --train-source baseline_mesh \
  --model-type extra_trees \
  --max-samples-per-class-scene 12000 \
  --n-estimators 500 \
  --max-depth 40 \
  --min-samples-leaf 1 \
  --n-jobs -1

python run_3d_semantic_classifier_test15.py \
  --model checkpoints/semantic3d_extra_trees_baseline_mesh/model.joblib \
  --split splits/test_15.txt \
  --mesh-source baseline_sparse_only \
  --summary-json outputs/semantic3d_domain_matched_test15_summary.json
