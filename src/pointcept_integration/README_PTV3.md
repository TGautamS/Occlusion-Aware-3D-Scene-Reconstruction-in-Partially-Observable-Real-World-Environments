# Optional pretrained Pointcept PTv3+PPT comparison

This folder contains an optional Pointcept/PTv3 comparison path. It is **not**
part of the main geometry + SegFormer submission pipeline.

The scripts are aligned with the cleaned OCC3D setup:

```text
Geometry output root: outputs/geometry_sparse_stride10
Scene splits:         splits/train_34.txt, splits/val_8.txt, splits/test_8.txt
Pointcept export:     outputs/pointcept_ptv3_occ3d50
Pointcept run:        outputs/pointcept_ptv3_run_occ3d50_pretrained
Postprocess results:  results/pointcept_ptv3_occ3d50/
```

## Environments

Use two environments:

1. `occ_env`: export reconstructed meshes, map classes, refine and evaluate.
2. `pointcept-v151`: run Pointcept v1.5.1 and the released PTv3+PPT checkpoint.

The released checkpoint is paired with Pointcept v1.5.1, so use that tag rather than the latest Pointcept code.

---

## 1. Prepare or verify the Pointcept environment

```bash
conda activate pointcept-v151
cd /home/lodestargpu/Gautam/occ3d
bash pointcept_integration/recreate_clean_pointcept_v151.sh
```

Then use:

```bash
export PROJECT_ROOT=/home/lodestargpu/Gautam/occ3d
export POINTCEPT_ROOT=/home/lodestargpu/Gautam/occ3d/Pointcept-v1.5.1-clean
```

---

## 2. Optional split-overlap audit

```bash
source /home/lodestargpu/Gautam/occ3d/occ_env/bin/activate
cd /home/lodestargpu/Gautam/occ3d
python pointcept_integration/check_ptv3_split_overlap.py \
  --project-split splits/test_8.txt \
  --pointcept-root Pointcept-v1.5.1-clean
```

---

## 3. Export Pointcept-compatible data in `occ_env`

The aligned default mesh is the selected geometry output:

```text
outputs/geometry_sparse_stride10/<scene>/mesh/single_poisson_mesh_trimmed.ply
```

Export test scenes:

```bash
python pointcept_integration/export_ptv3_inputs.py \
  --split splits/test_8.txt \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --pointcept-split test \
  --mesh-source single_poisson_trimmed \
  --color-source frames \
  --frame-stride 10
```

If training/reconstruction adaptation is attempted, export train and validation splits separately:

```bash
python pointcept_integration/export_ptv3_inputs.py \
  --split splits/train_34.txt \
  --pointcept-split train \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed

python pointcept_integration/export_ptv3_inputs.py \
  --split splits/val_8.txt \
  --pointcept-split val \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed
```

Pointcept input assets are stored in two forms:

```text
outputs/pointcept_ptv3_occ3d50/test/<scene>.pth
outputs/pointcept_ptv3_occ3d50/test/<scene>/coord.npy
outputs/pointcept_ptv3_occ3d50/test/<scene>/color.npy
outputs/pointcept_ptv3_occ3d50/test/<scene>/normal.npy
outputs/pointcept_ptv3_occ3d50/test/<scene>/segment20.npy
```

---

## 4. Run pretrained PTv3+PPT inference

```bash
conda activate pointcept-v151
cd /home/lodestargpu/Gautam/occ3d
POINTCEPT_SPLIT=test \
INPUT_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
RUN_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_run_occ3d50_pretrained \
PTV3_DISABLE_FLASH=1 \
bash pointcept_integration/run_ptv3_pretrained.sh
```

Raw predictions are written to:

```text
outputs/pointcept_ptv3_run_occ3d50_pretrained/result/<scene>_pred.npy
```

---

## 5. Return to `occ_env`, map and evaluate

```bash
conda deactivate
source /home/lodestargpu/Gautam/occ3d/occ_env/bin/activate
cd /home/lodestargpu/Gautam/occ3d

python pointcept_integration/postprocess_ptv3_predictions.py \
  --scannet-root scannet/scans \
  --project-output-root outputs/geometry_sparse_stride10 \
  --split splits/test_8.txt \
  --pointcept-input-root outputs/pointcept_ptv3_occ3d50 \
  --pointcept-run-root outputs/pointcept_ptv3_run_occ3d50_pretrained \
  --pointcept-split test \
  --mesh-source single_poisson_trimmed \
  --summary-json results/pointcept_ptv3_occ3d50/pretrained_test_summary.json
```

## Outputs

Detailed ScanNet20 and coarse OCC3D outputs are both retained with PTv3-specific names:

```text
outputs/geometry_sparse_stride10/<scene>/mesh/ptv3_scannet20_mesh.ply
outputs/geometry_sparse_stride10/<scene>/mesh/ptv3_occ3d6_raw_mesh.ply
outputs/geometry_sparse_stride10/<scene>/mesh/ptv3_occ3d6_refined_mesh.ply
outputs/geometry_sparse_stride10/<scene>/semantics/point_labels_ptv3_scannet20.npy
outputs/geometry_sparse_stride10/<scene>/semantics/point_labels_ptv3_occ3d6_raw.npy
outputs/geometry_sparse_stride10/<scene>/semantics/point_labels_ptv3_occ3d6_refined.npy
outputs/geometry_sparse_stride10/<scene>/eval/ptv3_pretrained_metrics.json
results/pointcept_ptv3_occ3d50/pretrained_test_summary.json
```

## Class mapping

The pretrained head predicts standard ScanNet20 classes. For project comparison,
ScanNet20 predictions are collapsed through `semantics/class_mapping.py` via the
compatibility wrapper `pointcept_integration/class_mapping.py`. Ceiling is not a
native ScanNet20 class and can only be recovered by geometry/refinement.

Report this path only as an optional comparison. The main submitted result remains the geometry + SegFormer pipeline.
