# Optional PTv3 five-class comparison

This folder contains an optional PTv3/Pointcept comparison path. It is **not**
part of the main geometry + SegFormer submission pipeline.

The scripts are aligned with the cleaned OCC3D setup:

```text
Geometry output root: outputs/geometry_sparse_stride10
Scene splits:         splits/train_34.txt, splits/val_8.txt, splits/test_8.txt
Pointcept export:     outputs/pointcept_ptv3_occ3d50
PTv3 probabilities:   outputs/ptv3_5class/probabilities_occ3d50
Feature cache:        outputs/ptv3_5class/cache_occ3d50
Head checkpoints:     outputs/ptv3_5class/head_occ3d50
Final results:        results/ptv3_5class/head_test_occ3d50
```

The central semantic mapping source is:

```text
semantics/class_mapping.py
```

The output classes are exactly:

```text
floor, wall, ceiling, platform, object
```

Unknown/unannotated ScanNet vertices are ignored during five-class training and primary five-class evaluation.

---

## 1. Export OCC3D meshes to Pointcept format

Run in the main `occ_env` environment after geometry reconstruction and visibility trimming are complete.

Training split:

```bash
python pointcept_integration/export_ptv3_inputs.py \
  --split splits/train_34.txt \
  --pointcept-split train \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed
```

Validation split:

```bash
python pointcept_integration/export_ptv3_inputs.py \
  --split splits/val_8.txt \
  --pointcept-split val \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed
```

Test split:

```bash
python pointcept_integration/export_ptv3_inputs.py \
  --split splits/test_8.txt \
  --pointcept-split test \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed
```

---

## 2. Extract frozen PTv3 probabilities

Run in the separate `pointcept-v151` environment.

Train:

```bash
INPUT_SPLIT=train OUTPUT_SPLIT=train \
bash ptv3_5class/run_extract_probabilities.sh
```

Validation:

```bash
INPUT_SPLIT=val OUTPUT_SPLIT=val \
bash ptv3_5class/run_extract_probabilities.sh
```

Test:

```bash
INPUT_SPLIT=test OUTPUT_SPLIT=test \
bash ptv3_5class/run_extract_probabilities.sh
```

By default this reads:

```text
outputs/pointcept_ptv3_occ3d50/<split>/
```

and writes:

```text
outputs/ptv3_5class/probabilities_occ3d50/<split>/
```

---

## 3. Build feature caches

Run in the main `occ_env` environment.

Train cache:

```bash
python ptv3_5class/build_feature_cache.py \
  --scene-split splits/train_34.txt \
  --input-split train \
  --probability-split train \
  --cache-split train
```

Validation cache:

```bash
python ptv3_5class/build_feature_cache.py \
  --scene-split splits/val_8.txt \
  --input-split val \
  --probability-split val \
  --cache-split val
```

Test cache:

```bash
python ptv3_5class/build_feature_cache.py \
  --scene-split splits/test_8.txt \
  --input-split test \
  --probability-split test \
  --cache-split test
```

---

## 4. Train the lightweight five-class head

```bash
python ptv3_5class/train_five_class_head.py \
  --cache-root outputs/ptv3_5class/cache_occ3d50 \
  --train-scenes splits/train_34.txt \
  --val-scenes splits/val_8.txt \
  --output-dir outputs/ptv3_5class/head_occ3d50 \
  --max-per-class-per-scene 15000 \
  --epochs 25 \
  --batch-size 65536 \
  --val-chunk-size 200000 \
  --learning-rate 0.001 \
  --weight-decay 0.01 \
  --dropout 0.20 \
  --dice-weight 0.20 \
  --label-smoothing 0.03 \
  --early-stopping 6 \
  --num-workers 2 \
  --seed 42
```

This does not update the PTv3 backbone. Only the lightweight five-class head is trained.

---

## 5. Evaluate on the test split

```bash
python ptv3_5class/evaluate_five_class_head.py \
  --checkpoint outputs/ptv3_5class/head_occ3d50/model_best.pth \
  --cache-root outputs/ptv3_5class/cache_occ3d50 \
  --cache-split test \
  --scene-split splits/test_8.txt \
  --input-root outputs/pointcept_ptv3_occ3d50 \
  --input-split test \
  --project-output-root outputs/geometry_sparse_stride10 \
  --mesh-source single_poisson_trimmed \
  --result-root results/ptv3_5class/head_test_occ3d50 \
  --scannet-root scannet/scans \
  --chunk-size 200000
```

Final outputs remain separate from the main SegFormer submission outputs:

```text
results/ptv3_5class/head_test_occ3d50/summary.json
results/ptv3_5class/head_test_occ3d50/<scene>/predicted_labels5.npy
results/ptv3_5class/head_test_occ3d50/<scene>/ptv3_five_class_mesh.ply
results/ptv3_5class/head_test_occ3d50/<scene>/metrics.json
```

---

## 6. Interpretation

This path should be reported only as an optional comparison. The main submitted results remain the geometry + SegFormer pipeline. If PTv3/Pointcept does not exceed the final SegFormer semantic KPI or the geometry KPI, report it as a tried comparison that did not improve the selected system.
