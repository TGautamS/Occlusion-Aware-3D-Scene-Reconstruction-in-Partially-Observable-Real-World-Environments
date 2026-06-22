# Optional PTv3+PPT reconstruction-domain fine-tuning

This workflow adapts the released ScanNet PTv3+PPT model to OCC3D reconstructed
meshes. It is optional and is not part of the main geometry + SegFormer KPI path.

Aligned defaults:

```text
Pointcept export root: outputs/pointcept_ptv3_occ3d50
Train split:           splits/train_34.txt -> exported as train/
Validation split:      splits/val_8.txt    -> exported as val/
Test split:            splits/test_8.txt   -> exported as test/
Geometry source:       single_poisson_trimmed
```

## 1. Export train/validation/test meshes first

Run in `occ_env`:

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

python pointcept_integration/export_ptv3_inputs.py \
  --split splits/test_8.txt \
  --pointcept-split test \
  --project-output-root outputs/geometry_sparse_stride10 \
  --output-root outputs/pointcept_ptv3_occ3d50 \
  --mesh-source single_poisson_trimmed
```

## 2. Audit the completed exports

```bash
python pointcept_integration/audit_ptv3_recon_data.py \
  --data-root outputs/pointcept_ptv3_occ3d50 \
  --output-json outputs/pointcept_ptv3_occ3d50/audit.json
```

Expected counts are 34 train scenes, 8 validation scenes, and 8 test scenes.

## 3. Record the pretrained validation baseline

Run in `pointcept-v151`:

```bash
POINTCEPT_SPLIT=val \
INPUT_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
RUN_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_recon_val_pretrained_occ3d50 \
PTV3_DISABLE_FLASH=1 \
bash pointcept_integration/run_ptv3_checkpoint_inference.sh
```

Postprocess in `occ_env`:

```bash
python pointcept_integration/postprocess_ptv3_predictions.py \
  --scannet-root scannet/scans \
  --project-output-root outputs/geometry_sparse_stride10 \
  --split splits/val_8.txt \
  --pointcept-input-root outputs/pointcept_ptv3_occ3d50 \
  --pointcept-run-root outputs/pointcept_ptv3_recon_val_pretrained_occ3d50 \
  --pointcept-split val \
  --mesh-source single_poisson_trimmed \
  --summary-json results/pointcept_ptv3_occ3d50/pretrained_val_summary.json
```

## 4. Stage A: head/PPT-only adaptation

Run in `pointcept-v151`:

```bash
STAGE=head \
DATA_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
CUDA_VISIBLE_DEVICES=0 \
NUM_WORKERS=2 \
BATCH_SIZE=1 \
bash pointcept_integration/run_ptv3_recon_finetune.sh
```

Default output:

```text
outputs/pointcept_ptv3_recon_ft_head_occ3d50/model/model_best.pth
```

## 5. Evaluate the head checkpoint on validation scenes

```bash
POINTCEPT_SPLIT=val \
INPUT_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
CHECKPOINT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_recon_ft_head_occ3d50/model/model_best.pth \
RUN_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_recon_val_head_occ3d50 \
PTV3_DISABLE_FLASH=1 \
bash pointcept_integration/run_ptv3_checkpoint_inference.sh
```

Postprocess:

```bash
python pointcept_integration/postprocess_ptv3_predictions.py \
  --scannet-root scannet/scans \
  --project-output-root outputs/geometry_sparse_stride10 \
  --split splits/val_8.txt \
  --pointcept-input-root outputs/pointcept_ptv3_occ3d50 \
  --pointcept-run-root outputs/pointcept_ptv3_recon_val_head_occ3d50 \
  --pointcept-split val \
  --mesh-source single_poisson_trimmed \
  --summary-json results/pointcept_ptv3_occ3d50/recon_val_head_summary.json
```

Proceed to decoder adaptation only if the validation result improves the pretrained baseline.

## 6. Stage B: optional decoder adaptation

```bash
STAGE=decoder \
DATA_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
CUDA_VISIBLE_DEVICES=0 \
NUM_WORKERS=2 \
BATCH_SIZE=1 \
bash pointcept_integration/run_ptv3_recon_finetune.sh
```

Default output:

```text
outputs/pointcept_ptv3_recon_ft_decoder_occ3d50/model/model_best.pth
```

## 7. Final test evaluation

Set `CHECKPOINT` to the single validation-selected checkpoint. Do not choose the
checkpoint after looking at test scores.

```bash
POINTCEPT_SPLIT=test \
INPUT_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_occ3d50 \
CHECKPOINT=/absolute/path/to/validation_selected/model_best.pth \
RUN_ROOT=/home/lodestargpu/Gautam/occ3d/outputs/pointcept_ptv3_recon_test_selected_occ3d50 \
PTV3_DISABLE_FLASH=1 \
bash pointcept_integration/run_ptv3_checkpoint_inference.sh
```

Postprocess:

```bash
python pointcept_integration/postprocess_ptv3_predictions.py \
  --scannet-root scannet/scans \
  --project-output-root outputs/geometry_sparse_stride10 \
  --split splits/test_8.txt \
  --pointcept-input-root outputs/pointcept_ptv3_occ3d50 \
  --pointcept-run-root outputs/pointcept_ptv3_recon_test_selected_occ3d50 \
  --pointcept-split test \
  --mesh-source single_poisson_trimmed \
  --summary-json results/pointcept_ptv3_occ3d50/recon_test_selected_summary.json
```

## Stage defaults

| Stage | Trainable components | Epochs | Head/PPT max LR | Backbone LR |
|---|---|---:|---:|---:|
| `head` | PPT/context/head outside PTv3 backbone | 12 | `5e-4` | frozen |
| `decoder` | head/PPT + PTv3 decoder | 6 | `2e-4` | `2e-5` |
| `all` | all originally trainable parameters | 5 | `5e-5` | `5e-6` |

Report this path only as an optional comparison. The main submitted result remains the geometry + SegFormer pipeline.
