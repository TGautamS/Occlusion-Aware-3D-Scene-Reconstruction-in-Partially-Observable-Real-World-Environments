# SegFormer-B4 fine-tuning on ScanNet-6

This fine-tunes SegFormer for the project semantic classes using ScanNet 2D labels.

## Classes

Training uses 5 known classes plus ignore:

| Train id | Class |
|---:|---|
| 0 | floor |
| 1 | wall |
| 2 | ceiling |
| 3 | platform |
| 4 | object |
| 255 | ignore |

`unknown` is not trained as a real visual class. Unannotated/unknown ScanNet pixels become `255` and are ignored in the loss.

## Splits

Current clean split:

- `splits/train_20.txt`: 20 new scenes for training
- `splits/val_5.txt`: 5 new scenes for validation
- `splits/test_15.txt`: the original 15 scenes for final testing

Do not train on `splits/test_15.txt`.

## 1. Pull latest code

```bash
cd /home/lodestargpu/Gautam/occ3d
git pull origin main
source /home/lodestargpu/Gautam/occ3d/occ_env/bin/activate
```

## 2. Install requirements

```bash
pip install -r requirements.txt
```

## 3. Prepare 5-class masks

Run this once after extracting `.sens` and unzipping `label-filt`:

```bash
python training/prepare_scannet6_masks.py \
  --scannet-root /home/lodestargpu/Gautam/occ3d/scannet/scans \
  --splits splits/train_20.txt splits/val_5.txt \
  --frame-stride 1
```

This creates:

```text
/home/lodestargpu/Gautam/occ3d/scannet/scans/<scene>/label-scannet6/*.png
```

## 4. Fine-tune SegFormer-B4

Recommended first run:

```bash
python training/train_segformer_scannet6.py \
  --scannet-root /home/lodestargpu/Gautam/occ3d/scannet/scans \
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
```

If you get CUDA OOM, reduce batch size:

```bash
--batch-size 2 --grad-accum 4
```

## 5. Use the fine-tuned checkpoint in the pipeline

After training:

```bash
export OCC3D_SEGFORMER_MODEL=/home/lodestargpu/Gautam/occ3d/checkpoints/segformer_scannet6_b4/best
```

Then rerun semantic inference/finalization on your fixed 15 test scenes. To run only the original 15 scenes:

```bash
export OCC3D_SCENES=scene0011_00,scene0011_01,scene0021_00,scene0050_00,scene0084_00,scene0192_00,scene0207_00,scene0231_00,scene0277_00,scene0300_00,scene0356_00,scene0406_00,scene0474_00,scene0568_00,scene0645_00
```

At minimum, rerun the semantic stage/finalization after changing the SegFormer model. If the full pipeline is still your only entry point, run it only after confirming semantics-only rerun support.

## Notes

- The fine-tuned model outputs project labels directly, not ADE20K labels.
- `semantics/segformer_runner.py` automatically detects 5-label or 6-label project checkpoints.
- Keep the original 15 scenes as held-out final test scenes.
