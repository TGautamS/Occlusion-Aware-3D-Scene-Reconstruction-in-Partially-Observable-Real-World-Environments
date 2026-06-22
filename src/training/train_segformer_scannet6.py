#!/usr/bin/env python3
"""Fine-tune SegFormer on ScanNet 5 known classes + ignore.

This script trains a 2D semantic segmentation model for the project classes:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    255 ignore

After training, use the best checkpoint by setting:
    export OCC3D_SEGFORMER_MODEL=/path/to/checkpoints/segformer_scannet6_b4/best

Then rerun semantic inference/finalization.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    get_cosine_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IGNORE_INDEX = 255
CLASS_NAMES = ["floor", "wall", "ceiling", "platform", "object"]
ID2LABEL = {i: name for i, name in enumerate(CLASS_NAMES)}
LABEL2ID = {name: i for i, name in ID2LABEL.items()}


def read_split(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def numeric_sort_key(path: Path):
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def collect_samples(scannet_root: Path, split_file: Path, frame_stride: int) -> List[Tuple[Path, Path, str]]:
    scenes = read_split(split_file)
    samples: List[Tuple[Path, Path, str]] = []

    for scene in scenes:
        scene_dir = scannet_root / scene
        color_dir = scene_dir / "color"
        mask_dir = scene_dir / "label-scannet6"

        if not color_dir.exists():
            print(f"[collect] WARNING missing color dir: {color_dir}")
            continue
        if not mask_dir.exists():
            print(f"[collect] WARNING missing label-scannet6 dir: {mask_dir}")
            continue

        color_paths = sorted(color_dir.glob("*.jpg"), key=numeric_sort_key)
        color_paths = color_paths[:: max(1, int(frame_stride))]

        for img_path in color_paths:
            mask_path = mask_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                samples.append((img_path, mask_path, scene))

    return samples


class ScanNet6Dataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, Path, str]], train: bool = False):
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if not self.train:
            return image, mask

        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.5:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.5:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.90, 1.10))

        return image, mask

    def __getitem__(self, idx: int):
        img_path, mask_path, scene = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        image, mask = self._augment(image, mask)
        mask_np = np.array(mask, dtype=np.uint8)
        return image, mask_np, str(img_path), scene


def make_collate_fn(processor: SegformerImageProcessor):
    def collate(batch):
        images, masks, paths, scenes = zip(*batch)
        enc = processor(images=list(images), segmentation_maps=list(masks), return_tensors="pt")
        return {
            "pixel_values": enc["pixel_values"],
            "labels": enc["labels"].long(),
            "paths": paths,
            "scenes": scenes,
        }
    return collate


def update_confusion(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray):
    valid = gt != IGNORE_INDEX
    if not np.any(valid):
        return cm
    pred = pred[valid].astype(np.int64)
    gt = gt[valid].astype(np.int64)
    ok = (gt >= 0) & (gt < len(CLASS_NAMES)) & (pred >= 0) & (pred < len(CLASS_NAMES))
    idx = gt[ok] * len(CLASS_NAMES) + pred[ok]
    cm += np.bincount(idx, minlength=len(CLASS_NAMES) ** 2).reshape(len(CLASS_NAMES), len(CLASS_NAMES))
    return cm


def metrics_from_cm(cm: np.ndarray) -> Dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    overall_acc = float(tp.sum() / max(cm.sum(), 1))
    return {
        "overall_acc": overall_acc,
        "mIoU": float(np.nanmean(iou)),
        "per_class_iou": {CLASS_NAMES[i]: float(0.0 if np.isnan(iou[i]) else iou[i]) for i in range(len(CLASS_NAMES))},
        "confusion": cm.tolist(),
    }


@torch.no_grad()
def validate(model, loader, device) -> Dict:
    model.eval()
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    losses = []
    skipped_loss_batches = 0

    for batch in tqdm(loader, desc="val", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        out = model(pixel_values=pixel_values, labels=labels)

        loss_val = float(out.loss.detach().cpu())
        if math.isfinite(loss_val):
            losses.append(loss_val)
        else:
            skipped_loss_batches += 1

        logits = F.interpolate(out.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        gt = labels.detach().cpu().numpy()
        for p, g in zip(pred, gt):
            update_confusion(cm, p, g)

    m = metrics_from_cm(cm)
    m["loss"] = float(np.mean(losses)) if losses else float("nan")
    m["skipped_loss_batches"] = int(skipped_loss_batches)
    return m


def json_safe(obj):
    """Convert Path/NumPy/NaN values into strict JSON-safe Python objects."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, torch.Tensor):
        return json_safe(obj.detach().cpu().tolist())
    return obj


def write_json(path: Path, data: Dict):
    path.write_text(json.dumps(json_safe(data), indent=2, allow_nan=False))


def save_checkpoint(model, processor, out_dir: Path, metrics: Dict, args_dict: Dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "train_args.json", args_dict)
    write_json(out_dir / "labels.json", {"id2label": ID2LABEL, "label2id": LABEL2ID, "ignore_index": IGNORE_INDEX})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/home/lodestargpu/Gautam/occ3d/scannet/scans"))
    parser.add_argument("--train-split", type=Path, default=Path("splits/train_20.txt"))
    parser.add_argument("--val-split", type=Path, default=Path("splits/val_5.txt"))
    parser.add_argument("--model", type=str, default="nvidia/segformer-b4-finetuned-ade-512-512")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/segformer_scannet6_b4"))
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--train-frame-stride", type=int, default=10)
    parser.add_argument("--val-frame-stride", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_samples = collect_samples(args.scannet_root, args.train_split, args.train_frame_stride)
    val_samples = collect_samples(args.scannet_root, args.val_split, args.val_frame_stride)

    print(f"Train samples: {len(train_samples):,}")
    print(f"Val samples:   {len(val_samples):,}")
    if len(train_samples) == 0 or len(val_samples) == 0:
        raise RuntimeError("No train/val samples found. Run training/prepare_scannet6_masks.py first.")

    processor = SegformerImageProcessor.from_pretrained(
        args.model,
        do_reduce_labels=False,
        size={"height": args.image_size, "width": args.image_size},
    )

    model = SegformerForSemanticSegmentation.from_pretrained(
        args.model,
        num_labels=len(CLASS_NAMES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.config.semantic_loss_ignore_index = IGNORE_INDEX
    model.to(device)

    train_loader = DataLoader(
        ScanNet6Dataset(train_samples, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=make_collate_fn(processor),
    )
    val_loader = DataLoader(
        ScanNet6Dataset(val_samples, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=make_collate_fn(processor),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum))
    total_updates = updates_per_epoch * args.epochs
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_updates)

    use_fp16 = (not args.no_fp16) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    best_miou = -1.0
    global_step = 0

    print(f"Output: {args.output_dir}")
    print(f"Epochs={args.epochs}, batch={args.batch_size}, grad_accum={args.grad_accum}, effective_batch={args.batch_size * args.grad_accum}")
    print(f"LR={args.lr}, total_updates={total_updates}, warmup_steps={warmup_steps}, fp16={use_fp16}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = []

        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_fp16):
                out = model(pixel_values=pixel_values, labels=labels)
                loss = out.loss / max(1, args.grad_accum)

            loss_value = float(out.loss.detach().cpu())
            if not math.isfinite(loss_value):
                print(f"WARNING: non-finite train loss at epoch={epoch}, step={step}; skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            running_loss.append(loss_value)

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            pbar.set_postfix(loss=f"{np.mean(running_loss[-50:]):.4f}")

        val_metrics = validate(model, val_loader, device)
        epoch_record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(np.mean(running_loss)) if running_loss else float("nan"),
            "val": val_metrics,
            "time_sec": time.time() - t0,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(json_safe(epoch_record), allow_nan=False) + "\n")

        val_loss = val_metrics["loss"]
        val_loss_str = f"{val_loss:.4f}" if isinstance(val_loss, float) and math.isfinite(val_loss) else "nan"
        print(
            f"Epoch {epoch:03d}: train_loss={epoch_record['train_loss']:.4f} "
            f"val_loss={val_loss_str} "
            f"val_oAcc={val_metrics['overall_acc']:.4f} "
            f"val_mIoU={val_metrics['mIoU']:.4f} "
            f"time={epoch_record['time_sec']/60:.1f}min"
        )
        if val_metrics.get("skipped_loss_batches", 0):
            print(f"  skipped non-finite val loss batches: {val_metrics['skipped_loss_batches']}")
        print("  IoU:", " ".join(f"{k}={v:.3f}" for k, v in val_metrics["per_class_iou"].items()))

        save_checkpoint(model, processor, args.output_dir / "latest", epoch_record, vars(args))
        if val_metrics["mIoU"] > best_miou:
            best_miou = val_metrics["mIoU"]
            save_checkpoint(model, processor, args.output_dir / "best", epoch_record, vars(args))
            print(f"  saved new best checkpoint, mIoU={best_miou:.4f}")

    print("Training complete.")
    print(f"Best checkpoint: {args.output_dir / 'best'}")
    print("Use it with:")
    print(f"  export OCC3D_SEGFORMER_MODEL={args.output_dir.resolve() / 'best'}")


if __name__ == "__main__":
    main()
