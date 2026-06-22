#!/usr/bin/env python3
"""
Fine-tune SegFormer for OCC3D 5-class indoor semantic segmentation.

Input:
    scannet/scans/<scene_id>/color/*.jpg
    scannet/scans/<scene_id>/label-scannet6/*.png

Labels:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    255 ignore

Default splits:
    train: splits/train_34.txt
    val  : splits/val_8.txt

Output:
    checkpoints/segformer_5class/<run_name>/
        best/
        latest/
        train_log.json
        val_metrics_epoch_*.json
        train_frames.txt
        val_frames.txt

Recommended debug:
    python segformer/finetune_segformer_5class.py \
      --epochs 1 \
      --max-train-frames 200 \
      --max-val-frames 80 \
      --train-frame-stride 20 \
      --val-frame-stride 20 \
      --batch-size 2 \
      --run-name debug_occ3d5 \
      --amp

Recommended stronger run:
    python segformer/finetune_segformer_5class.py \
      --epochs 20 \
      --train-frame-stride 2 \
      --val-frame-stride 5 \
      --batch-size 2 \
      --grad-accum-steps 4 \
      --run-name segformer_b4_occ3d5 \
      --amp
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from semantics.class_mapping import CLASS_NAMES_5, IGNORE_INDEX_2D, NUM_CLASSES_5


try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def sanitize_name(text: str) -> str:
    text = text.strip().replace("\\", "/").split("/")[-1] or "segformer"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:80]


def numeric_sort_key(path: Path):
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def find_label_path(label_dir: Path, image_stem: str) -> Path | None:
    candidates = [label_dir / f"{image_stem}.png"]

    try:
        candidates.append(label_dir / f"{int(image_stem):06d}.png")
    except ValueError:
        pass

    for path in candidates:
        if path.exists():
            return path

    return None


def collect_frames(
    scannet_root: Path,
    split_path: Path,
    label_dir_name: str,
    frame_stride: int,
    max_frames: int | None,
) -> list[dict[str, str]]:
    scenes = read_scene_list(split_path)
    rows: list[dict[str, str]] = []

    for scene_id in scenes:
        scene_dir = scannet_root / scene_id
        color_dir = scene_dir / "color"
        label_dir = scene_dir / label_dir_name

        if not color_dir.exists():
            print(f"[WARN] missing color dir: {color_dir}")
            continue

        if not label_dir.exists():
            print(f"[WARN] missing label dir: {label_dir}")
            continue

        image_paths = sorted(color_dir.glob("*.jpg"), key=numeric_sort_key)
        image_paths = image_paths[:: max(1, int(frame_stride))]

        for image_path in image_paths:
            label_path = find_label_path(label_dir, image_path.stem)

            if label_path is None:
                continue

            rows.append(
                {
                    "scene": scene_id,
                    "image": str(image_path),
                    "label": str(label_path),
                    "frame": image_path.stem,
                }
            )

            if max_frames is not None and len(rows) >= max_frames:
                return rows

    return rows


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """
    Ensure labels are 0..4 or 255.
    Any invalid/unknown value becomes ignore.
    """
    mask = np.asarray(mask)

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mask = mask.astype(np.int64)

    valid = (mask >= 0) & (mask < NUM_CLASSES_5)
    out = np.full(mask.shape, IGNORE_INDEX_2D, dtype=np.uint8)
    out[valid] = mask[valid].astype(np.uint8)

    return out


class Occ3dSegFormerDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], processor):
        self.rows = rows
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]

        image = Image.open(row["image"]).convert("RGB")
        mask = cv2.imread(row["label"], cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise FileNotFoundError(row["label"])

        mask = clean_mask(mask)

        encoded = self.processor(
            images=image,
            segmentation_maps=mask,
            return_tensors="pt",
        )

        pixel_values = encoded["pixel_values"].squeeze(0)
        labels = encoded["labels"].squeeze(0).long()

        # Some processor versions may return invalid labels as 0..255 already.
        # Keep only 0..4 and 255.
        labels = torch.where(
            (labels >= 0) & (labels < NUM_CLASSES_5),
            labels,
            torch.full_like(labels, IGNORE_INDEX_2D),
        )

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "scene": row["scene"],
            "frame": row["frame"],
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """
    Compute 5x5 confusion matrix, ignoring target=255.
    """
    pred_np = pred.detach().cpu().numpy().astype(np.int64).reshape(-1)
    target_np = target.detach().cpu().numpy().astype(np.int64).reshape(-1)

    valid = (target_np >= 0) & (target_np < NUM_CLASSES_5)

    if not np.any(valid):
        return np.zeros((NUM_CLASSES_5, NUM_CLASSES_5), dtype=np.int64)

    pred_np = pred_np[valid]
    target_np = target_np[valid]

    pred_np = np.where(
        (pred_np >= 0) & (pred_np < NUM_CLASSES_5),
        pred_np,
        NUM_CLASSES_5 - 1,
    )

    flat = target_np * NUM_CLASSES_5 + pred_np

    cm = np.bincount(
        flat,
        minlength=NUM_CLASSES_5 * NUM_CLASSES_5,
    ).reshape(NUM_CLASSES_5, NUM_CLASSES_5)

    return cm.astype(np.int64)


def metrics_from_confusion(cm: np.ndarray) -> dict[str, Any]:
    cm = np.asarray(cm, dtype=np.int64)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    denom_iou = tp + fp + fn
    denom_precision = tp + fp
    denom_recall = tp + fn

    iou = np.divide(
        tp,
        denom_iou,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=denom_iou > 0,
    )

    precision = np.divide(
        tp,
        denom_precision,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=denom_precision > 0,
    )

    recall = np.divide(
        tp,
        denom_recall,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=denom_recall > 0,
    )

    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    total = float(cm.sum())
    correct = float(tp.sum())

    per_class = {}
    for i, name in enumerate(CLASS_NAMES_5):
        per_class[name] = {
            "iou": None if np.isnan(iou[i]) else float(iou[i]),
            "precision": None if np.isnan(precision[i]) else float(precision[i]),
            "recall": None if np.isnan(recall[i]) else float(recall[i]),
            "f1": None if np.isnan(f1[i]) else float(f1[i]),
            "gt_pixels": int(cm[i, :].sum()),
            "pred_pixels": int(cm[:, i].sum()),
            "tp": int(tp[i]),
            "fp": int(fp[i]),
            "fn": int(fn[i]),
        }

    return {
        "overall_accuracy": float(correct / max(total, 1.0)),
        "mean_iou": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else 0.0,
        "mean_precision": float(np.nanmean(precision)) if np.any(~np.isnan(precision)) else 0.0,
        "mean_recall": float(np.nanmean(recall)) if np.any(~np.isnan(recall)) else 0.0,
        "mean_f1": float(np.nanmean(f1)) if np.any(~np.isnan(f1)) else 0.0,
        "valid_pixels": int(total),
        "correct_pixels": int(correct),
        "per_class": per_class,
        "confusion": cm.tolist(),
    }


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None,
) -> torch.Tensor:
    """
    Upsample SegFormer logits to label size and compute CE loss.
    """
    logits_up = F.interpolate(
        logits,
        size=labels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )

    loss = F.cross_entropy(
        logits_up,
        labels,
        ignore_index=IGNORE_INDEX_2D,
        weight=class_weights,
    )

    return loss


def parse_class_weights(text: str | None, device: torch.device) -> torch.Tensor | None:
    if not text:
        return None

    values = [float(x.strip()) for x in text.split(",") if x.strip()]

    if len(values) != NUM_CLASSES_5:
        raise ValueError(
            f"--class-weights must contain {NUM_CLASSES_5} comma-separated values"
        )

    return torch.tensor(values, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor | None,
    amp: bool,
) -> dict[str, Any]:
    model.eval()

    cm_total = np.zeros((NUM_CLASSES_5, NUM_CLASSES_5), dtype=np.int64)
    losses = []

    for batch in tqdm(loader, desc="val", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            outputs = model(pixel_values=pixel_values)
            loss = compute_loss(outputs.logits, labels, class_weights)

        logits_up = F.interpolate(
            outputs.logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        pred = logits_up.argmax(dim=1)

        cm_total += confusion_matrix(pred, labels)
        losses.append(float(loss.detach().cpu()))

    metrics = metrics_from_confusion(cm_total)
    metrics["loss"] = float(np.mean(losses)) if losses else None

    return metrics


def save_checkpoint(
    model,
    processor,
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(path)
    processor.save_pretrained(path)

    (path / "training_state.json").write_text(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune SegFormer on OCC3D 5-class ScanNet masks."
    )

    parser.add_argument(
        "--pretrained-model",
        type=str,
        default="nvidia/segformer-b4-finetuned-ade-512-512",
        help="HuggingFace model name or local checkpoint.",
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=Path("scannet/scans"),
    )
    parser.add_argument(
        "--train-split",
        type=Path,
        default=Path("splits/train_34.txt"),
    )
    parser.add_argument(
        "--val-split",
        type=Path,
        default=Path("splits/val_8.txt"),
    )
    parser.add_argument(
        "--label-dir-name",
        type=str,
        default="label-scannet6",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/segformer_5class"),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--train-frame-stride",
        type=int,
        default=2,
        help="Use every Nth train frame. Use 1 for all frames if compute allows.",
    )
    parser.add_argument(
        "--val-frame-stride",
        type=int,
        default=5,
        help="Use every Nth val frame during training. Final 2D evaluation should use stride 1.",
    )
    parser.add_argument(
        "--max-train-frames",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-val-frames",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--class-weights",
        type=str,
        default=None,
        help="Optional comma-separated weights for floor,wall,ceiling,platform,object.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use mixed precision on CUDA.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional local checkpoint to resume from.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save epoch checkpoint every N epochs. 0 disables.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    seed_everything(args.seed)

    config.SCANNET_ROOT = args.scannet_root.resolve()

    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    run_name = args.run_name or sanitize_name(args.pretrained_model) + "_occ3d5"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("============================================================")
    print("Fine-tune SegFormer for OCC3D-5")
    print("============================================================")
    print(f"Pretrained model : {args.pretrained_model}")
    print(f"Resume checkpoint: {args.resume}")
    print(f"Run name         : {run_name}")
    print(f"Run dir          : {run_dir}")
    print(f"ScanNet root     : {config.SCANNET_ROOT}")
    print(f"Train split      : {args.train_split}")
    print(f"Val split        : {args.val_split}")
    print(f"Image size       : {args.image_size}")
    print(f"Epochs           : {args.epochs}")
    print(f"Batch size       : {args.batch_size}")
    print(f"Grad accum       : {args.grad_accum_steps}")
    print(f"LR               : {args.lr}")
    print(f"Device           : {device}")
    print(f"AMP              : {args.amp}")

    train_rows = collect_frames(
        scannet_root=config.SCANNET_ROOT,
        split_path=args.train_split,
        label_dir_name=args.label_dir_name,
        frame_stride=args.train_frame_stride,
        max_frames=args.max_train_frames,
    )

    val_rows = collect_frames(
        scannet_root=config.SCANNET_ROOT,
        split_path=args.val_split,
        label_dir_name=args.label_dir_name,
        frame_stride=args.val_frame_stride,
        max_frames=args.max_val_frames,
    )

    if not train_rows:
        raise RuntimeError("No training frames found.")

    if not val_rows:
        raise RuntimeError("No validation frames found.")

    print(f"Train frames: {len(train_rows)}")
    print(f"Val frames  : {len(val_rows)}")

    (run_dir / "train_frames.txt").write_text(
        "\n".join(f"{r['scene']} {r['frame']} {r['image']} {r['label']}" for r in train_rows)
    )
    (run_dir / "val_frames.txt").write_text(
        "\n".join(f"{r['scene']} {r['frame']} {r['image']} {r['label']}" for r in val_rows)
    )

    processor_source = str(args.resume) if args.resume else args.pretrained_model

    processor = SegformerImageProcessor.from_pretrained(
        processor_source,
        do_reduce_labels=False,
        size={
            "height": args.image_size,
            "width": args.image_size,
        },
    )

    id2label = {i: name for i, name in enumerate(CLASS_NAMES_5)}
    label2id = {name: i for i, name in enumerate(CLASS_NAMES_5)}

    model_source = str(args.resume) if args.resume else args.pretrained_model

    model = SegformerForSemanticSegmentation.from_pretrained(
        model_source,
        num_labels=NUM_CLASSES_5,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    model.config.semantic_loss_ignore_index = int(IGNORE_INDEX_2D)
    model.to(device)

    train_ds = Occ3dSegFormerDataset(train_rows, processor)
    val_ds = Occ3dSegFormerDataset(val_rows, processor)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }

    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = max(1, int(np.ceil(len(train_loader) / max(1, args.grad_accum_steps))))
    total_steps = max(1, steps_per_epoch * args.epochs)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
    )

    class_weights = parse_class_weights(args.class_weights, device)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_miou = -1.0
    train_log: list[dict[str, Any]] = []
    global_step = 0

    config_payload = {
        "pretrained_model": args.pretrained_model,
        "resume": str(args.resume) if args.resume else None,
        "run_name": run_name,
        "class_names": list(CLASS_NAMES_5),
        "ignore_index": int(IGNORE_INDEX_2D),
        "train_split": str(args.train_split),
        "val_split": str(args.val_split),
        "label_dir_name": args.label_dir_name,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "train_frame_stride": args.train_frame_stride,
        "val_frame_stride": args.val_frame_stride,
        "max_train_frames": args.max_train_frames,
        "max_val_frames": args.max_val_frames,
        "seed": args.seed,
    }

    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2))

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()

        running_loss = 0.0
        n_batches = 0

        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(train_loader, desc=f"train epoch {epoch}/{args.epochs}", leave=True)

        for step, batch in enumerate(progress, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                outputs = model(pixel_values=pixel_values)
                loss = compute_loss(outputs.logits, labels, class_weights)
                loss_for_backward = loss / max(1, args.grad_accum_steps)

            scaler.scale(loss_for_backward).backward()

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            running_loss += float(loss.detach().cpu())
            n_batches += 1

            progress.set_postfix(
                loss=f"{running_loss / max(n_batches, 1):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

        train_loss = running_loss / max(n_batches, 1)

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            class_weights=class_weights,
            amp=args.amp,
        )

        epoch_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_metrics.get("loss"),
            "val_overall_accuracy": val_metrics["overall_accuracy"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_mean_f1": val_metrics["mean_f1"],
            "lr": optimizer.param_groups[0]["lr"],
            "runtime_sec": time.time() - epoch_start,
        }

        train_log.append(epoch_payload)

        print("------------------------------------------------------------")
        print(
            f"Epoch {epoch:03d}: "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics.get('loss'):.4f} "
            f"val_oAcc={val_metrics['overall_accuracy']:.4f} "
            f"val_mIoU={val_metrics['mean_iou']:.4f} "
            f"val_mF1={val_metrics['mean_f1']:.4f}"
        )

        val_metrics_path = run_dir / f"val_metrics_epoch_{epoch:03d}.json"
        val_metrics_path.write_text(json.dumps(val_metrics, indent=2))

        (run_dir / "train_log.json").write_text(json.dumps(train_log, indent=2))

        latest_payload = {
            **config_payload,
            "epoch": epoch,
            "best_miou": best_miou,
            "last_epoch_metrics": epoch_payload,
        }

        save_checkpoint(
            model=model,
            processor=processor,
            path=run_dir / "latest",
            payload=latest_payload,
        )

        if val_metrics["mean_iou"] > best_miou:
            best_miou = float(val_metrics["mean_iou"])

            best_payload = {
                **config_payload,
                "epoch": epoch,
                "best_miou": best_miou,
                "best_metrics": val_metrics,
            }

            save_checkpoint(
                model=model,
                processor=processor,
                path=run_dir / "best",
                payload=best_payload,
            )

            print(f"[best] saved new best checkpoint with mIoU={best_miou:.4f}")

        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(
                model=model,
                processor=processor,
                path=run_dir / f"epoch_{epoch:03d}",
                payload={
                    **config_payload,
                    "epoch": epoch,
                    "best_miou": best_miou,
                    "epoch_metrics": epoch_payload,
                },
            )

    print("============================================================")
    print("Fine-tuning complete")
    print("============================================================")
    print(f"Best mIoU : {best_miou:.4f}")
    print(f"Best path : {run_dir / 'best'}")
    print(f"Latest    : {run_dir / 'latest'}")


if __name__ == "__main__":
    main()
