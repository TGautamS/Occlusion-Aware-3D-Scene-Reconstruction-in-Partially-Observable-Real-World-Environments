#!/usr/bin/env python3
"""Evaluate SegFormer directly on 2D ScanNet label-scannet6 masks.

Use this to diagnose whether a fine-tuned checkpoint is actually good in 2D
before projecting labels onto 3D point clouds.

Examples:
    export OCC3D_SEGFORMER_MODEL=/path/to/checkpoints/segformer_scannet6_b4/best
    python training/evaluate_segformer2d_scannet6.py --split splits/test_15.txt --model $OCC3D_SEGFORMER_MODEL

    python training/evaluate_segformer2d_scannet6.py --split splits/val_5.txt --model checkpoints/segformer_scannet6_b4/best
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

IGNORE_INDEX = 255
CLASS_NAMES = ["floor", "wall", "ceiling", "platform", "object"]
N_CLASSES = len(CLASS_NAMES)

COLORS = np.array([
    [128, 76, 25],     # floor
    [180, 180, 180],   # wall
    [230, 230, 255],   # ceiling
    [50, 153, 230],    # platform
    [230, 102, 50],    # object
    [30, 30, 30],      # ignore/unknown
], dtype=np.uint8)


def read_split(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def numeric_key(p: Path):
    try:
        return int(p.stem)
    except ValueError:
        return p.stem


def collect_samples(scannet_root: Path, split: Path, frame_stride: int, max_frames_per_scene: int | None):
    samples = []
    for scene in read_split(split):
        color_dir = scannet_root / scene / "color"
        mask_dir = scannet_root / scene / "label-scannet6"
        if not color_dir.exists() or not mask_dir.exists():
            print(f"WARNING: missing color or label-scannet6 for {scene}")
            continue
        color_paths = sorted(color_dir.glob("*.jpg"), key=numeric_key)[:: max(1, frame_stride)]
        if max_frames_per_scene is not None:
            color_paths = color_paths[: max_frames_per_scene]
        for img in color_paths:
            mask = mask_dir / f"{img.stem}.png"
            if mask.exists():
                samples.append((scene, img, mask))
    return samples


def update_cm(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray):
    valid = gt != IGNORE_INDEX
    pred = pred[valid].astype(np.int64)
    gt = gt[valid].astype(np.int64)
    valid2 = (pred >= 0) & (pred < N_CLASSES) & (gt >= 0) & (gt < N_CLASSES)
    idx = gt[valid2] * N_CLASSES + pred[valid2]
    cm += np.bincount(idx, minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)


def metrics(cm: np.ndarray) -> Dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0).astype(np.float64) - tp
    fn = cm.sum(1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    return {
        "overall_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mean_iou": float(np.nanmean(iou)),
        "per_class_iou": {CLASS_NAMES[i]: float(0.0 if np.isnan(iou[i]) else iou[i]) for i in range(N_CLASSES)},
        "confusion": cm.tolist(),
    }


def ade_to_project5(pred_ade: np.ndarray) -> np.ndarray:
    coarse = np.full(pred_ade.shape, IGNORE_INDEX, dtype=np.uint8)
    for ade_id, coarse_id in config.ADE_TO_COARSE.items():
        if coarse_id in [config.CLASS_FLOOR, config.CLASS_WALL, config.CLASS_CEILING, config.CLASS_PLATFORM, config.CLASS_OBJECT]:
            coarse[pred_ade == ade_id] = np.uint8(coarse_id)
    return coarse


def colorize(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for i in range(N_CLASSES):
        out[mask == i] = COLORS[i]
    out[mask == IGNORE_INDEX] = COLORS[-1]
    return out


@torch.no_grad()
def predict(model, processor, device, rgb: Image.Image, direct_project_labels: bool):
    W, H = rgb.size
    inputs = processor(images=rgb, return_tensors="pt").to(device)
    out = model(**inputs)
    logits = F.interpolate(out.logits, size=(H, W), mode="bilinear", align_corners=False)
    pred = logits.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
    if direct_project_labels:
        pred = np.where(pred < N_CLASSES, pred, IGNORE_INDEX).astype(np.uint8)
    else:
        pred = ade_to_project5(pred)
    return pred


def save_viz(out_dir: Path, scene: str, img_path: Path, rgb: Image.Image, gt: np.ndarray, pred: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_np = np.asarray(rgb.convert("RGB"))
    gt_rgb = colorize(gt)
    pred_rgb = colorize(pred)
    panel = np.concatenate([rgb_np, gt_rgb, pred_rgb], axis=1)
    out = out_dir / f"{scene}_{img_path.stem}.png"
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/home/lodestargpu/Gautam/occ3d/scannet/scans"))
    parser.add_argument("--split", type=Path, default=Path("splits/test_15.txt"))
    parser.add_argument("--model", type=str, default=None, help="HF model name or local checkpoint folder. Defaults to OCC3D_SEGFORMER_MODEL/config.")
    parser.add_argument("--frame-stride", type=int, default=20)
    parser.add_argument("--max-frames-per-scene", type=int, default=None)
    parser.add_argument("--save-viz", action="store_true")
    parser.add_argument("--viz-dir", type=Path, default=Path("outputs/segformer2d_viz"))
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/segformer2d_eval_summary.json"))
    args = parser.parse_args()

    model_name = args.model or config.SEGFORMER_MODEL
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("2D SegFormer ScanNet-6 evaluation")
    print(f"Model: {model_name}")
    print(f"Split: {args.split}")
    print(f"ScanNet root: {args.scannet_root}")
    print(f"Device: {device}")

    processor = SegformerImageProcessor.from_pretrained(model_name, do_reduce_labels=False)
    model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
    num_labels = int(getattr(model.config, "num_labels", 0) or 0)
    direct_project_labels = num_labels in {5, 6}
    print(f"num_labels={num_labels}; mode={'direct-project' if direct_project_labels else 'ADE-to-project'}")

    samples = collect_samples(args.scannet_root, args.split, args.frame_stride, args.max_frames_per_scene)
    print(f"Samples: {len(samples):,}")
    if not samples:
        raise RuntimeError("No samples found. Did you run prepare_scannet6_masks.py?")

    cm_global = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    cm_by_scene: Dict[str, np.ndarray] = {}
    viz_saved = 0

    for scene, img_path, mask_path in tqdm(samples, desc="eval2d"):
        rgb = Image.open(img_path).convert("RGB")
        gt = np.array(Image.open(mask_path), dtype=np.uint8)
        pred = predict(model, processor, device, rgb, direct_project_labels)

        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

        if scene not in cm_by_scene:
            cm_by_scene[scene] = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        update_cm(cm_global, pred, gt)
        update_cm(cm_by_scene[scene], pred, gt)

        if args.save_viz and viz_saved < 5 * max(1, len(cm_by_scene)):
            save_viz(args.viz_dir, scene, img_path, rgb, gt, pred)
            viz_saved += 1

    scene_results = {scene: metrics(cm) for scene, cm in sorted(cm_by_scene.items())}
    global_metrics = metrics(cm_global)
    summary = {
        "model": model_name,
        "split": str(args.split),
        "num_samples": len(samples),
        "num_labels": num_labels,
        "mode": "direct-project" if direct_project_labels else "ADE-to-project",
        "global": global_metrics,
        "by_scene": scene_results,
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nGLOBAL 2D METRICS")
    print(f"  oAcc={global_metrics['overall_accuracy']:.4f}  mIoU={global_metrics['mean_iou']:.4f}")
    for k, v in global_metrics["per_class_iou"].items():
        print(f"  {k:>10}: {v:.4f}")

    print("\nPER-SCENE 2D METRICS")
    print(f"  {'scene':<15} {'oAcc':>8} {'mIoU':>8}")
    for scene, m in scene_results.items():
        print(f"  {scene:<15} {m['overall_accuracy']:>8.4f} {m['mean_iou']:>8.4f}")

    print(f"\nSaved summary -> {args.summary_json}")
    if args.save_viz:
        print(f"Saved visualizations -> {args.viz_dir}")


if __name__ == "__main__":
    main()
