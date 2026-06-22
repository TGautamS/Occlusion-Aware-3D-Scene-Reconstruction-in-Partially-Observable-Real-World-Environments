#!/usr/bin/env python3
"""
Evaluate SegFormer 2D semantic predictions against prepared OCC3D 5-class ScanNet masks.

This script is for the SegFormer baseline/fine-tuning stage.

Input per scene:
    scannet/scans/<scene_id>/color/*.jpg
    scannet/scans/<scene_id>/label-scannet6/*.png

The prepared label-scannet6 masks use:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    255 ignore

SegFormer prediction is produced by:
    semantics/segformer_runner.py

Prediction can be:
    - ADE20K SegFormer mapped to OCC3D-6
    - fine-tuned 5-class SegFormer
    - fine-tuned 6-class SegFormer

Metrics are reported over OCC3D-5 known classes.
Predicted unknown is counted as wrong for valid GT pixels.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import load_rgb, list_frames
from semantics.class_mapping import CLASS_NAMES_5, IGNORE_INDEX_2D, UNKNOWN_ID
from semantics.segformer_runner import segment_image


NUM_CLASSES_5 = len(CLASS_NAMES_5)
PRED_UNKNOWN_INDEX = NUM_CLASSES_5  # extra prediction column for unknown


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def sanitize_name(text: str) -> str:
    text = text.strip().replace("\\", "/").split("/")[-1] or "segformer"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:80]


def find_label_path(label_dir: Path, frame_idx: int) -> Path | None:
    candidates = [
        label_dir / f"{frame_idx}.png",
        label_dir / f"{frame_idx:06d}.png",
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


def load_gt_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise FileNotFoundError(f"Could not read label mask: {path}")

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    return mask.astype(np.uint8)


def normalize_prediction_for_5class_eval(pred: np.ndarray) -> np.ndarray:
    """
    Convert any SegFormer output mask to prediction indices for 5-class eval.

    Valid prediction classes:
        0..4 = OCC3D-5 known classes
        5    = predicted unknown / invalid

    This makes predicted unknown count as false negative for the true known class.
    """
    pred = np.asarray(pred).astype(np.int64)

    out = np.full(pred.shape, PRED_UNKNOWN_INDEX, dtype=np.int64)
    valid_known = (pred >= 0) & (pred < NUM_CLASSES_5)
    out[valid_known] = pred[valid_known]

    # Any OCC3D-6 unknown or invalid class becomes prediction-column 5.
    out[pred == UNKNOWN_ID] = PRED_UNKNOWN_INDEX

    return out


def confusion_gt5_pred6(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Confusion matrix with 5 GT rows and 6 prediction columns.

    Rows:
        GT 0..4

    Columns:
        Pred 0..4 known classes
        Pred 5 unknown/invalid

    GT ignore pixels are removed.
    """
    target = np.asarray(target).astype(np.int64)
    pred_eval = normalize_prediction_for_5class_eval(pred)

    valid = (target >= 0) & (target < NUM_CLASSES_5) & (target != IGNORE_INDEX_2D)

    if not np.any(valid):
        return np.zeros((NUM_CLASSES_5, NUM_CLASSES_5 + 1), dtype=np.int64)

    flat = target[valid] * (NUM_CLASSES_5 + 1) + pred_eval[valid]

    cm = np.bincount(
        flat,
        minlength=NUM_CLASSES_5 * (NUM_CLASSES_5 + 1),
    ).reshape(NUM_CLASSES_5, NUM_CLASSES_5 + 1)

    return cm.astype(np.int64)


def metrics_from_cm(cm: np.ndarray) -> dict[str, Any]:
    """
    Compute 5-class metrics from a 5x6 confusion matrix.

    Unknown prediction column contributes to FN of the true class, but not to
    FP of any known class. This is stricter and more honest than ignoring
    predicted unknown pixels.
    """
    cm = np.asarray(cm, dtype=np.int64)

    tp = np.diag(cm[:, :NUM_CLASSES_5]).astype(np.float64)

    gt_count = cm.sum(axis=1).astype(np.float64)
    pred_known_count = cm[:, :NUM_CLASSES_5].sum(axis=0).astype(np.float64)

    fn = gt_count - tp
    fp = pred_known_count - tp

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

    unknown_pred = float(cm[:, PRED_UNKNOWN_INDEX].sum())

    per_class = {}
    for class_id, name in enumerate(CLASS_NAMES_5):
        per_class[name] = {
            "iou": None if np.isnan(iou[class_id]) else float(iou[class_id]),
            "precision": None if np.isnan(precision[class_id]) else float(precision[class_id]),
            "recall": None if np.isnan(recall[class_id]) else float(recall[class_id]),
            "f1": None if np.isnan(f1[class_id]) else float(f1[class_id]),
            "gt_pixels": int(gt_count[class_id]),
            "pred_pixels": int(pred_known_count[class_id]),
            "tp": int(tp[class_id]),
            "fp": int(fp[class_id]),
            "fn": int(fn[class_id]),
        }

    return {
        "overall_accuracy": float(correct / max(total, 1.0)),
        "mean_iou": float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else 0.0,
        "mean_precision": float(np.nanmean(precision)) if np.any(~np.isnan(precision)) else 0.0,
        "mean_recall": float(np.nanmean(recall)) if np.any(~np.isnan(recall)) else 0.0,
        "mean_f1": float(np.nanmean(f1)) if np.any(~np.isnan(f1)) else 0.0,
        "valid_pixels": int(total),
        "correct_pixels": int(correct),
        "pred_unknown_pixels": int(unknown_pred),
        "pred_unknown_rate": float(unknown_pred / max(total, 1.0)),
        "per_class": per_class,
        "confusion_gt5_pred6": cm.tolist(),
        "prediction_columns": CLASS_NAMES_5 + ["pred_unknown"],
    }


def save_pred_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask.astype(np.uint8))


def evaluate_frame(
    scene_id: str,
    frame_idx: int,
    label_dir: Path,
    pred_dir: Path,
    force_2d: bool,
) -> dict[str, Any] | None:
    label_path = find_label_path(label_dir, frame_idx)

    if label_path is None:
        return None

    gt = load_gt_mask(label_path)
    pred_path = pred_dir / f"{frame_idx:06d}.png"

    if pred_path.exists() and not force_2d:
        pred = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)

        if pred is None:
            raise FileNotFoundError(f"Could not read cached pred mask: {pred_path}")

        if pred.ndim == 3:
            pred = pred[:, :, 0]

        pred = pred.astype(np.uint8)

    else:
        rgb = load_rgb(scene_id, frame_idx)
        pred = segment_image(rgb).astype(np.uint8)
        save_pred_mask(pred, pred_path)

    if pred.shape != gt.shape:
        pred = cv2.resize(
            pred,
            (gt.shape[1], gt.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)

    cm = confusion_gt5_pred6(pred, gt)
    metrics = metrics_from_cm(cm)

    return {
        "scene": scene_id,
        "frame_idx": int(frame_idx),
        "label_path": str(label_path),
        "pred_path": str(pred_path),
        "valid_pixels": metrics["valid_pixels"],
        "overall_accuracy": metrics["overall_accuracy"],
        "mean_iou": metrics["mean_iou"],
        "mean_f1": metrics["mean_f1"],
        "pred_unknown_rate": metrics["pred_unknown_rate"],
        "confusion_gt5_pred6": cm.tolist(),
    }


def evaluate_scene(
    scene_id: str,
    scannet_root: Path,
    output_root: Path,
    label_dir_name: str,
    frame_stride: int,
    force_2d: bool,
    max_frames: int | None,
) -> dict[str, Any]:
    scene_start = time.time()

    scene_dir = scannet_root / scene_id
    label_dir = scene_dir / label_dir_name

    if not label_dir.exists():
        raise FileNotFoundError(f"Missing prepared label directory: {label_dir}")

    pred_dir = output_root / "pred_masks" / scene_id
    pred_dir.mkdir(parents=True, exist_ok=True)

    frame_indices = list_frames(scene_id, stride=frame_stride)

    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    cm_scene = np.zeros((NUM_CLASSES_5, NUM_CLASSES_5 + 1), dtype=np.int64)
    frame_rows = []
    n_label_frames = 0

    for count, frame_idx in enumerate(frame_indices):
        result = evaluate_frame(
            scene_id=scene_id,
            frame_idx=frame_idx,
            label_dir=label_dir,
            pred_dir=pred_dir,
            force_2d=force_2d,
        )

        if result is None:
            continue

        n_label_frames += 1
        frame_rows.append(result)
        cm_scene += np.asarray(result["confusion_gt5_pred6"], dtype=np.int64)

        if count % 50 == 0:
            print(
                f"[2D] {scene_id} frame {count + 1}/{len(frame_indices)} "
                f"idx={frame_idx}"
            )

    metrics = metrics_from_cm(cm_scene)

    result = {
        "scene": scene_id,
        "status": "ok",
        "label_dir": str(label_dir),
        "pred_dir": str(pred_dir),
        "frame_stride": int(frame_stride),
        "n_candidate_frames": int(len(frame_indices)),
        "n_label_frames": int(n_label_frames),
        "metrics": metrics,
        "frame_rows": frame_rows,
        "runtime_sec": float(time.time() - scene_start),
    }

    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("")
        return

    fieldnames = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if key == "confusion_gt5_pred6":
                continue
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            clean = {k: v for k, v in row.items() if k in fieldnames}
            writer.writerow(clean)


def flatten_scene_row(scene_result: dict[str, Any]) -> dict[str, Any]:
    metrics = scene_result["metrics"]
    row = {
        "scene": scene_result["scene"],
        "status": scene_result["status"],
        "frame_stride": scene_result["frame_stride"],
        "n_candidate_frames": scene_result["n_candidate_frames"],
        "n_label_frames": scene_result["n_label_frames"],
        "valid_pixels": metrics["valid_pixels"],
        "overall_accuracy": metrics["overall_accuracy"],
        "mean_iou": metrics["mean_iou"],
        "mean_precision": metrics["mean_precision"],
        "mean_recall": metrics["mean_recall"],
        "mean_f1": metrics["mean_f1"],
        "pred_unknown_rate": metrics["pred_unknown_rate"],
        "runtime_sec": scene_result["runtime_sec"],
    }

    for class_name, class_metrics in metrics["per_class"].items():
        row[f"iou_{class_name}"] = class_metrics["iou"]
        row[f"precision_{class_name}"] = class_metrics["precision"]
        row[f"recall_{class_name}"] = class_metrics["recall"]
        row[f"f1_{class_name}"] = class_metrics["f1"]
        row[f"gt_pixels_{class_name}"] = class_metrics["gt_pixels"]

    return row


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate SegFormer 2D predictions on prepared OCC3D 5-class masks."
    )

    parser.add_argument(
        "--scene-list",
        type=Path,
        default=Path("splits/val_8.txt"),
        help="Scene list file. Default: splits/val_8.txt",
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=Path("scannet/scans"),
        help="ScanNet scans root. Default: scannet/scans",
    )
    parser.add_argument(
        "--label-dir-name",
        type=str,
        default="label-scannet6",
        help="Prepared label directory name inside each scene.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/segformer_2d_eval"),
        help="Output directory for predictions and metrics.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name. Default is sanitized SEGFORMER_MODEL.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="Evaluate every Nth frame. Use 1 for all labeled frames.",
    )
    parser.add_argument(
        "--force-2d",
        action="store_true",
        help="Re-run SegFormer even when cached prediction masks exist.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional debug limit per scene.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop on first failed scene.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)

    run_name = args.run_name or sanitize_name(config.SEGFORMER_MODEL)
    output_root = args.output_root / run_name
    output_root.mkdir(parents=True, exist_ok=True)

    scenes = read_scene_list(args.scene_list)

    print("============================================================")
    print("SegFormer 2D evaluation")
    print("============================================================")
    print(f"Model          : {config.SEGFORMER_MODEL}")
    print(f"Run name       : {run_name}")
    print(f"Scene list     : {args.scene_list}")
    print(f"Scenes         : {len(scenes)}")
    print(f"ScanNet root   : {config.SCANNET_ROOT}")
    print(f"Label dir      : {args.label_dir_name}")
    print(f"Output root    : {output_root}")
    print(f"Frame stride   : {args.frame_stride}")
    print(f"Max frames     : {args.max_frames}")

    scene_results = []
    scene_csv_rows = []
    frame_csv_rows = []
    failed = []

    cm_global = np.zeros((NUM_CLASSES_5, NUM_CLASSES_5 + 1), dtype=np.int64)

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")

        try:
            result = evaluate_scene(
                scene_id=scene_id,
                scannet_root=config.SCANNET_ROOT,
                output_root=output_root,
                label_dir_name=args.label_dir_name,
                frame_stride=args.frame_stride,
                force_2d=args.force_2d,
                max_frames=args.max_frames,
            )

            scene_results.append(result)
            scene_csv_rows.append(flatten_scene_row(result))
            frame_csv_rows.extend(result["frame_rows"])

            cm_global += np.asarray(
                result["metrics"]["confusion_gt5_pred6"],
                dtype=np.int64,
            )

            m = result["metrics"]
            print(f"[scene] oAcc={m['overall_accuracy']:.4f}")
            print(f"[scene] mIoU={m['mean_iou']:.4f}")
            print(f"[scene] mF1 ={m['mean_f1']:.4f}")
            print(f"[scene] pred_unknown_rate={m['pred_unknown_rate']:.4f}")

        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            scene_results.append(
                {
                    "scene": scene_id,
                    "status": "exception",
                    "error": str(exc),
                }
            )

            if args.stop_on_error:
                raise

    global_metrics = metrics_from_cm(cm_global)

    summary = {
        "config": {
            "model": config.SEGFORMER_MODEL,
            "run_name": run_name,
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "scannet_root": str(config.SCANNET_ROOT),
            "label_dir_name": args.label_dir_name,
            "frame_stride": args.frame_stride,
            "max_frames": args.max_frames,
        },
        "failed_scenes": failed,
        "global_metrics": global_metrics,
        "scene_results": scene_results,
    }

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    write_csv(output_root / "scene_metrics.csv", scene_csv_rows)
    write_csv(output_root / "frame_metrics.csv", frame_csv_rows)

    print("\n============================================================")
    print("SegFormer 2D evaluation complete")
    print("============================================================")
    print(f"Saved summary      : {summary_path}")
    print(f"Saved scene metrics: {output_root / 'scene_metrics.csv'}")
    print(f"Saved frame metrics: {output_root / 'frame_metrics.csv'}")
    print()
    print("Global metrics:")
    print(f"  overall accuracy : {global_metrics['overall_accuracy']:.4f}")
    print(f"  mean IoU         : {global_metrics['mean_iou']:.4f}")
    print(f"  mean F1          : {global_metrics['mean_f1']:.4f}")
    print(f"  pred unknown rate: {global_metrics['pred_unknown_rate']:.4f}")

    if failed:
        print("\nFailed scenes:")
        for scene_id in failed:
            print(f"  - {scene_id}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
