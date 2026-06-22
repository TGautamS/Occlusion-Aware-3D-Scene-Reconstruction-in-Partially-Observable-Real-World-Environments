#!/usr/bin/env python3
"""Audit reconstructed Pointcept train/validation exports before fine-tuning.

Checks:
- train/val scene overlap
- required Pointcept .pth keys
- consistent first dimensions
- finite coordinates, colors, and normals
- normal lengths and orientation summary
- valid ScanNet20 supervision fraction
- aggregate class histogram
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

CLASS_NAMES = [
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "shower curtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
]

REQUIRED_KEYS = {
    "coord",
    "color",
    "normal",
    "semantic_gt20",
    "instance_gt",
    "scene_id",
}


def to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def audit_split(root: Path, split: str) -> dict[str, Any]:
    split_dir = root / split
    files = sorted(split_dir.glob("*.pth"))
    if not files:
        raise FileNotFoundError(f"No .pth files found in {split_dir}")

    aggregate_hist = np.zeros(20, dtype=np.int64)
    total_points = 0
    total_valid = 0
    weighted_normal_sum = np.zeros(3, dtype=np.float64)
    weighted_color_sum = np.zeros(3, dtype=np.float64)
    scenes: list[dict[str, Any]] = []

    for path in files:
        data = torch.load(path, map_location="cpu")
        missing = sorted(REQUIRED_KEYS.difference(data.keys()))
        if missing:
            raise KeyError(f"{path}: missing keys {missing}")

        coord = to_numpy(data["coord"]).astype(np.float32)
        color = to_numpy(data["color"]).astype(np.float32)
        normal = to_numpy(data["normal"]).astype(np.float32)
        segment = to_numpy(data["semantic_gt20"]).reshape(-1).astype(np.int64)
        instance = to_numpy(data["instance_gt"]).reshape(-1)
        scene_id = str(data["scene_id"])

        n = len(coord)
        shapes = {
            "coord": coord.shape,
            "color": color.shape,
            "normal": normal.shape,
            "semantic_gt20": segment.shape,
            "instance_gt": instance.shape,
        }
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError(f"{path}: coord must have shape (N, 3), got {coord.shape}")
        if color.shape != (n, 3):
            raise ValueError(f"{path}: color must have shape {(n, 3)}, got {color.shape}")
        if normal.shape != (n, 3):
            raise ValueError(f"{path}: normal must have shape {(n, 3)}, got {normal.shape}")
        if segment.shape != (n,):
            raise ValueError(f"{path}: semantic_gt20 must have shape {(n,)}, got {segment.shape}")
        if instance.shape != (n,):
            raise ValueError(f"{path}: instance_gt must have shape {(n,)}, got {instance.shape}")

        for name, array in (("coord", coord), ("color", color), ("normal", normal)):
            if not np.isfinite(array).all():
                raise ValueError(f"{path}: {name} contains NaN or Inf")

        invalid_labels = segment[(segment < -1) | (segment > 19)]
        if invalid_labels.size:
            raise ValueError(
                f"{path}: semantic_gt20 contains invalid values: "
                f"{np.unique(invalid_labels).tolist()}"
            )

        valid = segment >= 0
        hist = np.bincount(segment[valid], minlength=20) if valid.any() else np.zeros(20, dtype=np.int64)
        normal_length = np.linalg.norm(normal, axis=1)

        aggregate_hist += hist
        total_points += n
        total_valid += int(valid.sum())
        weighted_normal_sum += normal.astype(np.float64).sum(axis=0)
        weighted_color_sum += color.astype(np.float64).sum(axis=0)

        scenes.append(
            {
                "scene": scene_id,
                "file": str(path),
                "n_points": n,
                "valid_labels": int(valid.sum()),
                "valid_label_percent": float(100.0 * valid.mean()),
                "normal_mean": normal.mean(axis=0).tolist(),
                "normal_length_mean": float(normal_length.mean()),
                "normal_length_min": float(normal_length.min()),
                "normal_length_max": float(normal_length.max()),
                "color_mean": color.mean(axis=0).tolist(),
                "class_histogram": {
                    name: int(hist[i]) for i, name in enumerate(CLASS_NAMES)
                },
                "shapes": {key: list(value) for key, value in shapes.items()},
            }
        )

    summary = {
        "split": split,
        "root": str(split_dir),
        "n_scenes": len(files),
        "scene_ids": [item["scene"] for item in scenes],
        "total_points": int(total_points),
        "valid_labels": int(total_valid),
        "valid_label_percent": float(100.0 * total_valid / max(total_points, 1)),
        "normal_mean": (weighted_normal_sum / max(total_points, 1)).tolist(),
        "color_mean": (weighted_color_sum / max(total_points, 1)).tolist(),
        "class_histogram": {
            name: int(aggregate_hist[i]) for i, name in enumerate(CLASS_NAMES)
        },
        "present_classes": [
            name for i, name in enumerate(CLASS_NAMES) if aggregate_hist[i] > 0
        ],
        "scenes": scenes,
    }
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(f"{summary['split'].upper()} SPLIT")
    print("=" * 88)
    print(f"Scenes:               {summary['n_scenes']}")
    print(f"Total points:         {summary['total_points']:,}")
    print(f"Valid labels:         {summary['valid_labels']:,}")
    print(f"Valid label percent:  {summary['valid_label_percent']:.2f}%")
    print(f"Mean normal:          {np.round(summary['normal_mean'], 4).tolist()}")
    print(f"Mean color:           {np.round(summary['color_mean'], 2).tolist()}")
    print(f"Classes present:      {len(summary['present_classes'])}/20")
    print("\nAggregate class histogram:")
    for name, count in summary["class_histogram"].items():
        print(f"  {name:<18} {count:>12,}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("outputs/pointcept_ptv3_recon_ft"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/pointcept_ptv3_recon_ft/audit.json"),
    )
    args = parser.parse_args()

    root = args.data_root.resolve()
    train = audit_split(root, "train")
    val = audit_split(root, "val")

    train_ids = set(train["scene_ids"])
    val_ids = set(val["scene_ids"])
    overlap = sorted(train_ids.intersection(val_ids))
    if overlap:
        raise RuntimeError(f"Train/validation overlap detected: {overlap}")

    print_summary(train)
    print_summary(val)

    warnings: list[str] = []
    if train["valid_label_percent"] < 70:
        warnings.append("Training valid-label coverage is below 70%.")
    if val["valid_label_percent"] < 70:
        warnings.append("Validation valid-label coverage is below 70%.")
    if train["normal_mean"][2] <= 0:
        warnings.append(
            "Training mean normal z is non-positive. Verify that --flip-normals was used."
        )
    if val["normal_mean"][2] <= 0:
        warnings.append(
            "Validation mean normal z is non-positive. Verify that --flip-normals was used."
        )

    result = {
        "data_root": str(root),
        "train": train,
        "val": val,
        "train_val_overlap": overlap,
        "warnings": warnings,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 88)
    print("AUDIT RESULT")
    print("=" * 88)
    print("Train/validation overlap: none")
    if warnings:
        for warning in warnings:
            print(f"WARNING: {warning}")
    else:
        print("No critical warnings detected.")
    print(f"JSON report: {args.output_json}")


if __name__ == "__main__":
    main()
