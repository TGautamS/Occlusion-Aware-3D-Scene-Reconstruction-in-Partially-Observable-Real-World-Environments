#!/usr/bin/env python3
"""Evaluate a fixed probability ensemble of two five-class fusion heads.

The script is additive and intended for validation-only model selection. Each head
keeps its own feature standardization statistics. Their softmax probabilities are
combined with a fixed weight, then evaluated against cached five-class labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ptv3_5class.common import (
    CLASS_NAMES_5,
    confusion_matrix_5,
    metrics_from_confusion,
    read_split,
    write_json,
)
from ptv3_5class.evaluate_five_class_head import load_checkpoint


@torch.no_grad()
def predict_ensemble(
    model_a,
    mean_a,
    std_a,
    model_b,
    mean_b,
    std_b,
    features,
    device,
    weight_a,
    chunk_size,
):
    predictions = []

    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        batch = np.asarray(features[start:end], dtype=np.float32)

        batch_a = (batch - mean_a) / std_a
        batch_b = (batch - mean_b) / std_b

        tensor_a = torch.from_numpy(batch_a).to(device, non_blocking=True)
        tensor_b = torch.from_numpy(batch_b).to(device, non_blocking=True)

        probability_a = torch.softmax(model_a(tensor_a).float(), dim=1)
        probability_b = torch.softmax(model_b(tensor_b).float(), dim=1)
        probability = weight_a * probability_a + (1.0 - weight_a) * probability_b

        predictions.append(probability.argmax(dim=1).cpu().numpy().astype(np.uint8))

    return np.concatenate(predictions) if predictions else np.zeros(0, np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cache-split", type=str, required=True)
    parser.add_argument("--scene-split", type=Path, required=True)
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=200000)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.weight_a <= 1.0:
        raise ValueError("--weight-a must be in [0, 1]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, mean_a, std_a, checkpoint_a = load_checkpoint(
        args.checkpoint_a.resolve(), device
    )
    model_b, mean_b, std_b, checkpoint_b = load_checkpoint(
        args.checkpoint_b.resolve(), device
    )

    scenes = read_split(args.scene_split)
    global_confusion = np.zeros((5, 5), dtype=np.int64)
    scene_results = {}

    print("Fixed two-head probability ensemble")
    print(f"Device:        {device}")
    print(f"Checkpoint A:  {args.checkpoint_a.resolve()}")
    print(f"Checkpoint B:  {args.checkpoint_b.resolve()}")
    print(f"Weight A:      {args.weight_a:.3f}")
    print(f"Weight B:      {1.0 - args.weight_a:.3f}")
    print(f"Scenes:        {len(scenes)}")

    for scene in scenes:
        cache_path = args.cache_root / args.cache_split / f"{scene}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(cache_path)

        data = np.load(cache_path)
        features = data["features"]
        labels = data["labels5"].astype(np.int64)

        prediction = predict_ensemble(
            model_a,
            mean_a,
            std_a,
            model_b,
            mean_b,
            std_b,
            features,
            device,
            args.weight_a,
            args.chunk_size,
        )

        confusion = confusion_matrix_5(prediction, labels)
        metrics = metrics_from_confusion(confusion)
        global_confusion += confusion
        scene_results[scene] = metrics

        print(
            f"{scene}: oAcc={metrics['overall_accuracy']:.4f}, "
            f"mIoU={metrics['mean_iou']:.4f}"
        )

    global_metrics = metrics_from_confusion(global_confusion)
    cm = np.asarray(global_metrics["confusion"], dtype=np.int64)
    tp = np.diag(cm)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)

    print("\nGLOBAL RESULTS")
    print(
        f"oAcc={global_metrics['overall_accuracy']:.4f}, "
        f"mIoU={global_metrics['mean_iou']:.4f}, "
        f"mAcc={global_metrics['mean_class_accuracy']:.4f}"
    )

    print("\nPER-CLASS RESULTS")
    for index, class_name in enumerate(CLASS_NAMES_5):
        print(
            f"{class_name:<12} "
            f"IoU={global_metrics['per_class_iou'][class_name]:.4f} "
            f"precision={precision[index]:.4f} "
            f"recall={recall[index]:.4f}"
        )

    payload = {
        "method": "fixed_probability_ensemble",
        "checkpoint_a": str(args.checkpoint_a.resolve()),
        "checkpoint_b": str(args.checkpoint_b.resolve()),
        "checkpoint_a_epoch": int(checkpoint_a.get("epoch", -1)),
        "checkpoint_b_epoch": int(checkpoint_b.get("epoch", -1)),
        "weight_a": float(args.weight_a),
        "weight_b": float(1.0 - args.weight_a),
        "cache_split": args.cache_split,
        "scene_split": str(args.scene_split),
        "global": global_metrics,
        "precision": {
            name: float(precision[index]) for index, name in enumerate(CLASS_NAMES_5)
        },
        "recall": {
            name: float(recall[index]) for index, name in enumerate(CLASS_NAMES_5)
        },
        "scenes": scene_results,
    }
    write_json(args.output_json, payload)
    print(f"\nSaved: {args.output_json}")


if __name__ == "__main__":
    main()
