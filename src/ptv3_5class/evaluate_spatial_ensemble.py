#!/usr/bin/env python3
"""Evaluate a fixed two-head ensemble with one-pass mesh smoothing.

This script is additive. It combines two frozen five-class heads using a fixed
probability average and applies confidence-adaptive smoothing over mesh adjacency.
No ground-truth labels are used to generate predictions; labels are read only for
post-hoc evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from ptv3_5class.common import (
    CLASS_NAMES_5,
    colorize5,
    confusion_matrix_5,
    metrics_from_confusion,
    read_split,
    write_json,
)
from ptv3_5class.evaluate_five_class_head import load_checkpoint


@torch.no_grad()
def ensemble_probabilities(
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
    outputs = []
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        batch = np.asarray(features[start:end], dtype=np.float32)

        tensor_a = torch.from_numpy((batch - mean_a) / std_a).to(
            device, non_blocking=True
        )
        tensor_b = torch.from_numpy((batch - mean_b) / std_b).to(
            device, non_blocking=True
        )

        probability_a = torch.softmax(model_a(tensor_a).float(), dim=1)
        probability_b = torch.softmax(model_b(tensor_b).float(), dim=1)
        probability = weight_a * probability_a + (1.0 - weight_a) * probability_b
        outputs.append(probability.cpu().numpy().astype(np.float32))

    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 5), np.float32)


def spatial_refine(probability, triangles, strength, triangle_chunk):
    n_vertices = len(probability)
    neighbour_sum = np.zeros((n_vertices, len(CLASS_NAMES_5)), dtype=np.float32)
    degree = np.zeros(n_vertices, dtype=np.int32)

    for start in range(0, len(triangles), triangle_chunk):
        tri = triangles[start : start + triangle_chunk]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        for destination, source in (
            (a, b), (a, c),
            (b, a), (b, c),
            (c, a), (c, b),
        ):
            np.add.at(neighbour_sum, destination, probability[source])
            np.add.at(degree, destination, 1)

    neighbour_probability = probability.copy()
    valid = degree > 0
    neighbour_probability[valid] = neighbour_sum[valid] / degree[valid, None]

    confidence = probability.max(axis=1)
    smoothing = (strength * (1.0 - confidence)).astype(np.float32)
    refined = (
        (1.0 - smoothing[:, None]) * probability
        + smoothing[:, None] * neighbour_probability
    )
    refined /= np.maximum(refined.sum(axis=1, keepdims=True), 1e-8)
    return refined


def save_colored_mesh(mesh, labels, path):
    colored = o3d.geometry.TriangleMesh(mesh)
    colored.vertex_colors = o3d.utility.Vector3dVector(
        colorize5(labels).astype(np.float64) / 255.0
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), colored)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", type=Path, required=True)
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--spatial-strength", type=float, default=0.35)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cache-split", type=str, required=True)
    parser.add_argument("--scene-split", type=Path, required=True)
    parser.add_argument("--project-output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=200000)
    parser.add_argument("--triangle-chunk", type=int, default=200000)
    args = parser.parse_args()

    if not 0.0 <= args.weight_a <= 1.0:
        raise ValueError("--weight-a must be in [0, 1]")
    if not 0.0 <= args.spatial_strength <= 1.0:
        raise ValueError("--spatial-strength must be in [0, 1]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, mean_a, std_a, checkpoint_a = load_checkpoint(
        args.checkpoint_a.resolve(), device
    )
    model_b, mean_b, std_b, checkpoint_b = load_checkpoint(
        args.checkpoint_b.resolve(), device
    )

    scenes = read_split(args.scene_split)
    result_root = args.result_root.resolve()
    result_root.mkdir(parents=True, exist_ok=True)

    raw_global = np.zeros((5, 5), dtype=np.int64)
    spatial_global = np.zeros((5, 5), dtype=np.int64)
    scene_results = {}

    print("Fixed two-head spatial ensemble evaluation")
    print(f"Device:            {device}")
    print(f"Checkpoint A:      {args.checkpoint_a.resolve()}")
    print(f"Checkpoint B:      {args.checkpoint_b.resolve()}")
    print(f"Weight A/B:        {args.weight_a:.3f}/{1.0-args.weight_a:.3f}")
    print(f"Spatial strength:  {args.spatial_strength:.3f}")
    print(f"Scenes:            {len(scenes)}")

    for scene in scenes:
        cache_path = args.cache_root / args.cache_split / f"{scene}.npz"
        mesh_path = (
            args.project_output_root / scene / "mesh" / "baseline_sparse_only.ply"
        )
        if not cache_path.exists():
            raise FileNotFoundError(cache_path)
        if not mesh_path.exists():
            raise FileNotFoundError(mesh_path)

        data = np.load(cache_path)
        features = data["features"]
        labels = data["labels5"].astype(np.int64)

        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        triangles = np.asarray(mesh.triangles, dtype=np.int64)
        if len(mesh.vertices) != len(features):
            raise ValueError(
                f"{scene}: mesh vertices={len(mesh.vertices)}, features={len(features)}"
            )

        raw_probability = ensemble_probabilities(
            model_a, mean_a, std_a,
            model_b, mean_b, std_b,
            features, device, args.weight_a, args.chunk_size,
        )
        spatial_probability = spatial_refine(
            raw_probability,
            triangles,
            args.spatial_strength,
            args.triangle_chunk,
        )

        raw_prediction = raw_probability.argmax(axis=1).astype(np.uint8)
        spatial_prediction = spatial_probability.argmax(axis=1).astype(np.uint8)

        raw_confusion = confusion_matrix_5(raw_prediction, labels)
        spatial_confusion = confusion_matrix_5(spatial_prediction, labels)
        raw_metrics = metrics_from_confusion(raw_confusion)
        spatial_metrics = metrics_from_confusion(spatial_confusion)

        raw_global += raw_confusion
        spatial_global += spatial_confusion
        scene_results[scene] = {
            "raw_ensemble": raw_metrics,
            "spatial_ensemble": spatial_metrics,
        }

        scene_dir = result_root / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        np.save(scene_dir / "raw_ensemble_labels5.npy", raw_prediction)
        np.save(scene_dir / "spatial_ensemble_labels5.npy", spatial_prediction)
        save_colored_mesh(mesh, spatial_prediction, scene_dir / "spatial_ensemble_mesh.ply")

        print(
            f"{scene}: raw oAcc={raw_metrics['overall_accuracy']:.4f}, "
            f"spatial={spatial_metrics['overall_accuracy']:.4f}, "
            f"raw mIoU={raw_metrics['mean_iou']:.4f}, "
            f"spatial={spatial_metrics['mean_iou']:.4f}"
        )

    raw = metrics_from_confusion(raw_global)
    spatial = metrics_from_confusion(spatial_global)

    print("\nGLOBAL COMPARISON")
    print(
        f"Raw ensemble:     oAcc={raw['overall_accuracy']:.4f}, "
        f"mIoU={raw['mean_iou']:.4f}, mAcc={raw['mean_class_accuracy']:.4f}"
    )
    print(
        f"Spatial ensemble: oAcc={spatial['overall_accuracy']:.4f}, "
        f"mIoU={spatial['mean_iou']:.4f}, mAcc={spatial['mean_class_accuracy']:.4f}"
    )

    print("\nPER-CLASS SPATIAL IoU")
    for class_name in CLASS_NAMES_5:
        print(f"{class_name:<12}{spatial['per_class_iou'][class_name]:.4f}")

    summary = {
        "method": "fixed_50_50_two_head_probability_ensemble_with_one_pass_confidence_adaptive_mesh_smoothing",
        "checkpoint_a": str(args.checkpoint_a.resolve()),
        "checkpoint_b": str(args.checkpoint_b.resolve()),
        "checkpoint_a_epoch": int(checkpoint_a.get("epoch", -1)),
        "checkpoint_b_epoch": int(checkpoint_b.get("epoch", -1)),
        "weight_a": float(args.weight_a),
        "weight_b": float(1.0 - args.weight_a),
        "spatial_strength": float(args.spatial_strength),
        "cache_split": args.cache_split,
        "scene_split": str(args.scene_split),
        "raw_global": raw,
        "spatial_global": spatial,
        "scenes": scene_results,
        "benchmark_080_met": bool(spatial["overall_accuracy"] >= 0.80),
        "target_090_met": bool(spatial["overall_accuracy"] >= 0.90),
    }
    write_json(result_root / "summary.json", summary)
    print(f"\nSummary -> {result_root / 'summary.json'}")


if __name__ == "__main__":
    main()
