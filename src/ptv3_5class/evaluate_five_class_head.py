#!/usr/bin/env python3
"""Evaluate the optional additive five-class PTv3 fusion head.

Aligned defaults use the cleaned OCC3D setup and write results separately from
the main geometry + SegFormer pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from eval.semantic_metrics import eval_semantic_vs_gt
from ptv3_5class.common import (
    CLASS_NAMES_5,
    colorize5,
    confusion_matrix_5,
    metrics_from_confusion,
    read_split,
    write_json,
)
from ptv3_5class.train_five_class_head import FiveClassFusionHead, predict_chunks


MESH_FILES = {
    "baseline_sparse_only": ("geometry", "baseline_sparse_only.ply"),
    "single_poisson_trimmed": ("mesh", "single_poisson_mesh_trimmed.ply"),
    "single_poisson": ("mesh", "single_poisson_mesh.ply"),
    "semantic_mesh_trimmed": ("mesh", "semantic_mesh_trimmed.ply"),
    "semantic_mesh": ("mesh", "semantic_mesh.ply"),
}


def load_checkpoint(path: Path, device):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    model_config = checkpoint["model_config"]
    model = FiveClassFusionHead(
        int(checkpoint["feature_dim"]),
        hidden1=int(model_config["hidden1"]),
        hidden2=int(model_config["hidden2"]),
        dropout=float(model_config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    return model, mean, std, checkpoint


def source_mesh_path(output_root: Path, scene: str, mesh_source: str) -> Path:
    subdir, filename = MESH_FILES[mesh_source]
    path = output_root / scene / subdir / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def save_colored_mesh(source_path: Path, labels: np.ndarray, output_path: Path) -> None:
    mesh = o3d.io.read_triangle_mesh(str(source_path))
    if mesh is None or len(mesh.vertices) == 0:
        raise RuntimeError(f"Could not read source mesh: {source_path}")
    if len(mesh.vertices) != len(labels):
        raise ValueError(
            f"Mesh/prediction mismatch for {source_path}: "
            f"{len(mesh.vertices)} vertices versus {len(labels)} predictions"
        )
    mesh.vertex_colors = o3d.utility.Vector3dVector(colorize5(labels).astype(np.float64) / 255.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)


def mean_scene_metrics(scene_results: dict, key: str) -> dict:
    values_oacc = [item[key]["overall_accuracy"] for item in scene_results.values()]
    values_miou = [item[key]["mean_iou"] for item in scene_results.values()]
    return {
        "overall_accuracy": float(np.mean(values_oacc)) if values_oacc else None,
        "mean_iou": float(np.mean(values_miou)) if values_miou else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate optional PTv3 five-class fusion head.")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/ptv3_5class/head_occ3d50/model_best.pth"))
    parser.add_argument("--cache-root", type=Path, default=Path("outputs/ptv3_5class/cache_occ3d50"))
    parser.add_argument("--cache-split", type=str, default="test")
    parser.add_argument("--scene-split", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--input-root", type=Path, default=Path("outputs/pointcept_ptv3_occ3d50"))
    parser.add_argument("--input-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--project-output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--mesh-source", choices=sorted(MESH_FILES), default="single_poisson_trimmed")
    parser.add_argument("--result-root", type=Path, default=Path("results/ptv3_5class/head_test_occ3d50"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--chunk-size", type=int, default=200000)
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config.SCANNET_ROOT = args.scannet_root.resolve()
    cache_root = args.cache_root.resolve()
    input_root = args.input_root.resolve()
    project_output_root = args.project_output_root.resolve()
    result_root = args.result_root.resolve()
    result_root.mkdir(parents=True, exist_ok=True)
    scenes = read_split(args.scene_split)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    model, mean, std, checkpoint = load_checkpoint(args.checkpoint.resolve(), device)

    print("Five-class frozen-PTv3 head evaluation")
    print(f"Checkpoint:       {args.checkpoint.resolve()}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"Scenes:           {len(scenes)}")
    print(f"Mesh source:      {args.mesh_source}")
    print(f"Device:           {device}")
    print(f"Result root:      {result_root}")

    global_head = np.zeros((5, 5), dtype=np.int64)
    global_teacher = np.zeros((5, 5), dtype=np.int64)
    scene_results = {}
    started_all = time.time()

    for scene_index, scene in enumerate(scenes, 1):
        started = time.time()
        cache_path = cache_root / args.cache_split / f"{scene}.npz"
        sidecar_dir = input_root / args.input_split / scene
        coord_path = sidecar_dir / "coord.npy"
        source_mesh = source_mesh_path(project_output_root, scene, args.mesh_source)
        for required in (cache_path, coord_path, source_mesh):
            if not required.exists():
                raise FileNotFoundError(f"{scene}: missing {required}")

        data = np.load(cache_path)
        features = data["features"]
        labels = data["labels5"].astype(np.int64)
        teacher = data["teacher5"].argmax(axis=1).astype(np.uint8)
        coord = np.asarray(np.load(coord_path, mmap_mode="r"), dtype=np.float32)
        if not (len(features) == len(labels) == len(teacher) == len(coord)):
            raise ValueError(f"{scene}: cache/coordinate count mismatch")

        prediction = predict_chunks(model, features, mean, std, device, args.chunk_size, amp)
        head_confusion = confusion_matrix_5(prediction, labels)
        teacher_confusion = confusion_matrix_5(teacher, labels)
        head_metrics = metrics_from_confusion(head_confusion)
        teacher_metrics = metrics_from_confusion(teacher_confusion)
        global_head += head_confusion
        global_teacher += teacher_confusion

        scene_dir = result_root / scene
        scene_dir.mkdir(parents=True, exist_ok=True)
        np.save(scene_dir / "predicted_labels5.npy", prediction)
        np.save(scene_dir / "teacher_labels5.npy", teacher)
        save_colored_mesh(source_mesh, prediction, scene_dir / "ptv3_five_class_mesh.ply")
        save_colored_mesh(source_mesh, teacher, scene_dir / "ptv3_teacher_collapsed_mesh.ply")

        gt_path = config.SCANNET_ROOT / scene / f"{scene}_vh_clean_2.labels.ply"
        legacy_six = eval_semantic_vs_gt(coord, prediction, gt_path)

        result = {
            "scene": scene,
            "mesh_source": args.mesh_source,
            "n_vertices": int(len(prediction)),
            "five_class_head": head_metrics,
            "five_class_teacher": teacher_metrics,
            "legacy_six_class_head": legacy_six,
            "outputs": {
                "labels": str(scene_dir / "predicted_labels5.npy"),
                "mesh": str(scene_dir / "ptv3_five_class_mesh.ply"),
                "teacher_labels": str(scene_dir / "teacher_labels5.npy"),
                "teacher_mesh": str(scene_dir / "ptv3_teacher_collapsed_mesh.ply"),
            },
            "elapsed_seconds": float(time.time() - started),
        }
        write_json(scene_dir / "metrics.json", result)
        scene_results[scene] = result
        print(
            f"[{scene_index}/{len(scenes)}] {scene}: head oAcc="
            f"{head_metrics['overall_accuracy']:.4f}, mIoU={head_metrics['mean_iou']:.4f}; "
            f"teacher oAcc={teacher_metrics['overall_accuracy']:.4f}, "
            f"mIoU={teacher_metrics['mean_iou']:.4f}"
        )

    head_global_metrics = metrics_from_confusion(global_head)
    teacher_global_metrics = metrics_from_confusion(global_teacher)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "scene_split": str(args.scene_split.resolve()),
        "n_scenes": len(scene_results),
        "mesh_source": args.mesh_source,
        "class_names": CLASS_NAMES_5,
        "five_class_head_global": head_global_metrics,
        "five_class_teacher_global": teacher_global_metrics,
        "five_class_head_mean_scene": mean_scene_metrics(scene_results, "five_class_head"),
        "five_class_teacher_mean_scene": mean_scene_metrics(scene_results, "five_class_teacher"),
        "semantic_accuracy_target": 0.90,
        "target_met": bool(head_global_metrics["overall_accuracy"] > 0.90),
        "scenes": scene_results,
        "elapsed_minutes": float((time.time() - started_all) / 60.0),
        "project_root": str(project_root),
    }
    summary_path = result_root / "summary.json"
    write_json(summary_path, summary)

    print("\nFIVE-CLASS GLOBAL RESULTS")
    print(
        f"Teacher collapsed: oAcc={teacher_global_metrics['overall_accuracy']:.4f}, "
        f"mIoU={teacher_global_metrics['mean_iou']:.4f}"
    )
    print(
        f"New five-class head: oAcc={head_global_metrics['overall_accuracy']:.4f}, "
        f"mIoU={head_global_metrics['mean_iou']:.4f}"
    )
    print(f"Semantic target >0.90 met: {summary['target_met']}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
