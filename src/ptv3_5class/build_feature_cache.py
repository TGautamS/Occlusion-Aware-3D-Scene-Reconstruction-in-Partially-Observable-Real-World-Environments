#!/usr/bin/env python3
"""Build per-vertex feature caches for the optional five-class PTv3 head.

Aligned defaults use the cleaned OCC3D setup:

    geometry output: outputs/geometry_sparse_stride10
    Pointcept export: outputs/pointcept_ptv3_occ3d50
    PTv3 probabilities: outputs/ptv3_5class/probabilities_occ3d50
    feature cache: outputs/ptv3_5class/cache_occ3d50

This script does not overwrite SegFormer or main geometry/navigation outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ptv3_5class.common import (
    CLASS_NAMES_5,
    FEATURE_NAMES,
    build_feature_matrix,
    collapse_scannet20_probabilities,
    confusion_matrix_5,
    metrics_from_confusion,
    project5_targets,
    read_split,
    write_json,
)


def load_sidecar(input_root: Path, input_split: str, scene: str):
    scene_dir = input_root / input_split / scene
    required = {
        "coord": scene_dir / "coord.npy",
        "color": scene_dir / "color.npy",
        "normal": scene_dir / "normal.npy",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing sidecar files: {missing}")
    return {key: np.load(path, mmap_mode="r") for key, path in required.items()}, scene_dir


def class_histogram(labels: np.ndarray):
    return {name: int((labels == index).sum()) for index, name in enumerate(CLASS_NAMES_5)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build optional PTv3 five-class feature caches.")
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--scene-split", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--input-root", type=Path, default=Path("outputs/pointcept_ptv3_occ3d50"))
    parser.add_argument("--input-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--probability-root", type=Path, default=Path("outputs/ptv3_5class/probabilities_occ3d50"))
    parser.add_argument("--probability-split", type=str, default="test")
    parser.add_argument("--cache-root", type=Path, default=Path("outputs/ptv3_5class/cache_occ3d50"))
    parser.add_argument("--cache-split", type=str, default="test")
    parser.add_argument("--no-geometry-rule", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config.SCANNET_ROOT = args.scannet_root.resolve()
    input_root = args.input_root.resolve()
    probability_root = args.probability_root.resolve()
    cache_root = args.cache_root.resolve()
    cache_dir = cache_root / args.cache_split
    cache_dir.mkdir(parents=True, exist_ok=True)

    scenes = read_split(args.scene_split)
    print("Five-class PTv3 feature-cache build")
    print(f"Scenes:             {len(scenes)}")
    print(f"Input:              {input_root / args.input_split}")
    print(f"Probabilities:      {probability_root / args.probability_split}")
    print(f"Cache:              {cache_dir}")
    print(f"Geometry rule:      {not args.no_geometry_rule}")

    summary = {}
    for scene_index, scene in enumerate(scenes, 1):
        started = time.time()
        output_path = cache_dir / f"{scene}.npz"
        metadata_path = cache_dir / f"{scene}_meta.json"
        if output_path.exists() and not args.force:
            print(f"[{scene_index}/{len(scenes)}] {scene}: existing cache; skipped")
            summary[scene] = {"status": "existing", "cache": str(output_path)}
            continue

        sidecar, scene_dir = load_sidecar(input_root, args.input_split, scene)
        coord = np.asarray(sidecar["coord"], dtype=np.float32)
        color = np.asarray(sidecar["color"], dtype=np.float32)
        normal = np.asarray(sidecar["normal"], dtype=np.float32)

        probability_path = probability_root / args.probability_split / f"{scene}_prob20.npy"
        if not probability_path.exists():
            raise FileNotFoundError(f"{scene}: missing {probability_path}")
        prob20 = np.asarray(np.load(probability_path, mmap_mode="r"), dtype=np.float32)

        if not (len(coord) == len(color) == len(normal) == len(prob20)):
            raise ValueError(
                f"{scene}: count mismatch coord={len(coord)}, color={len(color)}, "
                f"normal={len(normal)}, prob={len(prob20)}"
            )

        features, feature_meta = build_feature_matrix(
            coord,
            color,
            normal,
            prob20,
            include_geometry_rule=not args.no_geometry_rule,
        )
        labels5 = project5_targets(scene, coord)
        teacher5 = collapse_scannet20_probabilities(prob20)
        teacher_pred = teacher5.argmax(axis=1).astype(np.uint8)
        teacher_metrics = metrics_from_confusion(confusion_matrix_5(teacher_pred, labels5))

        np.savez_compressed(
            output_path,
            features=features.astype(np.float16),
            labels5=labels5.astype(np.int8),
            teacher5=teacher5.astype(np.float16),
        )

        elapsed = time.time() - started
        metadata = {
            "scene": scene,
            "input_scene_dir": str(scene_dir),
            "probability_file": str(probability_path),
            "cache_file": str(output_path),
            "n_vertices": int(len(coord)),
            "n_valid_five_class": int((labels5 >= 0).sum()),
            "valid_five_class_percent": float(100.0 * (labels5 >= 0).mean()),
            "class_histogram": class_histogram(labels5),
            "teacher_five_class_metrics": teacher_metrics,
            "feature_metadata": feature_meta,
            "elapsed_seconds": float(elapsed),
        }
        write_json(metadata_path, metadata)
        summary[scene] = metadata
        print(
            f"[{scene_index}/{len(scenes)}] {scene}: vertices={len(coord):,}, "
            f"valid={(labels5 >= 0).sum():,}, teacher oAcc="
            f"{teacher_metrics['overall_accuracy']:.4f}, "
            f"mIoU={teacher_metrics['mean_iou']:.4f}, time={elapsed:.1f}s"
        )

    aggregate_confusion = np.zeros((5, 5), dtype=np.int64)
    aggregate_hist = np.zeros(5, dtype=np.int64)
    built = 0
    for scene in scenes:
        cache_path = cache_dir / f"{scene}.npz"
        if not cache_path.exists():
            continue
        data = np.load(cache_path)
        labels = data["labels5"].astype(np.int64)
        teacher = data["teacher5"].argmax(axis=1)
        aggregate_confusion += confusion_matrix_5(teacher, labels)
        for class_index in range(5):
            aggregate_hist[class_index] += int((labels == class_index).sum())
        built += 1

    aggregate = {
        "project_root": str(project_root),
        "cache_split": args.cache_split,
        "n_scenes": built,
        "feature_names": FEATURE_NAMES,
        "feature_dim": len(FEATURE_NAMES),
        "class_histogram": {name: int(aggregate_hist[index]) for index, name in enumerate(CLASS_NAMES_5)},
        "teacher_five_class_global": metrics_from_confusion(aggregate_confusion),
        "scenes": summary,
    }
    summary_path = cache_root / f"{args.cache_split}_summary.json"
    write_json(summary_path, aggregate)
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
