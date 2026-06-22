#!/usr/bin/env python3
"""
Geometry-aware refinement for projected OCC3D 3D semantic labels.

This is a new tuning script and does not modify old label files. It reads an
existing point-label file, applies conservative indoor geometry rules, and writes
a new refined label file.

Typical use:

    python semantics/refine_projected_semantics_3d.py \
      --scene-list splits/val_8.txt \
      --input-labels-name point_labels_weighted.npy \
      --output-labels-name point_labels_weighted_refined.npy

Refinement rules:

    - large low horizontal planes    -> floor
    - large high horizontal planes   -> ceiling
    - mid-height horizontal planes   -> platform
    - large vertical planes          -> wall
    - optional kNN majority smoothing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from eval.semantic_metrics import eval_semantic_vs_gt, eval_semantic_vs_gt_5class
from semantics.class_mapping import (
    CEILING_ID,
    CLASS_NAMES_6,
    FLOOR_ID,
    NUM_CLASSES_6,
    PLATFORM_ID,
    UNKNOWN_ID,
    WALL_ID,
)
from semantics.semantic3d_features import colorize_project_labels


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def scene_root(output_root: Path, scene_id: str) -> Path:
    return output_root / scene_id


def load_geometry_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    candidates = [
        scene_root(output_root, scene_id) / "geometry" / "baseline_sparse_only.ply",
        scene_root(output_root, scene_id) / "geometry" / "fused_cloud.ply",
        scene_root(output_root, scene_id) / "geometry" / "fused.ply",
    ]
    for path in candidates:
        if path.exists():
            cloud = o3d.io.read_point_cloud(str(path))
            if len(cloud.points) > 0:
                return cloud, path
    raise FileNotFoundError(
        f"No geometry cloud found for {scene_id}. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def load_labels(path: Path, n_points: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Input labels not found: {path}")
    labels = np.asarray(np.load(path)).reshape(-1).astype(np.int64)
    if len(labels) != n_points:
        raise ValueError(f"Label count mismatch: labels={len(labels)}, points={n_points}, file={path}")
    labels = labels.copy()
    labels[(labels < 0) | (labels >= NUM_CLASSES_6)] = UNKNOWN_ID
    return labels.astype(np.uint8)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    return {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES_6)}


def classify_plane(
    normal: np.ndarray,
    centroid_z: float,
    floor_z: float,
    ceiling_z: float,
    horizontal_thresh: float,
    vertical_thresh: float,
    floor_margin: float,
    ceiling_margin: float,
    platform_min_height: float,
    platform_max_height: float,
) -> int | None:
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / (np.linalg.norm(normal) + 1e-9)
    abs_z = abs(float(normal[2]))

    if abs_z >= horizontal_thresh:
        if centroid_z <= floor_z + floor_margin:
            return FLOOR_ID
        if centroid_z >= ceiling_z - ceiling_margin:
            return CEILING_ID
        height_above_floor = centroid_z - floor_z
        if platform_min_height <= height_above_floor <= platform_max_height:
            return PLATFORM_ID
        return None

    if abs_z <= vertical_thresh:
        return WALL_ID

    return None


def refine_by_planes(
    points: np.ndarray,
    labels: np.ndarray,
    *,
    max_planes: int,
    min_plane_inliers: int,
    plane_dist_thresh: float,
    ransac_n: int,
    ransac_iter: int,
    horizontal_thresh: float,
    vertical_thresh: float,
    floor_percentile: float,
    ceiling_percentile: float,
    floor_margin: float,
    ceiling_margin: float,
    platform_min_height: float,
    platform_max_height: float,
    overwrite_all: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    refined = labels.copy()

    floor_z = float(np.percentile(points[:, 2], floor_percentile))
    ceiling_z = float(np.percentile(points[:, 2], ceiling_percentile))

    remaining_indices = np.arange(len(points), dtype=np.int64)
    plane_records: list[dict[str, Any]] = []

    for plane_id in range(max_planes):
        if len(remaining_indices) < min_plane_inliers:
            break

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[remaining_indices])

        try:
            plane_eq, inliers_local = pcd.segment_plane(
                distance_threshold=plane_dist_thresh,
                ransac_n=ransac_n,
                num_iterations=ransac_iter,
            )
        except RuntimeError:
            break

        if len(inliers_local) < min_plane_inliers:
            break

        inliers_local = np.asarray(inliers_local, dtype=np.int64)
        inliers_global = remaining_indices[inliers_local]
        inlier_points = points[inliers_global]

        normal = np.asarray(plane_eq[:3], dtype=np.float64)
        centroid_z = float(np.median(inlier_points[:, 2]))

        new_class = classify_plane(
            normal=normal,
            centroid_z=centroid_z,
            floor_z=floor_z,
            ceiling_z=ceiling_z,
            horizontal_thresh=horizontal_thresh,
            vertical_thresh=vertical_thresh,
            floor_margin=floor_margin,
            ceiling_margin=ceiling_margin,
            platform_min_height=platform_min_height,
            platform_max_height=platform_max_height,
        )

        changed = 0
        if new_class is not None:
            if overwrite_all:
                update_mask = np.ones(len(inliers_global), dtype=bool)
            else:
                # Conservative mode: update unknown labels and structural/platform
                # labels, but avoid overwriting obvious object labels unless the new
                # class is floor/wall/ceiling with strong plane evidence.
                current = refined[inliers_global]
                update_mask = (current == UNKNOWN_ID) | (current == new_class)
                if new_class in {FLOOR_ID, WALL_ID, CEILING_ID, PLATFORM_ID}:
                    update_mask |= np.isin(current, [FLOOR_ID, WALL_ID, CEILING_ID, PLATFORM_ID])

            target_idx = inliers_global[update_mask]
            refined[target_idx] = np.uint8(new_class)
            changed = int(len(target_idx))

        plane_records.append(
            {
                "plane_id": int(plane_id),
                "plane_eq": [float(x) for x in plane_eq],
                "n_inliers": int(len(inliers_global)),
                "centroid_z": centroid_z,
                "class_id": None if new_class is None else int(new_class),
                "class_name": None if new_class is None else CLASS_NAMES_6[int(new_class)],
                "changed_points": changed,
            }
        )

        keep_local = np.ones(len(remaining_indices), dtype=bool)
        keep_local[inliers_local] = False
        remaining_indices = remaining_indices[keep_local]

    return refined, plane_records


def knn_smooth_labels(
    points: np.ndarray,
    labels: np.ndarray,
    k: int,
    min_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if k <= 1 or len(points) <= k:
        return labels, {"enabled": False, "changed_points": 0}

    tree = cKDTree(points)
    _, idx = tree.query(points, k=k)
    idx = np.asarray(idx)

    smoothed = labels.copy()
    changed = 0

    for i in range(len(points)):
        neigh = labels[idx[i]]
        counts = np.bincount(neigh.astype(np.int64), minlength=NUM_CLASSES_6)
        majority = int(counts.argmax())
        fraction = float(counts[majority]) / float(k)
        if fraction >= min_fraction and majority != int(labels[i]):
            smoothed[i] = np.uint8(majority)
            changed += 1

    return smoothed, {"enabled": True, "k": int(k), "min_fraction": float(min_fraction), "changed_points": int(changed)}


def save_labeled_cloud(cloud: o3d.geometry.PointCloud, labels: np.ndarray, path: Path) -> None:
    out_cloud = o3d.geometry.PointCloud(cloud)
    colors = colorize_project_labels(labels).astype(np.float64) / 255.0
    out_cloud.colors = o3d.utility.Vector3dVector(colors)
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), out_cloud)


def evaluate_labels(scene_id: str, points: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    gt_labels_path = config.SCANNET_ROOT / scene_id / f"{scene_id}_vh_clean_2.labels.ply"
    if not gt_labels_path.exists():
        return {"warning": f"GT labels not found: {gt_labels_path}"}

    metrics6 = eval_semantic_vs_gt(points, labels, gt_labels_path)
    metrics5 = eval_semantic_vs_gt_5class(points, labels, gt_labels_path)
    return {"occ3d6": metrics6, "occ3d5": metrics5}


def process_scene(scene_id: str, args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    root = scene_root(args.output_root, scene_id)
    sem_dir = root / "semantics"
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    input_path = sem_dir / args.input_labels_name
    output_path = sem_dir / args.output_labels_name
    cloud_path_out = sem_dir / args.output_cloud_name
    metrics_path = eval_dir / args.metrics_name

    if output_path.exists() and metrics_path.exists() and not args.force:
        print(f"[SKIP] {scene_id}: refined labels already exist: {output_path}")
        return {"scene": scene_id, "status": "skipped_existing", "labels_path": str(output_path)}

    cloud, cloud_path = load_geometry_cloud(args.output_root, scene_id)
    points = np.asarray(cloud.points).astype(np.float32)
    labels = load_labels(input_path, n_points=len(points))

    print(f"[refine] cloud : {cloud_path}")
    print(f"[refine] input : {input_path}")
    print(f"[refine] points: {len(points):,}")

    refined, planes = refine_by_planes(
        points,
        labels,
        max_planes=args.max_planes,
        min_plane_inliers=args.min_plane_inliers,
        plane_dist_thresh=args.plane_dist_thresh,
        ransac_n=args.ransac_n,
        ransac_iter=args.ransac_iter,
        horizontal_thresh=args.horizontal_thresh,
        vertical_thresh=args.vertical_thresh,
        floor_percentile=args.floor_percentile,
        ceiling_percentile=args.ceiling_percentile,
        floor_margin=args.floor_margin,
        ceiling_margin=args.ceiling_margin,
        platform_min_height=args.platform_min_height,
        platform_max_height=args.platform_max_height,
        overwrite_all=args.overwrite_all,
    )

    refined, smoothing = knn_smooth_labels(
        points,
        refined,
        k=args.smooth_k,
        min_fraction=args.smooth_min_fraction,
    )

    np.save(output_path, refined.astype(np.uint8))
    save_labeled_cloud(cloud, refined, cloud_path_out)

    metrics = evaluate_labels(scene_id, points, refined)

    result = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "input_labels_path": str(input_path),
        "output_labels_path": str(output_path),
        "output_cloud_path": str(cloud_path_out),
        "n_points": int(len(points)),
        "input_counts": class_counts(labels),
        "refined_counts": class_counts(refined),
        "changed_points": int((labels != refined).sum()),
        "changed_rate": float((labels != refined).mean()) if len(labels) else 0.0,
        "planes": planes,
        "smoothing": smoothing,
        "metrics": metrics,
        "runtime_sec": float(time.time() - t0),
    }

    metrics_path.write_text(json.dumps(result, indent=2))

    if "occ3d6" in metrics:
        print(
            f"[eval] 6-oAcc={metrics['occ3d6']['overall_accuracy']:.4f}, "
            f"6-mIoU={metrics['occ3d6']['mean_iou']:.4f}, "
            f"5-oAcc={metrics['occ3d5']['overall_accuracy']:.4f}, "
            f"5-mIoU={metrics['occ3d5']['mean_iou']:.4f}"
        )

    print(f"[refine] changed points: {result['changed_points']:,} ({100.0 * result['changed_rate']:.2f}%)")
    print(f"[refine] saved labels -> {output_path}")
    print(f"[refine] saved cloud  -> {cloud_path_out}")
    print(f"[refine] saved eval   -> {metrics_path}")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Geometry-aware refinement for OCC3D 3D semantic labels.")
    parser.add_argument("--scene-list", type=Path, default=Path("splits/val_8.txt"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--input-labels-name", required=True)
    parser.add_argument("--output-labels-name", required=True)
    parser.add_argument("--output-cloud-name", default=None)
    parser.add_argument("--metrics-name", default=None)
    parser.add_argument("--max-planes", type=int, default=12)
    parser.add_argument("--min-plane-inliers", type=int, default=1000)
    parser.add_argument("--plane-dist-thresh", type=float, default=0.03)
    parser.add_argument("--ransac-n", type=int, default=3)
    parser.add_argument("--ransac-iter", type=int, default=1000)
    parser.add_argument("--horizontal-thresh", type=float, default=0.85)
    parser.add_argument("--vertical-thresh", type=float, default=0.25)
    parser.add_argument("--floor-percentile", type=float, default=2.0)
    parser.add_argument("--ceiling-percentile", type=float, default=98.0)
    parser.add_argument("--floor-margin", type=float, default=0.25)
    parser.add_argument("--ceiling-margin", type=float, default=0.35)
    parser.add_argument("--platform-min-height", type=float, default=0.25)
    parser.add_argument("--platform-max-height", type=float, default=1.30)
    parser.add_argument("--overwrite-all", action="store_true")
    parser.add_argument("--smooth-k", type=int, default=0, help="Set >1 to enable kNN majority smoothing.")
    parser.add_argument("--smooth-min-fraction", type=float, default=0.75)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()

    if args.output_cloud_name is None:
        args.output_cloud_name = f"{Path(args.output_labels_name).stem}.ply".replace("point_labels", "labeled_cloud")
    if args.metrics_name is None:
        args.metrics_name = f"semantic_refinement_metrics_{Path(args.output_labels_name).stem}.json"

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D geometry-aware 3D semantic refinement")
    print("============================================================")
    print(f"Scene list         : {args.scene_list}")
    print(f"Scenes             : {len(scenes)}")
    print(f"Input labels       : {args.input_labels_name}")
    print(f"Output labels      : {args.output_labels_name}")
    print(f"Output cloud       : {args.output_cloud_name}")
    print(f"Metrics name       : {args.metrics_name}")

    summaries: list[dict[str, Any]] = []
    failed: list[str] = []

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")
        try:
            result = process_scene(scene_id, args)
            summaries.append(result)
            if result.get("status") not in {"ok", "skipped_existing"}:
                failed.append(scene_id)
        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            summaries.append({"scene": scene_id, "status": "exception", "error": str(exc)})
            if args.stop_on_error:
                raise

    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs") / f"refine_projected_semantics_3d_{Path(args.output_labels_name).stem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Refinement finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
