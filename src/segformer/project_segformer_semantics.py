#!/usr/bin/env python3
"""
Project SegFormer 2D semantic predictions onto reconstructed OCC3D 3D points.

Input per scene:
    scannet/scans/<scene_id>/color/
    scannet/scans/<scene_id>/depth/
    scannet/scans/<scene_id>/pose/
    scannet/scans/<scene_id>/intrinsic/

    outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply

Default output per scene:
    outputs/geometry_sparse_stride10/<scene_id>/semantics/segformer_masks/*.png
    outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels.npy
    outputs/geometry_sparse_stride10/<scene_id>/semantics/votes.npy
    outputs/geometry_sparse_stride10/<scene_id>/semantics/labeled_cloud.ply
    outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_projection_metrics.json

Use custom output names to avoid overwriting baselines, for example:
    --labels-name point_labels_segformer_ft.npy
    --votes-name votes_segformer_ft.npy
    --labeled-cloud-name labeled_cloud_segformer_ft.ply
    --mask-subdir segformer_masks_ft
    --metrics-name semantic_projection_metrics_ft.json

Labels use OCC3D-6:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    5 unknown
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import (
    is_valid_pose,
    list_frames,
    load_depth,
    load_intrinsic_color,
    load_intrinsic_depth,
    load_pose,
    load_rgb,
)
from eval.semantic_metrics import eval_semantic_vs_gt
from semantics.class_mapping import (
    CLASS_NAMES_6,
    NUM_CLASSES_6,
    UNKNOWN_ID,
)
from semantics.segformer_runner import segment_image
from semantics.semantic3d_features import colorize_project_labels


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def scene_out(output_root: Path, scene_id: str, subdir: str) -> Path:
    path = output_root / scene_id / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_geometry_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    """
    Load the reconstructed point cloud to be semantically labeled.
    """
    candidates = [
        output_root / scene_id / "geometry" / "baseline_sparse_only.ply",
        output_root / scene_id / "geometry" / "fused_cloud.ply",
    ]

    for path in candidates:
        if path.exists():
            cloud = o3d.io.read_point_cloud(str(path))
            if len(cloud.points) > 0:
                return cloud, path

    raise FileNotFoundError(
        f"No reconstructed cloud found for {scene_id}. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def load_or_run_segformer_mask(
    scene_id: str,
    frame_idx: int,
    mask_dir: Path,
    force_2d: bool,
) -> np.ndarray:
    """
    Load cached 2D SegFormer mask, or run SegFormer and save it.
    """
    mask_path = mask_dir / f"{frame_idx:06d}.png"

    if mask_path.exists() and not force_2d:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise FileNotFoundError(f"Could not read cached mask: {mask_path}")

        if mask.ndim == 3:
            mask = mask[:, :, 0]

        return mask.astype(np.uint8)

    rgb = load_rgb(scene_id, frame_idx)
    mask = segment_image(rgb).astype(np.uint8)

    mask_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_path), mask)

    return mask


def project_points_to_frame(
    points: np.ndarray,
    pose_c2w: np.ndarray,
    k_color: np.ndarray,
    k_depth: np.ndarray,
    color_shape: tuple[int, int],
    depth: np.ndarray,
    depth_tolerance: float,
    accept_missing_depth: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project 3D points into one RGB/depth frame.

    Returns:
        keep_idx:
            point indices passing frustum and depth-consistency tests
        u_color:
            integer x-pixels in color frame for kept points
        v_color:
            integer y-pixels in color frame for kept points
    """
    n_points = len(points)

    points_h = np.concatenate(
        [points.astype(np.float32), np.ones((n_points, 1), dtype=np.float32)],
        axis=1,
    )

    t_w2c = np.linalg.inv(pose_c2w).astype(np.float32)
    pts_cam = (points_h @ t_w2c.T)[:, :3]

    z = pts_cam[:, 2]
    in_front = z > 0.10
    z_safe = np.where(in_front, z, 1.0)

    height_color, width_color = color_shape

    u_color = (
        k_color[0, 0] * pts_cam[:, 0] / z_safe + k_color[0, 2]
    ).astype(np.int32)
    v_color = (
        k_color[1, 1] * pts_cam[:, 1] / z_safe + k_color[1, 2]
    ).astype(np.int32)

    in_color = (
        in_front
        & (u_color >= 0)
        & (u_color < width_color)
        & (v_color >= 0)
        & (v_color < height_color)
    )

    height_depth, width_depth = depth.shape

    u_depth = (
        k_depth[0, 0] * pts_cam[:, 0] / z_safe + k_depth[0, 2]
    ).astype(np.int32)
    v_depth = (
        k_depth[1, 1] * pts_cam[:, 1] / z_safe + k_depth[1, 2]
    ).astype(np.int32)

    in_depth = (
        in_front
        & (u_depth >= 0)
        & (u_depth < width_depth)
        & (v_depth >= 0)
        & (v_depth < height_depth)
    )

    valid = in_color & in_depth
    valid_idx = np.flatnonzero(valid)

    if len(valid_idx) == 0:
        return valid_idx, u_color[valid_idx], v_color[valid_idx]

    observed_depth = depth[v_depth[valid_idx], u_depth[valid_idx]]
    point_depth = z[valid_idx]

    has_depth = observed_depth > 0.05
    depth_match = np.abs(point_depth - observed_depth) <= depth_tolerance

    if accept_missing_depth:
        keep_mask = (~has_depth) | depth_match
    else:
        keep_mask = has_depth & depth_match

    keep_idx = valid_idx[keep_mask]

    return keep_idx, u_color[keep_idx], v_color[keep_idx]


def semantic_vote_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    depth_tolerance: float,
    accept_missing_depth: bool,
    force_2d: bool,
    max_frames: int | None,
    labels_name: str,
    votes_name: str,
    labeled_cloud_name: str,
    mask_subdir: str,
    metrics_name: str,
) -> dict[str, Any]:
    """
    Run 2D SegFormer masks and vote them onto reconstructed 3D points.
    """
    scene_start = time.time()

    sem_dir = scene_out(output_root, scene_id, "semantics")
    eval_dir = scene_out(output_root, scene_id, "eval")

    mask_dir = sem_dir / mask_subdir
    mask_dir.mkdir(parents=True, exist_ok=True)

    cloud, cloud_path = load_geometry_cloud(output_root, scene_id)
    points = np.asarray(cloud.points).astype(np.float32)

    if len(points) == 0:
        raise RuntimeError(f"Empty cloud: {cloud_path}")

    print(f"[semantics] cloud: {cloud_path}")
    print(f"[semantics] points: {len(points):,}")

    frame_indices = list_frames(scene_id, stride=frame_stride)

    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    k_color = load_intrinsic_color(scene_id)
    k_depth = load_intrinsic_depth(scene_id)

    votes = np.zeros((len(points), NUM_CLASSES_6), dtype=np.int32)

    n_frames_used = 0
    n_total_votes = 0
    frame_stats = []

    for frame_count, frame_idx in enumerate(frame_indices):
        try:
            pose = load_pose(scene_id, frame_idx)

            if not is_valid_pose(pose):
                continue

            depth = load_depth(scene_id, frame_idx).astype(np.float32)

            mask = load_or_run_segformer_mask(
                scene_id=scene_id,
                frame_idx=frame_idx,
                mask_dir=mask_dir,
                force_2d=force_2d,
            )

            keep_idx, u_color, v_color = project_points_to_frame(
                points=points,
                pose_c2w=pose,
                k_color=k_color,
                k_depth=k_depth,
                color_shape=mask.shape,
                depth=depth,
                depth_tolerance=depth_tolerance,
                accept_missing_depth=accept_missing_depth,
            )

            if len(keep_idx) == 0:
                frame_stats.append(
                    {
                        "frame": int(frame_idx),
                        "votes": 0,
                        "status": "no_valid_projection",
                    }
                )
                continue

            labels = mask[v_color, u_color].astype(np.int64)
            labels = np.where(
                (labels >= 0) & (labels < NUM_CLASSES_6),
                labels,
                UNKNOWN_ID,
            )

            np.add.at(votes, (keep_idx, labels), 1)

            n_frames_used += 1
            n_total_votes += int(len(keep_idx))

            if frame_count % 25 == 0:
                print(
                    f"[semantics] frame {frame_count + 1}/{len(frame_indices)} "
                    f"idx={frame_idx}: votes={len(keep_idx):,}"
                )

            frame_stats.append(
                {
                    "frame": int(frame_idx),
                    "votes": int(len(keep_idx)),
                    "status": "ok",
                }
            )

        except Exception as exc:
            print(f"[semantics] frame {frame_idx} failed: {exc}")
            frame_stats.append(
                {
                    "frame": int(frame_idx),
                    "votes": 0,
                    "status": "exception",
                    "error": str(exc),
                }
            )
            continue

    total_votes_per_point = votes.sum(axis=1)
    point_labels = votes.argmax(axis=1).astype(np.uint8)

    no_vote = total_votes_per_point == 0
    point_labels[no_vote] = UNKNOWN_ID

    n_voted_points = int((~no_vote).sum())

    print(
        f"[semantics] voted points: {n_voted_points:,}/{len(points):,} "
        f"({100.0 * n_voted_points / max(len(points), 1):.2f}%)"
    )

    print("[semantics] class distribution:")
    class_counts = {}
    for class_id, name in enumerate(CLASS_NAMES_6):
        count = int((point_labels == class_id).sum())
        class_counts[name] = count
        print(f"  {name:>10}: {count:>10,}")

    labels_path = sem_dir / labels_name
    votes_path = sem_dir / votes_name
    labeled_cloud_path = sem_dir / labeled_cloud_name

    np.save(labels_path, point_labels)
    np.save(votes_path, votes.astype(np.int16))

    colors = colorize_project_labels(point_labels).astype(np.float64) / 255.0
    cloud.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(labeled_cloud_path), cloud)

    print(f"[semantics] saved labels -> {labels_path}")
    print(f"[semantics] saved votes  -> {votes_path}")
    print(f"[semantics] saved cloud  -> {labeled_cloud_path}")

    metrics = {}
    gt_labels_path = config.SCANNET_ROOT / scene_id / f"{scene_id}_vh_clean_2.labels.ply"

    if gt_labels_path.exists():
        try:
            metrics = eval_semantic_vs_gt(
            points,
            point_labels,
            gt_labels_path,
        )

            print(f"[eval] overall accuracy: {metrics['overall_accuracy']:.4f}")
            print(f"[eval] mean IoU        : {metrics['mean_iou']:.4f}")

        except Exception as exc:
            print(f"[eval] failed: {exc}")
            metrics = {"error": str(exc)}
    else:
        metrics = {"warning": f"GT labels not found: {gt_labels_path}"}

    result = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "votes_path": str(votes_path),
        "labeled_cloud_path": str(labeled_cloud_path),
        "mask_dir": str(mask_dir),
        "metrics_name": metrics_name,
        "frame_stride": int(frame_stride),
        "depth_tolerance": float(depth_tolerance),
        "accept_missing_depth": bool(accept_missing_depth),
        "n_points": int(len(points)),
        "n_frames_candidate": int(len(frame_indices)),
        "n_frames_used": int(n_frames_used),
        "n_total_votes": int(n_total_votes),
        "n_voted_points": int(n_voted_points),
        "class_counts": class_counts,
        "metrics": metrics,
        "frame_stats": frame_stats,
        "runtime_sec": float(time.time() - scene_start),
    }

    metrics_path = eval_dir / metrics_name
    metrics_path.write_text(json.dumps(result, indent=2))

    print(f"[eval] saved -> {metrics_path}")

    return result


def process_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    depth_tolerance: float,
    accept_missing_depth: bool,
    force: bool,
    force_2d: bool,
    max_frames: int | None,
    labels_name: str,
    votes_name: str,
    labeled_cloud_name: str,
    mask_subdir: str,
    metrics_name: str,
) -> dict[str, Any]:
    sem_dir = scene_out(output_root, scene_id, "semantics")
    eval_dir = scene_out(output_root, scene_id, "eval")

    labels_path = sem_dir / labels_name
    metrics_path = eval_dir / metrics_name

    if labels_path.exists() and metrics_path.exists() and not force:
        print(f"[SKIP] {scene_id}: semantic labels already exist: {labels_path}")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "labels_path": str(labels_path),
            "metrics_path": str(metrics_path),
        }

    return semantic_vote_scene(
        scene_id=scene_id,
        output_root=output_root,
        frame_stride=frame_stride,
        depth_tolerance=depth_tolerance,
        accept_missing_depth=accept_missing_depth,
        force_2d=force_2d,
        max_frames=max_frames,
        labels_name=labels_name,
        votes_name=votes_name,
        labeled_cloud_name=labeled_cloud_name,
        mask_subdir=mask_subdir,
        metrics_name=metrics_name,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Project SegFormer 2D semantic masks onto OCC3D 3D clouds."
    )

    parser.add_argument(
        "--scene-list",
        type=Path,
        default=Path("splits/scenes_all_50.txt"),
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=Path("scannet/scans"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/geometry_sparse_stride10"),
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--depth-tolerance",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--accept-missing-depth",
        action="store_true",
    )
    parser.add_argument(
        "--labels-name",
        type=str,
        default="point_labels.npy",
        help="Output label filename inside <scene>/semantics/.",
    )
    parser.add_argument(
        "--votes-name",
        type=str,
        default="votes.npy",
        help="Output votes filename inside <scene>/semantics/.",
    )
    parser.add_argument(
        "--labeled-cloud-name",
        type=str,
        default="labeled_cloud.ply",
        help="Output labeled cloud filename inside <scene>/semantics/.",
    )
    parser.add_argument(
        "--mask-subdir",
        type=str,
        default="segformer_masks",
        help="Subdirectory inside <scene>/semantics/ for cached 2D masks.",
    )
    parser.add_argument(
        "--metrics-name",
        type=str,
        default="semantic_projection_metrics.json",
        help="Output metrics filename inside <scene>/eval/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute 3D point labels even if outputs already exist.",
    )
    parser.add_argument(
        "--force-2d",
        action="store_true",
        help="Re-run SegFormer even if cached 2D masks exist.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D SegFormer 2D-to-3D semantic projection")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"ScanNet root        : {config.SCANNET_ROOT}")
    print(f"Output root         : {config.OUTPUT_ROOT}")
    print(f"Frame stride        : {config.FRAME_STRIDE}")
    print(f"Depth tolerance     : {args.depth_tolerance}")
    print(f"Accept missing depth: {args.accept_missing_depth}")
    print(f"Labels name         : {args.labels_name}")
    print(f"Votes name          : {args.votes_name}")
    print(f"Labeled cloud name  : {args.labeled_cloud_name}")
    print(f"Mask subdir         : {args.mask_subdir}")
    print(f"Metrics name        : {args.metrics_name}")
    print(f"Max frames          : {args.max_frames}")

    summaries: list[dict[str, Any]] = []
    failed: list[str] = []

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")

        try:
            result = process_scene(
                scene_id=scene_id,
                output_root=config.OUTPUT_ROOT,
                frame_stride=config.FRAME_STRIDE,
                depth_tolerance=args.depth_tolerance,
                accept_missing_depth=args.accept_missing_depth,
                force=args.force,
                force_2d=args.force_2d,
                max_frames=args.max_frames,
                labels_name=args.labels_name,
                votes_name=args.votes_name,
                labeled_cloud_name=args.labeled_cloud_name,
                mask_subdir=args.mask_subdir,
                metrics_name=args.metrics_name,
            )

            summaries.append(result)

            if result.get("status") not in {"ok", "skipped_existing"}:
                failed.append(scene_id)

        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            summaries.append(
                {
                    "scene": scene_id,
                    "status": "exception",
                    "error": str(exc),
                }
            )

            if args.stop_on_error:
                raise

    summary = {
        "config": {
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "scannet_root": str(config.SCANNET_ROOT),
            "output_root": str(config.OUTPUT_ROOT),
            "frame_stride": config.FRAME_STRIDE,
            "depth_tolerance": args.depth_tolerance,
            "accept_missing_depth": args.accept_missing_depth,
            "labels_name": args.labels_name,
            "votes_name": args.votes_name,
            "labeled_cloud_name": args.labeled_cloud_name,
            "mask_subdir": args.mask_subdir,
            "metrics_name": args.metrics_name,
            "max_frames": args.max_frames,
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_name = f"project_segformer_semantics_{Path(args.labels_name).stem}.json"
    summary_path = Path("logs") / summary_name
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Semantic projection finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if failed:
        print("Failed scenes:")
        for scene_id in failed:
            print(f"  - {scene_id}")
        raise SystemExit(1)

    print("All scenes processed successfully.")


if __name__ == "__main__":
    main()
