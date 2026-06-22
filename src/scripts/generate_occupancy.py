#!/usr/bin/env python3
"""
Generate OCC3D free / occupied / occluded occupancy grids.

This script is the clean reviewer-facing occupancy step.

Input:
    outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply

Scene data:
    scannet/scans/<scene_id>/depth/
    scannet/scans/<scene_id>/pose/
    scannet/scans/<scene_id>/intrinsic/

Output:
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_3d.npz
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.png
    logs/generate_occupancy_summary.json

The 3D grid states are:
    0 free
    1 occupied
    2 occluded / unknown
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import (
    is_valid_pose,
    list_frames,
    load_depth,
    load_intrinsic_depth,
    load_pose,
)
from occupancy.carve import (
    STATE_FREE,
    STATE_OCCLUDED,
    STATE_OCCUPIED,
    build_grid,
    carve_frames,
    derive_bounds,
    label_states,
)
from occupancy.grid_2p5d import collapse_2p5d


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


def save_2p5d_visualization(grid_2d: np.ndarray, out_path: Path) -> None:
    """
    Save 2.5D occupancy grid as RGB image.

    Colors:
        free     -> green
        occupied -> red
        occluded -> gray
    """
    height, width = grid_2d.shape
    rgb = np.zeros((height, width, 3), dtype=np.uint8)

    rgb[grid_2d == STATE_FREE] = [60, 200, 80]
    rgb[grid_2d == STATE_OCCUPIED] = [220, 50, 50]
    rgb[grid_2d == STATE_OCCLUDED] = [120, 120, 120]

    # Flip vertically for top-down map display.
    rgb = rgb[::-1, :, :]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def robust_floor_z(points: np.ndarray) -> float:
    """
    Estimate floor height from reconstructed points.

    Uses a low percentile to avoid being dominated by outliers.
    """
    if len(points) == 0:
        return 0.0
    return float(np.percentile(points[:, 2], 2.0))


def load_geometry_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    """
    Load sparse-depth reconstructed point cloud.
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
        f"No geometry cloud found for {scene_id}. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def collect_carving_frames(scene_id: str, frame_stride: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Collect depth, intrinsics, and pose for ray carving.
    """
    frames = []
    k_depth = load_intrinsic_depth(scene_id)

    for frame_idx in list_frames(scene_id, stride=frame_stride):
        pose = load_pose(scene_id, frame_idx)

        if not is_valid_pose(pose):
            continue

        depth = load_depth(scene_id, frame_idx).astype(np.float32)

        if depth.size == 0:
            continue

        frames.append((depth, k_depth, pose))

    return frames


def process_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    force: bool,
) -> dict:
    scene_start = time.time()

    occ_dir = scene_out(output_root, scene_id, "occupancy")
    grid_3d_path = occ_dir / "grid_3d.npz"
    grid_2p5d_path = occ_dir / "grid_2p5d.npz"
    grid_2p5d_png = occ_dir / "grid_2p5d.png"

    if grid_3d_path.exists() and grid_2p5d_path.exists() and not force:
        print(f"[SKIP] {scene_id}: occupancy already exists")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "grid_3d_path": str(grid_3d_path),
            "grid_2p5d_path": str(grid_2p5d_path),
            "grid_2p5d_png": str(grid_2p5d_png),
        }

    cloud, cloud_path = load_geometry_cloud(output_root, scene_id)
    points = np.asarray(cloud.points)

    print(f"[occupancy] using cloud: {cloud_path}")
    print(f"[occupancy] cloud points: {len(points):,}")

    frames = collect_carving_frames(scene_id, frame_stride=frame_stride)

    if not frames:
        raise RuntimeError(f"No valid carving frames found for {scene_id}")

    print(f"[occupancy] valid carving frames: {len(frames)}")

    bound_min, bound_max = derive_bounds(points, pad=config.GRID_PAD)
    centers, dims, origin = build_grid(
        bound_min,
        bound_max,
        voxel=config.VOXEL_SIZE,
    )

    n_voxels = len(centers)

    print(f"[occupancy] grid dims: {dims}")
    print(f"[occupancy] voxels: {n_voxels:,}")
    print(f"[occupancy] bbox min: {bound_min.round(3)}")
    print(f"[occupancy] bbox max: {bound_max.round(3)}")

    t0 = time.time()

    free_votes, occ_votes = carve_frames(
        centers,
        frames,
        surf_thick=config.SURF_THICK,
        free_margin=config.FREE_MARGIN,
    )

    state_flat = label_states(
        free_votes,
        occ_votes,
        occ_min=config.OCC_VOTE_MIN,
        free_min=config.FREE_VOTE_MIN,
    ).astype(np.int8)

    state_3d = state_flat.reshape(dims)

    carve_time = time.time() - t0

    n_free = int((state_flat == STATE_FREE).sum())
    n_occ = int((state_flat == STATE_OCCUPIED).sum())
    n_occ_unknown = int((state_flat == STATE_OCCLUDED).sum())

    print("[occupancy] 3D states:")
    print(f"  free     : {n_free:,}")
    print(f"  occupied : {n_occ:,}")
    print(f"  occluded : {n_occ_unknown:,}")

    floor_z = robust_floor_z(points)
    z_min = floor_z + config.Z_ROBOT_MIN
    z_max = floor_z + config.Z_ROBOT_MAX

    grid_2p5d, meta_2p5d = collapse_2p5d(
        state_3d,
        centers,
        dims,
        origin,
        z_min=z_min,
        z_max=z_max,
        voxel=config.VOXEL_SIZE,
    )

    n_free_2d = int((grid_2p5d == STATE_FREE).sum())
    n_occ_2d = int((grid_2p5d == STATE_OCCUPIED).sum())
    n_occ_unknown_2d = int((grid_2p5d == STATE_OCCLUDED).sum())

    print("[occupancy] 2.5D states:")
    print(f"  free     : {n_free_2d:,}")
    print(f"  occupied : {n_occ_2d:,}")
    print(f"  occluded : {n_occ_unknown_2d:,}")

    np.savez_compressed(
        grid_3d_path,
        state=state_3d.astype(np.uint8),
        free_votes=free_votes.astype(np.int16),
        occ_votes=occ_votes.astype(np.int16),
        centers=centers.astype(np.float32),
        origin=origin.astype(np.float32),
        dims=np.asarray(dims, dtype=np.int32),
        voxel=np.float32(config.VOXEL_SIZE),
        bound_min=bound_min.astype(np.float32),
        bound_max=bound_max.astype(np.float32),
    )

    np.savez_compressed(
        grid_2p5d_path,
        state=grid_2p5d.astype(np.uint8),
        origin=origin[:2].astype(np.float32),
        origin_xy=np.asarray(meta_2p5d.get("origin_xy", origin[:2]), dtype=np.float32),
        dims=np.asarray(grid_2p5d.shape, dtype=np.int32),
        dims_xy=np.asarray(meta_2p5d.get("dims_xy", grid_2p5d.shape), dtype=np.int32),
        voxel=np.float32(config.VOXEL_SIZE),
        floor_z=np.float32(floor_z),
        z_min=np.float32(z_min),
        z_max=np.float32(z_max),
    )

    save_2p5d_visualization(grid_2p5d, grid_2p5d_png)

    result = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "grid_3d_path": str(grid_3d_path),
        "grid_2p5d_path": str(grid_2p5d_path),
        "grid_2p5d_png": str(grid_2p5d_png),
        "frame_stride": int(frame_stride),
        "n_frames": int(len(frames)),
        "voxel_size": float(config.VOXEL_SIZE),
        "dims_3d": list(map(int, dims)),
        "n_voxels": int(n_voxels),
        "floor_z": float(floor_z),
        "z_band": [float(z_min), float(z_max)],
        "states_3d": {
            "free": n_free,
            "occupied": n_occ,
            "occluded": n_occ_unknown,
        },
        "states_2p5d": {
            "free": n_free_2d,
            "occupied": n_occ_2d,
            "occluded": n_occ_unknown_2d,
        },
        "runtime_sec": float(time.time() - scene_start),
        "carve_runtime_sec": float(carve_time),
    }

    (occ_dir / "occupancy_metrics.json").write_text(json.dumps(result, indent=2))

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate OCC3D free/occupied/occluded occupancy grids."
    )

    parser.add_argument(
        "--scene-list",
        type=Path,
        default=Path("splits/scenes_all_50.txt"),
        help="Scene list file. Default: splits/scenes_all_50.txt",
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=Path("scannet/scans"),
        help="ScanNet scans root. Default: scannet/scans",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/geometry_sparse_stride10"),
        help="Geometry output root containing reconstructed clouds.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="Use every Nth frame for carving. Final selected value: 10.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute occupancy even if outputs already exist.",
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
    config.OUTPUT_ROOT = args.output_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D occupancy generation")
    print("============================================================")
    print(f"Scene list    : {args.scene_list}")
    print(f"Scenes        : {len(scenes)}")
    print(f"ScanNet root  : {config.SCANNET_ROOT}")
    print(f"Output root   : {config.OUTPUT_ROOT}")
    print(f"Frame stride  : {config.FRAME_STRIDE}")
    print(f"Voxel size    : {config.VOXEL_SIZE}")

    summaries: list[dict] = []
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
                force=args.force,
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
            "voxel_size": config.VOXEL_SIZE,
            "grid_pad": config.GRID_PAD,
            "surf_thick": config.SURF_THICK,
            "free_margin": config.FREE_MARGIN,
            "z_robot_min": config.Z_ROBOT_MIN,
            "z_robot_max": config.Z_ROBOT_MAX,
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs/generate_occupancy_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Occupancy generation finished")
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
