#!/usr/bin/env python3
"""
Reconstruct OCC3D geometry from ScanNet RGB-D scenes using sparse depth.

This is the clean reviewer-facing geometry reconstruction script.

Input:
    scannet/scans/<scene_id>/
        color/
        depth/
        pose/
        intrinsic/
        <scene_id>_vh_clean_2.ply

Default scene list:
    splits/scenes_all_50.txt

Output:
    outputs/geometry_sparse_stride10/<scene_id>/
        data/sparse_masks/*.png
        geometry/baseline_sparse_only.ply
        mesh/single_poisson_mesh.ply
        eval/geometry_single_poisson.json

This step reconstructs:
    sparse-depth fused point cloud
    single Poisson mesh

Visibility trimming is performed later after the occupancy grid is created.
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
    load_gt_mesh,
    load_intrinsic_depth,
    load_pose,
)
from data.sparse_depth import sample_sparse_depth, sparse_to_points
from eval.mesh_metrics import eval_mesh_vs_gt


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


def build_sparse_cloud_for_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    n_sparse_per_frame: int,
    sparse_seed: int,
    min_sparse_pixels: int,
) -> tuple[o3d.geometry.PointCloud | None, dict]:
    """
    Build sparse-depth fused point cloud for one scene.
    """
    print(f"[geometry] scene={scene_id}")
    print(f"[geometry] frame_stride={frame_stride}, n_sparse_per_frame={n_sparse_per_frame}")

    masks_dir = scene_out(output_root, scene_id, "data") / "sparse_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    k_depth = load_intrinsic_depth(scene_id)
    frame_indices = list_frames(scene_id, stride=frame_stride)

    all_points: list[np.ndarray] = []

    stats = {
        "scene": scene_id,
        "n_candidate_frames": len(frame_indices),
        "n_used_frames": 0,
        "n_skipped_invalid_pose": 0,
        "n_skipped_few_sparse": 0,
        "n_sparse_points_raw": 0,
        "n_sparse_points_clean": 0,
        "errors": [],
    }

    for frame_idx in frame_indices:
        try:
            pose = load_pose(scene_id, frame_idx)

            if not is_valid_pose(pose):
                stats["n_skipped_invalid_pose"] += 1
                continue

            depth = load_depth(scene_id, frame_idx)

            sparse_depth, sparse_mask = sample_sparse_depth(
                depth,
                n=n_sparse_per_frame,
                seed=sparse_seed + frame_idx,
            )

            if int(sparse_mask.sum()) < min_sparse_pixels:
                stats["n_skipped_few_sparse"] += 1
                continue

            cv2.imwrite(
                str(masks_dir / f"{frame_idx:06d}.png"),
                (sparse_mask.astype(np.uint8) * 255),
            )

            points = sparse_to_points(
                sparse_depth=sparse_depth,
                mask=sparse_mask,
                K=k_depth,
                T_c2w=pose,
            )

            if len(points) == 0:
                stats["n_skipped_few_sparse"] += 1
                continue

            all_points.append(points)
            stats["n_used_frames"] += 1
            stats["n_sparse_points_raw"] += int(len(points))

        except Exception as exc:
            stats["errors"].append(f"frame {frame_idx}: {exc}")

    if not all_points:
        stats["errors"].append("no sparse points produced")
        return None, stats

    points_np = np.concatenate(all_points, axis=0).astype(np.float32)

    print(f"[geometry] raw sparse points: {len(points_np):,}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_np)

    pcd = pcd.voxel_down_sample(config.DOWNSAMPLE_VOXEL)
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0,
    )

    if len(pcd.points) < 100:
        stats["errors"].append(f"too few clean points: {len(pcd.points)}")
        return None, stats

    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.1,
            max_nn=30,
        )
    )

    pcd.orient_normals_consistent_tangent_plane(50)

    stats["n_sparse_points_clean"] = int(len(pcd.points))

    cloud_path = scene_out(output_root, scene_id, "geometry") / "baseline_sparse_only.ply"
    o3d.io.write_point_cloud(str(cloud_path), pcd)

    stats["cloud_path"] = str(cloud_path)

    print(f"[geometry] clean sparse cloud: {len(pcd.points):,}")
    print(f"[geometry] saved cloud -> {cloud_path}")

    return pcd, stats


def poisson_mesh_from_cloud(
    pcd: o3d.geometry.PointCloud,
    poisson_depth: int,
    trim_quantile: float,
) -> o3d.geometry.TriangleMesh:
    """
    Build single Poisson mesh from point cloud.
    """
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=poisson_depth,
    )

    densities_np = np.asarray(densities)

    if len(densities_np) > 0 and trim_quantile > 0:
        cutoff = float(np.quantile(densities_np, trim_quantile))
        mesh.remove_vertices_by_mask(densities_np < cutoff)

    mesh.compute_vertex_normals()

    return mesh


def process_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    n_sparse_per_frame: int,
    sparse_seed: int,
    min_sparse_pixels: int,
    force: bool,
) -> dict:
    """
    Process one scene.
    """
    scene_start = time.time()

    mesh_path = scene_out(output_root, scene_id, "mesh") / "single_poisson_mesh.ply"
    eval_path = scene_out(output_root, scene_id, "eval") / "geometry_single_poisson.json"

    if mesh_path.exists() and eval_path.exists() and not force:
        print(f"[SKIP] {scene_id}: geometry already exists")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "mesh_path": str(mesh_path),
            "eval_path": str(eval_path),
        }

    pcd, stats = build_sparse_cloud_for_scene(
        scene_id=scene_id,
        output_root=output_root,
        frame_stride=frame_stride,
        n_sparse_per_frame=n_sparse_per_frame,
        sparse_seed=sparse_seed,
        min_sparse_pixels=min_sparse_pixels,
    )

    if pcd is None:
        return {
            "scene": scene_id,
            "status": "failed_cloud",
            "stats": stats,
        }

    print(f"[mesh] running single Poisson depth={config.POISSON_DEPTH}")

    mesh = poisson_mesh_from_cloud(
        pcd=pcd,
        poisson_depth=config.POISSON_DEPTH,
        trim_quantile=config.POISSON_TRIM_QUANT,
    )

    o3d.io.write_triangle_mesh(str(mesh_path), mesh)

    print(f"[mesh] saved -> {mesh_path}")
    print(f"[mesh] verts={len(mesh.vertices):,}, tris={len(mesh.triangles):,}")

    metrics = {}

    try:
        gt_mesh = load_gt_mesh(scene_id)
        metrics = eval_mesh_vs_gt(mesh, gt_mesh)

        trimmed = metrics["trimmed"]
        print(
            f"[eval] F1={trimmed['f1']:.4f} "
            f"acc={trimmed['acc'] * 100:.2f}cm "
            f"comp={trimmed['comp'] * 100:.2f}cm "
            f"chamfer={trimmed['chamfer'] * 100:.2f}cm"
        )

    except Exception as exc:
        print(f"[eval] failed: {exc}")
        metrics = {"error": str(exc)}

    payload = {
        "scene": scene_id,
        "status": "ok",
        "frame_stride": frame_stride,
        "n_sparse_per_frame": n_sparse_per_frame,
        "poisson_depth": config.POISSON_DEPTH,
        "poisson_trim_quantile": config.POISSON_TRIM_QUANT,
        "cloud_stats": stats,
        "mesh_path": str(mesh_path),
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
        "metrics": metrics,
        "runtime_sec": float(time.time() - scene_start),
    }

    eval_path.write_text(json.dumps(payload, indent=2))

    print(f"[eval] saved -> {eval_path}")

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sparse-depth geometry reconstruction for OCC3D."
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
        help="Output root for geometry reconstruction.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="Use every Nth frame. Final selected value: 10.",
    )
    parser.add_argument(
        "--n-sparse-per-frame",
        type=int,
        default=500,
        help="Number of sparse depth pixels per frame.",
    )
    parser.add_argument(
        "--sparse-seed",
        type=int,
        default=42,
        help="Base random seed for sparse-depth sampling.",
    )
    parser.add_argument(
        "--min-sparse-pixels",
        type=int,
        default=50,
        help="Drop frames with fewer sparse pixels than this.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if outputs already exist.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop on first failed scene.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Make old config-based modules use these reproducible paths.
    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)
    config.N_SPARSE_PER_FRAME = int(args.n_sparse_per_frame)
    config.SPARSE_SEED = int(args.sparse_seed)

    scenes = read_scene_list(args.scene_list)
    args.output_root.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D sparse-depth geometry reconstruction")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Number of scenes    : {len(scenes)}")
    print(f"ScanNet root        : {config.SCANNET_ROOT}")
    print(f"Output root         : {config.OUTPUT_ROOT}")
    print(f"Frame stride        : {config.FRAME_STRIDE}")
    print(f"Sparse points/frame : {config.N_SPARSE_PER_FRAME}")
    print(f"Poisson depth       : {config.POISSON_DEPTH}")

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
                n_sparse_per_frame=config.N_SPARSE_PER_FRAME,
                sparse_seed=config.SPARSE_SEED,
                min_sparse_pixels=args.min_sparse_pixels,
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
            "n_sparse_per_frame": config.N_SPARSE_PER_FRAME,
            "poisson_depth": config.POISSON_DEPTH,
            "poisson_trim_quantile": config.POISSON_TRIM_QUANT,
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs/reconstruct_geometry_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Geometry reconstruction finished")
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
