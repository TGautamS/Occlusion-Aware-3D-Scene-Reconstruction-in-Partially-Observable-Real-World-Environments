#!/usr/bin/env python3
"""
Apply visibility-aware trimming to OCC3D single-Poisson meshes.

Input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh.ply
    outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_3d.npz

Output per scene:
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh_trimmed.ply
    outputs/geometry_sparse_stride10/<scene_id>/eval/mesh_visibility_trim.json

This stage removes hallucinated Poisson vertices that fall in known-free space.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import load_gt_mesh
from eval.mesh_metrics import eval_mesh_vs_gt
from meshing.visibility_trim import visibility_trim


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def process_scene(scene_id: str, output_root: Path, force: bool) -> dict:
    scene_start = time.time()

    scene_root = output_root / scene_id
    mesh_dir = scene_root / "mesh"
    geom_dir = scene_root / "geometry"
    occ_dir = scene_root / "occupancy"
    eval_dir = scene_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    input_mesh_path = mesh_dir / "single_poisson_mesh.ply"
    input_cloud_path = geom_dir / "baseline_sparse_only.ply"
    grid_3d_path = occ_dir / "grid_3d.npz"

    trimmed_mesh_path = mesh_dir / "single_poisson_mesh_trimmed.ply"
    eval_path = eval_dir / "mesh_visibility_trim.json"

    if trimmed_mesh_path.exists() and eval_path.exists() and not force:
        print(f"[SKIP] {scene_id}: visibility-trimmed mesh already exists")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "trimmed_mesh_path": str(trimmed_mesh_path),
            "eval_path": str(eval_path),
        }

    if not input_mesh_path.exists():
        raise FileNotFoundError(f"Missing input mesh: {input_mesh_path}")

    if not input_cloud_path.exists():
        raise FileNotFoundError(f"Missing observed input cloud: {input_cloud_path}")

    if not grid_3d_path.exists():
        raise FileNotFoundError(f"Missing occupancy grid: {grid_3d_path}")

    print(f"[trim] mesh       : {input_mesh_path}")
    print(f"[trim] input cloud: {input_cloud_path}")
    print(f"[trim] grid       : {grid_3d_path}")

    mesh = o3d.io.read_triangle_mesh(str(input_mesh_path))
    input_cloud = o3d.io.read_point_cloud(str(input_cloud_path))
    input_points = np.asarray(input_cloud.points)

    grid = np.load(grid_3d_path)

    state_3d = grid["state"]
    state_flat = state_3d.reshape(-1)

    origin = grid["origin"].astype(np.float32)
    dims = tuple(int(x) for x in grid["dims"])
    voxel = float(grid["voxel"])

    n_vertices_before = len(mesh.vertices)
    n_triangles_before = len(mesh.triangles)

    print(f"[trim] before: verts={n_vertices_before:,}, tris={n_triangles_before:,}")

    trimmed = copy.deepcopy(mesh)
    trimmed = visibility_trim(
        trimmed,
        state_flat,
        origin,
        dims,
        input_points=input_points,
        near_thresh=0.10,
        voxel=voxel,
    )

    trimmed.compute_vertex_normals()

    n_vertices_after = len(trimmed.vertices)
    n_triangles_after = len(trimmed.triangles)

    print(f"[trim] after : verts={n_vertices_after:,}, tris={n_triangles_after:,}")

    mesh_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(trimmed_mesh_path), trimmed)
    print(f"[trim] saved -> {trimmed_mesh_path}")

    metrics = {}

    try:
        gt_mesh = load_gt_mesh(scene_id)

        print("[eval] evaluating untrimmed mesh...")
        metrics_untrimmed = eval_mesh_vs_gt(mesh, gt_mesh)

        print("[eval] evaluating visibility-trimmed mesh...")
        metrics_trimmed = eval_mesh_vs_gt(trimmed, gt_mesh)

        metrics = {
            "single_poisson": metrics_untrimmed,
            "single_poisson_trimmed": metrics_trimmed,
        }

        t = metrics_trimmed["trimmed"]
        print(
            f"[eval] trimmed mesh: "
            f"F1={t['f1']:.4f}, "
            f"acc={t['acc'] * 100:.2f}cm, "
            f"comp={t['comp'] * 100:.2f}cm, "
            f"chamfer={t['chamfer'] * 100:.2f}cm"
        )

    except Exception as exc:
        print(f"[eval] failed: {exc}")
        metrics = {"error": str(exc)}

    result = {
        "scene": scene_id,
        "status": "ok",
        "input_mesh_path": str(input_mesh_path),
        "input_cloud_path": str(input_cloud_path),
        "grid_3d_path": str(grid_3d_path),
        "trimmed_mesh_path": str(trimmed_mesh_path),
        "n_vertices_before": int(n_vertices_before),
        "n_triangles_before": int(n_triangles_before),
        "n_vertices_after": int(n_vertices_after),
        "n_triangles_after": int(n_triangles_after),
        "removed_vertices": int(n_vertices_before - n_vertices_after),
        "metrics": metrics,
        "runtime_sec": float(time.time() - scene_start),
    }

    eval_path.write_text(json.dumps(result, indent=2))
    print(f"[eval] saved -> {eval_path}")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply visibility-aware trimming to OCC3D Poisson meshes."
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
        help="Output root containing geometry and occupancy outputs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if visibility-trimmed mesh exists.",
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

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D visibility-aware mesh trimming")
    print("============================================================")
    print(f"Scene list   : {args.scene_list}")
    print(f"Scenes       : {len(scenes)}")
    print(f"ScanNet root : {config.SCANNET_ROOT}")
    print(f"Output root  : {config.OUTPUT_ROOT}")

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
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs/trim_visibility_mesh_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Visibility trimming finished")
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
