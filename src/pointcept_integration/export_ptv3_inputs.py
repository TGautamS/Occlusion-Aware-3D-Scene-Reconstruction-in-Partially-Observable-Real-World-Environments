#!/usr/bin/env python3
"""Export OCC3D reconstructed meshes for optional Pointcept/PTv3 experiments.

This script is aligned with the cleaned geometry + SegFormer repository setup.
It is **not** part of the main submission pipeline; it prepares optional 3D
semantic comparison inputs for Pointcept v1.5.1 / PTv3.

Default input geometry:
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh_trimmed.ply

Default scene split:
    splits/test_8.txt

Default output:
    outputs/pointcept_ptv3_occ3d50/test/<scene_id>.pth
    outputs/pointcept_ptv3_occ3d50/test/<scene_id>/coord.npy
    outputs/pointcept_ptv3_occ3d50/test/<scene_id>/color.npy
    outputs/pointcept_ptv3_occ3d50/test/<scene_id>/normal.npy
    outputs/pointcept_ptv3_occ3d50/test/<scene_id>/segment20.npy

ScanNet20 targets are exported only for evaluation. They are not input features.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import (
    is_valid_pose,
    list_frames,
    load_intrinsic_color,
    load_pose,
    load_rgb,
)
from eval.semantic_metrics import load_scannet_labels
from pointcept_integration.class_mapping import nyu40_to_scannet20


MESH_FILES = {
    "baseline_sparse_only": ("geometry", "baseline_sparse_only.ply"),
    "single_poisson_trimmed": ("mesh", "single_poisson_mesh_trimmed.ply"),
    "single_poisson": ("mesh", "single_poisson_mesh.ply"),
    "semantic_mesh_trimmed": ("mesh", "semantic_mesh_trimmed.ply"),
    "semantic_mesh": ("mesh", "semantic_mesh.ply"),
}


def read_split(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def mesh_path(scene_id: str, source: str, output_root: Path) -> Path:
    subdir, filename = MESH_FILES[source]
    path = output_root / scene_id / subdir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing mesh for {scene_id}: {path}")
    return path


def normalize_normals(normals: np.ndarray) -> np.ndarray:
    normals = normals.astype(np.float32)
    normal_len = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(normal_len, 1e-8)


def load_mesh(scene_id: str, source: str, output_root: Path):
    path = mesh_path(scene_id, source, output_root)
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh is None or len(mesh.vertices) == 0:
        raise RuntimeError(f"Invalid or empty mesh: {path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    points = np.asarray(mesh.vertices).astype(np.float32)
    normals = normalize_normals(np.asarray(mesh.vertex_normals).astype(np.float32))
    return path, mesh, points, normals.astype(np.float32)


def mesh_vertex_colors(mesh: o3d.geometry.TriangleMesh) -> np.ndarray | None:
    if not mesh.has_vertex_colors():
        return None
    colors = np.asarray(mesh.vertex_colors)
    if len(colors) != len(mesh.vertices):
        return None
    if not np.isfinite(colors).all() or float(np.max(colors)) <= 1e-6:
        return None
    if colors.max() <= 1.0 + 1e-6:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def project_rgb_colors(
    scene_id: str,
    points: np.ndarray,
    frame_stride: int,
    zbuffer_tolerance: float,
    max_frames: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Project RGB observations onto mesh vertices using a per-frame z-buffer."""
    n = len(points)
    accum = np.zeros((n, 3), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int32)
    points_h = np.concatenate(
        [points.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1
    )

    k_color = load_intrinsic_color(scene_id).astype(np.float64)
    frame_ids = list_frames(scene_id, stride=frame_stride)
    if max_frames > 0:
        frame_ids = frame_ids[:max_frames]

    used_frames = 0
    for frame_num, frame_id in enumerate(frame_ids, 1):
        pose = load_pose(scene_id, frame_id).astype(np.float64)
        if not is_valid_pose(pose):
            continue
        rgb = load_rgb(scene_id, frame_id)
        height, width = rgb.shape[:2]
        try:
            world_to_camera = np.linalg.inv(pose)
        except np.linalg.LinAlgError:
            continue

        camera = (world_to_camera @ points_h.T).T[:, :3]
        z = camera[:, 2]
        valid_front = z > 0.05
        z_safe = np.where(valid_front, z, 1.0)
        u = np.rint(k_color[0, 0] * camera[:, 0] / z_safe + k_color[0, 2]).astype(np.int64)
        v = np.rint(k_color[1, 1] * camera[:, 1] / z_safe + k_color[1, 2]).astype(np.int64)
        valid = valid_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        vertex_idx = np.flatnonzero(valid)
        if len(vertex_idx) == 0:
            continue

        u_valid = u[vertex_idx]
        v_valid = v[vertex_idx]
        z_valid = z[vertex_idx]
        pixel_id = v_valid * width + u_valid

        zbuffer = np.full(height * width, np.inf, dtype=np.float64)
        np.minimum.at(zbuffer, pixel_id, z_valid)
        visible = z_valid <= zbuffer[pixel_id] + zbuffer_tolerance
        keep = vertex_idx[visible]
        if len(keep) == 0:
            continue

        accum[keep] += rgb[v[keep], u[keep]].astype(np.float64)
        counts[keep] += 1
        used_frames += 1
        if frame_num % 25 == 0:
            print(
                f"    RGB projection {frame_num}/{len(frame_ids)}: "
                f"colored={(counts > 0).sum():,}/{n:,}"
            )

    colors = np.zeros((n, 3), dtype=np.uint8)
    voted = counts > 0
    if voted.any():
        colors[voted] = np.clip(accum[voted] / counts[voted, None], 0, 255).astype(np.uint8)
        missing = np.flatnonzero(~voted)
        if len(missing) > 0:
            tree = cKDTree(points[voted])
            _, nearest = tree.query(points[missing], k=1)
            colors[missing] = colors[voted][nearest]
    else:
        colors[:] = np.array([127, 127, 127], dtype=np.uint8)

    return colors, counts, used_frames


def nearest_scannet20_targets(scene_id: str, points: np.ndarray) -> np.ndarray:
    labels_path = config.SCANNET_ROOT / scene_id / f"{scene_id}_vh_clean_2.labels.ply"
    gt_points, gt_nyu40 = load_scannet_labels(labels_path)
    tree = cKDTree(gt_points.astype(np.float32))
    _, nearest = tree.query(points.astype(np.float32), k=1)
    return nyu40_to_scannet20(gt_nyu40[nearest], ignore_index=-1).astype(np.int32)


def export_scene(scene_id: str, args):
    print(f"\n[PTv3 export] {scene_id}")
    source_path, mesh, points, normals = load_mesh(scene_id, args.mesh_source, args.project_output_root)

    if args.flip_normals:
        normals = -normals
    if args.unit_normals:
        normals = normalize_normals(normals)

    if args.color_source == "mesh":
        colors = mesh_vertex_colors(mesh)
        if colors is None:
            raise RuntimeError(
                f"{source_path} has no usable vertex colors; use --color-source frames"
            )
        color_votes = np.ones(len(points), dtype=np.int32)
        used_frames = 0
    elif args.color_source == "gray":
        colors = np.full((len(points), 3), 127, dtype=np.uint8)
        color_votes = np.zeros(len(points), dtype=np.int32)
        used_frames = 0
    else:
        colors, color_votes, used_frames = project_rgb_colors(
            scene_id,
            points,
            frame_stride=args.frame_stride,
            zbuffer_tolerance=args.zbuffer_tolerance,
            max_frames=args.max_frames,
        )

    segment20 = nearest_scannet20_targets(scene_id, points)
    instance = np.full(len(points), -1, dtype=np.int32)
    source_index = np.arange(len(points), dtype=np.int64)

    split_dir = args.output_root / args.pointcept_split
    out_dir = split_dir / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "coord.npy", points.astype(np.float32))
    np.save(out_dir / "color.npy", colors.astype(np.uint8))
    np.save(out_dir / "normal.npy", normals.astype(np.float32))
    np.save(out_dir / "segment20.npy", segment20.astype(np.int32))
    np.save(out_dir / "instance.npy", instance)
    np.save(out_dir / "source_vertex_index.npy", source_index)
    np.save(out_dir / "color_votes.npy", color_votes)

    # Pointcept ScanNetDataset scans data_root/<split>/*.pth.
    pth_data = {
        "coord": points.astype(np.float32),
        "color": colors.astype(np.float32),
        "normal": normals.astype(np.float32),
        "semantic_gt20": segment20.astype(np.int32),
        "instance_gt": instance.astype(np.int32),
        "scene_id": scene_id,
    }
    pth_path = split_dir / f"{scene_id}.pth"
    torch.save(pth_data, pth_path)

    meta = {
        "scene": scene_id,
        "source_mesh": str(source_path),
        "mesh_source": args.mesh_source,
        "project_output_root": str(args.project_output_root),
        "n_vertices": int(len(points)),
        "pointcept_pth": str(pth_path),
        "normal_flip": bool(args.flip_normals),
        "normal_unit": bool(args.unit_normals),
        "normal_mean": normals.mean(axis=0).tolist(),
        "normal_min": normals.min(axis=0).tolist(),
        "normal_max": normals.max(axis=0).tolist(),
        "color_source": args.color_source,
        "frame_stride": int(args.frame_stride),
        "used_frames": int(used_frames),
        "colored_before_fill": int((color_votes > 0).sum()),
        "colored_before_fill_percent": float(100.0 * (color_votes > 0).sum() / max(len(points), 1)),
        "valid_scannet20_targets": int((segment20 >= 0).sum()),
    }
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2))

    print(
        f"  saved {len(points):,} vertices -> {out_dir}\n"
        f"  Pointcept .pth -> {pth_path}\n"
        f"  source={args.mesh_source} | color={args.color_source} | "
        f"valid targets={meta['valid_scannet20_targets']:,}"
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export OCC3D reconstructed meshes for optional Pointcept/PTv3 experiments."
    )
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--project-output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--split", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/pointcept_ptv3_occ3d50"))
    parser.add_argument("--pointcept-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--mesh-source", choices=sorted(MESH_FILES), default="single_poisson_trimmed")
    parser.add_argument("--color-source", choices=["frames", "mesh", "gray"], default="frames")
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all selected frames")
    parser.add_argument("--zbuffer-tolerance", type=float, default=0.06)
    parser.add_argument("--flip-normals", action="store_true")
    parser.add_argument("--unit-normals", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.project_output_root.resolve()
    args.project_output_root = args.project_output_root.resolve()
    args.output_root = args.output_root.resolve()

    scenes = read_split(args.split)

    print("Export OCC3D meshes for optional Pointcept/PTv3")
    print(f"ScanNet root       : {config.SCANNET_ROOT}")
    print(f"Project output root: {args.project_output_root}")
    print(f"Pointcept root out : {args.output_root}")
    print(f"Pointcept split    : {args.pointcept_split}")
    print(f"Mesh source        : {args.mesh_source}")
    print(f"Scenes             : {len(scenes)}")

    start = time.time()
    summary = {}
    for scene in scenes:
        try:
            summary[scene] = export_scene(scene, args)
        except Exception as exc:
            summary[scene] = {"error": str(exc)}
            print(f"  ERROR {scene}: {exc}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / f"export_summary_{args.pointcept_split}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    n_ok = sum("error" not in value for value in summary.values())

    print(f"\nDONE in {(time.time() - start) / 60:.1f} min: {n_ok}/{len(scenes)} scenes")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
