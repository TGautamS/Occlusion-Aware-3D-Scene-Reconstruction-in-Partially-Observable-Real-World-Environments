#!/usr/bin/env python3
"""Export ScanNet coarse semantic blocks for PointNeXt-lite training.

The script samples local kNN blocks from reconstructed baseline meshes (recommended)
or GT meshes. Labels are assigned from ScanNet 3D GT labels using nearest-neighbor
matching. Old SegFormer and 3D ML scripts are untouched.

Output layout:
    outputs/pointnext_lite_blocks/
      train/*.npz
      val/*.npz
      test/*.npz
      metadata.json

Each NPZ contains:
    pos:    (N, 3) local normalized xyz used for kNN grouping
    x:      (N, C) per-point features from semantics.semantic3d_features
    y:      (N,) labels in [0..4]
    index:  (N,) source vertex indices
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from semantics.semantic3d_features import (
    FEATURE_NAMES,
    TRAIN_CLASS_IDS,
    TRAIN_CLASS_NAMES,
    extract_features,
    load_gt_mesh,
    load_gt_vertices_and_labels,
    nearest_gt_labels,
    scene_geometry_context,
)


def read_split(path: Path):
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def mesh_path_for_scene(scene_id: str, source: str) -> Optional[Path]:
    mesh_dir = config.scene_out(scene_id, "mesh")
    geom_dir = config.scene_out(scene_id, "geometry")
    mapping = {
        "baseline_mesh": mesh_dir / "baseline_sparse_only.ply",
        "single_poisson_trimmed": mesh_dir / "single_poisson_mesh_trimmed.ply",
        "single_poisson": mesh_dir / "single_poisson_mesh.ply",
        "semantic_mesh_trimmed": mesh_dir / "semantic_mesh_trimmed.ply",
        "semantic_mesh": mesh_dir / "semantic_mesh.ply",
        "baseline_cloud": geom_dir / "baseline_sparse_only.ply",
        "fused_cloud": geom_dir / "fused_cloud.ply",
    }
    p = mapping.get(source)
    return p if p is not None and p.exists() else None


def load_mesh_or_cloud(scene_id: str, source: str, fallback_gt: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if source == "gt_mesh":
        mesh = load_gt_mesh(scene_id)
        pts = np.asarray(mesh.vertices).astype(np.float32)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        normals = np.asarray(mesh.vertex_normals).astype(np.float32)
        gt_verts, labels = load_gt_vertices_and_labels(scene_id)
        if len(labels) != len(pts):
            labels = nearest_gt_labels(scene_id, pts, k=1)
        return pts, normals, labels.astype(np.uint8), "gt_mesh"

    p = mesh_path_for_scene(scene_id, source)
    if p is None:
        if not fallback_gt:
            raise FileNotFoundError(f"Missing {source} for {scene_id}")
        print(f"  [export-pn] {scene_id}: missing {source}; fallback to GT mesh")
        return load_mesh_or_cloud(scene_id, "gt_mesh", fallback_gt=False)

    mesh = o3d.io.read_triangle_mesh(str(p))
    if mesh is not None and len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
        pts = np.asarray(mesh.vertices).astype(np.float32)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        normals = np.asarray(mesh.vertex_normals).astype(np.float32)
    else:
        pcd = o3d.io.read_point_cloud(str(p))
        pts = np.asarray(pcd.points).astype(np.float32)
        if len(pts) == 0:
            raise RuntimeError(f"Empty cloud/mesh: {p}")
        if not pcd.has_normals():
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        normals = np.asarray(pcd.normals).astype(np.float32)

    labels = nearest_gt_labels(scene_id, pts, k=1).astype(np.uint8)
    return pts, normals, labels, source


def local_block(points, features, labels, center_idx, tree, num_points: int, rng: np.random.Generator):
    n = len(points)
    k = min(num_points, n)
    _, idx = tree.query(points[center_idx], k=k)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    if len(idx) < num_points:
        pad = rng.choice(idx, size=num_points - len(idx), replace=True)
        idx = np.concatenate([idx, pad])
    elif len(idx) > num_points:
        idx = idx[:num_points]

    block_pts = points[idx].astype(np.float32)
    center = block_pts.mean(axis=0, keepdims=True)
    pos = block_pts - center
    scale = float(np.percentile(np.linalg.norm(pos, axis=1), 95))
    scale = max(scale, 1e-3)
    pos = (pos / scale).astype(np.float32)
    x = features[idx].astype(np.float32)
    y = labels[idx].astype(np.int64)
    return pos, x, y, idx


def choose_centers(labels, n_blocks: int, rng: np.random.Generator):
    centers = []
    classes = [int(c) for c in TRAIN_CLASS_IDS]
    per_cls = max(1, n_blocks // len(classes))
    for cls in classes:
        idx = np.where(labels == cls)[0]
        if len(idx) == 0:
            continue
        take = min(per_cls, n_blocks - len(centers))
        centers.extend(rng.choice(idx, size=take, replace=len(idx) < take).tolist())
    valid = np.where(np.isin(labels, TRAIN_CLASS_IDS))[0]
    while len(centers) < n_blocks and len(valid) > 0:
        centers.append(int(rng.choice(valid)))
    rng.shuffle(centers)
    return centers[:n_blocks]


def export_split(split_name: str, split_path: Path, out_root: Path, args, rng):
    scenes = read_split(split_path)
    out_dir = out_root / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_blocks = args.blocks_train if split_name == "train" else args.blocks_eval

    summary = {}
    for scene in scenes:
        print(f"\n[export-pn] {split_name}: {scene}")
        try:
            pts, normals, labels, used_source = load_mesh_or_cloud(scene, args.source, args.fallback_gt_mesh)
            valid = np.isin(labels, TRAIN_CLASS_IDS)
            if valid.sum() < args.num_points:
                print(f"  skip: too few valid labeled points ({valid.sum()})")
                continue

            ctx = scene_geometry_context(pts)
            features = extract_features(pts, normals, context=ctx)
            tree = cKDTree(pts)
            centers = choose_centers(labels, n_blocks, rng)
            class_counts_total = {config.CLASS_NAMES[int(c)]: int((labels == c).sum()) for c in TRAIN_CLASS_IDS}

            written = 0
            for b, cidx in enumerate(centers):
                pos, x, y, idx = local_block(pts, features, labels, cidx, tree, args.num_points, rng)
                # Avoid nearly single-class empty/unknown blocks.
                if not np.isin(y, TRAIN_CLASS_IDS).any():
                    continue
                out_path = out_dir / f"{scene}_block{b:04d}.npz"
                np.savez_compressed(
                    out_path,
                    pos=pos,
                    x=x,
                    y=y.astype(np.int64),
                    index=idx.astype(np.int64),
                    scene_id=np.array(scene),
                    source=np.array(used_source),
                )
                written += 1
            summary[scene] = {
                "source": used_source,
                "n_points": int(len(pts)),
                "blocks": int(written),
                "class_counts_total": class_counts_total,
            }
            print(f"  wrote {written} blocks from {len(pts):,} vertices; source={used_source}")
        except Exception as e:
            summary[scene] = {"error": str(e)}
            print(f"  ERROR: {e}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/home/lodestargpu/Gautam/occ3d/scannet/scans"))
    parser.add_argument("--train-split", type=Path, default=Path("splits/train_20.txt"))
    parser.add_argument("--val-split", type=Path, default=Path("splits/val_5.txt"))
    parser.add_argument("--test-split", type=Path, default=Path("splits/test_15.txt"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/pointnext_lite_blocks"))
    parser.add_argument("--source", choices=["baseline_mesh", "gt_mesh", "baseline_cloud", "fused_cloud", "single_poisson", "single_poisson_trimmed", "semantic_mesh", "semantic_mesh_trimmed"], default="baseline_mesh")
    parser.add_argument("--fallback-gt-mesh", action="store_true")
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--blocks-train", type=int, default=96)
    parser.add_argument("--blocks-eval", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config.SCANNET_ROOT = args.scannet_root
    rng = np.random.default_rng(args.seed)
    args.out_root.mkdir(parents=True, exist_ok=True)

    print("Export PointNeXt-lite blocks")
    print(f"ScanNet root: {config.SCANNET_ROOT}")
    print(f"Output root:  {args.out_root}")
    print(f"Source:       {args.source}")
    print(f"Num points:   {args.num_points}")

    payload = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "feature_names": FEATURE_NAMES,
        "class_ids": [int(c) for c in TRAIN_CLASS_IDS],
        "class_names": TRAIN_CLASS_NAMES,
        "splits": {},
    }
    payload["splits"]["train"] = export_split("train", args.train_split, args.out_root, args, rng)
    payload["splits"]["val"] = export_split("val", args.val_split, args.out_root, args, rng)
    payload["splits"]["test"] = export_split("test", args.test_split, args.out_root, args, rng)

    with open(args.out_root / "metadata.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved metadata -> {args.out_root / 'metadata.json'}")


if __name__ == "__main__":
    main()
