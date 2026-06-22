#!/usr/bin/env python3
"""
Build semantic split/merge meshes for OCC3D.

This is the semantic-aware meshing ablation stage.

Input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply
    outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels.npy
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_3d.npz
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh.ply
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh_trimmed.ply

Output per scene:
    outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh.ply
    outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh_trimmed.ply
    outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh_<class>.ply
    outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_mesh_ablation.json

Ablation variants:
    1. single_poisson
    2. single_poisson_trimmed
    3. semantic_mesh
    4. semantic_mesh_trimmed
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import load_gt_mesh
from eval.mesh_metrics import eval_mesh_vs_gt
from meshing.poisson_merge import build_semantic_mesh
from meshing.semantic_split import split_by_class
from meshing.visibility_trim import visibility_trim
from semantics.class_mapping import CLASS_NAMES_6, UNKNOWN_ID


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


def load_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    candidates = [
        scene_root(output_root, scene_id) / "geometry" / "baseline_sparse_only.ply",
        scene_root(output_root, scene_id) / "geometry" / "fused_cloud.ply",
    ]

    for path in candidates:
        if path.exists():
            pcd = o3d.io.read_point_cloud(str(path))
            if len(pcd.points) > 0:
                return pcd, path

    raise FileNotFoundError(
        f"No point cloud found for {scene_id}. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def ensure_normals(pcd: o3d.geometry.PointCloud) -> np.ndarray:
    if not pcd.has_normals():
        print("[mesh] estimating point-cloud normals...")
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.1,
                max_nn=30,
            )
        )
        pcd.orient_normals_consistent_tangent_plane(50)

    normals = np.asarray(pcd.normals)

    if normals.shape[0] != len(pcd.points):
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.1,
                max_nn=30,
            )
        )
        pcd.orient_normals_consistent_tangent_plane(50)
        normals = np.asarray(pcd.normals)

    return normals.astype(np.float32)


def load_labels(output_root: Path, scene_id: str, labels_name: str) -> tuple[np.ndarray, Path]:
    labels_path = scene_root(output_root, scene_id) / "semantics" / labels_name

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing semantic labels: {labels_path}")

    labels = np.load(labels_path)

    if labels.ndim != 1:
        raise ValueError(f"Expected 1D labels array, got shape {labels.shape}: {labels_path}")

    return labels.astype(np.uint8), labels_path


def load_grid(output_root: Path, scene_id: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, Path]:
    grid_path = scene_root(output_root, scene_id) / "occupancy" / "grid_3d.npz"

    if not grid_path.exists():
        raise FileNotFoundError(f"Missing occupancy grid: {grid_path}")

    grid = np.load(grid_path)

    state = grid["state"]
    state_flat = state.reshape(-1).astype(np.int8)

    origin = grid["origin"].astype(np.float32)
    dims = tuple(int(x) for x in grid["dims"])
    voxel = float(grid["voxel"])

    return state_flat, origin, dims, voxel, grid_path


def save_mesh(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), mesh)


def summarize_parts(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    for class_name, content in parts.items():
        item: dict[str, Any] = {}

        if "planes" in content:
            planes = content["planes"]
            item["type"] = "planes"
            item["n_planes"] = int(len(planes))
            item["n_points"] = int(sum(p.get("n_inliers", 0) for p in planes))

        elif "clusters" in content:
            clusters = content["clusters"]
            item["type"] = "clusters"
            item["n_clusters"] = int(len(clusters))
            item["n_points"] = int(sum(len(c.points) for c in clusters))

        else:
            item["type"] = "empty"
            item["n_points"] = 0

        summary[class_name] = item

    return summary


def evaluate_meshes(
    scene_id: str,
    output_root: Path,
    meshes: dict[str, o3d.geometry.TriangleMesh],
) -> dict[str, Any]:
    """
    Evaluate mesh variants against ScanNet GT mesh.
    """
    metrics: dict[str, Any] = {}

    try:
        gt_mesh = load_gt_mesh(scene_id)
    except Exception as exc:
        return {"error": f"GT mesh load failed: {exc}"}

    for name, mesh in meshes.items():
        if mesh is None or len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            metrics[name] = {
                "error": "empty mesh",
                "n_vertices": int(0 if mesh is None else len(mesh.vertices)),
                "n_triangles": int(0 if mesh is None else len(mesh.triangles)),
            }
            continue

        try:
            result = eval_mesh_vs_gt(mesh, gt_mesh)
            metrics[name] = {
                "trimmed": result["trimmed"],
                "untrimmed": result["untrimmed"],
                "n_vertices": int(len(mesh.vertices)),
                "n_triangles": int(len(mesh.triangles)),
            }

            t = result["trimmed"]
            print(
                f"[eval] {name:<24} "
                f"F1={t['f1']:.4f} "
                f"acc={t['acc'] * 100:.2f}cm "
                f"comp={t['comp'] * 100:.2f}cm "
                f"chamfer={t['chamfer'] * 100:.2f}cm"
            )

        except Exception as exc:
            metrics[name] = {
                "error": str(exc),
                "n_vertices": int(len(mesh.vertices)),
                "n_triangles": int(len(mesh.triangles)),
            }

    return metrics


def compute_ablation_deltas(metrics: dict[str, Any]) -> dict[str, Any]:
    """
    Compute simple delta values for the ablation table.
    """
    def f1(name: str) -> float | None:
        item = metrics.get(name)
        if not isinstance(item, dict):
            return None
        if "trimmed" not in item:
            return None
        return float(item["trimmed"]["f1"])

    single = f1("single_poisson")
    single_trim = f1("single_poisson_trimmed")
    sem = f1("semantic_mesh")
    sem_trim = f1("semantic_mesh_trimmed")

    out: dict[str, Any] = {}

    if single is not None and single_trim is not None:
        out["visibility_trim_delta_f1"] = single_trim - single

    if single is not None and sem is not None:
        out["semantic_split_delta_f1_untrimmed"] = sem - single

    if single_trim is not None and sem_trim is not None:
        out["semantic_split_delta_f1_trimmed"] = sem_trim - single_trim

    return out


def process_scene(
    scene_id: str,
    output_root: Path,
    labels_name: str,
    force: bool,
    skip_visibility_trim: bool,
) -> dict[str, Any]:
    scene_start = time.time()

    root = scene_root(output_root, scene_id)
    mesh_dir = root / "mesh"
    eval_dir = root / "eval"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    semantic_mesh_path = mesh_dir / "semantic_mesh.ply"
    semantic_trimmed_path = mesh_dir / "semantic_mesh_trimmed.ply"
    eval_path = eval_dir / "semantic_mesh_ablation.json"

    if eval_path.exists() and semantic_mesh_path.exists() and not force:
        print(f"[SKIP] {scene_id}: semantic mesh ablation already exists")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "semantic_mesh_path": str(semantic_mesh_path),
            "semantic_trimmed_path": str(semantic_trimmed_path),
            "eval_path": str(eval_path),
        }

    pcd, cloud_path = load_cloud(output_root, scene_id)
    points = np.asarray(pcd.points).astype(np.float32)
    normals = ensure_normals(pcd)

    labels, labels_path = load_labels(output_root, scene_id, labels_name)

    if len(labels) != len(points):
        raise ValueError(
            f"Label count does not match point count for {scene_id}: "
            f"labels={len(labels)}, points={len(points)}"
        )

    print(f"[mesh] scene      : {scene_id}")
    print(f"[mesh] cloud      : {cloud_path}")
    print(f"[mesh] labels     : {labels_path}")
    print(f"[mesh] points     : {len(points):,}")

    class_counts = {}
    print("[mesh] label distribution:")
    for class_id, class_name in enumerate(CLASS_NAMES_6):
        count = int((labels == class_id).sum())
        class_counts[class_name] = count
        print(f"  {class_name:>10}: {count:>10,}")

    unknown_count = int((labels == UNKNOWN_ID).sum())

    if unknown_count == len(labels):
        raise RuntimeError(f"All labels are unknown for {scene_id}; cannot build semantic mesh.")

    print("[mesh] splitting point cloud by semantic class...")
    parts = split_by_class(points, labels, normals)
    parts_summary = summarize_parts(parts)

    for class_name, item in parts_summary.items():
        if item["type"] == "planes":
            print(
                f"  {class_name:>10}: "
                f"{item['n_planes']} planes, {item['n_points']:,} inlier points"
            )
        elif item["type"] == "clusters":
            print(
                f"  {class_name:>10}: "
                f"{item['n_clusters']} clusters, {item['n_points']:,} clustered points"
            )
        else:
            print(f"  {class_name:>10}: empty")

    print("[mesh] building semantic merged mesh...")
    t0 = time.time()
    semantic_mesh, sub_meshes = build_semantic_mesh(parts)
    build_time = time.time() - t0

    print(
        f"[mesh] semantic mesh: "
        f"verts={len(semantic_mesh.vertices):,}, "
        f"tris={len(semantic_mesh.triangles):,}, "
        f"time={build_time:.1f}s"
    )

    save_mesh(semantic_mesh, semantic_mesh_path)
    print(f"[mesh] saved -> {semantic_mesh_path}")

    submesh_paths = {}
    for class_name, submesh in sub_meshes.items():
        if submesh is None or len(submesh.vertices) == 0:
            continue

        sub_path = mesh_dir / f"semantic_mesh_{class_name}.ply"
        save_mesh(submesh, sub_path)
        submesh_paths[class_name] = str(sub_path)

    semantic_trimmed = None

    if not skip_visibility_trim:
        state_flat, origin, dims, voxel, grid_path = load_grid(output_root, scene_id)

        print(f"[mesh] occupancy grid: {grid_path}")
        print("[mesh] applying visibility trim to semantic mesh...")

        semantic_trimmed = copy.deepcopy(semantic_mesh)
        semantic_trimmed = visibility_trim(
            semantic_trimmed,
            state_flat,
            origin,
            dims,
            input_points=points,
            near_thresh=0.10,
            voxel=voxel,
        )

        if len(semantic_trimmed.vertices) > 0:
            save_mesh(semantic_trimmed, semantic_trimmed_path)
            print(f"[mesh] saved -> {semantic_trimmed_path}")
        else:
            print("[mesh] semantic visibility trim produced empty mesh.")

    # Load previous single-Poisson variants for a unified ablation table.
    mesh_variants: dict[str, o3d.geometry.TriangleMesh] = {}

    single_path = mesh_dir / "single_poisson_mesh.ply"
    single_trimmed_path = mesh_dir / "single_poisson_mesh_trimmed.ply"

    if single_path.exists():
        mesh_variants["single_poisson"] = o3d.io.read_triangle_mesh(str(single_path))

    if single_trimmed_path.exists():
        mesh_variants["single_poisson_trimmed"] = o3d.io.read_triangle_mesh(str(single_trimmed_path))

    mesh_variants["semantic_mesh"] = semantic_mesh

    if semantic_trimmed is not None and len(semantic_trimmed.vertices) > 0:
        mesh_variants["semantic_mesh_trimmed"] = semantic_trimmed

    print("[eval] evaluating mesh variants...")
    metrics = evaluate_meshes(scene_id, output_root, mesh_variants)
    deltas = compute_ablation_deltas(metrics)

    if deltas:
        print("[eval] ablation deltas:")
        for key, value in deltas.items():
            print(f"  {key}: {value:+.4f}")

    result = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "labels_name": labels_name,
        "semantic_mesh_path": str(semantic_mesh_path),
        "semantic_trimmed_path": str(semantic_trimmed_path) if semantic_trimmed_path.exists() else None,
        "submesh_paths": submesh_paths,
        "class_counts": class_counts,
        "parts_summary": parts_summary,
        "build_time_sec": float(build_time),
        "runtime_sec": float(time.time() - scene_start),
        "metrics": metrics,
        "ablation_deltas": deltas,
    }

    eval_path.write_text(json.dumps(result, indent=2))
    print(f"[eval] saved -> {eval_path}")

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build semantic split/merge OCC3D meshes."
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
        help="Output root containing geometry, occupancy, and semantic labels.",
    )
    parser.add_argument(
        "--labels-name",
        type=str,
        default="point_labels.npy",
        help=(
            "Label filename inside <scene>/semantics/. "
            "Examples: point_labels.npy, point_labels_ptv3.npy"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if semantic mesh ablation output exists.",
    )
    parser.add_argument(
        "--skip-visibility-trim",
        action="store_true",
        help="Build semantic_mesh.ply only; skip semantic_mesh_trimmed.ply.",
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
    print("OCC3D semantic split/merge mesh builder")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"ScanNet root        : {config.SCANNET_ROOT}")
    print(f"Output root         : {config.OUTPUT_ROOT}")
    print(f"Labels name         : {args.labels_name}")
    print(f"Skip visibility trim: {args.skip_visibility_trim}")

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
                labels_name=args.labels_name,
                force=args.force,
                skip_visibility_trim=args.skip_visibility_trim,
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
            "labels_name": args.labels_name,
            "skip_visibility_trim": args.skip_visibility_trim,
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs/build_semantic_meshes_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Semantic mesh building finished")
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
