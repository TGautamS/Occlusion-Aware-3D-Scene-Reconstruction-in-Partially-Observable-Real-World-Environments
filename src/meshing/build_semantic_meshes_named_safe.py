#!/usr/bin/env python3
"""
Safe named semantic mesh builder for OCC3D tuning outputs.

Why this file exists
--------------------
The original semantic mesh builder uses a convex-hull plane meshing step. Some
ScanNet scenes contain nearly coplanar / lower-dimensional plane inliers that can
trigger a native Qhull crash inside Open3D. Python cannot catch that kind of
segmentation fault.

This safe variant avoids Qhull completely for structural classes. Instead of
triangulating a convex hull, it creates a conservative rectangular plane patch
from the projected inlier footprint. This is sufficient for the semantic-mesh
ablation/visualization step and prevents the run from crashing on scenes such as
scene0340_01.

It does not change old files unless you choose the same run name. Outputs are
run-specific:

    outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh_<run-name>.ply
    outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh_<run-name>_trimmed.ply
    outputs/geometry_sparse_stride10/<scene>/eval/semantic_mesh_ablation_<run-name>.json
"""

from __future__ import annotations

import argparse
import copy
import json
import re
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
from meshing.semantic_split import split_by_class
from meshing.visibility_trim import visibility_trim
from semantics.class_mapping import CLASS_NAMES_6, UNKNOWN_ID
from semantics.lift_labels import colorize_labels


def safe_name(name: str) -> str:
    name = name.strip().replace(".", "_").replace("/", "_")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "run"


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
        scene_root(output_root, scene_id) / "geometry" / "fused.ply",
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
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)
    normals = np.asarray(pcd.normals)
    if normals.shape[0] != len(pcd.points):
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)
        normals = np.asarray(pcd.normals)
    return normals.astype(np.float32)


def load_labels(output_root: Path, scene_id: str, labels_name: str) -> tuple[np.ndarray, Path]:
    labels_path = scene_root(output_root, scene_id) / "semantics" / labels_name
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing semantic labels: {labels_path}")
    labels = np.asarray(np.load(labels_path)).reshape(-1).astype(np.int64)
    labels[(labels < 0) | (labels >= len(CLASS_NAMES_6))] = UNKNOWN_ID
    return labels.astype(np.uint8), labels_path


def load_grid(output_root: Path, scene_id: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], float, Path]:
    grid_path = scene_root(output_root, scene_id) / "occupancy" / "grid_3d.npz"
    if not grid_path.exists():
        raise FileNotFoundError(f"Missing occupancy grid: {grid_path}")
    grid = np.load(grid_path)
    state_flat = grid["state"].reshape(-1).astype(np.int8)
    origin = grid["origin"].astype(np.float32)
    dims = tuple(int(x) for x in grid["dims"])
    voxel = float(grid["voxel"])
    return state_flat, origin, dims, voxel, grid_path


def color_mesh(mesh: o3d.geometry.TriangleMesh, class_id: int) -> o3d.geometry.TriangleMesh:
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return mesh
    color = colorize_labels(np.full(n_verts, class_id, np.uint8)) / 255.0
    mesh.vertex_colors = o3d.utility.Vector3dVector(color)
    return mesh


def save_mesh(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(mesh.vertices) > 0:
        mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), mesh)


def plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) + 1e-12)

    # Pick a stable vector not parallel to the normal.
    if abs(float(n[2])) < 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    u = np.cross(n, ref)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(n, u)
    v = v / (np.linalg.norm(v) + 1e-12)
    return u, v


def safe_plane_patch_mesh(
    plane_eq: np.ndarray | list[float],
    inlier_pcd: o3d.geometry.PointCloud,
    class_id: int,
    pad: float = 0.05,
    min_span: float = 0.05,
) -> o3d.geometry.TriangleMesh:
    """Create a rectangular plane patch without Qhull.

    The old path used Open3D's convex hull on coplanar 3D points. This can call
    Qhull and can segfault on degenerate inlier sets. This function projects
    inliers to a local 2D basis and uses the min/max extents to make two
    triangles. It uses no Qhull.
    """
    pts = np.asarray(inlier_pcd.points, dtype=np.float64)
    if len(pts) < 10:
        return o3d.geometry.TriangleMesh()

    plane_eq = np.asarray(plane_eq, dtype=np.float64).reshape(-1)
    if plane_eq.size < 4:
        return o3d.geometry.TriangleMesh()

    n = plane_eq[:3]
    norm = np.linalg.norm(n)
    if not np.isfinite(norm) or norm < 1e-9:
        return o3d.geometry.TriangleMesh()
    n = n / norm
    d = float(plane_eq[3]) / norm

    # Project inlier points exactly onto the fitted plane.
    offsets = pts @ n + d
    projected = pts - offsets[:, None] * n

    center = np.median(projected, axis=0)
    u, v = plane_basis(n)
    rel = projected - center[None, :]
    cu = rel @ u
    cv = rel @ v

    u0, u1 = float(np.min(cu)) - pad, float(np.max(cu)) + pad
    v0, v1 = float(np.min(cv)) - pad, float(np.max(cv)) + pad

    if not all(np.isfinite([u0, u1, v0, v1])):
        return o3d.geometry.TriangleMesh()
    if (u1 - u0) < min_span or (v1 - v0) < min_span:
        return o3d.geometry.TriangleMesh()

    verts = np.stack(
        [
            center + u0 * u + v0 * v,
            center + u1 * u + v0 * v,
            center + u1 * u + v1 * v,
            center + u0 * u + v1 * v,
        ],
        axis=0,
    ).astype(np.float64)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32))
    mesh.compute_vertex_normals()
    return color_mesh(mesh, class_id)


def is_3d_enough(points: np.ndarray, min_extent: float = 0.02) -> bool:
    if len(points) < 50:
        return False
    pts = np.asarray(points, dtype=np.float64)
    if not np.isfinite(pts).all():
        return False
    extent = np.ptp(pts, axis=0)
    if float(np.max(extent)) < min_extent:
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    try:
        _, s, _ = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return False
    if len(s) < 3:
        return False
    # Avoid very degenerate clusters. This prevents unstable Poisson calls.
    return bool(s[2] > 1e-5 * max(s[0], 1e-12))


def safe_poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    class_id: int,
    depth: int | None = None,
    trim_quant: float | None = None,
) -> o3d.geometry.TriangleMesh:
    depth = depth or int(getattr(config, "POISSON_DEPTH", 8))
    trim_quant = float(trim_quant if trim_quant is not None else getattr(config, "POISSON_TRIM_QUANT", 0.05))

    if len(pcd.points) < 50:
        return o3d.geometry.TriangleMesh()

    pts = np.asarray(pcd.points)
    if not is_3d_enough(pts):
        return o3d.geometry.TriangleMesh()

    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)

    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    except Exception:
        return o3d.geometry.TriangleMesh()

    densities = np.asarray(densities)
    if len(densities) > 0 and len(densities) == len(mesh.vertices):
        cutoff = np.quantile(densities, trim_quant)
        mesh.remove_vertices_by_mask(densities < cutoff)

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        return o3d.geometry.TriangleMesh()

    mesh.compute_vertex_normals()
    return color_mesh(mesh, class_id)


def build_semantic_mesh_safe(parts: dict[str, dict[str, Any]]) -> tuple[o3d.geometry.TriangleMesh, dict[str, o3d.geometry.TriangleMesh], dict[str, Any]]:
    merged = o3d.geometry.TriangleMesh()
    subs: dict[str, o3d.geometry.TriangleMesh] = {}
    build_summary: dict[str, Any] = {}

    for cls_name, content in parts.items():
        cls_id = config.CLASS_NAMES.index(cls_name)
        cls_mesh = o3d.geometry.TriangleMesh()
        n_elements = 0
        n_nonempty = 0

        if "planes" in content:
            for entry in content["planes"]:
                n_elements += 1
                m = safe_plane_patch_mesh(entry["plane"], entry["inlier_pcd"], class_id=cls_id)
                if len(m.vertices) > 0 and len(m.triangles) > 0:
                    cls_mesh += m
                    n_nonempty += 1
        elif "clusters" in content:
            for cl in content["clusters"]:
                n_elements += 1
                m = safe_poisson_mesh(cl, class_id=cls_id)
                if len(m.vertices) > 0 and len(m.triangles) > 0:
                    cls_mesh += m
                    n_nonempty += 1

        if len(cls_mesh.vertices) > 0:
            cls_mesh.compute_vertex_normals()
        cls_mesh = color_mesh(cls_mesh, cls_id)
        subs[cls_name] = cls_mesh
        merged += cls_mesh

        build_summary[cls_name] = {
            "input_elements": int(n_elements),
            "nonempty_mesh_elements": int(n_nonempty),
            "vertices": int(len(cls_mesh.vertices)),
            "triangles": int(len(cls_mesh.triangles)),
        }

    if len(merged.vertices) > 0:
        merged.compute_vertex_normals()
    return merged, subs, build_summary


def summarize_parts(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for class_name, content in parts.items():
        if "planes" in content:
            planes = content["planes"]
            summary[class_name] = {
                "type": "planes",
                "n_planes": int(len(planes)),
                "n_points": int(sum(p.get("n_inliers", 0) for p in planes)),
            }
        elif "clusters" in content:
            clusters = content["clusters"]
            summary[class_name] = {
                "type": "clusters",
                "n_clusters": int(len(clusters)),
                "n_points": int(sum(len(c.points) for c in clusters)),
            }
        else:
            summary[class_name] = {"type": "empty", "n_points": 0}
    return summary


def evaluate_meshes(scene_id: str, meshes: dict[str, o3d.geometry.TriangleMesh]) -> dict[str, Any]:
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
                f"[eval] {name:<35} "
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


def f1_from_metrics(metrics: dict[str, Any], name: str) -> float | None:
    item = metrics.get(name)
    if not isinstance(item, dict) or "trimmed" not in item:
        return None
    try:
        return float(item["trimmed"]["f1"])
    except Exception:
        return None


def compute_deltas(metrics: dict[str, Any], semantic_key: str, semantic_trim_key: str) -> dict[str, Any]:
    single = f1_from_metrics(metrics, "single_poisson")
    single_trim = f1_from_metrics(metrics, "single_poisson_trimmed")
    sem = f1_from_metrics(metrics, semantic_key)
    sem_trim = f1_from_metrics(metrics, semantic_trim_key)
    out: dict[str, Any] = {}
    if single is not None and single_trim is not None:
        out["visibility_trim_delta_f1"] = single_trim - single
    if single is not None and sem is not None:
        out["semantic_named_delta_f1_untrimmed"] = sem - single
    if single_trim is not None and sem_trim is not None:
        out["semantic_named_delta_f1_trimmed"] = sem_trim - single_trim
    return out


def process_scene(
    scene_id: str,
    output_root: Path,
    labels_name: str,
    run_name: str,
    force: bool,
    skip_visibility_trim: bool,
) -> dict[str, Any]:
    t0 = time.time()
    root = scene_root(output_root, scene_id)
    mesh_dir = root / "mesh"
    eval_dir = root / "eval"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    semantic_key = f"semantic_mesh_{run_name}"
    semantic_trim_key = f"semantic_mesh_{run_name}_trimmed"

    semantic_mesh_path = mesh_dir / f"{semantic_key}.ply"
    semantic_trimmed_path = mesh_dir / f"{semantic_trim_key}.ply"
    eval_path = eval_dir / f"semantic_mesh_ablation_{run_name}.json"

    if eval_path.exists() and semantic_mesh_path.exists() and not force:
        print(f"[SKIP] {scene_id}: safe named semantic mesh already exists")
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
        raise ValueError(f"Label count does not match point count: labels={len(labels)}, points={len(points)}")

    print(f"[mesh-safe] scene : {scene_id}")
    print(f"[mesh-safe] cloud : {cloud_path}")
    print(f"[mesh-safe] labels: {labels_path}")
    print(f"[mesh-safe] run   : {run_name}")

    class_counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES_6)}
    if int((labels == UNKNOWN_ID).sum()) == len(labels):
        raise RuntimeError(f"All labels are unknown for {scene_id}; cannot build semantic mesh.")

    parts = split_by_class(points, labels, normals)
    parts_summary = summarize_parts(parts)

    build_start = time.time()
    semantic_mesh, sub_meshes, build_summary = build_semantic_mesh_safe(parts)
    build_time = time.time() - build_start

    save_mesh(semantic_mesh, semantic_mesh_path)
    print(f"[mesh-safe] saved -> {semantic_mesh_path}")

    submesh_paths = {}
    for class_name, submesh in sub_meshes.items():
        if submesh is None or len(submesh.vertices) == 0:
            continue
        sub_path = mesh_dir / f"{semantic_key}_{class_name}.ply"
        save_mesh(submesh, sub_path)
        submesh_paths[class_name] = str(sub_path)

    semantic_trimmed = None
    if not skip_visibility_trim and len(semantic_mesh.vertices) > 0:
        state_flat, origin, dims, voxel, grid_path = load_grid(output_root, scene_id)
        print(f"[mesh-safe] occupancy grid: {grid_path}")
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
            print(f"[mesh-safe] saved -> {semantic_trimmed_path}")

    mesh_variants: dict[str, o3d.geometry.TriangleMesh] = {}
    single_path = mesh_dir / "single_poisson_mesh.ply"
    single_trimmed_path = mesh_dir / "single_poisson_mesh_trimmed.ply"
    if single_path.exists():
        mesh_variants["single_poisson"] = o3d.io.read_triangle_mesh(str(single_path))
    if single_trimmed_path.exists():
        mesh_variants["single_poisson_trimmed"] = o3d.io.read_triangle_mesh(str(single_trimmed_path))
    mesh_variants[semantic_key] = semantic_mesh
    if semantic_trimmed is not None and len(semantic_trimmed.vertices) > 0:
        mesh_variants[semantic_trim_key] = semantic_trimmed

    metrics = evaluate_meshes(scene_id, mesh_variants)
    deltas = compute_deltas(metrics, semantic_key, semantic_trim_key)

    result = {
        "scene": scene_id,
        "status": "ok",
        "builder": "safe_rectangular_plane_patches_no_qhull",
        "run_name": run_name,
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "labels_name": labels_name,
        "semantic_mesh_path": str(semantic_mesh_path),
        "semantic_trimmed_path": str(semantic_trimmed_path) if semantic_trimmed_path.exists() else None,
        "submesh_paths": submesh_paths,
        "class_counts": class_counts,
        "parts_summary": parts_summary,
        "build_summary": build_summary,
        "build_time_sec": float(build_time),
        "runtime_sec": float(time.time() - t0),
        "metrics": metrics,
        "ablation_deltas": deltas,
    }

    eval_path.write_text(json.dumps(result, indent=2))
    print(f"[mesh-safe] saved eval -> {eval_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build safe named semantic OCC3D meshes without Qhull plane hulls.")
    parser.add_argument("--scene-list", type=Path, default=Path("splits/val_8.txt"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--labels-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-visibility-trim", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()
    run_name = safe_name(args.run_name)

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D safe named semantic mesh builder")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"Labels name         : {args.labels_name}")
    print(f"Run name            : {run_name}")
    print(f"Skip visibility trim: {args.skip_visibility_trim}")
    print("Plane meshing       : rectangular projected patch, no Qhull")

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
                run_name=run_name,
                force=args.force,
                skip_visibility_trim=args.skip_visibility_trim,
            )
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
        "config": {
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "scannet_root": str(config.SCANNET_ROOT),
            "output_root": str(config.OUTPUT_ROOT),
            "labels_name": args.labels_name,
            "run_name": run_name,
            "skip_visibility_trim": args.skip_visibility_trim,
            "builder": "safe_rectangular_plane_patches_no_qhull",
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs") / f"build_semantic_meshes_named_safe_{run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Safe named semantic mesh building finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
