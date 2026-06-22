#!/usr/bin/env python3
"""
Build semantic split/merge meshes with run-specific output names.

This is a safe tuning wrapper around the existing semantic meshing components. It
prevents accidental overwriting of:

    semantic_mesh.ply
    semantic_mesh_trimmed.ply
    semantic_mesh_ablation.json

Typical use:

    python meshing/build_semantic_meshes_named.py \
      --scene-list splits/val_8.txt \
      --labels-name point_labels_weighted_refined.npy \
      --run-name weighted_refined

Outputs per scene:

    mesh/semantic_mesh_<run-name>.ply
    mesh/semantic_mesh_<run-name>_trimmed.ply
    eval/semantic_mesh_ablation_<run-name>.json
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
from meshing.poisson_merge import build_semantic_mesh
from meshing.semantic_split import split_by_class
from meshing.visibility_trim import visibility_trim
from semantics.class_mapping import CLASS_NAMES_6, UNKNOWN_ID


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


def save_mesh(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(mesh.vertices) > 0:
        mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(path), mesh)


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
                f"[eval] {name:<30} "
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
        print(f"[SKIP] {scene_id}: named semantic mesh already exists")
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

    print(f"[mesh-named] scene : {scene_id}")
    print(f"[mesh-named] cloud : {cloud_path}")
    print(f"[mesh-named] labels: {labels_path}")
    print(f"[mesh-named] run   : {run_name}")

    class_counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES_6)}
    if int((labels == UNKNOWN_ID).sum()) == len(labels):
        raise RuntimeError(f"All labels are unknown for {scene_id}; cannot build semantic mesh.")

    parts = split_by_class(points, labels, normals)
    parts_summary = summarize_parts(parts)

    build_start = time.time()
    semantic_mesh, sub_meshes = build_semantic_mesh(parts)
    build_time = time.time() - build_start

    save_mesh(semantic_mesh, semantic_mesh_path)
    print(f"[mesh-named] saved -> {semantic_mesh_path}")

    submesh_paths = {}
    for class_name, submesh in sub_meshes.items():
        if submesh is None or len(submesh.vertices) == 0:
            continue
        sub_path = mesh_dir / f"{semantic_key}_{class_name}.ply"
        save_mesh(submesh, sub_path)
        submesh_paths[class_name] = str(sub_path)

    semantic_trimmed = None
    if not skip_visibility_trim:
        state_flat, origin, dims, voxel, grid_path = load_grid(output_root, scene_id)
        print(f"[mesh-named] occupancy grid: {grid_path}")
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
            print(f"[mesh-named] saved -> {semantic_trimmed_path}")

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
        "run_name": run_name,
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "labels_name": labels_name,
        "semantic_mesh_path": str(semantic_mesh_path),
        "semantic_trimmed_path": str(semantic_trimmed_path) if semantic_trimmed_path.exists() else None,
        "submesh_paths": submesh_paths,
        "class_counts": class_counts,
        "parts_summary": parts_summary,
        "build_time_sec": float(build_time),
        "runtime_sec": float(time.time() - t0),
        "metrics": metrics,
        "ablation_deltas": deltas,
    }

    eval_path.write_text(json.dumps(result, indent=2))
    print(f"[mesh-named] saved eval -> {eval_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build named semantic split/merge OCC3D meshes.")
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
    print("OCC3D named semantic mesh builder")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"Labels name         : {args.labels_name}")
    print(f"Run name            : {run_name}")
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
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs") / f"build_semantic_meshes_named_{run_name}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Named semantic mesh building finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
