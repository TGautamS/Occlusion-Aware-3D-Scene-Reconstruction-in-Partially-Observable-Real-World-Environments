#!/usr/bin/env python3
"""
VGGT geometry comparison for OCC3D.

This script runs the existing geometry/vggt_runner.py in a reviewer-facing way:

1. Select ScanNet frames.
2. Run VGGT on RGB windows.
3. Resize VGGT depth to the ScanNet depth resolution.
4. Align VGGT depth to the same sparse depth anchors used by the sparse-depth
   baseline, using robust scale+shift fitting.
5. Unproject the aligned dense VGGT depth with ScanNet intrinsics and GT poses.
6. Fuse/downsample the dense point cloud.
7. Mesh it with the same Open3D Poisson backend used by the main baseline.
8. Evaluate against the ScanNet GT mesh.

Important: this is a comparison/ablation, not the main selected geometry path.
The selected geometry path remains sparse-depth fusion + Open3D Poisson +
visibility trimming. This script writes separate VGGT-named outputs and does not
overwrite the original sparse-depth geometry files.
"""

from __future__ import annotations

import argparse
import csv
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
    load_gt_mesh,
    load_intrinsic_depth,
    load_pose,
    scene_dir,
)
from data.sparse_depth import sample_sparse_depth
from eval.mesh_metrics import eval_mesh_vs_gt
from geometry.vggt_runner import align_scale_robust, run_window, unproject, windows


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


def color_path(scene_id: str, frame_idx: int) -> Path:
    return scene_dir(scene_id) / "color" / f"{frame_idx}.jpg"


def normalize_window_array(arr: Any, item_index: int, name: str) -> np.ndarray | None:
    """Return an HxW array for one frame from common VGGT output layouts."""
    if arr is None:
        return None

    x = np.asarray(arr)

    # Remove batch dimension if present: [1, S, H, W, 1] or [1, S, H, W].
    if x.ndim >= 4 and x.shape[0] == 1:
        x = x[0]

    if x.ndim == 5:
        # Fallback for unusual [B, S, H, W, C] after non-squeezed batch.
        x = x[0]

    if x.ndim == 4:
        if item_index >= x.shape[0]:
            raise IndexError(f"{name}: item_index={item_index} out of range for shape {x.shape}")
        item = x[item_index]
        if item.ndim == 3 and item.shape[-1] == 1:
            item = item[..., 0]
        elif item.ndim == 3 and item.shape[0] == 1:
            item = item[0]
        elif item.ndim == 3:
            item = item[..., 0]
        return item.astype(np.float32)

    if x.ndim == 3:
        # [S, H, W]
        if item_index >= x.shape[0]:
            raise IndexError(f"{name}: item_index={item_index} out of range for shape {x.shape}")
        return x[item_index].astype(np.float32)

    if x.ndim == 2:
        if item_index != 0:
            raise IndexError(f"{name}: one 2D frame but requested item_index={item_index}")
        return x.astype(np.float32)

    raise ValueError(f"Unsupported {name} shape: {x.shape}")


def resize_to_depth_grid(image_like: np.ndarray, depth_shape: tuple[int, int], is_conf: bool = False) -> np.ndarray:
    h, w = depth_shape
    interp = cv2.INTER_LINEAR if not is_conf else cv2.INTER_LINEAR
    out = cv2.resize(image_like.astype(np.float32), (w, h), interpolation=interp)
    return out.astype(np.float32)


def make_dense_mask(
    depth: np.ndarray,
    conf: np.ndarray | None,
    pixel_step: int,
    min_depth: float,
    max_depth: float,
    conf_thresh: float,
) -> np.ndarray:
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)

    if conf is not None and conf_thresh > 0:
        valid &= np.isfinite(conf) & (conf >= conf_thresh)

    if pixel_step > 1:
        stride_mask = np.zeros_like(valid, dtype=bool)
        stride_mask[::pixel_step, ::pixel_step] = True
        valid &= stride_mask

    return valid


def poisson_mesh_from_cloud(
    pcd: o3d.geometry.PointCloud,
    poisson_depth: int,
    trim_quantile: float,
) -> o3d.geometry.TriangleMesh:
    if len(pcd.points) < 100:
        return o3d.geometry.TriangleMesh()

    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=poisson_depth,
    )

    densities_np = np.asarray(densities)
    if len(densities_np) > 0 and trim_quantile > 0:
        cutoff = float(np.quantile(densities_np, trim_quantile))
        mesh.remove_vertices_by_mask(densities_np < cutoff)

    if len(mesh.vertices) > 0:
        mesh.compute_vertex_normals()
    return mesh


def safe_metric_value(metrics: dict[str, Any], key: str) -> float | None:
    try:
        value = float(metrics["trimmed"][key])
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return value


def load_sparse_baseline_metrics(output_root: Path, scene_id: str) -> dict[str, Any] | None:
    path = output_root / scene_id / "eval" / "geometry_single_poisson.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def process_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    n_sparse_per_frame: int,
    sparse_seed: int,
    min_sparse_pixels: int,
    window_size: int | None,
    window_overlap: int | None,
    pixel_step: int,
    max_frames: int | None,
    min_depth: float,
    max_depth: float,
    conf_thresh: float,
    downsample_voxel: float,
    poisson_depth: int,
    poisson_trim_quantile: float,
    force: bool,
) -> dict[str, Any]:
    t0 = time.time()

    geometry_dir = scene_out(output_root, scene_id, "geometry")
    mesh_dir = scene_out(output_root, scene_id, "mesh")
    eval_dir = scene_out(output_root, scene_id, "eval")

    cloud_path = geometry_dir / "vggt_aligned_cloud.ply"
    mesh_path = mesh_dir / "vggt_poisson_mesh.ply"
    eval_path = eval_dir / "geometry_vggt_poisson.json"

    if cloud_path.exists() and mesh_path.exists() and eval_path.exists() and not force:
        print(f"[SKIP] {scene_id}: VGGT comparison already exists")
        return json.loads(eval_path.read_text())

    k_depth = load_intrinsic_depth(scene_id)
    frame_indices = list_frames(scene_id, stride=frame_stride)
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    win_list = windows(frame_indices, win_size=window_size, overlap=window_overlap)

    print(f"[vggt-compare] scene={scene_id}")
    print(f"[vggt-compare] frames={len(frame_indices)}, windows={len(win_list)}, frame_stride={frame_stride}")
    print(f"[vggt-compare] sparse anchors/frame={n_sparse_per_frame}, pixel_step={pixel_step}")

    all_points: list[np.ndarray] = []
    processed_frames: set[int] = set()
    frame_records: list[dict[str, Any]] = []

    stats: dict[str, Any] = {
        "scene": scene_id,
        "n_candidate_frames": int(len(frame_indices)),
        "n_windows": int(len(win_list)),
        "n_used_frames": 0,
        "n_skipped_invalid_pose": 0,
        "n_skipped_few_sparse": 0,
        "n_skipped_no_points": 0,
        "n_sparse_points_raw": 0,
        "n_vggt_points_raw": 0,
        "errors": [],
    }

    for win_id, win in enumerate(win_list):
        win = [idx for idx in win if idx not in processed_frames]
        if not win:
            continue

        paths = [color_path(scene_id, idx) for idx in win]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            stats["errors"].append(f"window {win_id}: missing color images: {missing[:3]}")
            continue

        try:
            pred = run_window(paths)
        except Exception as exc:
            message = f"window {win_id}: VGGT failed: {exc}"
            print(f"[vggt-compare] {message}")
            stats["errors"].append(message)
            continue

        for item_i, frame_idx in enumerate(win):
            processed_frames.add(frame_idx)
            record: dict[str, Any] = {"frame": int(frame_idx), "window": int(win_id)}

            try:
                pose = load_pose(scene_id, frame_idx)
                if not is_valid_pose(pose):
                    stats["n_skipped_invalid_pose"] += 1
                    record["status"] = "invalid_pose"
                    frame_records.append(record)
                    continue

                depth_gt = load_depth(scene_id, frame_idx).astype(np.float32)
                sparse_depth, sparse_mask = sample_sparse_depth(
                    depth_gt,
                    n=n_sparse_per_frame,
                    seed=sparse_seed + frame_idx,
                )

                n_sparse = int(sparse_mask.sum())
                stats["n_sparse_points_raw"] += n_sparse
                record["n_sparse"] = n_sparse

                if n_sparse < min_sparse_pixels:
                    stats["n_skipped_few_sparse"] += 1
                    record["status"] = "few_sparse"
                    frame_records.append(record)
                    continue

                d_pred = normalize_window_array(pred.get("depth"), item_i, "depth")
                d_pred = resize_to_depth_grid(d_pred, depth_gt.shape, is_conf=False)

                conf = normalize_window_array(pred.get("depth_conf"), item_i, "depth_conf")
                if conf is not None:
                    conf = resize_to_depth_grid(conf, depth_gt.shape, is_conf=True)

                scale, shift = align_scale_robust(d_pred, sparse_depth, sparse_mask)
                d_aligned = scale * d_pred + shift

                dense_mask = make_dense_mask(
                    depth=d_aligned,
                    conf=conf,
                    pixel_step=pixel_step,
                    min_depth=min_depth,
                    max_depth=max_depth,
                    conf_thresh=conf_thresh,
                )

                points = unproject(
                    depth=d_aligned,
                    mask=dense_mask,
                    K=k_depth,
                    T_c2w=pose,
                )

                if len(points) == 0:
                    stats["n_skipped_no_points"] += 1
                    record["status"] = "no_points"
                    frame_records.append(record)
                    continue

                all_points.append(points)
                stats["n_used_frames"] += 1
                stats["n_vggt_points_raw"] += int(len(points))

                record.update(
                    {
                        "status": "ok",
                        "scale": float(scale),
                        "shift": float(shift),
                        "n_dense_points": int(len(points)),
                        "pred_depth_min": float(np.nanmin(d_aligned)),
                        "pred_depth_max": float(np.nanmax(d_aligned)),
                    }
                )
                frame_records.append(record)

                if stats["n_used_frames"] % 20 == 0:
                    print(
                        f"[vggt-compare] used_frames={stats['n_used_frames']} "
                        f"raw_points={stats['n_vggt_points_raw']:,}"
                    )

            except Exception as exc:
                message = f"frame {frame_idx}: {exc}"
                print(f"[vggt-compare] {message}")
                stats["errors"].append(message)
                record["status"] = "error"
                record["error"] = str(exc)
                frame_records.append(record)
                continue

    if not all_points:
        payload = {
            "scene": scene_id,
            "status": "failed_cloud",
            "stats": stats,
            "frame_records": frame_records,
            "runtime_sec": float(time.time() - t0),
        }
        eval_path.write_text(json.dumps(payload, indent=2))
        return payload

    points_np = np.concatenate(all_points, axis=0).astype(np.float32)
    print(f"[vggt-compare] raw dense VGGT points: {len(points_np):,}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_np)

    if downsample_voxel > 0:
        pcd = pcd.voxel_down_sample(downsample_voxel)

    if len(pcd.points) >= 100:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    if len(pcd.points) >= 100:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)

    stats["n_vggt_points_clean"] = int(len(pcd.points))
    o3d.io.write_point_cloud(str(cloud_path), pcd)
    print(f"[vggt-compare] clean cloud: {len(pcd.points):,}")
    print(f"[vggt-compare] saved cloud -> {cloud_path}")

    mesh = poisson_mesh_from_cloud(
        pcd=pcd,
        poisson_depth=poisson_depth,
        trim_quantile=poisson_trim_quantile,
    )
    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    print(f"[vggt-compare] saved mesh -> {mesh_path}")
    print(f"[vggt-compare] verts={len(mesh.vertices):,}, tris={len(mesh.triangles):,}")

    metrics: dict[str, Any]
    try:
        gt_mesh = load_gt_mesh(scene_id)
        metrics = eval_mesh_vs_gt(mesh, gt_mesh)
        trimmed = metrics["trimmed"]
        print(
            f"[vggt-eval] F1={trimmed['f1']:.4f} "
            f"acc={trimmed['acc'] * 100:.2f}cm "
            f"comp={trimmed['comp'] * 100:.2f}cm "
            f"chamfer={trimmed['chamfer'] * 100:.2f}cm"
        )
    except Exception as exc:
        print(f"[vggt-eval] failed: {exc}")
        metrics = {"error": str(exc)}

    sparse_baseline = load_sparse_baseline_metrics(output_root, scene_id)
    sparse_trimmed = None
    if sparse_baseline and isinstance(sparse_baseline.get("metrics"), dict):
        sparse_trimmed = sparse_baseline["metrics"].get("trimmed")

    payload = {
        "scene": scene_id,
        "status": "ok",
        "method": "vggt_aligned_depth_poisson",
        "frame_stride": int(frame_stride),
        "n_sparse_per_frame": int(n_sparse_per_frame),
        "window_size": int(window_size or config.VGGT_WINDOW_SIZE),
        "window_overlap": int(window_overlap if window_overlap is not None else config.VGGT_WINDOW_OVERLAP),
        "pixel_step": int(pixel_step),
        "min_depth": float(min_depth),
        "max_depth": float(max_depth),
        "conf_thresh": float(conf_thresh),
        "downsample_voxel": float(downsample_voxel),
        "poisson_depth": int(poisson_depth),
        "poisson_trim_quantile": float(poisson_trim_quantile),
        "cloud_path": str(cloud_path),
        "mesh_path": str(mesh_path),
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
        "stats": stats,
        "frame_records": frame_records,
        "metrics": metrics,
        "sparse_baseline_trimmed_metrics": sparse_trimmed,
        "runtime_sec": float(time.time() - t0),
    }

    eval_path.write_text(json.dumps(payload, indent=2))
    print(f"[vggt-eval] saved -> {eval_path}")
    return payload


def flatten_summary(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("metrics", {}) if isinstance(row, dict) else {}
    trimmed = metrics.get("trimmed", {}) if isinstance(metrics, dict) else {}
    sparse = row.get("sparse_baseline_trimmed_metrics", {}) if isinstance(row, dict) else {}

    out = {
        "scene": row.get("scene"),
        "status": row.get("status"),
        "vggt_f1": trimmed.get("f1"),
        "vggt_acc_cm": trimmed.get("acc") * 100 if isinstance(trimmed.get("acc"), (int, float)) else None,
        "vggt_comp_cm": trimmed.get("comp") * 100 if isinstance(trimmed.get("comp"), (int, float)) else None,
        "vggt_chamfer_cm": trimmed.get("chamfer") * 100 if isinstance(trimmed.get("chamfer"), (int, float)) else None,
        "sparse_f1": sparse.get("f1") if isinstance(sparse, dict) else None,
        "sparse_acc_cm": sparse.get("acc") * 100 if isinstance(sparse, dict) and isinstance(sparse.get("acc"), (int, float)) else None,
        "sparse_comp_cm": sparse.get("comp") * 100 if isinstance(sparse, dict) and isinstance(sparse.get("comp"), (int, float)) else None,
        "sparse_chamfer_cm": sparse.get("chamfer") * 100 if isinstance(sparse, dict) and isinstance(sparse.get("chamfer"), (int, float)) else None,
        "vggt_clean_points": row.get("stats", {}).get("n_vggt_points_clean") if isinstance(row.get("stats"), dict) else None,
        "runtime_sec": row.get("runtime_sec"),
    }

    if out["vggt_f1"] is not None and out["sparse_f1"] is not None:
        out["delta_f1_vggt_minus_sparse"] = out["vggt_f1"] - out["sparse_f1"]
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean(values: list[Any]) -> float | None:
    xs = []
    for v in values:
        try:
            v = float(v)
        except Exception:
            continue
        if np.isfinite(v):
            xs.append(v)
    if not xs:
        return None
    return float(np.mean(xs))


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    keys = [
        "vggt_f1",
        "vggt_acc_cm",
        "vggt_comp_cm",
        "vggt_chamfer_cm",
        "sparse_f1",
        "sparse_acc_cm",
        "sparse_comp_cm",
        "sparse_chamfer_cm",
        "delta_f1_vggt_minus_sparse",
        "vggt_clean_points",
        "runtime_sec",
    ]
    out: dict[str, Any] = {
        "n_scenes": len(rows),
        "n_ok": len(ok),
        "n_failed": len(rows) - len(ok),
    }
    for key in keys:
        out[f"mean_{key}"] = mean([r.get(key) for r in ok])
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VGGT geometry comparison for OCC3D.")
    parser.add_argument("--scene-list", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--n-sparse-per-frame", type=int, default=500)
    parser.add_argument("--sparse-seed", type=int, default=42)
    parser.add_argument("--min-sparse-pixels", type=int, default=50)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--window-overlap", type=int, default=None)
    parser.add_argument("--pixel-step", type=int, default=4, help="Use every Nth pixel from aligned VGGT depth to control cloud size.")
    parser.add_argument("--max-frames", type=int, default=None, help="Debug/smoke-test cap per scene.")
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=8.0)
    parser.add_argument("--conf-thresh", type=float, default=0.0)
    parser.add_argument("--downsample-voxel", type=float, default=0.03)
    parser.add_argument("--poisson-depth", type=int, default=None)
    parser.add_argument("--poisson-trim-quantile", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--results-root", type=Path, default=Path("results/vggt_geometry_compare"))
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)
    config.N_SPARSE_PER_FRAME = int(args.n_sparse_per_frame)
    config.SPARSE_SEED = int(args.sparse_seed)

    poisson_depth = int(args.poisson_depth or config.POISSON_DEPTH)
    poisson_trim_quantile = float(
        args.poisson_trim_quantile if args.poisson_trim_quantile is not None else config.POISSON_TRIM_QUANT
    )

    scenes = read_scene_list(args.scene_list)
    args.results_root.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D VGGT geometry comparison")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"ScanNet root        : {config.SCANNET_ROOT}")
    print(f"Output root         : {config.OUTPUT_ROOT}")
    print(f"Frame stride        : {config.FRAME_STRIDE}")
    print(f"Sparse points/frame : {config.N_SPARSE_PER_FRAME}")
    print(f"Window size         : {args.window_size or config.VGGT_WINDOW_SIZE}")
    print(f"Window overlap      : {args.window_overlap if args.window_overlap is not None else config.VGGT_WINDOW_OVERLAP}")
    print(f"Pixel step          : {args.pixel_step}")
    print(f"Poisson depth       : {poisson_depth}")
    print("Note: VGGT depth is aligned to sparse depth anchors and meshed with the same Poisson backend.")

    full_rows: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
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
                window_size=args.window_size,
                window_overlap=args.window_overlap,
                pixel_step=args.pixel_step,
                max_frames=args.max_frames,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                conf_thresh=args.conf_thresh,
                downsample_voxel=args.downsample_voxel,
                poisson_depth=poisson_depth,
                poisson_trim_quantile=poisson_trim_quantile,
                force=args.force,
            )
            full_rows.append(result)
            flat = flatten_summary(result)
            flat_rows.append(flat)
            if result.get("status") != "ok":
                failed.append(scene_id)
        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            result = {"scene": scene_id, "status": "exception", "error": str(exc)}
            full_rows.append(result)
            flat_rows.append(flatten_summary(result))
            if args.stop_on_error:
                raise

        write_csv(args.results_root / "vggt_geometry_compare_per_scene.csv", flat_rows)
        (args.results_root / "vggt_geometry_compare_summary.json").write_text(
            json.dumps(
                {
                    "config": {
                        "scene_list": str(args.scene_list),
                        "scannet_root": str(config.SCANNET_ROOT),
                        "output_root": str(config.OUTPUT_ROOT),
                        "frame_stride": config.FRAME_STRIDE,
                        "n_sparse_per_frame": config.N_SPARSE_PER_FRAME,
                        "window_size": int(args.window_size or config.VGGT_WINDOW_SIZE),
                        "window_overlap": int(args.window_overlap if args.window_overlap is not None else config.VGGT_WINDOW_OVERLAP),
                        "pixel_step": args.pixel_step,
                        "max_frames": args.max_frames,
                        "min_depth": args.min_depth,
                        "max_depth": args.max_depth,
                        "conf_thresh": args.conf_thresh,
                        "downsample_voxel": args.downsample_voxel,
                        "poisson_depth": poisson_depth,
                        "poisson_trim_quantile": poisson_trim_quantile,
                    },
                    "aggregate": aggregate(flat_rows),
                    "failed_scenes": failed,
                    "scenes": full_rows,
                },
                indent=2,
            )
        )

    summary = aggregate(flat_rows)
    print("\n============================================================")
    print("VGGT geometry comparison finished")
    print("============================================================")
    print(json.dumps(summary, indent=2))
    print(f"CSV : {args.results_root / 'vggt_geometry_compare_per_scene.csv'}")
    print(f"JSON: {args.results_root / 'vggt_geometry_compare_summary.json'}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
