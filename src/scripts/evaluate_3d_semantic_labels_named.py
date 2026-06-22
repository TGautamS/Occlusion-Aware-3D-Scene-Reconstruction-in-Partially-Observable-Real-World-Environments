#!/usr/bin/env python3
"""
Evaluate any named OCC3D 3D semantic label file without overwriting old outputs.

This is intended for projection/SegFormer tuning experiments where labels are
saved with names such as:

    point_labels_ft_conf05_dt010_s5.npy
    point_labels_weighted.npy
    point_labels_weighted_refined.npy

The script reads:

    outputs/geometry_sparse_stride10/<scene>/geometry/baseline_sparse_only.ply
    outputs/geometry_sparse_stride10/<scene>/semantics/<labels-name>
    scannet/scans/<scene>/<scene>_vh_clean_2.labels.ply

and writes aggregate CSV/JSON files under results/ by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from eval.semantic_metrics import eval_semantic_vs_gt, eval_semantic_vs_gt_5class
from semantics.class_mapping import CLASS_NAMES_5, CLASS_NAMES_6, UNKNOWN_ID


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def load_geometry_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    candidates = [
        output_root / scene_id / "geometry" / "baseline_sparse_only.ply",
        output_root / scene_id / "geometry" / "fused_cloud.ply",
        output_root / scene_id / "geometry" / "fused.ply",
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


def load_labels(labels_path: Path, n_points: int) -> np.ndarray:
    if not labels_path.exists():
        raise FileNotFoundError(f"Label file not found: {labels_path}")

    labels = np.load(labels_path)
    labels = np.asarray(labels).reshape(-1).astype(np.int64)

    if len(labels) != n_points:
        raise ValueError(
            f"Label count does not match point count: labels={len(labels)}, points={n_points}, file={labels_path}"
        )

    labels = labels.copy()
    labels[(labels < 0) | (labels > UNKNOWN_ID)] = UNKNOWN_ID
    return labels.astype(np.uint8)


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return value


def mean(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not valid:
        return None
    return float(np.mean(valid))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def flatten_metrics(prefix: str, metrics: dict[str, Any], class_names: list[str]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    row[f"{prefix}_overall_accuracy"] = safe_float(metrics.get("overall_accuracy"))
    row[f"{prefix}_mean_iou"] = safe_float(metrics.get("mean_iou"))

    if "n_valid" in metrics:
        row[f"{prefix}_n_valid"] = metrics.get("n_valid")

    per_iou = metrics.get("per_class_iou", {}) or {}
    for class_name in class_names:
        row[f"{prefix}_iou_{class_name}"] = safe_float(per_iou.get(class_name))

    return row


def evaluate_scene(
    scene_id: str,
    scannet_root: Path,
    output_root: Path,
    labels_name: str,
    k: int,
) -> dict[str, Any]:
    cloud, cloud_path = load_geometry_cloud(output_root, scene_id)
    points = np.asarray(cloud.points).astype(np.float32)

    labels_path = output_root / scene_id / "semantics" / labels_name
    labels = load_labels(labels_path, n_points=len(points))

    gt_labels_path = scannet_root / scene_id / f"{scene_id}_vh_clean_2.labels.ply"
    if not gt_labels_path.exists():
        raise FileNotFoundError(f"GT labels not found: {gt_labels_path}")

    metrics6 = eval_semantic_vs_gt(points, labels, gt_labels_path, k=k)
    metrics5 = eval_semantic_vs_gt_5class(points, labels, gt_labels_path, k=k)

    class_counts = {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES_6)}

    row: dict[str, Any] = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "gt_labels_path": str(gt_labels_path),
        "n_points": int(len(points)),
        "unknown_rate": float((labels == UNKNOWN_ID).mean()) if len(labels) else None,
    }
    row.update({f"pred_count_{name}": class_counts[name] for name in CLASS_NAMES_6})
    row.update(flatten_metrics("occ3d6", metrics6, CLASS_NAMES_6))
    row.update(flatten_metrics("occ3d5", metrics5, CLASS_NAMES_5))

    return row


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]

    metric_keys = [
        "unknown_rate",
        "occ3d6_overall_accuracy",
        "occ3d6_mean_iou",
        "occ3d5_overall_accuracy",
        "occ3d5_mean_iou",
    ]
    for class_name in CLASS_NAMES_6:
        metric_keys.append(f"occ3d6_iou_{class_name}")
    for class_name in CLASS_NAMES_5:
        metric_keys.append(f"occ3d5_iou_{class_name}")

    out: dict[str, Any] = {
        "n_scenes": len(rows),
        "n_ok": len(ok),
        "n_failed": len(rows) - len(ok),
    }

    for key in metric_keys:
        out[f"mean_{key}"] = mean([safe_float(r.get(key)) for r in ok])

    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate any named OCC3D 3D semantic label file."
    )
    parser.add_argument("--scene-list", type=Path, default=Path("splits/val_8.txt"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--labels-name", required=True, help="Label filename inside <scene>/semantics/.")
    parser.add_argument("--run-name", default=None, help="Name used for output CSV/JSON files.")
    parser.add_argument("--k", type=int, default=1, help="Nearest-neighbor k for GT matching. Default: 1.")
    parser.add_argument("--results-root", type=Path, default=Path("results/segformer_3d_tuning"))
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    scenes = read_scene_list(args.scene_list)

    run_name = args.run_name or Path(args.labels_name).stem
    args.results_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    failed: list[str] = []

    print("============================================================")
    print("OCC3D named 3D semantic label evaluation")
    print("============================================================")
    print(f"Scene list  : {args.scene_list}")
    print(f"Scenes      : {len(scenes)}")
    print(f"Labels name : {args.labels_name}")
    print(f"Run name    : {run_name}")

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")
        try:
            row = evaluate_scene(
                scene_id=scene_id,
                scannet_root=args.scannet_root,
                output_root=args.output_root,
                labels_name=args.labels_name,
                k=args.k,
            )
            rows.append(row)
            print(
                f"[ok] 6-oAcc={row['occ3d6_overall_accuracy']:.4f}, "
                f"6-mIoU={row['occ3d6_mean_iou']:.4f}, "
                f"5-oAcc={row['occ3d5_overall_accuracy']:.4f}, "
                f"5-mIoU={row['occ3d5_mean_iou']:.4f}"
            )
        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            rows.append({"scene": scene_id, "status": "failed", "error": str(exc)})
            if args.stop_on_error:
                raise

    summary = {
        "config": {
            "scene_list": str(args.scene_list),
            "scannet_root": str(args.scannet_root),
            "output_root": str(args.output_root),
            "labels_name": args.labels_name,
            "run_name": run_name,
            "k": args.k,
        },
        "failed_scenes": failed,
        "aggregate": aggregate(rows),
        "scenes": rows,
    }

    csv_path = args.results_root / f"semantic3d_eval_{run_name}.csv"
    json_path = args.results_root / f"semantic3d_eval_{run_name}.json"
    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Evaluation finished")
    print("============================================================")
    print(json.dumps(summary["aggregate"], indent=2))
    print(f"CSV : {csv_path}")
    print(f"JSON: {json_path}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
