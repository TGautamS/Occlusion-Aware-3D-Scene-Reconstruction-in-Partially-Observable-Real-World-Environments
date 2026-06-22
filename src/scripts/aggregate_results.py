#!/usr/bin/env python3
"""
Aggregate OCC3D results into clean report-ready CSV/JSON tables.

Input root:
    outputs/geometry_sparse_stride10/<scene_id>/

Expected per-scene files:
    eval/geometry_single_poisson.json
    eval/mesh_visibility_trim.json
    eval/semantic_projection_metrics.json
    eval/semantic_mesh_ablation.json
    navigation/navigation_eval.json

Outputs:
    results/occ3d_aggregate/geometry_mesh_summary.csv
    results/occ3d_aggregate/semantic_summary.csv
    results/occ3d_aggregate/navigation_summary.csv
    results/occ3d_aggregate/scene_summary.csv
    results/occ3d_aggregate/final_aggregate_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


MESH_VARIANTS = [
    "single_poisson",
    "single_poisson_trimmed",
    "semantic_mesh",
    "semantic_mesh_trimmed",
]

CLASS_NAMES_6 = [
    "floor",
    "wall",
    "ceiling",
    "platform",
    "object",
    "unknown",
]


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def safe_get(obj: dict[str, Any] | None, keys: list[str], default=None):
    if obj is None:
        return default

    cur: Any = obj

    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]

    return cur


def safe_float(value) -> float | None:
    if value is None:
        return None

    try:
        value = float(value)
    except Exception:
        return None

    if math.isnan(value) or math.isinf(value):
        return None

    return value


def cm(value) -> float | None:
    value = safe_float(value)
    if value is None:
        return None
    return value * 100.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("")
        return

    fieldnames: list[str] = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def mean(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]

    if not valid:
        return None

    return sum(valid) / len(valid)


def collect_mesh_rows(scene: str, root: Path) -> list[dict[str, Any]]:
    """
    Collect mesh metrics for all mesh variants.

    Preferred source:
        eval/semantic_mesh_ablation.json

    Fallbacks:
        eval/mesh_visibility_trim.json
        eval/geometry_single_poisson.json
    """
    scene_root = root / scene

    semantic_ablation = load_json(scene_root / "eval" / "semantic_mesh_ablation.json")
    visibility_trim = load_json(scene_root / "eval" / "mesh_visibility_trim.json")
    geometry_single = load_json(scene_root / "eval" / "geometry_single_poisson.json")

    rows = []

    for variant in MESH_VARIANTS:
        metric_block = None
        n_vertices = None
        n_triangles = None
        source = None

        # Best source: semantic mesh ablation.
        item = safe_get(semantic_ablation, ["metrics", variant])
        if isinstance(item, dict) and "trimmed" in item:
            metric_block = item["trimmed"]
            n_vertices = item.get("n_vertices")
            n_triangles = item.get("n_triangles")
            source = "semantic_mesh_ablation"

        # Fallback: visibility trim file.
        if metric_block is None:
            item = safe_get(visibility_trim, ["metrics", variant])
            if isinstance(item, dict) and "trimmed" in item:
                metric_block = item["trimmed"]
                source = "mesh_visibility_trim"

        # Fallback: original geometry file.
        if metric_block is None and variant == "single_poisson":
            item = safe_get(geometry_single, ["metrics", "trimmed"])
            if isinstance(item, dict):
                metric_block = item
                n_vertices = geometry_single.get("n_vertices") if geometry_single else None
                n_triangles = geometry_single.get("n_triangles") if geometry_single else None
                source = "geometry_single_poisson"

        row = {
            "scene": scene,
            "variant": variant,
            "source": source,
            "f1": safe_float(safe_get(metric_block, ["f1"])),
            "acc_cm": cm(safe_get(metric_block, ["acc"])),
            "comp_cm": cm(safe_get(metric_block, ["comp"])),
            "chamfer_cm": cm(safe_get(metric_block, ["chamfer"])),
            "n_vertices": n_vertices,
            "n_triangles": n_triangles,
            "has_metrics": metric_block is not None,
        }

        rows.append(row)

    return rows


def collect_semantic_row(scene: str, root: Path) -> dict[str, Any]:
    scene_root = root / scene
    data = load_json(scene_root / "eval" / "semantic_projection_metrics.json")

    metrics = safe_get(data, ["metrics"], {})

    row = {
        "scene": scene,
        "status": safe_get(data, ["status"]),
        "n_points": safe_get(data, ["n_points"]),
        "n_voted_points": safe_get(data, ["n_voted_points"]),
        "n_total_votes": safe_get(data, ["n_total_votes"]),
        "n_frames_used": safe_get(data, ["n_frames_used"]),
        "overall_accuracy": safe_float(safe_get(metrics, ["overall_accuracy"])),
        "mean_iou": safe_float(safe_get(metrics, ["mean_iou"])),
        "valid_vertices": safe_get(metrics, ["valid_vertices"]),
    }

    per_iou = safe_get(metrics, ["per_class_iou"], {}) or {}

    for class_name in CLASS_NAMES_6:
        row[f"iou_{class_name}"] = safe_float(per_iou.get(class_name))

    return row


def collect_navigation_row(scene: str, root: Path) -> dict[str, Any]:
    scene_root = root / scene
    data = load_json(scene_root / "navigation" / "navigation_eval.json")

    risky_counts = safe_get(data, ["risky", "state_counts"], {}) or {}
    naive_counts = safe_get(data, ["naive", "state_counts"], {}) or {}

    row = {
        "scene": scene,
        "status": safe_get(data, ["status"]),
        "risky_path_found": safe_get(data, ["risky", "path_found"]),
        "naive_path_found": safe_get(data, ["naive", "path_found"]),
        "risky_path_length_m": safe_float(safe_get(data, ["risky", "path_length_m"])),
        "naive_path_length_m": safe_float(safe_get(data, ["naive", "path_length_m"])),
        "extra_path_length_m": safe_float(safe_get(data, ["comparison", "extra_path_length_m"])),
        "risky_occluded_cells": safe_float(risky_counts.get("occluded")),
        "naive_occluded_cells": safe_float(naive_counts.get("occluded")),
        "occluded_cell_reduction": safe_float(
            safe_get(data, ["comparison", "occluded_cell_reduction"])
        ),
        "risky_total_cost": safe_float(safe_get(data, ["risky", "total_cost"])),
        "naive_total_cost": safe_float(safe_get(data, ["naive", "total_cost"])),
    }

    return row


def collect_scene_summary(
    scene: str,
    mesh_rows: list[dict[str, Any]],
    semantic_row: dict[str, Any],
    nav_row: dict[str, Any],
) -> dict[str, Any]:
    mesh_by_variant = {
        row["variant"]: row
        for row in mesh_rows
        if row["scene"] == scene
    }

    return {
        "scene": scene,
        "f1_single_poisson": mesh_by_variant.get("single_poisson", {}).get("f1"),
        "f1_single_poisson_trimmed": mesh_by_variant.get("single_poisson_trimmed", {}).get("f1"),
        "f1_semantic_mesh": mesh_by_variant.get("semantic_mesh", {}).get("f1"),
        "f1_semantic_mesh_trimmed": mesh_by_variant.get("semantic_mesh_trimmed", {}).get("f1"),
        "acc_cm_semantic_mesh_trimmed": mesh_by_variant.get("semantic_mesh_trimmed", {}).get("acc_cm"),
        "semantic_overall_accuracy": semantic_row.get("overall_accuracy"),
        "semantic_mean_iou": semantic_row.get("mean_iou"),
        "nav_occluded_cell_reduction": nav_row.get("occluded_cell_reduction"),
        "nav_extra_path_length_m": nav_row.get("extra_path_length_m"),
    }


def aggregate_mesh(mesh_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}

    for variant in MESH_VARIANTS:
        rows = [r for r in mesh_rows if r["variant"] == variant and r["has_metrics"]]

        out[variant] = {
            "n_scenes": len(rows),
            "mean_f1": mean([r["f1"] for r in rows]),
            "mean_acc_cm": mean([r["acc_cm"] for r in rows]),
            "mean_comp_cm": mean([r["comp_cm"] for r in rows]),
            "mean_chamfer_cm": mean([r["chamfer_cm"] for r in rows]),
        }

    return out


def aggregate_semantics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "n_scenes": len(rows),
        "mean_overall_accuracy": mean([r.get("overall_accuracy") for r in rows]),
        "mean_iou": mean([r.get("mean_iou") for r in rows]),
    }

    for class_name in CLASS_NAMES_6:
        out[f"mean_iou_{class_name}"] = mean([r.get(f"iou_{class_name}") for r in rows])

    return out


def aggregate_navigation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_scenes": len(rows),
        "mean_risky_path_length_m": mean([r.get("risky_path_length_m") for r in rows]),
        "mean_naive_path_length_m": mean([r.get("naive_path_length_m") for r in rows]),
        "mean_extra_path_length_m": mean([r.get("extra_path_length_m") for r in rows]),
        "mean_risky_occluded_cells": mean([r.get("risky_occluded_cells") for r in rows]),
        "mean_naive_occluded_cells": mean([r.get("naive_occluded_cells") for r in rows]),
        "mean_occluded_cell_reduction": mean([r.get("occluded_cell_reduction") for r in rows]),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate OCC3D metrics into report-ready tables."
    )

    parser.add_argument(
        "--scene-list",
        type=Path,
        default=Path("splits/scenes_all_50.txt"),
        help="Scene list file. Default: splits/scenes_all_50.txt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/geometry_sparse_stride10"),
        help="Root containing per-scene outputs.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/occ3d_aggregate"),
        help="Directory where aggregate CSV/JSON files will be written.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    scenes = read_scene_list(args.scene_list)
    args.results_root.mkdir(parents=True, exist_ok=True)

    mesh_rows: list[dict[str, Any]] = []
    semantic_rows: list[dict[str, Any]] = []
    nav_rows: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []

    for scene in scenes:
        scene_mesh_rows = collect_mesh_rows(scene, args.output_root)
        semantic_row = collect_semantic_row(scene, args.output_root)
        nav_row = collect_navigation_row(scene, args.output_root)

        mesh_rows.extend(scene_mesh_rows)
        semantic_rows.append(semantic_row)
        nav_rows.append(nav_row)

        scene_rows.append(
            collect_scene_summary(
                scene=scene,
                mesh_rows=scene_mesh_rows,
                semantic_row=semantic_row,
                nav_row=nav_row,
            )
        )

    write_csv(args.results_root / "geometry_mesh_summary.csv", mesh_rows)
    write_csv(args.results_root / "semantic_summary.csv", semantic_rows)
    write_csv(args.results_root / "navigation_summary.csv", nav_rows)
    write_csv(args.results_root / "scene_summary.csv", scene_rows)

    aggregate = {
        "config": {
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "output_root": str(args.output_root),
            "results_root": str(args.results_root),
        },
        "mesh": aggregate_mesh(mesh_rows),
        "semantics": aggregate_semantics(semantic_rows),
        "navigation": aggregate_navigation(nav_rows),
    }

    summary_path = args.results_root / "final_aggregate_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2))

    print("============================================================")
    print("OCC3D result aggregation complete")
    print("============================================================")
    print(f"Scenes: {len(scenes)}")
    print()
    print(f"Saved: {args.results_root / 'geometry_mesh_summary.csv'}")
    print(f"Saved: {args.results_root / 'semantic_summary.csv'}")
    print(f"Saved: {args.results_root / 'navigation_summary.csv'}")
    print(f"Saved: {args.results_root / 'scene_summary.csv'}")
    print(f"Saved: {summary_path}")
    print()
    print("Key aggregate summary:")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
