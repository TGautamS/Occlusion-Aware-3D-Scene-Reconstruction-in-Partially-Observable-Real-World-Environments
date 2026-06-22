#!/usr/bin/env python3
"""
Aggregate semantic-aware navigation ablation results.

Input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/navigation_semantic_aware/
        semantic_aware_navigation_eval.json

Outputs:
    results/occ3d_navigation_semantic_aware_ablation/
        semantic_aware_navigation_scene_summary.csv
        semantic_aware_navigation_final_summary.json

This script does not read or overwrite the main navigation aggregate. It is only
for the optional occupancy + semantic-aware navigation ablation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


SEMANTIC_CLASSES = ["floor", "wall", "ceiling", "platform", "object", "unknown", "no_semantic_evidence"]
MODES = ["occupancy_risky", "occupancy_naive", "semantic_aware"]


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


def safe_get(obj: Any, keys: list[str], default=None):
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def mean(values: list[Any]) -> float | None:
    vals = []
    for value in values:
        v = safe_float(value)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return

    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def scene_result_path(output_root: Path, scene_id: str, output_subdir: str) -> Path:
    return output_root / scene_id / output_subdir / "semantic_aware_navigation_eval.json"


def flatten_scene(scene_id: str, result: dict[str, Any] | None, path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "scene": scene_id,
        "status": "missing" if result is None else result.get("status"),
        "result_path": str(path),
    }

    if result is None:
        return row

    row["labels_name"] = result.get("labels_name")
    row["semantic_evidence_cells"] = result.get("semantic_evidence_cells")
    row["semantic_evidence_percent"] = result.get("semantic_evidence_percent")
    row["start_goal_source"] = result.get("start_goal_source")

    for mode in MODES:
        row[f"{mode}_path_found"] = safe_get(result, ["modes", mode, "path_found"])
        row[f"{mode}_path_cells"] = safe_get(result, ["modes", mode, "path_cells"])
        row[f"{mode}_path_length_m"] = safe_get(result, ["modes", mode, "path_length_m"])
        row[f"{mode}_total_cost"] = safe_get(result, ["modes", mode, "total_cost"])

        occ_counts = safe_get(result, ["modes", mode, "occupancy_state_counts"], {}) or {}
        row[f"{mode}_free_cells"] = occ_counts.get("free")
        row[f"{mode}_occupied_cells"] = occ_counts.get("occupied")
        row[f"{mode}_occluded_cells"] = occ_counts.get("occluded")

        sem_counts = safe_get(result, ["modes", mode, "semantic_counts"], {}) or {}
        for class_name in SEMANTIC_CLASSES:
            row[f"{mode}_{class_name}_cells"] = sem_counts.get(class_name)

    comparison = result.get("comparison", {}) or {}
    for key, value in comparison.items():
        row[key] = value

    return row


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in rows if r.get("status") == "ok"]

    out: dict[str, Any] = {
        "n_scenes": len(rows),
        "n_completed": len(completed),
        "n_missing_or_failed": len(rows) - len(completed),
        "mean_semantic_evidence_percent": mean([r.get("semantic_evidence_percent") for r in completed]),
    }

    for mode in MODES:
        out[f"mean_{mode}_path_length_m"] = mean([r.get(f"{mode}_path_length_m") for r in completed])
        out[f"mean_{mode}_total_cost"] = mean([r.get(f"{mode}_total_cost") for r in completed])
        out[f"mean_{mode}_occluded_cells"] = mean([r.get(f"{mode}_occluded_cells") for r in completed])
        for class_name in SEMANTIC_CLASSES:
            out[f"mean_{mode}_{class_name}_cells"] = mean([r.get(f"{mode}_{class_name}_cells") for r in completed])

    compare_keys = [
        "semantic_minus_risky_path_length_m",
        "semantic_minus_naive_path_length_m",
        "semantic_object_cell_reduction_vs_risky",
        "semantic_platform_cell_reduction_vs_risky",
        "semantic_unknown_cell_reduction_vs_risky",
        "semantic_object_cell_reduction_vs_naive",
        "semantic_platform_cell_reduction_vs_naive",
        "semantic_unknown_cell_reduction_vs_naive",
    ]
    for key in compare_keys:
        out[f"mean_{key}"] = mean([r.get(key) for r in completed])

    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate semantic-aware navigation ablation results.")
    parser.add_argument("--scene-list", type=Path, default=Path("splits/scenes_all_50.txt"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--output-subdir", type=str, default="navigation_semantic_aware")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/occ3d_navigation_semantic_aware_ablation"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    scenes = read_scene_list(args.scene_list)
    args.results_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    missing: list[str] = []

    for scene_id in scenes:
        path = scene_result_path(args.output_root, scene_id, args.output_subdir)
        result = load_json(path)
        if result is None:
            missing.append(scene_id)
        rows.append(flatten_scene(scene_id, result, path))

    summary = {
        "config": {
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "output_root": str(args.output_root),
            "output_subdir": args.output_subdir,
            "results_root": str(args.results_root),
        },
        "missing_scenes": missing,
        "aggregate": aggregate(rows),
        "scenes": rows,
    }

    csv_path = args.results_root / "semantic_aware_navigation_scene_summary.csv"
    json_path = args.results_root / "semantic_aware_navigation_final_summary.json"

    write_csv(csv_path, rows)
    json_path.write_text(json.dumps(summary, indent=2))

    print("============================================================")
    print("Semantic-aware navigation aggregation complete")
    print("============================================================")
    print(f"Scene rows : {len(rows)}")
    print(f"Missing    : {len(missing)}")
    print(f"Saved CSV  : {csv_path}")
    print(f"Saved JSON : {json_path}")
    print()
    print(json.dumps(summary["aggregate"], indent=2))

    if missing:
        print("\nMissing scenes:")
        for scene_id in missing:
            print(f"  - {scene_id}")


if __name__ == "__main__":
    main()
