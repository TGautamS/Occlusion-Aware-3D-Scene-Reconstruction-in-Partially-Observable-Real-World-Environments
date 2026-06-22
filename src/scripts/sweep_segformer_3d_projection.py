#!/usr/bin/env python3
"""
Run a safe SegFormer 2D-to-3D projection sweep without overwriting old outputs.

This script launches segformer/project_segformer_semantics.py with custom output
names for each hyperparameter combination, then aggregates the 3D semantic
projection metrics into CSV/JSON files.

It is designed for validation-set tuning. Use the best setting on test_8 only
after selecting hyperparameters on val_8.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


CLASS_NAMES_6 = ["floor", "wall", "ceiling", "platform", "object", "unknown"]


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def safe_tag(text: str) -> str:
    text = text.strip().replace("/", "_").replace(".", "p")
    text = re.sub(r"[^A-Za-z0-9_\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "run"


def parse_model_entry(entry: str) -> tuple[str, str]:
    """Parse tag=path or path into (tag, path)."""
    if "=" in entry:
        tag, model = entry.split("=", 1)
        return safe_tag(tag), model.strip()
    model = entry.strip()
    return safe_tag(Path(model).name if "/" in model else model), model


def float_tag(value: float) -> str:
    return f"{value:.3f}".replace(".", "p").rstrip("0").rstrip("p")


def bool_tag(value: bool) -> str:
    return "miss1" if value else "miss0"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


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


def build_run_id(
    model_tag: str,
    depth_tolerance: float,
    frame_stride: int,
    conf_thresh: float,
    accept_missing_depth: bool,
) -> str:
    return safe_tag(
        f"{model_tag}_dt{float_tag(depth_tolerance)}_s{frame_stride}_conf{float_tag(conf_thresh)}_{bool_tag(accept_missing_depth)}"
    )


def run_projection(
    *,
    scene_list: Path,
    output_root: Path,
    model: str,
    conf_thresh: float,
    frame_stride: int,
    depth_tolerance: float,
    accept_missing_depth: bool,
    run_id: str,
    force: bool,
    force_2d: bool,
    max_frames: int | None,
    dry_run: bool,
) -> dict[str, str]:
    labels_name = f"point_labels_{run_id}.npy"
    votes_name = f"votes_{run_id}.npy"
    cloud_name = f"labeled_cloud_{run_id}.ply"
    mask_subdir = f"segformer_masks_{run_id}"
    metrics_name = f"semantic_projection_metrics_{run_id}.json"

    cmd = [
        sys.executable,
        "segformer/project_segformer_semantics.py",
        "--scene-list",
        str(scene_list),
        "--output-root",
        str(output_root),
        "--frame-stride",
        str(frame_stride),
        "--depth-tolerance",
        str(depth_tolerance),
        "--labels-name",
        labels_name,
        "--votes-name",
        votes_name,
        "--labeled-cloud-name",
        cloud_name,
        "--mask-subdir",
        mask_subdir,
        "--metrics-name",
        metrics_name,
    ]

    if accept_missing_depth:
        cmd.append("--accept-missing-depth")
    if force:
        cmd.append("--force")
    if force_2d:
        cmd.append("--force-2d")
    if max_frames is not None:
        cmd.extend(["--max-frames", str(max_frames)])

    env = os.environ.copy()
    env["OCC3D_SEGFORMER_MODEL"] = model
    env["OCC3D_SEGFORMER_CONF_THRESH"] = str(conf_thresh)

    print("\n------------------------------------------------------------")
    print(f"Run id: {run_id}")
    print(f"Model : {model}")
    print("Command:")
    print(" ".join(cmd))

    if not dry_run:
        subprocess.run(cmd, check=True, env=env)

    return {
        "labels_name": labels_name,
        "votes_name": votes_name,
        "cloud_name": cloud_name,
        "mask_subdir": mask_subdir,
        "metrics_name": metrics_name,
    }


def collect_metrics_for_run(
    scenes: list[str],
    output_root: Path,
    metrics_name: str,
    run_config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scene_rows: list[dict[str, Any]] = []

    for scene in scenes:
        path = output_root / scene / "eval" / metrics_name
        data = load_json(path)
        metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
        per_iou = metrics.get("per_class_iou", {}) if isinstance(metrics, dict) else {}

        n_points = data.get("n_points") if isinstance(data, dict) else None
        n_voted = data.get("n_voted_points") if isinstance(data, dict) else None

        row: dict[str, Any] = {
            **run_config,
            "scene": scene,
            "metrics_path": str(path),
            "status": data.get("status") if isinstance(data, dict) else "missing",
            "n_points": n_points,
            "n_voted_points": n_voted,
            "voted_rate": (float(n_voted) / float(n_points)) if n_points else None,
            "overall_accuracy": safe_float(metrics.get("overall_accuracy")) if isinstance(metrics, dict) else None,
            "mean_iou": safe_float(metrics.get("mean_iou")) if isinstance(metrics, dict) else None,
        }

        for class_name in CLASS_NAMES_6:
            row[f"iou_{class_name}"] = safe_float(per_iou.get(class_name))

        scene_rows.append(row)

    summary: dict[str, Any] = dict(run_config)
    summary["n_scenes"] = len(scene_rows)
    summary["n_ok"] = sum(1 for r in scene_rows if r.get("status") == "ok")
    summary["mean_overall_accuracy"] = mean([safe_float(r.get("overall_accuracy")) for r in scene_rows])
    summary["mean_iou"] = mean([safe_float(r.get("mean_iou")) for r in scene_rows])
    summary["mean_voted_rate"] = mean([safe_float(r.get("voted_rate")) for r in scene_rows])

    for class_name in CLASS_NAMES_6:
        summary[f"mean_iou_{class_name}"] = mean(
            [safe_float(r.get(f"iou_{class_name}")) for r in scene_rows]
        )

    return summary, scene_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep SegFormer 2D-to-3D projection settings safely."
    )
    parser.add_argument("--scene-list", type=Path, default=Path("splits/val_8.txt"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help=(
            "Model entry. Use tag=path, for example "
            "ft=checkpoints/segformer_5class/segformer_b4_occ3d5_bs16/best. "
            "Can be repeated. If omitted, uses current OCC3D_SEGFORMER_MODEL or ADE B4."
        ),
    )
    parser.add_argument("--depth-tolerances", type=float, nargs="+", default=[0.10, 0.15, 0.20])
    parser.add_argument("--frame-strides", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--conf-thresholds", type=float, nargs="+", default=[0.0, 0.3, 0.5])
    parser.add_argument("--include-accept-missing-depth", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute 3D labels even if outputs exist.")
    parser.add_argument("--force-2d", action="store_true", help="Re-run SegFormer 2D masks even if cached.")
    parser.add_argument("--max-frames", type=int, default=None, help="Debug only: cap frames per scene.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--results-root", type=Path, default=Path("results/segformer_3d_tuning"))
    return parser


def main() -> None:
    args = build_parser().parse_args()

    scenes = read_scene_list(args.scene_list)
    args.results_root.mkdir(parents=True, exist_ok=True)

    if args.model:
        models = [parse_model_entry(m) for m in args.model]
    else:
        default_model = os.environ.get(
            "OCC3D_SEGFORMER_MODEL",
            "nvidia/segformer-b4-finetuned-ade-512-512",
        )
        models = [("default", default_model)]

    accept_missing_values = [False, True] if args.include_accept_missing_depth else [False]

    run_summaries: list[dict[str, Any]] = []
    per_scene_rows_all: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    print("============================================================")
    print("OCC3D SegFormer 3D projection sweep")
    print("============================================================")
    print(f"Scene list : {args.scene_list}")
    print(f"Scenes     : {len(scenes)}")
    print(f"Models     : {models}")
    print(f"Results    : {args.results_root}")

    for (model_tag, model), depth_tolerance, frame_stride, conf_thresh, accept_missing in itertools.product(
        models,
        args.depth_tolerances,
        args.frame_strides,
        args.conf_thresholds,
        accept_missing_values,
    ):
        run_id = build_run_id(model_tag, depth_tolerance, frame_stride, conf_thresh, accept_missing)
        run_config = {
            "run_id": run_id,
            "model_tag": model_tag,
            "model": model,
            "depth_tolerance": depth_tolerance,
            "frame_stride": frame_stride,
            "conf_thresh": conf_thresh,
            "accept_missing_depth": accept_missing,
        }

        try:
            names = run_projection(
                scene_list=args.scene_list,
                output_root=args.output_root,
                model=model,
                conf_thresh=conf_thresh,
                frame_stride=frame_stride,
                depth_tolerance=depth_tolerance,
                accept_missing_depth=accept_missing,
                run_id=run_id,
                force=args.force,
                force_2d=args.force_2d,
                max_frames=args.max_frames,
                dry_run=args.dry_run,
            )
            run_config.update(names)

            if args.dry_run:
                summary = {**run_config, "status": "dry_run"}
                scene_rows: list[dict[str, Any]] = []
            else:
                summary, scene_rows = collect_metrics_for_run(
                    scenes,
                    args.output_root,
                    names["metrics_name"],
                    run_config,
                )
                summary["status"] = "ok"

            run_summaries.append(summary)
            per_scene_rows_all.extend(scene_rows)

            print(
                f"[summary] {run_id}: "
                f"oAcc={summary.get('mean_overall_accuracy')}, "
                f"mIoU={summary.get('mean_iou')}, "
                f"voted={summary.get('mean_voted_rate')}"
            )

        except Exception as exc:
            print(f"[ERROR] {run_id}: {exc}")
            failure = {**run_config, "status": "failed", "error": str(exc)}
            failures.append(failure)
            run_summaries.append(failure)
            if args.stop_on_error:
                raise

        write_csv(args.results_root / "projection_sweep_summary.csv", run_summaries)
        write_csv(args.results_root / "projection_sweep_per_scene.csv", per_scene_rows_all)
        (args.results_root / "projection_sweep_summary.json").write_text(
            json.dumps(
                {
                    "config": vars(args) | {"models": models},
                    "failures": failures,
                    "runs": run_summaries,
                },
                indent=2,
                default=str,
            )
        )

    print("\n============================================================")
    print("Sweep finished")
    print("============================================================")
    print(f"Summary CSV  : {args.results_root / 'projection_sweep_summary.csv'}")
    print(f"Per-scene CSV: {args.results_root / 'projection_sweep_per_scene.csv'}")
    print(f"Summary JSON : {args.results_root / 'projection_sweep_summary.json'}")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
