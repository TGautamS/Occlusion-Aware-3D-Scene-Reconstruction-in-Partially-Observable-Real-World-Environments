#!/usr/bin/env python3
"""
Evaluate OCC3D occlusion-aware navigation.

This script compares two policies on the same 2.5D occupancy grid:

1. risky:
       occupied -> blocked
       occluded -> high cost
       free     -> low cost

2. naive:
       occupied -> blocked
       occluded -> free
       free     -> low cost

Input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz

Output per scene:
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_eval.json
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.npz
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.png

Global output:
    logs/evaluate_navigation_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, label as cc_label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from nav.costmap import build_cost_map, grid_to_world
from nav.planner import astar
from occupancy.carve import STATE_FREE, STATE_OCCLUDED, STATE_OCCUPIED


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


def load_grid_2p5d(output_root: Path, scene_id: str) -> tuple[np.ndarray, dict[str, Any], Path]:
    """
    Load 2.5D occupancy grid.

    Supports both old and new key names:
        state / grid
        origin_xy / origin
        dims_xy / dims
    """
    path = scene_root(output_root, scene_id) / "occupancy" / "grid_2p5d.npz"

    if not path.exists():
        raise FileNotFoundError(f"Missing 2.5D grid: {path}")

    data = np.load(path)

    if "state" in data:
        grid = data["state"].astype(np.uint8)
    elif "grid" in data:
        grid = data["grid"].astype(np.uint8)
    else:
        raise KeyError(f"{path} has neither 'state' nor 'grid'")

    if "origin_xy" in data:
        origin_xy = data["origin_xy"].astype(np.float32)
    elif "origin" in data:
        origin_xy = data["origin"].astype(np.float32)[:2]
    else:
        origin_xy = np.zeros(2, dtype=np.float32)

    if "voxel" in data:
        voxel = float(data["voxel"])
    else:
        voxel = float(config.VOXEL_SIZE)

    if "dims_xy" in data:
        dims_xy = tuple(int(x) for x in data["dims_xy"])
    elif "dims" in data:
        dims_arr = data["dims"]
        dims_xy = tuple(int(x) for x in dims_arr[:2])
    else:
        dims_xy = tuple(int(x) for x in grid.shape)

    meta = {
        "origin_xy": origin_xy,
        "voxel": voxel,
        "dims_xy": dims_xy,
    }

    return grid, meta, path


def largest_finite_component(cost: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    Return boolean mask for largest connected navigable component.

    Navigable = finite cost. We select the component with the most free cells,
    because start and goal should be placed in free cells, not occluded cells.
    """
    finite = np.isfinite(cost)

    structure = np.ones((3, 3), dtype=np.uint8)
    labeled, n_cc = cc_label(finite, structure=structure)

    if n_cc == 0:
        return np.zeros_like(finite, dtype=bool)

    best_id = 0
    best_count = -1

    for cc_id in range(1, n_cc + 1):
        comp = labeled == cc_id
        free_count = int((comp & (grid == STATE_FREE)).sum())

        if free_count > best_count:
            best_count = free_count
            best_id = cc_id

    if best_id == 0:
        return np.zeros_like(finite, dtype=bool)

    return labeled == best_id


def choose_start_goal(grid: np.ndarray, risky_cost: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    """
    Automatically choose a start/goal pair.

    Strategy:
        1. Use the largest navigable connected component.
        2. Restrict start/goal candidates to free cells inside that component.
        3. Pick a far-apart pair using two-pass farthest-point selection.
    """
    component = largest_finite_component(risky_cost, grid)

    candidate_mask = component & (grid == STATE_FREE)
    candidates = np.argwhere(candidate_mask)

    if len(candidates) < 2:
        raise RuntimeError("Not enough free cells in largest navigable component.")

    # First seed: lower-left-ish extreme.
    score = candidates[:, 0] + candidates[:, 1]
    seed = candidates[int(np.argmin(score))]

    # Farthest from seed.
    d1 = np.sum((candidates - seed[None, :]) ** 2, axis=1)
    start = candidates[int(np.argmax(d1))]

    # Farthest from start.
    d2 = np.sum((candidates - start[None, :]) ** 2, axis=1)
    goal = candidates[int(np.argmax(d2))]

    return tuple(int(x) for x in start), tuple(int(x) for x in goal)


def path_length_m(path_grid: list[tuple[int, int]], voxel: float) -> float:
    if not path_grid or len(path_grid) < 2:
        return float("inf")

    path = np.asarray(path_grid, dtype=np.float32)
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)

    return float(step.sum() * voxel)


def path_state_counts(path_grid: list[tuple[int, int]], grid: np.ndarray) -> dict[str, int]:
    if not path_grid:
        return {
            "free": 0,
            "occupied": 0,
            "occluded": 0,
            "cells": 0,
        }

    path = np.asarray(path_grid, dtype=np.int64)
    states = grid[path[:, 0], path[:, 1]]

    return {
        "free": int((states == STATE_FREE).sum()),
        "occupied": int((states == STATE_OCCUPIED).sum()),
        "occluded": int((states == STATE_OCCLUDED).sum()),
        "cells": int(len(states)),
    }


def path_to_world(path_grid: list[tuple[int, int]], origin_xy: np.ndarray, voxel: float) -> np.ndarray:
    if not path_grid:
        return np.zeros((0, 2), dtype=np.float32)

    return np.asarray(
        [grid_to_world(cell, origin_xy, voxel) for cell in path_grid],
        dtype=np.float32,
    )


def make_path_mask(shape: tuple[int, int], path_grid: list[tuple[int, int]], radius: int = 1) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)

    for r, c in path_grid:
        if 0 <= r < shape[0] and 0 <= c < shape[1]:
            mask[r, c] = True

    if radius > 0 and mask.any():
        mask = binary_dilation(mask, iterations=radius)

    return mask


def save_navigation_visualization(
    grid: np.ndarray,
    risky_path: list[tuple[int, int]],
    naive_path: list[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    out_path: Path,
) -> None:
    """
    Save top-down path visualization.

    Base:
        free     = green
        occupied = red
        occluded = gray

    Paths:
        naive = yellow
        risky = blue
        start = white
        goal = magenta
    """
    rgb = np.zeros((*grid.shape, 3), dtype=np.uint8)

    rgb[grid == STATE_FREE] = [60, 200, 80]
    rgb[grid == STATE_OCCUPIED] = [220, 50, 50]
    rgb[grid == STATE_OCCLUDED] = [120, 120, 120]

    naive_mask = make_path_mask(grid.shape, naive_path, radius=1)
    risky_mask = make_path_mask(grid.shape, risky_path, radius=1)

    rgb[naive_mask] = [255, 220, 30]
    rgb[risky_mask] = [30, 120, 255]

    start_mask = np.zeros(grid.shape, dtype=bool)
    goal_mask = np.zeros(grid.shape, dtype=bool)

    start_mask[start] = True
    goal_mask[goal] = True

    start_mask = binary_dilation(start_mask, iterations=3)
    goal_mask = binary_dilation(goal_mask, iterations=3)

    rgb[start_mask] = [255, 255, 255]
    rgb[goal_mask] = [255, 0, 255]

    # Flip vertically for display.
    rgb = rgb[::-1, :, :]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def plan_for_scene(scene_id: str, output_root: Path, force: bool) -> dict[str, Any]:
    scene_start = time.time()

    nav_dir = scene_root(output_root, scene_id) / "navigation"
    nav_dir.mkdir(parents=True, exist_ok=True)

    eval_path = nav_dir / "navigation_eval.json"
    paths_npz_path = nav_dir / "navigation_paths.npz"
    png_path = nav_dir / "navigation_paths.png"

    if eval_path.exists() and paths_npz_path.exists() and png_path.exists() and not force:
        print(f"[SKIP] {scene_id}: navigation outputs already exist")
        return {
            "scene": scene_id,
            "status": "skipped_existing",
            "eval_path": str(eval_path),
            "paths_npz_path": str(paths_npz_path),
            "png_path": str(png_path),
        }

    grid, meta, grid_path = load_grid_2p5d(output_root, scene_id)

    origin_xy = meta["origin_xy"]
    voxel = float(meta["voxel"])

    risky_cost = build_cost_map(grid, mode="risky")
    naive_cost = build_cost_map(grid, mode="naive")

    start, goal = choose_start_goal(grid, risky_cost)

    print(f"[nav] scene       : {scene_id}")
    print(f"[nav] grid        : {grid_path}")
    print(f"[nav] grid shape  : {grid.shape}")
    print(f"[nav] start grid  : {start}")
    print(f"[nav] goal grid   : {goal}")

    risky_path, risky_total_cost = astar(risky_cost, start, goal)
    naive_path, naive_total_cost = astar(naive_cost, start, goal)

    if not risky_path:
        print("[nav] risky path not found")

    if not naive_path:
        print("[nav] naive path not found")

    risky_len_m = path_length_m(risky_path, voxel)
    naive_len_m = path_length_m(naive_path, voxel)

    risky_counts = path_state_counts(risky_path, grid)
    naive_counts = path_state_counts(naive_path, grid)

    risky_world = path_to_world(risky_path, origin_xy, voxel)
    naive_world = path_to_world(naive_path, origin_xy, voxel)

    save_navigation_visualization(
        grid=grid,
        risky_path=risky_path,
        naive_path=naive_path,
        start=start,
        goal=goal,
        out_path=png_path,
    )

    np.savez_compressed(
        paths_npz_path,
        start_grid=np.asarray(start, dtype=np.int32),
        goal_grid=np.asarray(goal, dtype=np.int32),
        start_world=grid_to_world(start, origin_xy, voxel).astype(np.float32),
        goal_world=grid_to_world(goal, origin_xy, voxel).astype(np.float32),
        risky_path_grid=np.asarray(risky_path, dtype=np.int32),
        naive_path_grid=np.asarray(naive_path, dtype=np.int32),
        risky_path_world=risky_world,
        naive_path_world=naive_world,
    )

    occluded_reduction = naive_counts["occluded"] - risky_counts["occluded"]

    if np.isfinite(risky_len_m) and np.isfinite(naive_len_m):
        extra_length_m = risky_len_m - naive_len_m
    else:
        extra_length_m = None

    result = {
        "scene": scene_id,
        "status": "ok",
        "grid_path": str(grid_path),
        "eval_path": str(eval_path),
        "paths_npz_path": str(paths_npz_path),
        "png_path": str(png_path),
        "grid_shape": [int(grid.shape[0]), int(grid.shape[1])],
        "origin_xy": origin_xy.tolist(),
        "voxel": float(voxel),
        "start_grid": list(start),
        "goal_grid": list(goal),
        "start_world": grid_to_world(start, origin_xy, voxel).tolist(),
        "goal_world": grid_to_world(goal, origin_xy, voxel).tolist(),
        "risky": {
            "path_found": bool(len(risky_path) > 0),
            "path_cells": int(len(risky_path)),
            "path_length_m": None if not np.isfinite(risky_len_m) else float(risky_len_m),
            "total_cost": None if not np.isfinite(risky_total_cost) else float(risky_total_cost),
            "state_counts": risky_counts,
        },
        "naive": {
            "path_found": bool(len(naive_path) > 0),
            "path_cells": int(len(naive_path)),
            "path_length_m": None if not np.isfinite(naive_len_m) else float(naive_len_m),
            "total_cost": None if not np.isfinite(naive_total_cost) else float(naive_total_cost),
            "state_counts": naive_counts,
        },
        "comparison": {
            "occluded_cell_reduction": int(occluded_reduction),
            "extra_path_length_m": extra_length_m,
            "risky_uses_fewer_occluded_cells": bool(occluded_reduction > 0),
        },
        "runtime_sec": float(time.time() - scene_start),
    }

    eval_path.write_text(json.dumps(result, indent=2))

    print(
        f"[nav] risky: len={result['risky']['path_length_m']} m, "
        f"occluded={risky_counts['occluded']}"
    )
    print(
        f"[nav] naive: len={result['naive']['path_length_m']} m, "
        f"occluded={naive_counts['occluded']}"
    )
    print(f"[nav] occluded reduction: {occluded_reduction}")
    print(f"[nav] saved -> {eval_path}")
    print(f"[nav] saved -> {png_path}")

    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if r.get("status") in {"ok", "skipped_existing"}]

    completed = [r for r in results if r.get("status") == "ok"]

    reductions = []
    extra_lengths = []
    risky_occluded = []
    naive_occluded = []

    for r in completed:
        comparison = r.get("comparison", {})
        risky = r.get("risky", {})
        naive = r.get("naive", {})

        if "occluded_cell_reduction" in comparison:
            reductions.append(float(comparison["occluded_cell_reduction"]))

        if comparison.get("extra_path_length_m") is not None:
            extra_lengths.append(float(comparison["extra_path_length_m"]))

        risky_counts = risky.get("state_counts", {})
        naive_counts = naive.get("state_counts", {})

        if "occluded" in risky_counts:
            risky_occluded.append(float(risky_counts["occluded"]))

        if "occluded" in naive_counts:
            naive_occluded.append(float(naive_counts["occluded"]))

    def mean_or_none(values: list[float]) -> float | None:
        if not values:
            return None
        return float(np.mean(values))

    return {
        "n_ok_or_skipped": int(len(ok)),
        "n_completed_this_run": int(len(completed)),
        "mean_occluded_cell_reduction": mean_or_none(reductions),
        "mean_extra_path_length_m": mean_or_none(extra_lengths),
        "mean_risky_occluded_cells": mean_or_none(risky_occluded),
        "mean_naive_occluded_cells": mean_or_none(naive_occluded),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate OCC3D risk-aware navigation on 2.5D occupancy grids."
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
        help="Output root containing occupancy outputs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute even if navigation outputs already exist.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop on first failed scene.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.OUTPUT_ROOT = args.output_root.resolve()

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D navigation evaluation")
    print("============================================================")
    print(f"Scene list : {args.scene_list}")
    print(f"Scenes     : {len(scenes)}")
    print(f"Output root: {config.OUTPUT_ROOT}")
    print(f"Cost free  : {config.COST_FREE}")
    print(f"Cost occ   : {config.COST_OCCUPIED}")
    print(f"Cost unknown/risky: {config.COST_OCCLUDED}")

    results: list[dict[str, Any]] = []
    failed: list[str] = []

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")

        try:
            result = plan_for_scene(
                scene_id=scene_id,
                output_root=config.OUTPUT_ROOT,
                force=args.force,
            )

            results.append(result)

            if result.get("status") not in {"ok", "skipped_existing"}:
                failed.append(scene_id)

        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)

            results.append(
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
            "output_root": str(config.OUTPUT_ROOT),
            "cost_free": config.COST_FREE,
            "cost_occupied": "inf",
            "cost_occluded": config.COST_OCCLUDED,
            "inflate_cells": config.INFLATE_CELLS,
        },
        "failed_scenes": failed,
        "aggregate": summarize(results),
        "scenes": results,
    }

    summary_path = Path("logs/evaluate_navigation_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Navigation evaluation finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")
    print(json.dumps(summary["aggregate"], indent=2))

    if failed:
        print("Failed scenes:")
        for scene_id in failed:
            print(f"  - {scene_id}")
        raise SystemExit(1)

    print("All scenes processed successfully.")


if __name__ == "__main__":
    main()
