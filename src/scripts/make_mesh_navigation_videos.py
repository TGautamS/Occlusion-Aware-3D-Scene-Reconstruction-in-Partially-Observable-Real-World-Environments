#!/usr/bin/env python3
"""
Generate bright MP4 videos showing semantic mesh, occupancy overlay, and robot path.

This visualization script follows the older bright demo-video style while using
this repository's cleaned output layout.

Default input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh_trimmed.ply
    outputs/geometry_sparse_stride10/<scene_id>/semantics/labeled_cloud.ply
    outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels.npy
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.npz
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_eval.json

Default output:
    results/occ3d_mesh_navigation_videos/per_scene/<scene_id>_3d_mesh_robot_path_bright.mp4
    results/occ3d_mesh_navigation_videos/per_scene/<scene_id>_thumbnail.png
    results/occ3d_mesh_navigation_videos/video_summary.json
    logs/make_mesh_navigation_videos_summary.json

The video shows:
    - bright semantic-colored reconstructed mesh vertices,
    - free / occupied / occluded 2.5D occupancy overlay on the floor plane,
    - naive path in orange,
    - risk-aware final path in lime green,
    - animated yellow robot marker following the risk-aware path,
    - start and goal markers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from nav.costmap import build_cost_map, grid_to_world, world_to_grid
from nav.planner import astar
from occupancy.carve import STATE_FREE, STATE_OCCLUDED, STATE_OCCUPIED


CLASS_COLORS = {
    0: np.array([140, 100, 60], dtype=np.uint8),
    1: np.array([220, 220, 220], dtype=np.uint8),
    2: np.array([170, 220, 255], dtype=np.uint8),
    3: np.array([65, 130, 255], dtype=np.uint8),
    4: np.array([255, 140, 50], dtype=np.uint8),
    5: np.array([90, 90, 90], dtype=np.uint8),
}

COLOR_FREE = np.array([90, 220, 110], dtype=np.uint8) / 255.0
COLOR_OCC = np.array([230, 70, 70], dtype=np.uint8) / 255.0
COLOR_OCCLUDED = np.array([120, 120, 120], dtype=np.uint8) / 255.0

COLOR_PATH_FINAL = "limegreen"
COLOR_PATH_NAIVE = "orange"
COLOR_PATH_TRAIL = "deepskyblue"
COLOR_ROBOT = "yellow"

MESH_FILES = {
    "single_poisson_trimmed": ("mesh", "single_poisson_mesh_trimmed.ply"),
    "single_poisson": ("mesh", "single_poisson_mesh.ply"),
    "semantic_mesh_trimmed": ("mesh", "semantic_mesh_trimmed.ply"),
    "semantic_mesh": ("mesh", "semantic_mesh.ply"),
    "baseline_sparse_only": ("geometry", "baseline_sparse_only.ply"),
}


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def npz_get(data: np.lib.npyio.NpzFile, key: str, default):
    return data[key] if key in data.files else default


def clamp_ij(ij, shape):
    r, c = int(ij[0]), int(ij[1])
    r = max(0, min(r, shape[0] - 1))
    c = max(0, min(c, shape[1] - 1))
    return (r, c)


def mesh_path(output_root: Path, scene: str, mesh_source: str) -> Path:
    subdir, filename = MESH_FILES[mesh_source]
    path = output_root / scene / subdir / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_semantic_mesh_points(scene: str, args: argparse.Namespace):
    """Recolor selected mesh vertices from nearest semantic point labels."""
    selected_mesh_path = mesh_path(args.output_root, scene, args.mesh_source)
    semantic_cloud_path = args.output_root / scene / "semantics" / args.semantic_cloud_name
    label_path = args.output_root / scene / "semantics" / args.labels_name

    mesh = o3d.io.read_triangle_mesh(str(selected_mesh_path))
    if mesh is None or len(mesh.vertices) == 0:
        raise RuntimeError(f"Empty or unreadable mesh: {selected_mesh_path}")

    verts = np.asarray(mesh.vertices).astype(np.float32)
    if len(verts) == 0:
        raise RuntimeError(f"Empty mesh: {selected_mesh_path}")

    labels = None
    semantic_points = None

    if semantic_cloud_path.exists() and label_path.exists():
        pcd = o3d.io.read_point_cloud(str(semantic_cloud_path))
        semantic_points = np.asarray(pcd.points).astype(np.float32)
        labels = np.load(label_path).astype(np.int64).reshape(-1)

        if len(semantic_points) == 0 or len(labels) != len(semantic_points):
            raise RuntimeError(
                f"Invalid semantic cloud/label count for {scene}: "
                f"points={len(semantic_points)}, labels={len(labels)}"
            )

    elif label_path.exists():
        labels = np.load(label_path).astype(np.int64).reshape(-1)
        if len(labels) != len(verts):
            raise RuntimeError(
                f"Missing semantic cloud and labels do not match mesh vertices for {scene}: "
                f"labels={len(labels)}, verts={len(verts)}"
            )
    else:
        raise FileNotFoundError(
            f"Missing semantic labels for {scene}: expected {label_path}. "
            "Run semantic projection first or pass --labels-name."
        )

    # Sample vertices before nearest-neighbor semantic assignment for speed.
    if len(verts) > args.max_mesh_points:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(verts), size=args.max_mesh_points, replace=False)
        verts = verts[idx]
        if semantic_points is None and labels is not None and len(labels) == len(mesh.vertices):
            labels = labels[idx]

    if semantic_points is not None:
        tree = cKDTree(semantic_points)
        _, nn = tree.query(verts, k=1)
        mesh_labels = labels[nn]
    else:
        mesh_labels = labels

    mesh_labels = np.clip(mesh_labels.astype(np.int64), 0, 5)
    colors = np.stack([CLASS_COLORS[int(c)] for c in mesh_labels], axis=0).astype(np.float32) / 255.0
    colors = np.clip(colors * args.semantic_brightness + args.semantic_brightness_bias, 0.0, 1.0)

    return verts, colors, selected_mesh_path, semantic_cloud_path, label_path


def load_grid_2p5d(output_root: Path, scene: str):
    grid_path = output_root / scene / "occupancy" / "grid_2p5d.npz"
    if not grid_path.exists():
        raise FileNotFoundError(grid_path)

    data = np.load(grid_path)
    if "state" in data.files:
        grid = data["state"].astype(np.uint8)
    elif "grid" in data.files:
        grid = data["grid"].astype(np.uint8)
    else:
        raise KeyError(f"{grid_path} has neither state nor grid")

    if "origin_xy" in data.files:
        origin_xy = np.asarray(data["origin_xy"], dtype=np.float32).reshape(-1)[:2]
    elif "origin" in data.files:
        origin_xy = np.asarray(data["origin"], dtype=np.float32).reshape(-1)[:2]
    else:
        origin_xy = np.zeros(2, dtype=np.float32)

    voxel = float(data["voxel"]) if "voxel" in data.files else float(config.VOXEL_SIZE)
    return grid, origin_xy, voxel, grid_path


def path_state_counts(path_grid, grid):
    if not path_grid:
        return {"free": 0, "occupied": 0, "occluded": 0, "cells": 0}
    states = np.asarray([grid[r, c] for r, c in path_grid], dtype=np.uint8)
    return {
        "free": int((states == STATE_FREE).sum()),
        "occupied": int((states == STATE_OCCUPIED).sum()),
        "occluded": int((states == STATE_OCCLUDED).sum()),
        "cells": int(len(states)),
    }


def world_path_to_grid(path_xy, origin_xy, voxel, shape):
    out = []
    for xy in np.asarray(path_xy, dtype=np.float32):
        out.append(clamp_ij(world_to_grid(xy, origin_xy, voxel), shape))
    return out


def load_saved_paths(output_root: Path, scene: str, grid, origin_xy, voxel):
    path = output_root / scene / "navigation" / "navigation_paths.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path)

    risky_xy = np.asarray(npz_get(data, "risky_path_world", np.zeros((0, 2))), dtype=np.float32)
    naive_xy = np.asarray(npz_get(data, "naive_path_world", np.zeros((0, 2))), dtype=np.float32)
    start_world = np.asarray(npz_get(data, "start_world", np.zeros(2)), dtype=np.float32).reshape(-1)[:2]
    goal_world = np.asarray(npz_get(data, "goal_world", np.zeros(2)), dtype=np.float32).reshape(-1)[:2]

    risky_grid = np.asarray(npz_get(data, "risky_path_grid", np.zeros((0, 2))), dtype=np.int64)
    naive_grid = np.asarray(npz_get(data, "naive_path_grid", np.zeros((0, 2))), dtype=np.int64)

    if len(risky_grid) == 0 and len(risky_xy) > 0:
        risky_grid_list = world_path_to_grid(risky_xy, origin_xy, voxel, grid.shape)
    else:
        risky_grid_list = [clamp_ij(p, grid.shape) for p in risky_grid]

    if len(naive_grid) == 0 and len(naive_xy) > 0:
        naive_grid_list = world_path_to_grid(naive_xy, origin_xy, voxel, grid.shape)
    else:
        naive_grid_list = [clamp_ij(p, grid.shape) for p in naive_grid]

    return {
        "path_file": path,
        "start_world": start_world,
        "goal_world": goal_world,
        "risky_xy": risky_xy,
        "naive_xy": naive_xy,
        "risky_grid": risky_grid_list,
        "naive_grid": naive_grid_list,
        "risky_total": None,
        "naive_total": None,
    }


def recompute_paths(grid, origin_xy, voxel, start_world, goal_world, risky_occluded_cost):
    start_ij = clamp_ij(world_to_grid(start_world, origin_xy, voxel), grid.shape)
    goal_ij = clamp_ij(world_to_grid(goal_world, origin_xy, voxel), grid.shape)

    risky_cost = build_cost_map(grid, mode="risky", inflate_cells=config.INFLATE_CELLS)
    risky_cost = risky_cost.copy()
    risky_cost[(grid == STATE_OCCLUDED) & np.isfinite(risky_cost)] = float(risky_occluded_cost)

    naive_cost = build_cost_map(grid, mode="naive", inflate_cells=config.INFLATE_CELLS)

    risky_grid, risky_total = astar(risky_cost, start_ij, goal_ij)
    naive_grid, naive_total = astar(naive_cost, start_ij, goal_ij)

    if len(risky_grid) == 0 or len(naive_grid) == 0:
        raise RuntimeError("No valid risky/naive path after recomputation")

    risky_xy = np.asarray([grid_to_world(p, origin_xy, voxel) for p in risky_grid], dtype=np.float32)
    naive_xy = np.asarray([grid_to_world(p, origin_xy, voxel) for p in naive_grid], dtype=np.float32)

    return {
        "risky_xy": risky_xy,
        "naive_xy": naive_xy,
        "risky_grid": risky_grid,
        "naive_grid": naive_grid,
        "risky_total": risky_total,
        "naive_total": naive_total,
    }


def load_nav_and_grid(scene: str, args: argparse.Namespace):
    grid, origin_xy, voxel, grid_path = load_grid_2p5d(args.output_root, scene)
    saved = load_saved_paths(args.output_root, scene, grid, origin_xy, voxel)

    if args.path_source == "recompute":
        try:
            recomputed = recompute_paths(
                grid=grid,
                origin_xy=origin_xy,
                voxel=voxel,
                start_world=saved["start_world"],
                goal_world=saved["goal_world"],
                risky_occluded_cost=args.risky_occluded_cost,
            )
            saved.update(recomputed)
            saved["path_source"] = "recomputed"
        except Exception as exc:
            if args.fail_on_recompute_error:
                raise
            print(f"  [video] recompute failed for {scene}; using saved paths: {exc}")
            saved["path_source"] = "saved_after_recompute_failure"
    else:
        saved["path_source"] = "saved"

    if len(saved["risky_xy"]) == 0 or len(saved["naive_xy"]) == 0:
        raise RuntimeError(f"No valid saved paths for {scene}")

    risky_counts = path_state_counts(saved["risky_grid"], grid)
    naive_counts = path_state_counts(saved["naive_grid"], grid)

    saved.update(
        {
            "grid": grid,
            "origin_xy": origin_xy,
            "voxel": voxel,
            "grid_path": grid_path,
            "risky_occ": risky_counts["occluded"],
            "naive_occ": naive_counts["occluded"],
            "risky_counts": risky_counts,
            "naive_counts": naive_counts,
        }
    )
    return saved


def interpolate_path(path_xy, n_frames):
    if len(path_xy) == 0:
        return np.zeros((n_frames, 2), dtype=np.float32)
    if len(path_xy) == 1:
        return np.repeat(path_xy[:1], n_frames, axis=0)

    seg = np.linalg.norm(np.diff(path_xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 1e-6:
        return np.repeat(path_xy[:1], n_frames, axis=0)

    targets = np.linspace(0, total, n_frames)
    out = []
    for target in targets:
        j = np.searchsorted(cum, target, side="right") - 1
        j = min(max(j, 0), len(path_xy) - 2)
        alpha = (target - cum[j]) / max(seg[j], 1e-6)
        p = path_xy[j] * (1.0 - alpha) + path_xy[j + 1] * alpha
        out.append(p)
    return np.asarray(out, dtype=np.float32)


def floor_z(mesh_xyz):
    return float(np.percentile(mesh_xyz[:, 2], 5))


def to_xyz(path_xy, z):
    if len(path_xy) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return np.c_[path_xy[:, :2], np.full(len(path_xy), z, dtype=np.float32)]


def equal_3d_axes(ax, mesh_xyz, extra_xy=None):
    xs = mesh_xyz[:, 0]
    ys = mesh_xyz[:, 1]
    zs = mesh_xyz[:, 2]

    if extra_xy is not None and len(extra_xy) > 0:
        xs = np.concatenate([xs, extra_xy[:, 0]])
        ys = np.concatenate([ys, extra_xy[:, 1]])

    cx = 0.5 * (xs.min() + xs.max())
    cy = 0.5 * (ys.min() + ys.max())
    rx = xs.max() - xs.min()
    ry = ys.max() - ys.min()
    radius = max(rx, ry, 1.0) * 0.58

    zmin = np.percentile(zs, 1) - 0.12
    zmax = np.percentile(zs, 99) + 0.45

    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius, cy + radius)
    ax.set_zlim(zmin, zmax)


def fig_to_bgr(fig, width: int, height: int):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    rgb = rgba[:, :, :3]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return bgr


def build_occupancy_overlay(grid, origin_xy, voxel, z_plane, max_cells, seed):
    free_idx = np.argwhere(grid == STATE_FREE)
    occ_idx = np.argwhere(grid == STATE_OCCUPIED)
    occu_idx = np.argwhere(grid == STATE_OCCLUDED)

    def sample(idx, cap, offset):
        if len(idx) <= cap:
            return idx
        rng = np.random.default_rng(seed + offset)
        keep = rng.choice(len(idx), size=cap, replace=False)
        return idx[keep]

    free_idx = sample(free_idx, int(max_cells * 0.70), 101)
    occ_idx = sample(occ_idx, int(max_cells * 0.15), 202)
    occu_idx = sample(occu_idx, int(max_cells * 0.15), 303)

    def to_world(idx):
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        xy = np.asarray([grid_to_world((int(r), int(c)), origin_xy, voxel) for r, c in idx], dtype=np.float32)
        z = np.full((len(xy), 1), z_plane, dtype=np.float32)
        return np.concatenate([xy, z], axis=1)

    return to_world(free_idx), to_world(occ_idx), to_world(occu_idx)


def make_video(scene: str, args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    out_dir = args.results_root / "per_scene"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_video = out_dir / f"{scene}_3d_mesh_robot_path_bright.mp4"
    out_thumb = out_dir / f"{scene}_thumbnail.png"

    if out_video.exists() and not args.force:
        print(f"[SKIP] {scene}: video exists -> {out_video}")
        return {"scene": scene, "status": "skipped_existing", "video": str(out_video)}

    print("\n" + "=" * 80)
    print("Creating bright 3D mesh robot path video:", scene)
    print("=" * 80)

    mesh_xyz, mesh_rgb, mesh_file, semantic_cloud_file, label_file = load_semantic_mesh_points(scene, args)
    nav = load_nav_and_grid(scene, args)

    risky_xy = nav["risky_xy"]
    naive_xy = nav["naive_xy"]

    z0 = floor_z(mesh_xyz)
    path_z = z0 + args.path_z_offset

    risky_xyz = to_xyz(risky_xy, path_z)
    naive_xyz = to_xyz(naive_xy, path_z)
    robot_xy = interpolate_path(risky_xy, args.frames)
    robot_xyz = to_xyz(robot_xy, path_z + args.robot_z_offset)

    free_xyz, occ_xyz, occu_xyz = build_occupancy_overlay(
        nav["grid"],
        nav["origin_xy"],
        nav["voxel"],
        z_plane=z0 - args.occupancy_z_offset,
        max_cells=args.max_overlay_cells,
        seed=args.seed,
    )

    print(f"  mesh          : {mesh_file}")
    print(f"  semantic cloud: {semantic_cloud_file}")
    print(f"  labels        : {label_file}")
    print(f"  grid          : {nav['grid_path']}")
    print(f"  path source   : {nav['path_source']}")
    print(f"  output        : {out_video}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter: {out_video}")

    all_path_xy = np.vstack([risky_xy, naive_xy]) if len(risky_xy) and len(naive_xy) else None
    thumbnail_saved = False

    for frame_idx in range(args.frames):
        fig = plt.figure(figsize=(args.width / 100.0, args.height / 100.0), dpi=100)
        ax = fig.add_subplot(111, projection="3d")

        fig.patch.set_facecolor("white")
        ax.set_facecolor((0.98, 0.99, 1.00))

        if args.show_occupancy_overlay:
            if len(free_xyz):
                ax.scatter(
                    free_xyz[:, 0], free_xyz[:, 1], free_xyz[:, 2],
                    c=[COLOR_FREE], s=args.free_cell_size, marker="s", alpha=args.free_alpha, linewidths=0,
                )
            if len(occ_xyz):
                ax.scatter(
                    occ_xyz[:, 0], occ_xyz[:, 1], occ_xyz[:, 2],
                    c=[COLOR_OCC], s=args.occupied_cell_size, marker="s", alpha=args.occupied_alpha, linewidths=0,
                )
            if len(occu_xyz):
                ax.scatter(
                    occu_xyz[:, 0], occu_xyz[:, 1], occu_xyz[:, 2],
                    c=[COLOR_OCCLUDED], s=args.occluded_cell_size, marker="s", alpha=args.occluded_alpha, linewidths=0,
                )

        ax.scatter(
            mesh_xyz[:, 0], mesh_xyz[:, 1], mesh_xyz[:, 2],
            c=mesh_rgb,
            s=args.mesh_point_size,
            linewidths=0,
            alpha=args.mesh_alpha,
            depthshade=False,
        )

        ax.plot(
            naive_xyz[:, 0], naive_xyz[:, 1], naive_xyz[:, 2],
            color=COLOR_PATH_NAIVE,
            linewidth=args.naive_linewidth,
            linestyle="--",
            label=f"Naive path ({nav['naive_occ']} occluded cells)",
        )

        ax.plot(
            risky_xyz[:, 0], risky_xyz[:, 1], risky_xyz[:, 2],
            color=COLOR_PATH_FINAL,
            linewidth=args.risky_linewidth,
            label=f"Risk-aware final path ({nav['risky_occ']} occluded cells)",
        )

        trail = robot_xyz[: frame_idx + 1]
        ax.plot(
            trail[:, 0], trail[:, 1], trail[:, 2],
            color=COLOR_PATH_TRAIL,
            linewidth=args.trail_linewidth,
            label="Robot progress",
        )

        p = robot_xyz[min(frame_idx, len(robot_xyz) - 1)]
        ax.scatter(
            [p[0]], [p[1]], [p[2]],
            c=COLOR_ROBOT,
            s=args.robot_size,
            edgecolors="black",
            linewidths=1.3,
        )

        ax.scatter(
            [risky_xyz[0, 0]], [risky_xyz[0, 1]], [risky_xyz[0, 2] + 0.03],
            c="white", s=args.start_size, edgecolors="black", linewidths=1.2, label="Start",
        )
        ax.scatter(
            [risky_xyz[-1, 0]], [risky_xyz[-1, 1]], [risky_xyz[-1, 2] + 0.03],
            c="magenta", s=args.goal_size, edgecolors="black", linewidths=1.2, label="Goal",
        )

        equal_3d_axes(ax, mesh_xyz, all_path_xy)
        ax.view_init(elev=args.elev, azim=args.azim_start + args.azim_sweep * frame_idx / max(args.frames - 1, 1))

        ax.set_title(
            f"{scene}: Bright semantic 3D mesh + occupancy overlay + robot path",
            fontsize=12,
            pad=14,
            color="black",
        )
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.xaxis.label.set_color("black")
        ax.yaxis.label.set_color("black")
        ax.zaxis.label.set_color("black")
        ax.tick_params(colors="black")

        ax.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        ax.grid(True, alpha=0.18)
        ax.legend(loc="upper left", fontsize=7, framealpha=0.92)

        reduction = nav["naive_occ"] - nav["risky_occ"]
        info = (
            f"Free=green  Occupied=red  Occluded=gray   |   "
            f"Naive occ cells={nav['naive_occ']}   Final occ cells={nav['risky_occ']}   Reduced={reduction}"
        )
        ax.text2D(
            0.015, 0.02, info,
            transform=ax.transAxes,
            fontsize=9,
            color="black",
            bbox=dict(facecolor="white", alpha=0.90, edgecolor="lightgray", boxstyle="round,pad=0.45"),
        )

        fig.tight_layout()
        bgr = fig_to_bgr(fig, args.width, args.height)
        writer.write(bgr)
        if not thumbnail_saved:
            cv2.imwrite(str(out_thumb), bgr)
            thumbnail_saved = True
        plt.close(fig)

    writer.release()

    print("Saved:", out_video)
    return {
        "scene": scene,
        "status": "ok",
        "video": str(out_video),
        "thumbnail": str(out_thumb),
        "mesh": str(mesh_file),
        "semantic_cloud": str(semantic_cloud_file),
        "labels": str(label_file),
        "grid": str(nav["grid_path"]),
        "path_source": nav["path_source"],
        "risky_occluded_cells": int(nav["risky_occ"]),
        "naive_occluded_cells": int(nav["naive_occ"]),
        "occluded_reduction": int(nav["naive_occ"] - nav["risky_occ"]),
        "frames": int(args.frames),
        "fps": int(args.fps),
        "n_mesh_points_rendered": int(len(mesh_xyz)),
        "runtime_sec": float(time.time() - started),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create bright semantic mesh + robot path MP4 videos.")

    parser.add_argument("--scene-list", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--results-root", type=Path, default=Path("results/occ3d_mesh_navigation_videos"))
    parser.add_argument("--mesh-source", choices=sorted(MESH_FILES), default="single_poisson_trimmed")
    parser.add_argument("--semantic-cloud-name", type=str, default="labeled_cloud.ply")
    parser.add_argument("--labels-name", type=str, default="point_labels.npy")

    parser.add_argument("--path-source", choices=["saved", "recompute"], default="saved")
    parser.add_argument("--risky-occluded-cost", type=float, default=200.0)
    parser.add_argument("--fail-on-recompute-error", action="store_true")

    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--frames", type=int, default=140)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--max-mesh-points", type=int, default=180000)
    parser.add_argument("--max-overlay-cells", type=int, default=120000)

    parser.add_argument("--semantic-brightness", type=float, default=1.12)
    parser.add_argument("--semantic-brightness-bias", type=float, default=0.03)
    parser.add_argument("--mesh-point-size", type=float, default=1.15)
    parser.add_argument("--mesh-alpha", type=float, default=0.96)

    parser.add_argument("--show-occupancy-overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--free-cell-size", type=float, default=8.0)
    parser.add_argument("--occupied-cell-size", type=float, default=12.0)
    parser.add_argument("--occluded-cell-size", type=float, default=10.0)
    parser.add_argument("--free-alpha", type=float, default=0.10)
    parser.add_argument("--occupied-alpha", type=float, default=0.28)
    parser.add_argument("--occluded-alpha", type=float, default=0.18)

    parser.add_argument("--risky-linewidth", type=float, default=4.5)
    parser.add_argument("--naive-linewidth", type=float, default=3.2)
    parser.add_argument("--trail-linewidth", type=float, default=3.2)
    parser.add_argument("--robot-size", type=float, default=160.0)
    parser.add_argument("--start-size", type=float, default=95.0)
    parser.add_argument("--goal-size", type=float, default=110.0)

    parser.add_argument("--path-z-offset", type=float, default=0.16)
    parser.add_argument("--robot-z-offset", type=float, default=0.08)
    parser.add_argument("--occupancy-z-offset", type=float, default=0.03)
    parser.add_argument("--elev", type=float, default=42.0)
    parser.add_argument("--azim-start", type=float, default=-70.0)
    parser.add_argument("--azim-sweep", type=float, default=150.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_root = args.output_root.resolve()
    args.results_root = args.results_root.resolve()
    args.results_root.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    scenes = read_scene_list(args.scene_list)
    created = []
    failed = {}
    scene_results = []

    print("=" * 80)
    print("OCC3D bright semantic mesh robot-path video generation")
    print("=" * 80)
    print(f"Scenes      : {len(scenes)}")
    print(f"Output root : {args.output_root}")
    print(f"Results root: {args.results_root}")
    print(f"Labels name : {args.labels_name}")
    print(f"Path source : {args.path_source}")

    start_all = time.time()
    for scene in scenes:
        try:
            result = make_video(scene, args)
            scene_results.append(result)
            if result.get("status") == "ok":
                created.append(result["video"])
        except Exception as exc:
            traceback.print_exc()
            failed[scene] = repr(exc)
            scene_results.append({"scene": scene, "status": "exception", "error": repr(exc)})
            if args.stop_on_error:
                raise

    manifest = {
        "created": created,
        "failed": failed,
        "runtime_sec": float(time.time() - start_all),
        "config": {
            "scene_list": str(args.scene_list),
            "output_root": str(args.output_root),
            "results_root": str(args.results_root),
            "mesh_source": args.mesh_source,
            "semantic_cloud_name": args.semantic_cloud_name,
            "labels_name": args.labels_name,
            "path_source": args.path_source,
            "frames": args.frames,
            "fps": args.fps,
            "max_mesh_points": args.max_mesh_points,
            "max_overlay_cells": args.max_overlay_cells,
        },
        "scenes": scene_results,
        "note": "Bright semantic mesh videos with explicit class colors, occupancy overlay, naive path, risk-aware final path, and animated robot marker.",
    }

    manifest_path = args.results_root / "mesh_path_video_manifest.json"
    summary_path = args.results_root / "video_summary.json"
    log_path = Path("logs/make_mesh_navigation_videos_summary.json")
    write_json(manifest_path, manifest)
    write_json(summary_path, manifest)
    write_json(log_path, manifest)

    print("\n" + "=" * 80)
    print("DONE")
    print(json.dumps({"created": created, "failed": failed}, indent=2))
    print("Output folder:", args.results_root / "per_scene")
    print("Manifest:", manifest_path)
    print("=" * 80)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
