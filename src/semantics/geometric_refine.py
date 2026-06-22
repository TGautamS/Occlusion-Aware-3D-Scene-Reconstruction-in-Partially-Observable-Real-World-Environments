"""Geometry-aware refinement for coarse semantic labels.

This is a lightweight post-processing step for the 6-class project labels:
    floor, wall, ceiling, platform, object, unknown

It does not require retraining. It uses the geometry of the reconstructed mesh or
point cloud to correct obvious semantic mistakes:
  - lowest dominant horizontal plane -> floor
  - highest dominant horizontal plane -> ceiling
  - dominant vertical planes -> wall
  - implausible floor/ceiling labels at mid-height -> platform/object

The refinement is intentionally conservative. It is meant to improve the final
semantic mesh labels without changing geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d


# Defaults are kept here so this module can be used without changing config.py.
MAX_RANSAC_POINTS = 200_000
MAX_PLANES = 10
PLANE_DIST_THRESH = 0.045      # 4.5 cm; slightly relaxed for sparse/noisy meshes
MIN_PLANE_INLIERS_ABS = 2_000
MIN_PLANE_INLIER_FRAC = 0.006  # at least 0.6% of full vertices/points
HORIZONTAL_NZ = 0.85           # |normal_z| >= this -> horizontal plane
VERTICAL_NZ = 0.25             # |normal_z| <= this -> vertical plane
CEILING_MIN_ABOVE_FLOOR = 1.70 # meters; avoid marking tables as ceiling
FLOOR_BAND = 0.20              # floor labels above floor+20cm are suspicious
CEILING_BAND = 0.30            # ceiling labels below ceiling-30cm are suspicious
PLATFORM_Z_MIN = 0.30          # relative to floor
PLATFORM_Z_MAX = 1.35          # relative to floor


def _as_np(x):
    return np.asarray(x, dtype=np.float32)


def _plane_normal(plane):
    n = np.asarray(plane[:3], dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        return n, 0.0
    return n / norm, norm


def _plane_dist(points: np.ndarray, plane) -> np.ndarray:
    n = np.asarray(plane[:3], dtype=np.float64)
    d = float(plane[3])
    denom = np.linalg.norm(n) + 1e-12
    return np.abs(points.astype(np.float64) @ n + d) / denom


def _sample_points(points: np.ndarray, max_points: int = MAX_RANSAC_POINTS):
    n = len(points)
    if n <= max_points:
        return points, np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=max_points, replace=False)
    return points[idx], idx


def _fit_candidate_planes(points: np.ndarray) -> List[Dict]:
    """Fit candidate planes on a subsample, then score inliers on full points."""
    if len(points) < MIN_PLANE_INLIERS_ABS:
        return []

    sample, sample_idx = _sample_points(points)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(sample)

    remaining = pcd
    planes = []
    min_sample_inliers = max(500, int(0.005 * len(sample)))
    min_full_inliers = max(MIN_PLANE_INLIERS_ABS, int(MIN_PLANE_INLIER_FRAC * len(points)))

    for _ in range(MAX_PLANES):
        if len(remaining.points) < min_sample_inliers:
            break
        try:
            plane, inliers = remaining.segment_plane(
                distance_threshold=PLANE_DIST_THRESH,
                ransac_n=3,
                num_iterations=1000,
            )
        except RuntimeError:
            break

        if len(inliers) < min_sample_inliers:
            break

        d_full = _plane_dist(points, plane)
        full_mask = d_full <= PLANE_DIST_THRESH
        n_full = int(full_mask.sum())
        if n_full >= min_full_inliers:
            n_unit, _ = _plane_normal(plane)
            z_med = float(np.median(points[full_mask, 2]))
            planes.append({
                "plane": tuple(float(x) for x in plane),
                "normal": n_unit.astype(float),
                "mask": full_mask,
                "n_inliers": n_full,
                "median_z": z_med,
                "abs_nz": float(abs(n_unit[2])),
            })

        remaining = remaining.select_by_index(inliers, invert=True)

    return planes


def _class_hist(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.sum() == 0:
        return np.zeros(config.N_CLASSES, dtype=np.int64)
    return np.bincount(labels[mask].astype(np.int64), minlength=config.N_CLASSES)


def refine_semantic_labels(points, labels, verbose: bool = False) -> Tuple[np.ndarray, Dict]:
    """Refine 6-class semantic labels using simple geometric constraints.

    Args:
        points: (N, 3) vertices or point-cloud points in ScanNet/world coordinates.
        labels: (N,) coarse labels using config.CLASS_* ids.
        verbose: print diagnostic summary.

    Returns:
        refined_labels, stats
    """
    points = _as_np(points)
    labels = np.asarray(labels, dtype=np.uint8)
    refined = labels.copy()

    stats = {
        "enabled": True,
        "n_points": int(len(points)),
        "n_changed": 0,
        "planes_found": 0,
        "floor_inliers": 0,
        "ceiling_inliers": 0,
        "wall_inliers": 0,
        "implausible_floor_to_platform": 0,
        "implausible_ceiling_to_object": 0,
    }

    if len(points) == 0 or len(points) != len(labels):
        stats["enabled"] = False
        stats["reason"] = "empty_or_length_mismatch"
        return refined, stats

    z = points[:, 2]
    z_lo = float(np.percentile(z, 1.0))
    z_hi = float(np.percentile(z, 99.0))
    z_range = max(z_hi - z_lo, 1e-6)

    planes = _fit_candidate_planes(points)
    stats["planes_found"] = len(planes)

    horizontal = [p for p in planes if p["abs_nz"] >= HORIZONTAL_NZ]
    vertical = [p for p in planes if p["abs_nz"] <= VERTICAL_NZ]

    structural_mask = np.zeros(len(points), dtype=bool)
    floor_z = z_lo
    ceiling_z = None

    # Lowest dominant horizontal plane -> floor.
    if horizontal:
        floor_plane = min(horizontal, key=lambda p: p["median_z"])
        floor_mask = floor_plane["mask"]
        refined[floor_mask] = config.CLASS_FLOOR
        structural_mask |= floor_mask
        floor_z = floor_plane["median_z"]
        stats["floor_inliers"] = int(floor_mask.sum())
        stats["floor_z"] = float(floor_z)

    # Highest dominant horizontal plane -> ceiling, but only if plausible height.
    if horizontal:
        ceil_candidates = sorted(horizontal, key=lambda p: p["median_z"], reverse=True)
        for cand in ceil_candidates:
            if cand["median_z"] >= floor_z + CEILING_MIN_ABOVE_FLOOR:
                ceiling_mask = cand["mask"]
                refined[ceiling_mask] = config.CLASS_CEILING
                structural_mask |= ceiling_mask
                ceiling_z = cand["median_z"]
                stats["ceiling_inliers"] = int(ceiling_mask.sum())
                stats["ceiling_z"] = float(ceiling_z)
                break

    # Dominant vertical planes -> wall. Use a conservative overwrite rule:
    # do not overwrite confident platform labels, and only overwrite object labels
    # if the plane already has enough wall/structural support.
    wall_union = np.zeros(len(points), dtype=bool)
    for p in vertical:
        mask = p["mask"]
        hist = _class_hist(refined, mask)
        n = max(int(mask.sum()), 1)
        structural_share = float(
            hist[config.CLASS_FLOOR]
            + hist[config.CLASS_WALL]
            + hist[config.CLASS_CEILING]
            + hist[config.CLASS_UNKNOWN]
        ) / n
        wall_share = float(hist[config.CLASS_WALL]) / n

        if structural_share < 0.35 and wall_share < 0.15:
            continue

        overwrite = mask & (refined != config.CLASS_PLATFORM)
        refined[overwrite] = config.CLASS_WALL
        wall_union |= overwrite

    structural_mask |= wall_union
    stats["wall_inliers"] = int(wall_union.sum())

    # Remaining implausible structural labels. Keep plausible floor/wall/ceiling;
    # only correct floor/ceiling labels that are clearly at the wrong height.
    rel_z = z - floor_z
    bad_floor = (refined == config.CLASS_FLOOR) & (rel_z > FLOOR_BAND) & (~structural_mask)
    to_platform = bad_floor & (rel_z >= PLATFORM_Z_MIN) & (rel_z <= PLATFORM_Z_MAX)
    refined[to_platform] = config.CLASS_PLATFORM
    refined[bad_floor & (~to_platform)] = config.CLASS_OBJECT
    stats["implausible_floor_to_platform"] = int(to_platform.sum())

    if ceiling_z is not None:
        bad_ceiling = (refined == config.CLASS_CEILING) & (z < ceiling_z - CEILING_BAND) & (~structural_mask)
        refined[bad_ceiling] = config.CLASS_OBJECT
        stats["implausible_ceiling_to_object"] = int(bad_ceiling.sum())

    changed = refined != labels
    stats["n_changed"] = int(changed.sum())
    stats["changed_percent"] = float(100.0 * changed.sum() / max(len(labels), 1))

    if verbose:
        print(
            "  [sem-refine] "
            f"planes={stats['planes_found']} "
            f"floor={stats['floor_inliers']:,} "
            f"ceiling={stats['ceiling_inliers']:,} "
            f"wall={stats['wall_inliers']:,} "
            f"changed={stats['n_changed']:,} ({stats['changed_percent']:.2f}%)"
        )

    return refined.astype(np.uint8), stats
