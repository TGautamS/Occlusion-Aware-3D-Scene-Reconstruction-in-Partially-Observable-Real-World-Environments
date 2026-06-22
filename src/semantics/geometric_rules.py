#!/usr/bin/env python3
"""
Geometry-rule semantic labeling utilities for OCC3D.

This module contains the reusable geometry-only semantic labeling rule that was
originally used in the experimental ``run_geometry_only_semantics_test15.py``
script. It is kept as a normal library module because PTv3/Pointcept feature
construction can use the rule output as an auxiliary feature.

It predicts OCC3D labels from point coordinates and normals only:

    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object

The function intentionally does not depend on SegFormer or any learned model.
"""

from __future__ import annotations

import numpy as np

from semantics.class_mapping import (
    CLASS_NAMES_6,
    FLOOR_ID,
    WALL_ID,
    CEILING_ID,
    PLATFORM_ID,
    OBJECT_ID,
)
from semantics.geometric_refine import _fit_candidate_planes


HORIZONTAL_NZ = 0.82
VERTICAL_NZ = 0.30
FLOOR_BAND_M = 0.12
CEILING_BAND_M = 0.18
PLATFORM_MIN_M = 0.28
PLATFORM_MAX_M = 1.35
CEILING_MIN_ABOVE_FLOOR_M = 1.70


def label_geometry(
    points: np.ndarray,
    normals: np.ndarray,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Assign coarse OCC3D semantic labels using only geometry.

    Args:
        points:
            Nx3 point or vertex coordinates.
        normals:
            Nx3 normals aligned with points. If missing or mismatched, the normal
            cues are ignored and height/plane rules dominate.
        verbose:
            Print class statistics.

    Returns:
        labels:
            uint8 labels in OCC3D class ids.
        stats:
            Dictionary with plane and class-count diagnostics.
    """
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    n = len(points)

    labels = np.full(n, OBJECT_ID, dtype=np.uint8)
    stats = {
        "n_points": int(n),
        "planes_found": 0,
        "floor_z": None,
        "ceiling_z": None,
        "floor": 0,
        "wall": 0,
        "ceiling": 0,
        "platform": 0,
        "object": 0,
        "unknown": 0,
    }

    if n == 0:
        return labels, stats

    z = points[:, 2]
    abs_nz = np.abs(normals[:, 2]) if len(normals) == n else np.zeros(n, dtype=np.float32)

    planes = _fit_candidate_planes(points)
    stats["planes_found"] = len(planes)

    horizontal = [p for p in planes if p["abs_nz"] >= HORIZONTAL_NZ]
    vertical = [p for p in planes if p["abs_nz"] <= VERTICAL_NZ]

    z_low = float(np.percentile(z, 1.0))
    z_high = float(np.percentile(z, 99.0))
    floor_z = z_low
    ceiling_z = None

    structural = np.zeros(n, dtype=bool)

    # Floor: lowest horizontal RANSAC plane plus low horizontal band.
    if horizontal:
        floor_plane = min(horizontal, key=lambda p: p["median_z"])
        floor_z = float(floor_plane["median_z"])
        floor_mask = floor_plane["mask"] | (
            (np.abs(z - floor_z) <= FLOOR_BAND_M) & (abs_nz >= 0.45)
        )
    else:
        floor_mask = (z <= z_low + FLOOR_BAND_M) & (abs_nz >= 0.35)

    labels[floor_mask] = FLOOR_ID
    structural |= floor_mask
    stats["floor_z"] = float(floor_z)

    # Ceiling: highest plausible horizontal plane plus high horizontal band.
    if horizontal:
        for cand in sorted(horizontal, key=lambda p: p["median_z"], reverse=True):
            if cand["median_z"] >= floor_z + CEILING_MIN_ABOVE_FLOOR_M:
                ceiling_z = float(cand["median_z"])
                break

    if ceiling_z is None and (z_high >= floor_z + CEILING_MIN_ABOVE_FLOOR_M):
        ceiling_z = z_high

    if ceiling_z is not None:
        ceil_mask = (np.abs(z - ceiling_z) <= CEILING_BAND_M) & (abs_nz >= 0.35)
        if horizontal:
            for cand in horizontal:
                if abs(cand["median_z"] - ceiling_z) <= CEILING_BAND_M:
                    ceil_mask |= cand["mask"]
        labels[ceil_mask] = CEILING_ID
        structural |= ceil_mask
        stats["ceiling_z"] = float(ceiling_z)

    # Walls: dominant vertical planes, excluding floor/ceiling points.
    wall_mask = np.zeros(n, dtype=bool)
    for plane in vertical:
        mask = plane["mask"] & (~floor_mask)
        if ceiling_z is not None:
            mask &= np.abs(z - ceiling_z) > CEILING_BAND_M
        if mask.sum() > 0:
            height = np.percentile(z[mask], 95) - np.percentile(z[mask], 5)
            if height >= 0.8:
                wall_mask |= mask

    labels[wall_mask] = WALL_ID
    structural |= wall_mask

    # Platform: mid-height horizontal planes / top surfaces.
    rel_z = z - floor_z
    platform_mask = (
        (rel_z >= PLATFORM_MIN_M)
        & (rel_z <= PLATFORM_MAX_M)
        & (abs_nz >= 0.55)
        & (~structural)
    )

    for plane in horizontal:
        rel_plane_z = plane["median_z"] - floor_z
        if PLATFORM_MIN_M <= rel_plane_z <= PLATFORM_MAX_M:
            platform_mask |= plane["mask"] & (~structural)

    labels[platform_mask] = PLATFORM_ID

    for class_id, name in enumerate(CLASS_NAMES_6):
        stats[name] = int((labels == class_id).sum())

    if verbose:
        ceiling_text = "None" if stats["ceiling_z"] is None else f"{stats['ceiling_z']:.2f}"
        print(
            f"  [geom-rule] planes={stats['planes_found']} "
            f"floor_z={stats['floor_z']:.2f} ceiling_z={ceiling_text}"
        )
        for class_id, name in enumerate(CLASS_NAMES_6):
            count = int((labels == class_id).sum())
            print(f"    {name:>10}: {count:>8} ({100 * count / max(n, 1):.1f}%)")

    return labels, stats


__all__ = ["label_geometry"]
