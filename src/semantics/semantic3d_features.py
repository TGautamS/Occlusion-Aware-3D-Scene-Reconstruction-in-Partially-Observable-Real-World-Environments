"""Feature extraction and geometry utilities for 3D semantic classification.

The classifier is intentionally simple and CPU-friendly. It predicts the project's
coarse classes from 3D geometry features, avoiding the unreliable 2D->3D lifting
route observed in diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from eval.semantic_metrics import load_scannet_labels, nyu40_to_coarse


TRAIN_CLASS_IDS = np.array([
    config.CLASS_FLOOR,
    config.CLASS_WALL,
    config.CLASS_CEILING,
    config.CLASS_PLATFORM,
    config.CLASS_OBJECT,
], dtype=np.uint8)

TRAIN_CLASS_NAMES = [config.CLASS_NAMES[int(c)] for c in TRAIN_CLASS_IDS]

FEATURE_NAMES = [
    "x_centered",
    "y_centered",
    "z_centered",
    "z_rel_floor",
    "z_norm_scene",
    "radius_xy",
    "nx",
    "ny",
    "nz",
    "abs_nx",
    "abs_ny",
    "abs_nz",
    "horizontality",
    "verticality",
    "dist_to_floor_plane",
    "dist_to_ceiling_plane",
    "is_low_band",
    "is_high_band",
]


def scene_dir(scene_id: str) -> Path:
    return config.SCANNET_ROOT / scene_id


def load_gt_mesh(scene_id: str) -> o3d.geometry.TriangleMesh:
    path = scene_dir(scene_id) / f"{scene_id}_vh_clean_2.ply"
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh is None or len(mesh.vertices) == 0:
        raise FileNotFoundError(f"Could not read GT mesh: {path}")
    return mesh


def load_gt_vertices_and_labels(scene_id: str) -> Tuple[np.ndarray, np.ndarray]:
    path = scene_dir(scene_id) / f"{scene_id}_vh_clean_2.labels.ply"
    verts, nyu = load_scannet_labels(path)
    labels = nyu40_to_coarse(nyu).astype(np.uint8)
    return verts.astype(np.float32), labels


def ensure_vertex_normals(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    normals = np.asarray(mesh.vertex_normals)
    if normals.shape[0] != len(mesh.vertices):
        mesh.compute_vertex_normals()
        normals = np.asarray(mesh.vertex_normals)
    return normals.astype(np.float32)


def load_mesh_vertices_normals(path: Path) -> Tuple[o3d.geometry.TriangleMesh, np.ndarray, np.ndarray]:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"Mesh is empty or invalid: {path}")
    vertices = np.asarray(mesh.vertices).astype(np.float32)
    normals = ensure_vertex_normals(mesh)
    return mesh, vertices, normals


def scene_geometry_context(points: np.ndarray) -> Dict[str, float | np.ndarray]:
    """Return robust scene statistics used to normalize geometry features."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        raise ValueError("empty points")

    center = np.median(points, axis=0).astype(np.float32)
    z = points[:, 2].astype(np.float32)
    floor_z = float(np.percentile(z, 1.0))
    ceil_z = float(np.percentile(z, 99.0))
    z_span = float(max(ceil_z - floor_z, 1e-3))

    xy = points[:, :2]
    xy_center = np.median(xy, axis=0).astype(np.float32)
    xy_radius = np.linalg.norm(xy - xy_center[None, :], axis=1)
    r95 = float(max(np.percentile(xy_radius, 95.0), 1e-3))

    return {
        "center": center,
        "xy_center": xy_center,
        "floor_z": floor_z,
        "ceil_z": ceil_z,
        "z_span": z_span,
        "r95": r95,
    }


def extract_features(points: np.ndarray, normals: Optional[np.ndarray] = None, context: Optional[Dict] = None) -> np.ndarray:
    """Build per-vertex features for the coarse 3D semantic classifier."""
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    if normals is None or len(normals) != n:
        normals = np.zeros_like(points, dtype=np.float32)
    else:
        normals = np.asarray(normals, dtype=np.float32)

    # Normalize normals defensively.
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-6)

    ctx = context or scene_geometry_context(points)
    center = np.asarray(ctx["center"], dtype=np.float32)
    xy_center = np.asarray(ctx["xy_center"], dtype=np.float32)
    floor_z = float(ctx["floor_z"])
    ceil_z = float(ctx["ceil_z"])
    z_span = float(ctx["z_span"])
    r95 = float(ctx["r95"])

    p0 = points - center[None, :]
    z_rel = points[:, 2] - floor_z
    z_norm = z_rel / z_span
    radius_xy = np.linalg.norm(points[:, :2] - xy_center[None, :], axis=1) / r95

    nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
    abs_nx, abs_ny, abs_nz = np.abs(nx), np.abs(ny), np.abs(nz)
    horizontality = abs_nz
    verticality = 1.0 - abs_nz
    dist_floor = np.abs(points[:, 2] - floor_z) / z_span
    dist_ceil = np.abs(points[:, 2] - ceil_z) / z_span
    is_low = (z_rel <= 0.20).astype(np.float32)
    is_high = (points[:, 2] >= ceil_z - 0.30).astype(np.float32)

    feats = np.stack([
        p0[:, 0] / r95,
        p0[:, 1] / r95,
        p0[:, 2] / z_span,
        z_rel,
        z_norm,
        radius_xy,
        nx,
        ny,
        nz,
        abs_nx,
        abs_ny,
        abs_nz,
        horizontality,
        verticality,
        dist_floor,
        dist_ceil,
        is_low,
        is_high,
    ], axis=1).astype(np.float32)

    feats[~np.isfinite(feats)] = 0.0
    return feats


def nearest_gt_labels(scene_id: str, points: np.ndarray, k: int = 1) -> np.ndarray:
    """Assign each point the nearest ScanNet GT coarse semantic label."""
    gt_verts, gt_labels = load_gt_vertices_and_labels(scene_id)
    tree = cKDTree(gt_verts)
    _, idx = tree.query(points.astype(np.float32), k=k)
    if k == 1:
        return gt_labels[idx].astype(np.uint8)
    labels = np.array([
        np.bincount(gt_labels[row].astype(np.int64), minlength=config.N_CLASSES).argmax()
        for row in idx
    ], dtype=np.uint8)
    return labels


def class_balanced_sample(labels: np.ndarray, max_per_class: int, rng: np.random.Generator) -> np.ndarray:
    """Return class-balanced indices, ignoring unknown/unannotated labels."""
    labels = np.asarray(labels, dtype=np.uint8)
    idxs = []
    for cls in TRAIN_CLASS_IDS:
        cls_idx = np.where(labels == cls)[0]
        if len(cls_idx) == 0:
            continue
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
        idxs.append(cls_idx.astype(np.int64))
    if not idxs:
        return np.zeros(0, dtype=np.int64)
    out = np.concatenate(idxs)
    rng.shuffle(out)
    return out


def colorize_project_labels(labels: np.ndarray) -> np.ndarray:
    """Return RGB uint8 colors for project labels."""
    colors = np.array([
        [128, 76, 25],    # floor
        [179, 179, 179],  # wall
        [230, 230, 255],  # ceiling
        [51, 153, 230],   # platform
        [230, 102, 51],   # object
        [77, 77, 77],     # unknown
    ], dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.uint8)
    safe = np.where(labels < len(colors), labels, config.CLASS_UNKNOWN)
    return colors[safe]
