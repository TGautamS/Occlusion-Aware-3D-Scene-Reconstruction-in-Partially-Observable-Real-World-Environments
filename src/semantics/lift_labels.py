"""Lift 2D semantic labels to 3D points, then majority-vote per voxel.

For each frame: each depth pixel becomes a 3D point with its SegFormer class.
Across frames, the same surface region is observed many times -> majority vote
per voxel cleans noise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
from collections import Counter


def lift_frame_labels(depth, K, T_c2w, coarse_mask, stride=4, max_depth=8.0):
    """Project depth pixels (subsampled by stride) to world points with class labels.

    Returns:
        pts: Mx3 float32 world points
        lbl: M, uint8 class labels
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us]
    valid = (z > 1e-3) & (z < max_depth)
    vs, us, z = vs[valid], us[valid], z[valid]
    if len(z) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)

    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    pts_world = (pts_cam @ T_c2w.T)[:, :3]
    lbl = coarse_mask[vs, us]
    return pts_world.astype(np.float32), lbl.astype(np.uint8)


def majority_vote_voxel(points, labels, voxel=None, n_classes=None):
    """Group points by voxel; per-voxel majority-vote labels.

    Returns:
        vox_centers: Vx3 voxel centers
        vox_labels:  V    majority-vote labels
        idx_to_vox:  M    voxel index for each input point (for downstream use)
    """
    voxel = voxel or config.VOXEL_SIZE
    n_classes = n_classes or config.N_CLASSES

    if len(points) == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.uint8), np.zeros(0, np.int64)

    # Hash points to voxel keys
    keys = np.floor(points / voxel).astype(np.int64)
    # Unique voxel ids
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    V = inv.max() + 1

    # Per-voxel class histogram via bincount on (voxel * n_classes + label)
    flat = inv * n_classes + labels.astype(np.int64)
    hist = np.bincount(flat, minlength=V * n_classes).reshape(V, n_classes)
    vox_labels = hist.argmax(axis=1).astype(np.uint8)

    # Voxel centers = mean of contained points (more accurate than keys * voxel)
    sums = np.zeros((V, 3), np.float64)
    np.add.at(sums, inv, points)
    vox_centers = (sums / counts[:, None]).astype(np.float32)

    return vox_centers, vox_labels, inv


def colorize_labels(labels):
    """Map class ids -> RGB for visualization."""
    palette = np.array([
        [180, 180, 180],   # floor
        [200,  70,  70],   # wall
        [ 70, 200,  70],   # ceiling
        [ 70,  70, 200],   # platform
        [220, 200,  70],   # object
        [120, 120, 120],   # unknown
    ], dtype=np.uint8)
    return palette[np.clip(labels, 0, config.N_CLASSES - 1)]


if __name__ == "__main__":
    pts = np.random.randn(1000, 3).astype(np.float32) * 0.5
    lbl = np.random.randint(0, config.N_CLASSES, size=1000).astype(np.uint8)
    centers, vlabels, inv = majority_vote_voxel(pts, lbl, voxel=0.1)
    print(f"1000 pts -> {len(centers)} voxels; label histogram: {np.bincount(vlabels, minlength=config.N_CLASSES)}")
