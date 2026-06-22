"""Single-pass ray carving for free/occupied/occluded classification.

Pure NumPy — replaces OctoMap. Per-frame: project every voxel into the camera
in one matmul; voxels in front of the observed surface (by FREE_MARGIN) are
seen-free, voxels within +/- SURF_THICK of the surface are seen-occupied,
voxels behind / outside any frustum stay unknown (occluded).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np

STATE_FREE     = 0
STATE_OCCUPIED = 1
STATE_OCCLUDED = 2


def build_grid(bound_min, bound_max, voxel=None):
    """Create voxel centers and grid dimensions.

    Args:
        bound_min, bound_max: array-like (3,) world bounds in meters.
        voxel: voxel size in meters.

    Returns:
        centers: (M, 3) float32 voxel centers.
        dims: (W, H, D) tuple of grid dimensions.
        origin: (3,) float32, the world coord of voxel (0,0,0)'s center.
    """
    voxel = voxel or config.VOXEL_SIZE
    bound_min = np.asarray(bound_min, dtype=np.float32)
    bound_max = np.asarray(bound_max, dtype=np.float32)
    dims = np.ceil((bound_max - bound_min) / voxel).astype(np.int64)
    gx, gy, gz = np.meshgrid(*[np.arange(d) for d in dims], indexing="ij")
    grid_xyz = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    origin = bound_min + 0.5 * voxel
    centers = (origin + grid_xyz * voxel).astype(np.float32)
    return centers, tuple(int(d) for d in dims), origin


def carve_frames(centers, frames, surf_thick=None, free_margin=None):
    """Vote-based ray carving across all frames.

    Args:
        centers: (M, 3) float32 voxel centers in world coordinates.
        frames: iterable of (depth_HxW_meters, K_3x3, T_c2w_4x4) tuples.
        surf_thick, free_margin: thresholds (default from config).

    Returns:
        free_votes, occ_votes: (M,) int32 arrays.
    """
    surf_thick  = surf_thick  if surf_thick  is not None else config.SURF_THICK
    free_margin = free_margin if free_margin is not None else config.FREE_MARGIN

    M = len(centers)
    centers_h = np.concatenate([centers, np.ones((M, 1), np.float32)], axis=1)
    free_votes = np.zeros(M, np.int32)
    occ_votes  = np.zeros(M, np.int32)

    for depth, K, T_c2w in frames:
        H, W = depth.shape
        T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
        Pc = (centers_h @ T_w2c.T)[:, :3]                    # voxels in camera frame
        z = Pc[:, 2]
        in_front = z > 1e-6
        # Project
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        u = np.full(M, -1, dtype=np.int64)
        v = np.full(M, -1, dtype=np.int64)
        u[in_front] = np.round(fx * Pc[in_front, 0] / z[in_front] + cx).astype(np.int64)
        v[in_front] = np.round(fy * Pc[in_front, 1] / z[in_front] + cy).astype(np.int64)
        in_bounds = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)

        d_obs = np.zeros(M, np.float32)
        if in_bounds.any():
            d_obs[in_bounds] = depth[v[in_bounds], u[in_bounds]]
        observed = in_bounds & (d_obs > 1e-3)

        occ_votes  += (observed & (np.abs(z - d_obs) <= surf_thick)).astype(np.int32)
        free_votes += (observed & (z < d_obs - free_margin)).astype(np.int32)

    return free_votes, occ_votes


def label_states(free_votes, occ_votes, occ_min=None, free_min=None):
    """Threshold votes to assign FREE/OCCUPIED/OCCLUDED. Occupied overrides free."""
    occ_min  = occ_min  if occ_min  is not None else config.OCC_VOTE_MIN
    free_min = free_min if free_min is not None else config.FREE_VOTE_MIN

    state = np.full(len(occ_votes), STATE_OCCLUDED, dtype=np.int8)
    state[free_votes >= free_min] = STATE_FREE
    state[occ_votes  >= occ_min]  = STATE_OCCUPIED
    return state


def derive_bounds(points, pad=None):
    """Bounding box of a point set, padded for safety."""
    pad = pad if pad is not None else config.GRID_PAD
    bound_min = points.min(axis=0) - pad
    bound_max = points.max(axis=0) + pad
    return bound_min, bound_max


if __name__ == "__main__":
    # Smoke test on a synthetic scene
    print("[carve] smoke test...")
    centers, dims, origin = build_grid([-1, -1, 0], [1, 1, 2], voxel=0.1)
    print(f"  grid dims = {dims}, voxels = {len(centers)}")

    # One synthetic depth map: flat wall at z=1.5m looking from origin
    H, W = 60, 80
    depth = np.full((H, W), 1.5, np.float32)
    K = np.array([[60, 0, 40], [0, 60, 30], [0, 0, 1]], np.float32)
    T = np.eye(4, dtype=np.float32)
    free_v, occ_v = carve_frames(centers, [(depth, K, T)])
    state = label_states(free_v, occ_v)
    n_free, n_occ, n_unk = (state == 0).sum(), (state == 1).sum(), (state == 2).sum()
    print(f"  states -> free={n_free}, occupied={n_occ}, occluded={n_unk}")
