"""Collapse 3D occupancy to a 2.5D navigation grid in the robot's height band,
and provide point-wise state queries for visibility-aware mesh trimming.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
from .carve import STATE_FREE, STATE_OCCUPIED, STATE_OCCLUDED


def collapse_2p5d(state_3d, centers, dims, origin, z_min=None, z_max=None, voxel=None):
    """Project the 3D state grid down to a 2D (x, y) grid using the robot height band.

    A cell becomes:
        OCCUPIED if any in-band voxel is occupied
        FREE     if any in-band voxel is free and none occupied
        OCCLUDED otherwise (no in-band observation OR all in-band occluded)

    Returns:
        grid_2d: (Wx, Wy) int8 with state values.
        meta: dict with origin_xy, voxel, dims_xy for downstream nav.
    """
    z_min = z_min if z_min is not None else config.Z_ROBOT_MIN
    z_max = z_max if z_max is not None else config.Z_ROBOT_MAX
    voxel = voxel or config.VOXEL_SIZE

    Wx, Wy, Wz = dims
    state_3d = state_3d.reshape(Wx, Wy, Wz)

    # z_min/z_max are in ABSOLUTE world coordinates.
    # Convert to voxel index by subtracting grid origin z.
    z_lo_idx = max(0, int(np.floor((z_min - origin[2]) / voxel)))
    z_hi_idx = min(Wz, int(np.ceil((z_max - origin[2]) / voxel)))
    if z_hi_idx <= z_lo_idx:
        # Empty band -> everything occluded
        return np.full((Wx, Wy), STATE_OCCLUDED, dtype=np.int8), {
            "origin_xy": origin[:2].copy(),
            "voxel":     voxel,
            "dims_xy":   (Wx, Wy),
            "z_band":    (z_min, z_max),
            "z_band_idx": (z_lo_idx, z_hi_idx),
        }
    band = state_3d[:, :, z_lo_idx:z_hi_idx]

    is_occ  = (band == STATE_OCCUPIED).any(axis=2)
    is_free = (band == STATE_FREE).any(axis=2)

    grid_2d = np.full((Wx, Wy), STATE_OCCLUDED, dtype=np.int8)
    grid_2d[is_free & ~is_occ] = STATE_FREE
    grid_2d[is_occ] = STATE_OCCUPIED

    meta = {
        "origin_xy": origin[:2].copy(),
        "voxel":     voxel,
        "dims_xy":   (Wx, Wy),
        "z_band":    (z_min, z_max),
    }
    return grid_2d, meta


def point_states(query_points, state_3d, origin, dims, voxel=None):
    """Look up the state of arbitrary 3D query points in the voxel grid.

    Used by visibility-aware mesh trimming to drop filled vertices in FREE cells.

    Returns:
        states: (N,) int8 with values {STATE_FREE, STATE_OCCUPIED, STATE_OCCLUDED}.
                Points outside the grid -> STATE_OCCLUDED (conservative).
    """
    voxel = voxel or config.VOXEL_SIZE
    Wx, Wy, Wz = dims
    idx = np.floor((query_points - origin) / voxel + 0.5).astype(np.int64)
    in_bounds = (
        (idx[:, 0] >= 0) & (idx[:, 0] < Wx) &
        (idx[:, 1] >= 0) & (idx[:, 1] < Wy) &
        (idx[:, 2] >= 0) & (idx[:, 2] < Wz)
    )
    out = np.full(len(query_points), STATE_OCCLUDED, dtype=np.int8)
    flat = idx[in_bounds, 0] * Wy * Wz + idx[in_bounds, 1] * Wz + idx[in_bounds, 2]
    out[in_bounds] = state_3d[flat]
    return out


def save_grid_2p5d(grid_2d, meta, scene_id):
    out_dir = config.scene_out(scene_id, "occupancy")
    np.savez(out_dir / "grid_2p5d.npz",
             grid=grid_2d,
             origin_xy=meta["origin_xy"],
             voxel=meta["voxel"],
             dims_xy=np.array(meta["dims_xy"]))
    print(f"[grid_2p5d] saved {out_dir / 'grid_2p5d.npz'}  shape={grid_2d.shape}")


if __name__ == "__main__":
    # Smoke test
    Wx, Wy, Wz = 10, 10, 10
    centers = np.zeros((Wx*Wy*Wz, 3), np.float32)
    state = np.random.randint(0, 3, size=Wx*Wy*Wz).astype(np.int8)
    grid, meta = collapse_2p5d(state, centers, (Wx, Wy, Wz),
                                origin=np.array([0, 0, 0], np.float32))
    print(f"2.5D grid: shape={grid.shape}, unique states={np.unique(grid)}")
