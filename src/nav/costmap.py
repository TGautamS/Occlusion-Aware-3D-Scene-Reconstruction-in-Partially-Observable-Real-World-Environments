"""Build a 2D cost map from the 2.5D occupancy grid for navigation planning.

  occupied -> inf (lethal; inflated by robot radius)
  occluded -> high but finite (risky)
  free     -> low

A second 'unknown_as_free' variant treats occluded cells like free, for the
ablation that proves your occlusion-aware framing reduces unsafe paths.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
from scipy.ndimage import binary_dilation
from occupancy.carve import STATE_FREE, STATE_OCCUPIED, STATE_OCCLUDED


def build_cost_map(grid_2d, mode="risky", inflate_cells=None):
    """Convert state grid to a float cost map.

    Args:
        grid_2d: (Wx, Wy) int8 from grid_2p5d.collapse_2p5d.
        mode: 'risky'  -> occluded gets COST_OCCLUDED (high but finite).
              'naive'  -> occluded gets COST_FREE (treats unknown as empty).
        inflate_cells: obstacle inflation radius in cells.

    Returns:
        cost: (Wx, Wy) float32 cost map.
    """
    inflate_cells = inflate_cells if inflate_cells is not None else config.INFLATE_CELLS

    cost = np.full(grid_2d.shape, config.COST_FREE, dtype=np.float32)
    is_occ = grid_2d == STATE_OCCUPIED
    is_unk = grid_2d == STATE_OCCLUDED

    if inflate_cells > 0:
        is_occ_inflated = binary_dilation(is_occ, iterations=inflate_cells)
    else:
        is_occ_inflated = is_occ

    cost[is_occ_inflated] = config.COST_OCCUPIED

    if mode == "risky":
        cost[is_unk & ~is_occ_inflated] = config.COST_OCCLUDED
    elif mode == "naive":
        cost[is_unk & ~is_occ_inflated] = config.COST_FREE
    else:
        raise ValueError(f"unknown mode {mode!r}")

    return cost


def world_to_grid(xy, origin_xy, voxel):
    """Map world (x, y) to grid (col, row) indices."""
    idx = np.floor((np.asarray(xy) - np.asarray(origin_xy)) / voxel + 0.5).astype(np.int64)
    return tuple(int(v) for v in idx)


def grid_to_world(ij, origin_xy, voxel):
    """Inverse of world_to_grid."""
    return np.asarray(origin_xy) + (np.asarray(ij) + 0.5) * voxel


if __name__ == "__main__":
    # Smoke test
    grid = np.zeros((20, 20), dtype=np.int8)        # all free
    grid[5:15, 8:12] = STATE_OCCUPIED               # a wall
    grid[12:18, 0:6] = STATE_OCCLUDED               # an occluded corner
    risky = build_cost_map(grid, mode="risky")
    naive = build_cost_map(grid, mode="naive")
    print(f"risky cost range: {risky.min()} .. {risky[~np.isinf(risky)].max()}")
    print(f"naive cost range: {naive.min()} .. {naive[~np.isinf(naive)].max()}")
