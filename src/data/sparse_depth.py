"""Sparse depth generator: emulate the partial-observability input by keeping
only ~500 valid depth pixels per frame. Reproducible via per-frame seed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np


def sample_sparse_depth(depth_dense, n=None, seed=None):
    """Sample n valid (>0) depth pixels uniformly at random.

    Args:
        depth_dense: HxW float32 depth in meters (0 = invalid).
        n: number of samples (defaults to config.N_SPARSE_PER_FRAME).
        seed: RNG seed for reproducibility.

    Returns:
        sparse_depth: HxW float32 with only the sampled pixels filled, rest 0.
        mask: HxW bool, True where sampled.
    """
    n = n or config.N_SPARSE_PER_FRAME
    seed = seed if seed is not None else config.SPARSE_SEED

    valid = depth_dense > 0
    valid_idx = np.argwhere(valid)
    if len(valid_idx) == 0:
        return np.zeros_like(depth_dense), np.zeros_like(depth_dense, dtype=bool)

    rng = np.random.default_rng(seed)
    n = min(n, len(valid_idx))
    pick = rng.choice(len(valid_idx), size=n, replace=False)
    rows, cols = valid_idx[pick, 0], valid_idx[pick, 1]

    sparse = np.zeros_like(depth_dense)
    mask = np.zeros_like(depth_dense, dtype=bool)
    sparse[rows, cols] = depth_dense[rows, cols]
    mask[rows, cols] = True
    return sparse, mask


def sparse_to_points(sparse_depth, mask, K, T_c2w):
    """Unproject sparse depth pixels to world-frame 3D points.

    Args:
        sparse_depth: HxW float32 (only sampled pixels nonzero).
        mask: HxW bool.
        K: 3x3 intrinsics.
        T_c2w: 4x4 camera-to-world pose.

    Returns:
        Mx3 float32 world points.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vs, us = np.where(mask)
    if len(vs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = sparse_depth[vs, us]
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)  # (M, 4)
    pts_world = (pts_cam @ T_c2w.T)[:, :3]
    return pts_world.astype(np.float32)


if __name__ == "__main__":
    # Smoke test
    d = np.zeros((480, 640), dtype=np.float32)
    d[100:300, 200:500] = 2.5  # valid region
    sparse, mask = sample_sparse_depth(d, n=500)
    print(f"sampled {mask.sum()} pixels (target 500)")
