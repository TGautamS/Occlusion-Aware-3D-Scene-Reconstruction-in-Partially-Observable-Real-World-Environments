"""Visibility-aware mesh trimming.

After Poisson fills holes, some new vertices land in voxels the camera
observed as FREE — those are hallucinated surfaces in known-empty space.
Drop them. Keep fills only in OCCLUDED (truly unknown) cells or near
observed surfaces.

The 'filled_mask' tells which vertices came from hole-filling (post-Poisson).
For a simple heuristic when you don't track it: classify any vertex whose
nearest input point is farther than `near_thresh` as 'filled'.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from occupancy.grid_2p5d import point_states
from occupancy.carve import STATE_FREE, STATE_OCCUPIED, STATE_OCCLUDED


def estimate_filled_mask(mesh, input_points, near_thresh=0.10):
    """Heuristic: a vertex is 'filled' if it has no input point within near_thresh."""
    if len(input_points) == 0:
        return np.ones(len(mesh.vertices), dtype=bool)
    verts = np.asarray(mesh.vertices)
    tree = cKDTree(input_points)
    d, _ = tree.query(verts, k=1)
    return d > near_thresh


def visibility_trim(mesh, state_3d, origin, dims,
                    input_points=None, filled_mask=None,
                    near_thresh=0.10, voxel=None):
    """Drop mesh vertices that are 'filled' AND fall in STATE_FREE voxels.

    Args:
        mesh: o3d.geometry.TriangleMesh.
        state_3d: flat (M,) int8 state array from carve.label_states.
        origin, dims: grid metadata.
        input_points: original observed points (used if filled_mask not given).
        filled_mask: explicit per-vertex bool 'is filled by Poisson'.

    Returns:
        trimmed mesh (in place; also returned).
    """
    voxel = voxel or config.VOXEL_SIZE
    verts = np.asarray(mesh.vertices)
    if len(verts) == 0:
        return mesh

    if filled_mask is None:
        if input_points is None:
            raise ValueError("Provide either filled_mask or input_points.")
        filled_mask = estimate_filled_mask(mesh, input_points, near_thresh)

    states = point_states(verts, state_3d, origin, dims, voxel=voxel)
    drop = filled_mask & (states == STATE_FREE)
    if drop.any():
        mesh.remove_vertices_by_mask(drop)
        print(f"[visibility_trim] removed {drop.sum()} hallucinated verts "
              f"in known-free cells (of {len(verts)} total)")
    return mesh


if __name__ == "__main__":
    # Smoke test
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
    verts = np.asarray(sph.vertices)
    # Fake state grid: everything FREE -> should drop everything if marked filled
    state = np.zeros(1000, dtype=np.int8)  # all FREE
    origin = np.array([-1, -1, -1], np.float32)
    dims = (10, 10, 10)
    filled = np.ones(len(verts), dtype=bool)
    visibility_trim(sph, state, origin, dims, filled_mask=filled, voxel=0.2)
