"""A* path planner on a 2D cost map. Generates paths under both
'unknown-as-risky' and 'unknown-as-free' policies so the comparison is
the headline demo of the project.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import heapq
import numpy as np

from .costmap import build_cost_map, world_to_grid, grid_to_world


def _neighbors8(r, c, W, H):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr, cc = r + dr, c + dc
            if 0 <= rr < W and 0 <= cc < H:
                step = 1.41421356 if (dr and dc) else 1.0
                yield rr, cc, step


def astar(cost, start, goal):
    """A* over an 8-connected grid weighted by `cost` (np.inf = blocked).

    Args:
        cost: (W, H) float array; np.inf = lethal.
        start, goal: (col, row) tuples.

    Returns:
        path: list of (col, row), [] if no path.
        total_cost: sum of cell costs along the path.
    """
    W, H = cost.shape
    sr, sc = start
    gr, gc = goal
    if not (np.isfinite(cost[sr, sc]) and np.isfinite(cost[gr, gc])):
        return [], float("inf")

    h = lambda r, c: ((r - gr) ** 2 + (c - gc) ** 2) ** 0.5
    g = {(sr, sc): 0.0}
    parent = {}
    open_pq = [(h(sr, sc), 0.0, (sr, sc))]

    while open_pq:
        _, gcur, cur = heapq.heappop(open_pq)
        if cur == (gr, gc):
            # Reconstruct
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], gcur
        if gcur > g.get(cur, float("inf")):
            continue
        for nr, nc, step in _neighbors8(cur[0], cur[1], W, H):
            cell_cost = cost[nr, nc]
            if not np.isfinite(cell_cost):
                continue
            ng = gcur + step * cell_cost
            if ng < g.get((nr, nc), float("inf")):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heapq.heappush(open_pq, (ng + h(nr, nc), ng, (nr, nc)))
    return [], float("inf")


def plan_comparison(grid_2d, start_world, goal_world, meta):
    """Plan two paths from the same (start, goal): risky vs naive."""
    origin_xy = meta["origin_xy"]
    voxel = meta["voxel"]
    start = world_to_grid(start_world, origin_xy, voxel)
    goal  = world_to_grid(goal_world, origin_xy, voxel)

    out = {}
    for mode in ("risky", "naive"):
        cost = build_cost_map(grid_2d, mode=mode)
        path, total = astar(cost, start, goal)
        path_world = np.array([grid_to_world(p, origin_xy, voxel) for p in path]) if path else np.zeros((0, 2))
        out[mode] = {"path_grid": path, "path_world": path_world, "cost": total}
    return out


if __name__ == "__main__":
    # Smoke test on a tiny synthetic map
    grid = np.zeros((20, 20), dtype=np.int8)
    grid[5:15, 9:11] = 1   # wall splits the map
    grid[5:8, 11:15] = 2   # occluded region beside wall
    meta = {"origin_xy": np.array([0., 0.]), "voxel": 0.1, "dims_xy": (20, 20)}
    res = plan_comparison(grid, (0.1, 0.1), (1.8, 1.8), meta)
    for mode, r in res.items():
        print(f"  {mode}: cost={r['cost']:.2f}, len={len(r['path_grid'])}")
