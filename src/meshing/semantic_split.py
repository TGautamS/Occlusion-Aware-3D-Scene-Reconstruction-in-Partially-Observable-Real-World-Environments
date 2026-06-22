"""Split a semantically-labeled point cloud into class-specific parts:
- floor / wall / ceiling -> RANSAC planes (iterative peeling for multiple walls)
- platform / object       -> DBSCAN clusters (per-instance)
- unknown                 -> ignored (or used as occluded-fill seeds)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d


def _to_pcd(points, normals=None, colors=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(normals)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def fit_planes(points, normals=None,
               dist_thresh=None, ransac_iter=None, min_inliers=None, max_planes=8):
    """Iteratively peel RANSAC planes from a point set.

    Returns list of dicts: [{plane: (a,b,c,d), inlier_pcd: o3d.PCD}, ...]
    """
    dist_thresh = dist_thresh or config.PLANE_DIST_THRESH
    ransac_iter = ransac_iter or config.PLANE_RANSAC_ITER
    min_inliers = min_inliers or config.PLANE_MIN_INLIERS

    if len(points) < min_inliers:
        return []

    remaining = _to_pcd(points, normals)
    planes = []
    for _ in range(max_planes):
        if len(remaining.points) < min_inliers:
            break
        try:
            plane_eq, inliers = remaining.segment_plane(
                distance_threshold=dist_thresh,
                ransac_n=3,
                num_iterations=ransac_iter,
            )
        except RuntimeError:
            break
        if len(inliers) < min_inliers:
            break
        inlier_pcd = remaining.select_by_index(inliers)
        remaining = remaining.select_by_index(inliers, invert=True)
        planes.append({"plane": plane_eq, "inlier_pcd": inlier_pcd, "n_inliers": len(inliers)})
    return planes


def cluster_instances(points, normals=None,
                      eps=None, min_pts=None):
    """DBSCAN clustering. Returns list of inlier PCDs (one per cluster)."""
    eps = eps or config.DBSCAN_EPS
    min_pts = min_pts or config.DBSCAN_MIN_PTS

    pcd = _to_pcd(points, normals)
    if len(pcd.points) < min_pts:
        return []

    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_pts, print_progress=False))
    clusters = []
    for cid in range(labels.max() + 1):
        idx = np.where(labels == cid)[0]
        if len(idx) < min_pts:
            continue
        clusters.append(pcd.select_by_index(idx.tolist()))
    return clusters


def split_by_class(points, labels, normals=None):
    """Top-level: partition labeled cloud into class-specific groupings.

    Returns dict:
        {
          "floor":    {"planes": [...]},
          "wall":     {"planes": [...]},   # multiple walls
          "ceiling":  {"planes": [...]},
          "platform": {"clusters": [...]},
          "object":   {"clusters": [...]},
        }
    """
    out = {}
    for cls_id, cls_name in enumerate(config.CLASS_NAMES):
        if cls_name == "unknown":
            continue
        mask = labels == cls_id
        if mask.sum() == 0:
            out[cls_name] = {}
            continue

        pts_cls = points[mask]
        nrm_cls = normals[mask] if normals is not None else None

        if cls_name in ("floor", "wall", "ceiling"):
            out[cls_name] = {"planes": fit_planes(pts_cls, nrm_cls)}
        else:  # platform / object
            out[cls_name] = {"clusters": cluster_instances(pts_cls, nrm_cls)}
    return out


if __name__ == "__main__":
    pts = np.random.randn(2000, 3).astype(np.float32)
    pts[:800, 2] = 0          # synthetic floor
    pts[800:1600, 0] = 1      # synthetic wall
    lbl = np.zeros(2000, np.uint8)
    lbl[:800] = config.CLASS_FLOOR
    lbl[800:1600] = config.CLASS_WALL
    lbl[1600:] = config.CLASS_OBJECT

    parts = split_by_class(pts, lbl)
    for k, v in parts.items():
        if "planes" in v:
            print(f"{k:>10}: {len(v['planes'])} planes")
        elif "clusters" in v:
            print(f"{k:>10}: {len(v['clusters'])} clusters")
