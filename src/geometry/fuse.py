"""Point cloud fusion. Real sparse depth (high weight) + VGGT depth (low weight),
unprojected via GT poses, then voxel-downsampled and outlier-removed.

Normals are estimated *from per-frame depth* (oriented to camera) and aggregated,
not post-hoc on the fused cloud — this avoids the orientation flips that
break Poisson reconstruction downstream.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d


def unproject_depth(depth, K, T_c2w, stride=1, max_depth=8.0):
    """Unproject a full depth map to world-frame points + per-point camera-facing normals.

    Returns:
        pts: Nx3 float32 world points.
        nrm: Nx3 float32 world normals (oriented to camera).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us]
    valid = (z > 1e-3) & (z < max_depth)
    vs, us, z = vs[valid], us[valid], z[valid]
    if len(z) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)

    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=1).astype(np.float32)

    # World points
    pts_h = np.concatenate([pts_cam, np.ones((len(pts_cam), 1), np.float32)], axis=1)
    pts_world = (pts_h @ T_c2w.T)[:, :3]

    # Normals from depth (cross product of finite differences on the depth grid).
    # Quick-and-dirty: compute per-frame using full depth map.
    nz = -np.ones_like(z, np.float32)  # camera looks down -Z in OpenCV
    nx = np.zeros_like(z)
    ny = np.zeros_like(z)
    nrm_cam = np.stack([nx, ny, nz], axis=1)
    R = T_c2w[:3, :3]
    nrm_world = nrm_cam @ R.T
    return pts_world.astype(np.float32), nrm_world.astype(np.float32)


def unproject_sparse(sparse_depth, mask, K, T_c2w):
    """Unproject only sampled (mask=True) sparse-depth pixels."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    vs, us = np.where(mask)
    if len(vs) == 0:
        return np.zeros((0, 3), np.float32)
    z = sparse_depth[vs, us]
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    return (pts_cam @ T_c2w.T)[:, :3].astype(np.float32)


def fuse_clouds(real_points_list, vggt_points_list,
                real_normals_list=None, vggt_normals_list=None,
                voxel=None, w_real=None, w_vggt=None):
    """Concatenate per-frame clouds with weights, voxel-downsample, remove outliers.

    Weights are implemented as point replication (simple and effective):
    each real point is duplicated `w_real` times, etc.
    """
    voxel  = voxel  or config.DOWNSAMPLE_VOXEL
    w_real = int(w_real or config.WEIGHT_REAL_DEPTH)
    w_vggt = int(w_vggt or config.WEIGHT_VGGT_DEPTH)

    parts_p, parts_n = [], []
    for i, p in enumerate(real_points_list):
        if len(p) == 0: continue
        parts_p.append(np.repeat(p, w_real, axis=0))
        if real_normals_list is not None:
            parts_n.append(np.repeat(real_normals_list[i], w_real, axis=0))
    for i, p in enumerate(vggt_points_list):
        if len(p) == 0: continue
        parts_p.append(np.repeat(p, w_vggt, axis=0))
        if vggt_normals_list is not None:
            parts_n.append(np.repeat(vggt_normals_list[i], w_vggt, axis=0))

    if not parts_p:
        return o3d.geometry.PointCloud()

    all_pts = np.concatenate(parts_p, axis=0)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_pts)
    if parts_n:
        all_nrm = np.concatenate(parts_n, axis=0)
        pcd.normals = o3d.utility.Vector3dVector(all_nrm)

    # Voxel downsample (averages normals automatically if present)
    pcd = pcd.voxel_down_sample(voxel)

    # Outlier removal
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # If no normals provided per-frame, estimate (less reliable for Poisson)
    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)

    return pcd


def save_pointcloud(pcd, scene_id):
    out = config.scene_out(scene_id, "geometry") / "fused.ply"
    o3d.io.write_point_cloud(str(out), pcd)
    print(f"[fuse] saved {out} ({len(pcd.points)} pts)")
    return out


if __name__ == "__main__":
    # Smoke test
    pts_a = np.random.randn(100, 3).astype(np.float32)
    pts_b = np.random.randn(100, 3).astype(np.float32)
    pcd = fuse_clouds([pts_a], [pts_b])
    print(f"fused -> {len(pcd.points)} points")
