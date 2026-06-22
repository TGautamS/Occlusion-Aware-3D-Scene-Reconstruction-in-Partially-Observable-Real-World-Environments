"""Build the final semantic mesh:
- Planes (floor/wall/ceiling) -> ConvexHull-on-plane (extrapolates behind occluders)
- Objects/platforms          -> per-cluster Poisson + density trim
- Merge all with per-triangle semantic labels (stored as vertex colors).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d
from semantics.lift_labels import colorize_labels


def poisson_mesh(pcd, depth=None, trim_quant=None):
    """Poisson reconstruction with density-based trimming to prevent ballooning."""
    depth = depth or config.POISSON_DEPTH
    trim_quant = trim_quant if trim_quant is not None else config.POISSON_TRIM_QUANT

    if len(pcd.points) < 50:
        return o3d.geometry.TriangleMesh()

    if not pcd.has_normals():
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(50)

    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth
        )
    except RuntimeError:
        return o3d.geometry.TriangleMesh()

    densities = np.asarray(densities)
    if len(densities) > 0:
        cutoff = np.quantile(densities, trim_quant)
        mesh.remove_vertices_by_mask(densities < cutoff)
    return mesh


def plane_mesh(plane_eq, inlier_pcd, pad=0.5):
    """Mesh a plane by triangulating the convex hull of its inliers (projected on plane).

    plane_eq: (a, b, c, d) -> a x + b y + c z + d = 0
    Returns a TriangleMesh approximating the (slightly padded) inlier footprint.
    """
    pts = np.asarray(inlier_pcd.points)
    if len(pts) < 10:
        return o3d.geometry.TriangleMesh()

    a, b, c, d = plane_eq
    n = np.array([a, b, c], dtype=np.float32)
    n /= np.linalg.norm(n) + 1e-9

    # Project points onto the plane
    offsets = pts @ n + d / (np.linalg.norm([a, b, c]) + 1e-9)
    projected = pts - offsets[:, None] * n

    # Use Open3D's convex hull of projected points (in 3D)
    pcd_proj = o3d.geometry.PointCloud()
    pcd_proj.points = o3d.utility.Vector3dVector(projected)
    try:
        hull_mesh, _ = pcd_proj.compute_convex_hull()
    except RuntimeError:
        return o3d.geometry.TriangleMesh()
    hull_mesh.compute_vertex_normals()
    return hull_mesh


def color_mesh(mesh, class_id):
    """Tag a mesh with a per-vertex color encoding the semantic class."""
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return mesh
    color = colorize_labels(np.full(n_verts, class_id, np.uint8)) / 255.0
    mesh.vertex_colors = o3d.utility.Vector3dVector(color)
    return mesh


def build_semantic_mesh(parts):
    """parts dict from semantic_split.split_by_class -> merged labeled TriangleMesh.

    Returns:
        merged: o3d.geometry.TriangleMesh with vertex colors = class.
        sub_meshes: dict {class_name: TriangleMesh}.
    """
    merged = o3d.geometry.TriangleMesh()
    subs = {}

    for cls_name, content in parts.items():
        cls_id = config.CLASS_NAMES.index(cls_name)
        cls_mesh = o3d.geometry.TriangleMesh()
        if "planes" in content:
            for entry in content["planes"]:
                m = plane_mesh(entry["plane"], entry["inlier_pcd"])
                cls_mesh += m
        elif "clusters" in content:
            for cl in content["clusters"]:
                m = poisson_mesh(cl)
                cls_mesh += m

        color_mesh(cls_mesh, cls_id)
        subs[cls_name] = cls_mesh
        merged += cls_mesh

    return merged, subs


def save_mesh(mesh, scene_id, name="mesh_semantic.ply"):
    out = config.scene_out(scene_id, "mesh") / name
    o3d.io.write_triangle_mesh(str(out), mesh)
    print(f"[mesh] saved {out} ({len(mesh.vertices)} verts, {len(mesh.triangles)} tris)")
    return out


if __name__ == "__main__":
    # Tiny synthetic test of Poisson on a sphere
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
    pcd = sph.sample_points_uniformly(number_of_points=2000)
    pcd.estimate_normals()
    m = poisson_mesh(pcd, depth=7)
    print(f"poisson on sphere -> {len(m.vertices)} verts")
