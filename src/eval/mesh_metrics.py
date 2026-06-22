"""Mesh quality metrics: F1, precision, recall, accuracy distance,
completeness distance, chamfer distance. Includes the standard
TransformerFusion-style trimming protocol (drop predicted points
far from any GT point) so numbers are comparable to the literature.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def sample_mesh(mesh, n=None):
    """Uniformly sample points from a TriangleMesh."""
    n = n or config.EVAL_SAMPLES
    if len(mesh.triangles) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    pcd = mesh.sample_points_uniformly(number_of_points=n)
    return np.asarray(pcd.points, dtype=np.float32)


def mesh_metrics(pred_pts, gt_pts, tau=None, trim=True, trim_dist=None):
    """Compute F1, precision, recall, accuracy, completeness, chamfer.

    Args:
        pred_pts: (N, 3) sampled from predicted mesh.
        gt_pts:   (M, 3) sampled from GT mesh.
        tau: threshold for prec/recall (default config.F1_TAU = 5 cm).
        trim: apply TransformerFusion-style trimming on `pred_pts`.

    Returns:
        dict with all metric values.
    """
    tau = tau if tau is not None else config.F1_TAU
    trim_dist = trim_dist if trim_dist is not None else config.TRIM_DIST

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return {"precision": 0., "recall": 0., "f1": 0.,
                "acc": float("inf"), "comp": float("inf"), "chamfer": float("inf"),
                "trimmed": trim, "n_pred": len(pred_pts), "n_gt": len(gt_pts)}

    tree_gt = cKDTree(gt_pts)
    if trim:
        d_keep, _ = tree_gt.query(pred_pts, k=1)
        pred_pts = pred_pts[d_keep < trim_dist]
        if len(pred_pts) == 0:
            return {"precision": 0., "recall": 0., "f1": 0.,
                    "acc": float("inf"), "comp": float("inf"), "chamfer": float("inf"),
                    "trimmed": True, "n_pred": 0, "n_gt": len(gt_pts)}

    d_p, _ = cKDTree(gt_pts).query(pred_pts, k=1)
    d_g, _ = cKDTree(pred_pts).query(gt_pts, k=1)

    prec = float((d_p < tau).mean())
    rec  = float((d_g < tau).mean())
    f1   = 2 * prec * rec / (prec + rec + 1e-9)

    return {
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "acc":       float(np.median(d_p)),
        "comp":      float(np.median(d_g)),
        "chamfer":   float(0.5 * (d_p.mean() + d_g.mean())),
        "tau":       tau,
        "trimmed":   trim,
        "n_pred":    len(pred_pts),
        "n_gt":      len(gt_pts),
    }


def eval_mesh_vs_gt(pred_mesh, gt_mesh, tau=None):
    """Convenience: sample both meshes and compute metrics (trimmed + untrimmed)."""
    pred_pts = sample_mesh(pred_mesh)
    gt_pts   = sample_mesh(gt_mesh)
    return {
        "trimmed":   mesh_metrics(pred_pts, gt_pts, tau=tau, trim=True),
        "untrimmed": mesh_metrics(pred_pts, gt_pts, tau=tau, trim=False),
    }


if __name__ == "__main__":
    # Harness unit test: GT vs GT should give F1 ≈ 1, acc ≈ 0
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=30)
    res = eval_mesh_vs_gt(sph, sph)
    print("[unit] GT vs GT (should be ≈ perfect):")
    print(f"  trimmed:   f1={res['trimmed']['f1']:.4f}  acc={res['trimmed']['acc']*100:.2f} cm")
    print(f"  untrimmed: f1={res['untrimmed']['f1']:.4f}  acc={res['untrimmed']['acc']*100:.2f} cm")

    # Perturbed mesh: should drop F1, raise acc
    perturbed = o3d.geometry.TriangleMesh(sph)
    pts = np.asarray(perturbed.vertices) + np.random.randn(len(perturbed.vertices), 3) * 0.05
    perturbed.vertices = o3d.utility.Vector3dVector(pts)
    res2 = eval_mesh_vs_gt(perturbed, sph)
    print("[unit] perturbed vs GT (should be worse):")
    print(f"  trimmed:   f1={res2['trimmed']['f1']:.4f}  acc={res2['trimmed']['acc']*100:.2f} cm")
