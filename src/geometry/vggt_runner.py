"""VGGT runner. Windowed inference + scale alignment to sparse depth.

This module predicts dense per-frame depth from RGB windows, aligns the predicted
VGGT depth to the available sparse ScanNet depth anchors, and unprojects the
aligned depth into the ScanNet world frame using ScanNet intrinsics and GT poses.

Important implementation detail:
    Pixel coordinates are handled as u = image column and v = image row. The
    previous implementation swapped these axes during unprojection, which could
    distort the VGGT point cloud and degrade downstream reconstruction metrics.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import torch

# Lazy imports: only load VGGT when actually running geometry
_MODEL = None
_DEVICE = None


def _get_model():
    global _MODEL, _DEVICE
    if _MODEL is None:
        from vggt.models.vggt import VGGT
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = VGGT.from_pretrained(config.VGGT_MODEL).to(_DEVICE).eval()
        print(f"[vggt] loaded {config.VGGT_MODEL} on {_DEVICE}")
    return _MODEL, _DEVICE


def run_window(image_paths):
    """Run VGGT on a list of image paths (one temporal window).

    Returns:
        dict with NumPy arrays on CPU:
            depth:             VGGT predicted depth.
            depth_conf:        optional VGGT depth confidence.
            extrinsics:        camera extrinsics decoded from VGGT pose encoding.
            intrinsics:        camera intrinsics decoded from VGGT pose encoding.
            world_points:      optional VGGT world points.
            world_points_conf: optional VGGT world point confidence.

    Note:
        The pipeline currently uses ScanNet GT poses and intrinsics for metric
        evaluation. VGGT camera outputs are returned for ablation/diagnostics,
        but stage_geometry unprojects aligned depth with ScanNet calibration.
    """
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model, device = _get_model()
    imgs = load_and_preprocess_images([str(p) for p in image_paths]).to(device)

    autocast_device = "cuda" if device == "cuda" else "cpu"
    with torch.no_grad(), torch.autocast(
        device_type=autocast_device,
        dtype=torch.bfloat16,
        enabled=(device == "cuda"),
    ):
        pred = model(imgs)

    # Camera params from pose encoding. Keep these for diagnostics/ablation.
    extri, intri = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])

    out = {
        "depth":             pred["depth"].float().cpu().numpy(),
        "depth_conf":        pred["depth_conf"].float().cpu().numpy() if "depth_conf" in pred else None,
        "extrinsics":        extri.float().cpu().numpy(),
        "intrinsics":        intri.float().cpu().numpy(),
        "world_points":      pred["world_points"].float().cpu().numpy() if "world_points" in pred else None,
        "world_points_conf": pred["world_points_conf"].float().cpu().numpy() if "world_points_conf" in pred else None,
    }
    return out


def align_scale_robust(d_pred, d_sparse, mask):
    """Robust per-frame scale+shift alignment: s * d_pred + t ≈ d_sparse.

    Args:
        d_pred: HxW VGGT depth prediction.
        d_sparse: HxW sparse real depth in meters.
        mask: HxW bool, True where sparse depth is valid.

    Returns:
        s, t: scalars; aligned depth = s * d_pred + t.
    """
    valid = mask & np.isfinite(d_pred) & np.isfinite(d_sparse) & (d_pred > 1e-6) & (d_sparse > 1e-6)
    x = d_pred[valid].astype(np.float64)
    y = d_sparse[valid].astype(np.float64)
    if len(x) < 10:
        return 1.0, 0.0

    # Initial median ratio is robust to a few bad sparse anchors.
    s0 = np.median(y / np.clip(x, 1e-6, None))
    if not np.isfinite(s0) or s0 <= 0:
        return 1.0, 0.0

    # Refine with least-squares scale+shift.
    A = np.stack([x, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    s, t = sol

    # Sanity: if LSQ produces something far from median, fall back.
    if not (np.isfinite(s) and np.isfinite(t) and 0.1 * s0 < s < 10.0 * s0):
        s, t = s0, 0.0
    return float(s), float(t)


def windows(frame_indices, win_size=None, overlap=None):
    """Generate overlapping windowed slices over a list of frame indices."""
    win_size = win_size or config.VGGT_WINDOW_SIZE
    overlap = overlap if overlap is not None else config.VGGT_WINDOW_OVERLAP
    step = max(1, win_size - overlap)
    n = len(frame_indices)
    out = []
    for s in range(0, n, step):
        out.append(frame_indices[s:s + win_size])
        if s + win_size >= n:
            break
    return out


def unproject(depth, mask, K, T_c2w):
    """Unproject a depth map to 3D world-frame points.

    Args:
        depth: (H, W) float depth in meters.
        mask: (H, W) bool, True where depth is valid.
        K: (3, 3) camera intrinsic matrix.
        T_c2w: (4, 4) camera-to-world transform.

    Returns:
        points: (N, 3) float32 world-frame 3D points.
    """
    if depth.ndim != 2:
        raise ValueError(f"depth must be HxW, got shape {depth.shape}")
    if mask.shape != depth.shape:
        raise ValueError(f"mask shape {mask.shape} does not match depth shape {depth.shape}")

    H, W = depth.shape

    # u = column/x coordinate, v = row/y coordinate.
    # np.meshgrid with indexing='xy' returns arrays shaped (H, W).
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")

    depth = depth.astype(np.float32)
    valid = mask & np.isfinite(depth) & (depth > 0.0)
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)

    x_cam = (u - K[0, 2]) * depth / K[0, 0]
    y_cam = (v - K[1, 2]) * depth / K[1, 1]
    z_cam = depth

    pts_cam = np.stack([x_cam[valid], y_cam[valid], z_cam[valid]], axis=1).astype(np.float32)

    R = T_c2w[:3, :3].astype(np.float32)
    t = T_c2w[:3, 3].astype(np.float32)
    pts_world = pts_cam @ R.T + t[np.newaxis, :]
    return pts_world.astype(np.float32)


if __name__ == "__main__":
    print("[vggt] window planning test (no GPU needed):")
    idx = list(range(0, 200))
    wins = windows(idx)
    print(f"  {len(idx)} frames -> {len(wins)} windows of size up to {config.VGGT_WINDOW_SIZE}")
