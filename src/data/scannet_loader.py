"""ScanNet scene loader. Returns RGB/depth/poses/intrinsics/GT mesh and labels."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

import numpy as np
import cv2
import open3d as o3d


def scene_dir(scene_id):
    return config.SCANNET_ROOT / scene_id


def list_frames(scene_id, stride=None):
    """Return sorted list of integer frame indices for a scene, subsampled by stride."""
    stride = stride if stride is not None else config.FRAME_STRIDE
    color_dir = scene_dir(scene_id) / "color"
    if not color_dir.exists():
        raise FileNotFoundError(f"No color/ in {scene_dir(scene_id)}")
    idxs = sorted(int(p.stem) for p in color_dir.glob("*.jpg"))
    return idxs[::stride]


def load_rgb(scene_id, idx):
    path = scene_dir(scene_id) / "color" / f"{idx}.jpg"
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_depth(scene_id, idx):
    """Load depth image as float32 in METERS. Zero = invalid."""
    path = scene_dir(scene_id) / "depth" / f"{idx}.png"
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    return d.astype(np.float32) / config.DEPTH_SCALE


def load_pose(scene_id, idx):
    """Load 4x4 camera-to-world pose."""
    path = scene_dir(scene_id) / "pose" / f"{idx}.txt"
    T = np.loadtxt(path).astype(np.float32)
    # ScanNet sometimes has -inf rows for tracking failures — caller should filter.
    return T


def is_valid_pose(T):
    """Check pose is finite and SE(3)-ish."""
    return np.all(np.isfinite(T)) and T.shape == (4, 4)


def load_intrinsic_color(scene_id):
    """Return 3x3 K for color camera."""
    path = scene_dir(scene_id) / "intrinsic" / "intrinsic_color.txt"
    K4 = np.loadtxt(path)
    return K4[:3, :3].astype(np.float32)


def load_intrinsic_depth(scene_id):
    """Return 3x3 K for depth camera."""
    path = scene_dir(scene_id) / "intrinsic" / "intrinsic_depth.txt"
    K4 = np.loadtxt(path)
    return K4[:3, :3].astype(np.float32)


def load_gt_mesh(scene_id):
    """Load ScanNet's _vh_clean_2.ply ground-truth mesh."""
    path = scene_dir(scene_id) / f"{scene_id}_vh_clean_2.ply"
    return o3d.io.read_triangle_mesh(str(path))


def load_gt_semantic_labels(scene_id):
    """Load per-vertex semantic labels (nyu40 or scannet20) from labels.ply.
    Returns (vertices Nx3, labels N,) or (None, None) if not available."""
    path = scene_dir(scene_id) / f"{scene_id}_vh_clean_2.labels.ply"
    if not path.exists():
        return None, None
    # Open3D doesn't read labels.ply cleanly; use plyfile if you need labels.
    # For now, return mesh vertices and a label array if you've parsed elsewhere.
    mesh = o3d.io.read_triangle_mesh(str(path))
    return np.asarray(mesh.vertices), None  # TODO: parse vertex 'label' field via plyfile


def iter_keyframes(scene_id):
    """Yield dicts for each keyframe: idx, rgb, depth, pose, K_color, K_depth.
    Skips frames with non-finite poses."""
    K_color = load_intrinsic_color(scene_id)
    K_depth = load_intrinsic_depth(scene_id)
    for idx in list_frames(scene_id):
        pose = load_pose(scene_id, idx)
        if not is_valid_pose(pose):
            continue
        yield {
            "idx":     idx,
            "rgb":     load_rgb(scene_id, idx),
            "depth":   load_depth(scene_id, idx),
            "pose":    pose,
            "K_color": K_color,
            "K_depth": K_depth,
        }


if __name__ == "__main__":
    # Smoke test: print first scene's frame count
    for scene in config.SCENES:
        try:
            n = len(list_frames(scene))
            print(f"{scene}: {n} keyframes")
        except FileNotFoundError as e:
            print(f"{scene}: NOT FOUND - {e}")
