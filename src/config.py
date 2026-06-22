"""Configuration for the occlusion-aware reconstruction pipeline.

This file stores runtime paths and numeric hyperparameters only. Semantic class
names and mapping tables live in ``semantics/class_mapping.py`` and are imported
here only as backward-compatible aliases for older modules.

Environment overrides:
    OCC3D_SCANNET_ROOT=/path/to/scannet/scans
    OCC3D_OUTPUT_ROOT=/path/to/outputs
    OCC3D_SCENES=scene0011_00,scene0021_00,scene0207_00
    OCC3D_SCENES=all      # auto-discover all scene* folders under SCANNET_ROOT
    OCC3D_MAX_SCENES=15   # optional cap when auto-discovering
    OCC3D_SEGFORMER_MODEL=/path/to/fine_tuned_checkpoint_or_hf_model
    OCC3D_SEGFORMER_CONF_THRESH=0.0
"""

from __future__ import annotations

import os
from pathlib import Path

# -----------------------------------------------------------------------------
# Semantic aliases
# -----------------------------------------------------------------------------
# The source of truth for all semantic mappings is semantics/class_mapping.py.
# These aliases are kept so older geometry/meshing/diagnostic scripts that still
# refer to config.CLASS_* continue to run.
from semantics.class_mapping import (
    ADE_TO_OCC3D6 as ADE_TO_COARSE,
    CLASS_NAMES_6 as CLASS_NAMES,
    CEILING_ID as CLASS_CEILING,
    FLOOR_ID as CLASS_FLOOR,
    NUM_CLASSES_6 as N_CLASSES,
    OBJECT_ID as CLASS_OBJECT,
    PLATFORM_ID as CLASS_PLATFORM,
    UNKNOWN_ID as CLASS_UNKNOWN,
    WALL_ID as CLASS_WALL,
)


def _env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else Path(default)


def _env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else float(default)


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else int(default)


def discover_scannet_scenes(root, max_scenes=None):
    """Discover ScanNet scene IDs from a scans directory."""
    root = Path(root)
    if not root.exists():
        return []

    scenes = sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("scene")
    )

    if max_scenes is not None:
        scenes = scenes[: int(max_scenes)]

    return scenes


def _env_scenes(name, default, root):
    value = os.environ.get(name)
    max_scenes = os.environ.get("OCC3D_MAX_SCENES")
    max_scenes = int(max_scenes) if max_scenes else None

    # Explicit manual list.
    if value and value.strip().lower() not in {"all", "auto", "discover"}:
        scenes = [s.strip() for s in value.split(",") if s.strip()]
        return scenes if scenes else list(default)

    # Auto-discovery is the default when SCANNET_ROOT exists, and can also be
    # forced with OCC3D_SCENES=all.
    discovered = discover_scannet_scenes(root, max_scenes=max_scenes)
    if discovered:
        return discovered

    # Fallback for machines where the dataset is not mounted yet.
    return list(default)


# =============================================================================
# PATHS
# =============================================================================
SCANNET_ROOT = _env_path(
    "OCC3D_SCANNET_ROOT",
    Path(__file__).parent / "scannet" / "scans",
)
OUTPUT_ROOT = _env_path("OCC3D_OUTPUT_ROOT", Path(__file__).parent / "outputs")

# Scenes to process. By default this auto-discovers all scene* folders in
# SCANNET_ROOT. Use OCC3D_SCENES for a manual subset, or OCC3D_MAX_SCENES to cap
# the discovered list.
SCENES = _env_scenes(
    "OCC3D_SCENES",
    [
        "scene0011_00",
        "scene0021_00",
        "scene0207_00",
    ],
    SCANNET_ROOT,
)


# =============================================================================
# DATA / SPARSE DEPTH
# =============================================================================
DEPTH_SCALE = 1000.0
N_SPARSE_PER_FRAME = _env_int("OCC3D_N_SPARSE_PER_FRAME", 500)
SPARSE_SEED = _env_int("OCC3D_SPARSE_SEED", 42)
FRAME_STRIDE = _env_int("OCC3D_FRAME_STRIDE", 10)


# =============================================================================
# VGGT / OPTIONAL GEOMETRY DENSIFICATION
# =============================================================================
VGGT_MODEL = "facebook/VGGT-1B"
VGGT_WINDOW_SIZE = _env_int("OCC3D_VGGT_WINDOW_SIZE", 40)
VGGT_WINDOW_OVERLAP = _env_int("OCC3D_VGGT_WINDOW_OVERLAP", 20)
VGGT_USE_GT_POSES = True


# =============================================================================
# SEGFORMER
# =============================================================================
SEGFORMER_MODEL = os.environ.get(
    "OCC3D_SEGFORMER_MODEL",
    "nvidia/segformer-b4-finetuned-ade-512-512",
)

# Optional low-confidence threshold. Default 0.0 disables it.
# Pixels below this confidence become UNKNOWN.
SEGFORMER_CONF_THRESH = _env_float("OCC3D_SEGFORMER_CONF_THRESH", 0.0)


# =============================================================================
# OCCUPANCY / VOXEL GRID
# =============================================================================
VOXEL_SIZE = _env_float("OCC3D_VOXEL_SIZE", 0.05)
GRID_PAD = _env_float("OCC3D_GRID_PAD", 0.5)

# Ray carving thresholds.
SURF_THICK = _env_float("OCC3D_SURF_THICK", 0.06)
FREE_MARGIN = _env_float("OCC3D_FREE_MARGIN", 0.06)
OCC_VOTE_MIN = _env_int("OCC3D_OCC_VOTE_MIN", 1)
FREE_VOTE_MIN = _env_int("OCC3D_FREE_VOTE_MIN", 1)

# 2.5D collapse: robot operating height band above floor.
Z_ROBOT_MIN = _env_float("OCC3D_Z_ROBOT_MIN", 0.05)
Z_ROBOT_MAX = _env_float("OCC3D_Z_ROBOT_MAX", 1.80)


# =============================================================================
# NAVIGATION
# =============================================================================
INFLATE_CELLS = _env_int("OCC3D_INFLATE_CELLS", 1)
COST_FREE = _env_float("OCC3D_COST_FREE", 1.0)
COST_OCCUPIED = float("inf")
COST_OCCLUDED = _env_float("OCC3D_COST_OCCLUDED", 50.0)


# =============================================================================
# MESHING
# =============================================================================
POISSON_DEPTH = _env_int("OCC3D_POISSON_DEPTH", 9)
POISSON_TRIM_QUANT = _env_float("OCC3D_POISSON_TRIM_QUANT", 0.05)
PLANE_DIST_THRESH = _env_float("OCC3D_PLANE_DIST_THRESH", 0.02)
PLANE_RANSAC_ITER = _env_int("OCC3D_PLANE_RANSAC_ITER", 1000)
PLANE_MIN_INLIERS = _env_int("OCC3D_PLANE_MIN_INLIERS", 5000)
DBSCAN_EPS = _env_float("OCC3D_DBSCAN_EPS", 0.10)
DBSCAN_MIN_PTS = _env_int("OCC3D_DBSCAN_MIN_PTS", 30)
DOWNSAMPLE_VOXEL = _env_float("OCC3D_DOWNSAMPLE_VOXEL", 0.02)

# Optional fusion weights retained for older VGGT/fusion ablations.
WEIGHT_REAL_DEPTH = _env_float("OCC3D_WEIGHT_REAL_DEPTH", 5.0)
WEIGHT_VGGT_DEPTH = _env_float("OCC3D_WEIGHT_VGGT_DEPTH", 1.0)


# =============================================================================
# EVALUATION
# =============================================================================
F1_TAU = _env_float("OCC3D_F1_TAU", 0.05)
TRIM_DIST = _env_float("OCC3D_TRIM_DIST", 0.20)
EVAL_SAMPLES = _env_int("OCC3D_EVAL_SAMPLES", 200_000)


def scene_out(scene_id, sub=""):
    """Return/create the output directory for a scene and optional subfolder."""
    path = OUTPUT_ROOT / scene_id
    if sub:
        path = path / sub
    path.mkdir(parents=True, exist_ok=True)
    return path
