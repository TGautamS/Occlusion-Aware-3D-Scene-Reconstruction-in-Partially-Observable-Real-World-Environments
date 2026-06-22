#!/usr/bin/env python3
"""
Shared utilities for the additive five-class PTv3 experiment.

The central semantic mapping source is:

    semantics/class_mapping.py

The geometry-rule semantic feature source is:

    semantics/geometric_rules.py

This file remains necessary because PTv3 five-class experiments need utilities for:

1. Collapsing PTv3 / Pointcept ScanNet20 probabilities into OCC3D-5 probabilities.
2. Building feature matrices for the lightweight five-class head.
3. Projecting OCC3D five-class targets from ground-truth labels.
4. Computing five-class metrics.
5. Creating teacher predictions and colorized outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Allow running from repo root or this subfolder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantics.geometric_rules import label_geometry
from semantics.class_mapping import (
    CLASS_NAMES_5,
    NUM_CLASSES_5,
    IGNORE_LABEL,
    SCANNET20_NAMES,
    safe_normalize_probabilities as _safe_normalize_probabilities,
    collapse_scannet20_probabilities_to_occ3d5,
    teacher5_predictions_from_scannet20_probabilities,
    confusion_matrix_5 as _confusion_matrix_5,
    metrics_from_confusion as _metrics_from_confusion,
)
from semantics.semantic3d_features import (
    FEATURE_NAMES as GEOMETRY_FEATURE_NAMES,
    colorize_project_labels,
    extract_features as extract_geometry_features,
    nearest_gt_labels,
    scene_geometry_context,
)


UNCERTAINTY_FEATURE_NAMES = [
    "ptv3_confidence",
    "ptv3_entropy_norm",
    "ptv3_top1_top2_margin",
]

PTV3_PROB20_FEATURE_NAMES = [
    f"ptv3_prob20_{index:02d}"
    for index in range(20)
]

PTV3_COARSE5_FEATURE_NAMES = [
    f"ptv3_coarse_prob_{name}"
    for name in CLASS_NAMES_5
]

COLOR_FEATURE_NAMES = [
    "rgb_r",
    "rgb_g",
    "rgb_b",
]

GEOMETRY_RULE_FEATURE_NAMES = [
    f"geometry_rule_{name}"
    for name in CLASS_NAMES_5
]

FEATURE_NAMES = (
    PTV3_PROB20_FEATURE_NAMES
    + PTV3_COARSE5_FEATURE_NAMES
    + UNCERTAINTY_FEATURE_NAMES
    + list(GEOMETRY_FEATURE_NAMES)
    + COLOR_FEATURE_NAMES
    + GEOMETRY_RULE_FEATURE_NAMES
)

FEATURE_DIM = len(FEATURE_NAMES)


def read_split(path: Path) -> list[str]:
    """Read a split text file with one scene id per line."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def write_json(path: Path, payload: Any) -> None:
    """Write JSON with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def safe_normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """
    Normalize PTv3 / Pointcept ScanNet20 probabilities.

    Backward-compatible wrapper around semantics.class_mapping.
    Expected input shape: (N, 20).
    """
    return _safe_normalize_probabilities(probabilities, n_classes=20)


def collapse_scannet20_probabilities(prob20: np.ndarray) -> np.ndarray:
    """
    Collapse ScanNet20 PTv3 probabilities into OCC3D-5 probabilities.

    Output columns:
        0 floor
        1 wall
        2 ceiling
        3 platform
        4 object
    """
    return collapse_scannet20_probabilities_to_occ3d5(prob20)


def uncertainty_features(prob20: np.ndarray) -> np.ndarray:
    """
    Compute uncertainty features from PTv3 ScanNet20 probabilities.

    Returns:
        (N, 3) array with confidence, normalized entropy, and top1-top2 margin.
    """
    prob20 = safe_normalize_probabilities(prob20)

    confidence = prob20.max(axis=1)
    entropy = -(prob20 * np.log(np.maximum(prob20, 1e-12))).sum(axis=1)
    entropy /= np.log(prob20.shape[1])

    sorted_prob = np.sort(prob20, axis=1)
    margin = sorted_prob[:, -1] - sorted_prob[:, -2]

    return np.stack([confidence, entropy, margin], axis=1).astype(np.float32)


def project5_targets(scene_id: str, coord: np.ndarray) -> np.ndarray:
    """
    Project nearest-neighbor ground-truth labels to reconstructed coordinates.

    nearest_gt_labels() returns OCC3D-6-style labels. Valid 0..4 labels are used
    as OCC3D-5 targets. Unknown / invalid labels become IGNORE_LABEL = -1.
    """
    coarse6 = nearest_gt_labels(scene_id, coord).astype(np.int16)
    target = np.where(
        (coarse6 >= 0) & (coarse6 < NUM_CLASSES_5),
        coarse6,
        IGNORE_LABEL,
    ).astype(np.int8)
    return target


def geometry_rule_one_hot(
    coord: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Convert geometry-rule semantic labels into one-hot OCC3D-5 features."""
    labels, stats = label_geometry(coord, normal, verbose=False)
    labels = np.asarray(labels, dtype=np.int64)

    one_hot = np.zeros((len(labels), NUM_CLASSES_5), dtype=np.float32)
    valid = (labels >= 0) & (labels < NUM_CLASSES_5)
    one_hot[np.flatnonzero(valid), labels[valid]] = 1.0

    return one_hot, stats


def build_feature_matrix(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    prob20: np.ndarray,
    include_geometry_rule: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build the feature matrix used by the lightweight PTv3 five-class head.
    """
    coord = np.asarray(coord, dtype=np.float32)
    color = np.asarray(color, dtype=np.float32)
    normal = np.asarray(normal, dtype=np.float32)
    prob20 = safe_normalize_probabilities(prob20)

    n = len(coord)

    if coord.shape != (n, 3):
        raise ValueError(f"coord must be (N, 3), got {coord.shape}")
    if color.shape != (n, 3):
        raise ValueError(f"color must be (N, 3), got {color.shape}")
    if normal.shape != (n, 3):
        raise ValueError(f"normal must be (N, 3), got {normal.shape}")
    if prob20.shape != (n, 20):
        raise ValueError(
            f"probability count does not match vertices: {prob20.shape} versus {n}"
        )

    context = scene_geometry_context(coord)
    geometry_features = extract_geometry_features(coord, normal, context=context)
    coarse5 = collapse_scannet20_probabilities(prob20)
    uncertainty = uncertainty_features(prob20)

    if color.max(initial=0.0) > 1.5:
        color = color / 255.0
    color = np.clip(color, 0.0, 1.0)

    if include_geometry_rule:
        geometry_rule, geometry_rule_stats = geometry_rule_one_hot(coord, normal)
    else:
        geometry_rule = np.zeros((n, NUM_CLASSES_5), dtype=np.float32)
        geometry_rule_stats = {"enabled": False}

    features = np.concatenate(
        [prob20, coarse5, uncertainty, geometry_features, color, geometry_rule],
        axis=1,
    ).astype(np.float32)
    features[~np.isfinite(features)] = 0.0

    if features.shape[1] != FEATURE_DIM:
        raise RuntimeError(
            f"Feature dimension mismatch: expected {FEATURE_DIM}, got {features.shape[1]}"
        )

    metadata = {
        "n_vertices": int(n),
        "feature_dim": int(features.shape[1]),
        "feature_names": FEATURE_NAMES,
        "scene_context": {
            key: value.tolist() if isinstance(value, np.ndarray) else float(value)
            for key, value in context.items()
        },
        "geometry_rule": geometry_rule_stats,
    }

    return features, metadata


def confusion_matrix_5(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute OCC3D-5 confusion matrix. Invalid labels are ignored."""
    return _confusion_matrix_5(pred, target)


def metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    """Five-class metrics from confusion matrix."""
    return _metrics_from_confusion(confusion, class_names=CLASS_NAMES_5)


def teacher5_predictions(prob20: np.ndarray) -> np.ndarray:
    """Teacher-style five-class predictions from PTv3 ScanNet20 probabilities."""
    return teacher5_predictions_from_scannet20_probabilities(prob20)


def colorize5(labels: np.ndarray) -> np.ndarray:
    """Colorize OCC3D-5 labels using the project semantic color palette."""
    labels = np.asarray(labels, dtype=np.uint8)
    return colorize_project_labels(labels)


def print_summary() -> None:
    print("PTv3 five-class common utilities")
    print()
    print("OCC3D-5 classes:")
    for index, name in enumerate(CLASS_NAMES_5):
        print(f"  {index}: {name}")

    print()
    print("Feature dimension:", FEATURE_DIM)
    print("Number of feature names:", len(FEATURE_NAMES))

    if FEATURE_DIM != len(FEATURE_NAMES):
        raise RuntimeError("FEATURE_DIM mismatch")


if __name__ == "__main__":
    print_summary()
