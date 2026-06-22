#!/usr/bin/env python3
"""
Semantic evaluation utilities for OCC3D.

This file evaluates predicted OCC3D semantic labels against ScanNet ground-truth
vertex labels.

It now imports all semantic class definitions and mappings from:

    semantics/class_mapping.py

This avoids duplicated mappings across:
    - SegFormer semantic fusion
    - ScanNet / NYU40 ground-truth evaluation
    - SegFormer fine-tuning mask preparation
    - PTv3 / Pointcept comparisons

Main evaluation label space:
    OCC3D-6:
        0 floor
        1 wall
        2 ceiling
        3 platform
        4 object
        5 unknown

Fair semantic reporting can also use OCC3D-5 by mapping unknown to ignore.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

# Allow running this file directly from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantics.class_mapping import (
    CLASS_NAMES_5,
    CLASS_NAMES_6,
    NUM_CLASSES_5,
    NUM_CLASSES_6,
    UNKNOWN_ID,
    SCANNET_NYU40_TO_COARSE,
    confusion_matrix_5,
    map_nyu40_array_to_occ3d6,
    map_occ3d6_array_to_occ3d5,
    metrics_from_confusion,
    valid_occ3d5_mask,
)


# ---------------------------------------------------------------------
# Generic metric helpers
# ---------------------------------------------------------------------

def _class_names_for_n(n_classes: int) -> list[str]:
    """Return class names for n_classes."""
    if n_classes == NUM_CLASSES_5:
        return list(CLASS_NAMES_5)
    if n_classes == NUM_CLASSES_6:
        return list(CLASS_NAMES_6)
    return [f"class_{i}" for i in range(n_classes)]


def confusion_matrix(pred: np.ndarray, gt: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """
    Compute confusion matrix.

    Rows are ground truth labels and columns are predicted labels.
    Invalid/out-of-range labels are ignored.
    """
    if n_classes is None:
        n_classes = NUM_CLASSES_6

    pred = np.asarray(pred).reshape(-1).astype(np.int64)
    gt = np.asarray(gt).reshape(-1).astype(np.int64)

    valid = (
        (pred >= 0)
        & (pred < n_classes)
        & (gt >= 0)
        & (gt < n_classes)
    )

    pred_valid = pred[valid]
    gt_valid = gt[valid]

    encoded = gt_valid * n_classes + pred_valid

    return np.bincount(
        encoded,
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)


def per_class_iou(cm: np.ndarray) -> np.ndarray:
    """Compute per-class IoU from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    denom = tp + fp + fn

    return np.divide(
        tp,
        denom,
        out=np.full_like(tp, np.nan),
        where=denom > 0,
    )


def overall_accuracy(cm: np.ndarray) -> float:
    """Overall accuracy from confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)
    return float(np.diag(cm).sum() / max(cm.sum(), 1))


def semantic_report(
    pred: np.ndarray,
    gt: np.ndarray,
    n_classes: int | None = None,
    class_names: Iterable[str] | None = None,
) -> dict:
    """
    Compute confusion matrix, per-class IoU, mIoU, and overall accuracy.

    Default is OCC3D-6 evaluation.
    """
    if n_classes is None:
        n_classes = NUM_CLASSES_6

    if class_names is None:
        class_names = _class_names_for_n(n_classes)

    class_names = list(class_names)

    cm = confusion_matrix(pred, gt, n_classes=n_classes)
    iou = per_class_iou(cm)

    return {
        "confusion": cm,
        "per_class_iou": {
            class_names[i]: float(iou[i]) if np.isfinite(iou[i]) else float("nan")
            for i in range(n_classes)
        },
        "mIoU": float(np.nanmean(iou)),
        "overall_acc": overall_accuracy(cm),
    }


def semantic_report_5class_from_6(pred6: np.ndarray, gt6: np.ndarray) -> dict:
    """
    Fair 5-class semantic report from OCC3D-6 labels.

    Unknown is mapped to ignore and excluded from this metric.
    """
    pred5 = map_occ3d6_array_to_occ3d5(pred6)
    gt5 = map_occ3d6_array_to_occ3d5(gt6)

    valid = valid_occ3d5_mask(gt5, pred5)

    cm = confusion_matrix_5(pred5[valid], gt5[valid])
    metrics = metrics_from_confusion(cm, CLASS_NAMES_5)

    return {
        "confusion": cm,
        "per_class_iou": metrics["per_class_iou"],
        "mIoU": metrics["mean_iou"],
        "overall_acc": metrics["overall_accuracy"],
        "n_valid": metrics["n_valid"],
    }


# ---------------------------------------------------------------------
# Mesh semantic evaluation
# ---------------------------------------------------------------------

def eval_mesh_semantics(
    pred_verts: np.ndarray,
    pred_labels: np.ndarray,
    gt_verts: np.ndarray,
    gt_labels: np.ndarray,
    k: int = 1,
    n_classes: int | None = None,
) -> dict:
    """
    Nearest-neighbor semantic evaluation between predicted and GT vertices.

    Args:
        pred_verts:
            Predicted vertices or points, shape (N, 3).
        pred_labels:
            Predicted labels for pred_verts, shape (N,).
        gt_verts:
            Ground-truth vertices, shape (M, 3).
        gt_labels:
            Ground-truth labels for gt_verts, shape (M,).
        k:
            Number of nearest predicted vertices used for matching.
            k=1 uses nearest neighbor. k>1 uses majority vote.
        n_classes:
            Number of semantic classes. Default: OCC3D-6.

    Returns:
        semantic_report dictionary.
    """
    if n_classes is None:
        n_classes = NUM_CLASSES_6

    pred_verts = np.asarray(pred_verts)
    pred_labels = np.asarray(pred_labels).reshape(-1).astype(np.int64)
    gt_verts = np.asarray(gt_verts)
    gt_labels = np.asarray(gt_labels).reshape(-1).astype(np.int64)

    if len(pred_verts) == 0 or len(gt_verts) == 0:
        return semantic_report(
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            n_classes=n_classes,
        )

    tree = cKDTree(pred_verts)
    _, idx = tree.query(gt_verts, k=k)

    if k == 1:
        pred_matched = pred_labels[idx]
    else:
        idx = np.asarray(idx)
        pred_matched_list: list[int] = []

        for row in idx:
            labels = pred_labels[row]
            labels = labels[(labels >= 0) & (labels < n_classes)]

            if len(labels) == 0:
                pred_matched_list.append(UNKNOWN_ID)
            else:
                pred_matched_list.append(
                    int(np.bincount(labels, minlength=n_classes).argmax())
                )

        pred_matched = np.asarray(pred_matched_list, dtype=np.int64)

    return semantic_report(pred_matched, gt_labels, n_classes=n_classes)


# ---------------------------------------------------------------------
# ScanNet label loading
# ---------------------------------------------------------------------

def load_scannet_labels(labels_ply_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load vertices and NYU40 labels from a ScanNet *_vh_clean_2.labels.ply file.

    Returns:
        verts:
            Array of XYZ coordinates, shape (M, 3).
        labels_nyu40:
            NYU40 semantic labels, shape (M,).
    """
    labels_ply_path = str(labels_ply_path)

    try:
        from plyfile import PlyData

        ply = PlyData.read(labels_ply_path)
        vertex_data = ply["vertex"]

        verts = np.stack(
            [vertex_data["x"], vertex_data["y"], vertex_data["z"]],
            axis=1,
        ).astype(np.float32)

        if "label" not in vertex_data.data.dtype.names:
            raise ValueError(f"'label' property not found in {labels_ply_path}")

        labels_nyu40 = vertex_data["label"].astype(np.uint16)
        labels_nyu40 = np.clip(labels_nyu40, 0, 255).astype(np.uint8)

        return verts, labels_nyu40

    except ImportError:
        print("[eval] plyfile not available, using manual binary PLY parser")
        return _load_ply_manual(labels_ply_path)


def _load_ply_manual(ply_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Manual binary PLY parser for ScanNet labels files.

    This fallback is used when plyfile is not installed.
    """
    ply_path = str(ply_path)

    with open(ply_path, "rb") as handle:
        header_lines: list[str] = []

        while True:
            line = handle.readline().decode("ascii", errors="ignore").strip()
            header_lines.append(line)

            if line == "end_header":
                break

            if len(header_lines) > 100:
                raise ValueError("PLY header too long; not a valid ScanNet PLY file")

        n_verts = 0
        properties: list[tuple[str, tuple[str, int]]] = []
        in_vertex_element = False

        dtype_map = {
            "float": ("f", 4),
            "float32": ("f", 4),
            "double": ("d", 8),
            "float64": ("d", 8),
            "uchar": ("B", 1),
            "uint8": ("B", 1),
            "char": ("b", 1),
            "int8": ("b", 1),
            "ushort": ("H", 2),
            "uint16": ("H", 2),
            "short": ("h", 2),
            "int16": ("h", 2),
            "uint": ("I", 4),
            "uint32": ("I", 4),
            "int": ("i", 4),
            "int32": ("i", 4),
        }

        for line in header_lines:
            parts = line.split()

            if len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
                n_verts = int(parts[2])
                in_vertex_element = True
                continue

            if in_vertex_element and len(parts) >= 3 and parts[0] == "property":
                ply_type = parts[1]
                name = parts[2]

                if ply_type not in dtype_map:
                    raise ValueError(f"Unknown PLY property type: {ply_type}")

                properties.append((name, dtype_map[ply_type]))
                continue

            if len(parts) >= 2 and parts[0] == "element" and parts[1] != "vertex":
                in_vertex_element = False

        struct_dtype = np.dtype(
            [(name, np.dtype("<" + dtype_info[0])) for name, dtype_info in properties]
        )

        raw = handle.read(n_verts * struct_dtype.itemsize)
        data = np.frombuffer(raw, dtype=struct_dtype)

    verts = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)

    if "label" not in data.dtype.names:
        raise ValueError(f"'label' property not found in {ply_path}")

    labels = data["label"].astype(np.uint16)
    labels = np.clip(labels, 0, 255).astype(np.uint8)

    return verts, labels


# ---------------------------------------------------------------------
# Mapping wrappers
# ---------------------------------------------------------------------

def nyu40_to_coarse(labels_nyu40: np.ndarray) -> np.ndarray:
    """
    Backward-compatible wrapper.

    Maps ScanNet NYU40 labels to OCC3D-6 labels.
    """
    return map_nyu40_array_to_occ3d6(labels_nyu40)


def eval_semantic_vs_gt(
    pred_verts: np.ndarray,
    pred_labels: np.ndarray,
    gt_labels_ply_path: str | Path,
    k: int = 1,
) -> dict:
    """
    Full 3D semantic evaluation pipeline.

    Loads ScanNet GT labels, maps NYU40 -> OCC3D-6, nearest-neighbor matches
    prediction to GT vertices, and computes OCC3D-6 semantic metrics.

    Returns:
        {
            "overall_accuracy": float,
            "mean_iou": float,
            "per_class_iou": dict
        }
    """
    gt_verts, gt_labels_nyu40 = load_scannet_labels(gt_labels_ply_path)
    gt_labels_coarse = nyu40_to_coarse(gt_labels_nyu40)

    print(f"  [eval] GT mesh: {len(gt_verts)} vertices")
    print("  [eval] GT class distribution:")

    for class_id, name in enumerate(CLASS_NAMES_6):
        n = int((gt_labels_coarse == class_id).sum())
        if n > 0:
            print(f"    {name:>10}: {n:>8} ({100 * n / len(gt_labels_coarse):.1f}%)")

    report = eval_mesh_semantics(
        pred_verts=pred_verts,
        pred_labels=pred_labels,
        gt_verts=gt_verts,
        gt_labels=gt_labels_coarse,
        k=k,
        n_classes=NUM_CLASSES_6,
    )

    per_class = report.get("per_class_iou", {})
    iou_by_name: dict[str, float] = {}

    for name in CLASS_NAMES_6:
        value = per_class.get(name, 0.0) if isinstance(per_class, dict) else 0.0
        iou_by_name[name] = float(value) if np.isfinite(value) else 0.0

    return {
        "overall_accuracy": float(report.get("overall_acc", 0.0)),
        "mean_iou": float(report.get("mIoU", 0.0)),
        "per_class_iou": iou_by_name,
    }


def eval_semantic_vs_gt_5class(
    pred_verts: np.ndarray,
    pred_labels6: np.ndarray,
    gt_labels_ply_path: str | Path,
    k: int = 1,
) -> dict:
    """
    Fair 5-class semantic evaluation.

    Unknown is removed from the metric.
    """
    gt_verts, gt_labels_nyu40 = load_scannet_labels(gt_labels_ply_path)
    gt_labels6 = nyu40_to_coarse(gt_labels_nyu40)

    pred_verts = np.asarray(pred_verts)
    pred_labels6 = np.asarray(pred_labels6).reshape(-1).astype(np.int64)

    if len(pred_verts) == 0 or len(gt_verts) == 0:
        report = semantic_report_5class_from_6(
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    else:
        tree = cKDTree(pred_verts)
        _, idx = tree.query(gt_verts, k=k)

        if k == 1:
            pred_matched6 = pred_labels6[idx]
        else:
            idx = np.asarray(idx)
            pred_matched_list: list[int] = []

            for row in idx:
                labels = pred_labels6[row]
                labels = labels[(labels >= 0) & (labels < NUM_CLASSES_6)]

                if len(labels) == 0:
                    pred_matched_list.append(UNKNOWN_ID)
                else:
                    pred_matched_list.append(
                        int(np.bincount(labels, minlength=NUM_CLASSES_6).argmax())
                    )

            pred_matched6 = np.asarray(pred_matched_list, dtype=np.int64)

        report = semantic_report_5class_from_6(pred_matched6, gt_labels6)

    return {
        "overall_accuracy": float(report.get("overall_acc", 0.0)),
        "mean_iou": float(report.get("mIoU", 0.0)),
        "per_class_iou": {
            name: float(value) if value is not None and np.isfinite(value) else 0.0
            for name, value in report.get("per_class_iou", {}).items()
        },
        "n_valid": int(report.get("n_valid", 0)),
    }


# ---------------------------------------------------------------------
# Unit test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    gt = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    pred = gt.copy()

    print("[unit] 6-class perfect mIoU:", semantic_report(pred, gt)["mIoU"])

    pred[1] = 5
    print("[unit] 6-class one error mIoU:", semantic_report(pred, gt)["mIoU"])

    report5 = semantic_report_5class_from_6(pred, gt)
    print("[unit] 5-class fair mIoU:", report5["mIoU"])
