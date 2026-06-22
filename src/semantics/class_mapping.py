#!/usr/bin/env python3
"""
Central semantic class mapping for OCC3D.

This file centralizes the class definitions and mappings used by:

1. SegFormer ADE20K prediction -> OCC3D 6-class semantic map
2. ScanNet / NYU40 ground truth -> OCC3D 6-class evaluation labels
3. OCC3D 6-class -> OCC3D 5-class fair evaluation
4. ScanNet20 / Pointcept / PTv3 -> OCC3D semantic labels
5. SegFormer fine-tuning mask preparation

Important:
This file is designed to preserve the mappings used to generate the final
reported OCC3D results. Do not casually change these mappings, because semantic
metrics can change.

OCC3D 6-class taxonomy:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    5 unknown

OCC3D 5-class fair taxonomy:
    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object

The 5-class metric ignores unknown.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------
# OCC3D class definitions
# ---------------------------------------------------------------------

CLASS_NAMES_6 = [
    "floor",
    "wall",
    "ceiling",
    "platform",
    "object",
    "unknown",
]

CLASS_NAMES_5 = [
    "floor",
    "wall",
    "ceiling",
    "platform",
    "object",
]

FLOOR_ID = 0
WALL_ID = 1
CEILING_ID = 2
PLATFORM_ID = 3
OBJECT_ID = 4
UNKNOWN_ID = 5

NUM_CLASSES_6 = 6
NUM_CLASSES_5 = 5

IGNORE_LABEL = -1
IGNORE_INDEX_2D = 255

# Backward-compatible aliases for old config.py-style imports.
CLASS_NAMES = CLASS_NAMES_6
N_CLASSES = NUM_CLASSES_6

CLASS_FLOOR = FLOOR_ID
CLASS_WALL = WALL_ID
CLASS_CEILING = CEILING_ID
CLASS_PLATFORM = PLATFORM_ID
CLASS_OBJECT = OBJECT_ID
CLASS_UNKNOWN = UNKNOWN_ID


# ---------------------------------------------------------------------
# OCC3D-6 -> OCC3D-5 mapping
# ---------------------------------------------------------------------
#
# Unknown is not part of fair 5-class evaluation, so it maps to -1.
# ---------------------------------------------------------------------

OCC3D6_TO_OCC3D5: dict[int, int] = {
    FLOOR_ID: FLOOR_ID,
    WALL_ID: WALL_ID,
    CEILING_ID: CEILING_ID,
    PLATFORM_ID: PLATFORM_ID,
    OBJECT_ID: OBJECT_ID,
    UNKNOWN_ID: IGNORE_LABEL,
}


def occ3d6_id_to_occ3d5(class_id: int) -> int:
    """Map one OCC3D-6 class id to OCC3D-5. Unknown becomes -1."""
    return OCC3D6_TO_OCC3D5.get(int(class_id), IGNORE_LABEL)


def map_occ3d6_array_to_occ3d5(labels6: np.ndarray) -> np.ndarray:
    """Vectorized OCC3D-6 -> OCC3D-5 conversion."""
    labels6 = np.asarray(labels6)
    out = np.full(labels6.shape, IGNORE_LABEL, dtype=np.int64)

    for class6, class5 in OCC3D6_TO_OCC3D5.items():
        out[labels6 == class6] = class5

    return out


def valid_occ3d5_mask(gt5: np.ndarray, pred5: np.ndarray | None = None) -> np.ndarray:
    """
    Valid mask for fair 5-class evaluation.

    If pred5 is supplied, both gt and prediction must be valid 5-class labels.
    """
    gt5 = np.asarray(gt5)
    mask = (gt5 >= 0) & (gt5 < NUM_CLASSES_5)

    if pred5 is not None:
        pred5 = np.asarray(pred5)
        mask &= (pred5 >= 0) & (pred5 < NUM_CLASSES_5)

    return mask


# ---------------------------------------------------------------------
# ADE20K / SegFormer numeric id -> OCC3D-6 mapping
# ---------------------------------------------------------------------
#
# This preserves the old config.ADE_TO_COARSE behavior.
#
# Important:
# The selected final semantic model used SegFormer-B4 ADE20K predictions.
# The old code mapped numeric ADE ids to project classes. Unmapped ADE ids
# became unknown.
# ---------------------------------------------------------------------

ADE_TO_OCC3D6: dict[int, int] = {
    # ===== FLOOR =====
    3: FLOOR_ID,      # floor, flooring
    13: FLOOR_ID,     # earth, ground
    28: FLOOR_ID,     # rug, carpet

    # ===== WALL =====
    0: WALL_ID,       # wall

    # ===== CEILING =====
    5: CEILING_ID,    # ceiling
    85: CEILING_ID,   # chandelier / ceiling-mounted

    # ===== PLATFORM =====
    15: PLATFORM_ID,  # table
    24: PLATFORM_ID,  # shelf
    33: PLATFORM_ID,  # desk
    40: PLATFORM_ID,  # base, pedestal, stand
    44: PLATFORM_ID,  # chest of drawers, dresser
    45: PLATFORM_ID,  # counter
    56: PLATFORM_ID,  # pool table
    62: PLATFORM_ID,  # bookcase
    64: PLATFORM_ID,  # coffee table
    70: PLATFORM_ID,  # countertop
    71: PLATFORM_ID,  # stove
    73: PLATFORM_ID,  # kitchen island
    99: PLATFORM_ID,  # buffet, sideboard

    # ===== OBJECT =====
    # Wall-mounted / wall-adjacent objects
    8: OBJECT_ID,     # windowpane, window
    14: OBJECT_ID,    # door, double door
    22: OBJECT_ID,    # painting, picture
    27: OBJECT_ID,    # mirror
    42: OBJECT_ID,    # column, pillar
    58: OBJECT_ID,    # screen door
    100: OBJECT_ID,   # poster, placard
    144: OBJECT_ID,   # bulletin board

    # Furniture grouped as object in the final reported mapping
    7: OBJECT_ID,     # bed
    10: OBJECT_ID,    # cabinet
    19: OBJECT_ID,    # chair
    23: OBJECT_ID,    # sofa, couch
    30: OBJECT_ID,    # armchair
    31: OBJECT_ID,    # seat
    35: OBJECT_ID,    # wardrobe, closet
    39: OBJECT_ID,    # cushion
    57: OBJECT_ID,    # pillow
    69: OBJECT_ID,    # bench
    75: OBJECT_ID,    # swivel chair
    97: OBJECT_ID,    # ottoman, pouf
    110: OBJECT_ID,   # stool
    117: OBJECT_ID,   # cradle
    131: OBJECT_ID,   # blanket

    # Appliances and bathroom objects
    37: OBJECT_ID,    # bathtub
    47: OBJECT_ID,    # sink
    50: OBJECT_ID,    # refrigerator
    65: OBJECT_ID,    # toilet
    74: OBJECT_ID,    # computer
    89: OBJECT_ID,    # television
    107: OBJECT_ID,   # washer
    118: OBJECT_ID,   # oven
    124: OBJECT_ID,   # microwave
    129: OBJECT_ID,   # dishwasher
    145: OBJECT_ID,   # shower
    146: OBJECT_ID,   # radiator

    # Lighting and electronics
    36: OBJECT_ID,    # lamp
    82: OBJECT_ID,    # light
    134: OBJECT_ID,   # sconce
    139: OBJECT_ID,   # fan
    141: OBJECT_ID,   # CRT screen
    143: OBJECT_ID,   # monitor
    148: OBJECT_ID,   # clock

    # Decor / small objects
    17: OBJECT_ID,    # plant
    18: OBJECT_ID,    # curtain, drape
    41: OBJECT_ID,    # box
    49: OBJECT_ID,    # fireplace
    63: OBJECT_ID,    # blind, screen
    67: OBJECT_ID,    # book
    81: OBJECT_ID,    # towel
    98: OBJECT_ID,    # bottle
    108: OBJECT_ID,   # plaything, toy
    112: OBJECT_ID,   # basket
    115: OBJECT_ID,   # bag
    119: OBJECT_ID,   # ball
    125: OBJECT_ID,   # pot, flowerpot
    130: OBJECT_ID,   # projection screen
    132: OBJECT_ID,   # sculpture
    133: OBJECT_ID,   # hood, exhaust hood
    135: OBJECT_ID,   # vase
    137: OBJECT_ID,   # tray
    138: OBJECT_ID,   # trash can
    142: OBJECT_ID,   # plate
    147: OBJECT_ID,   # glass

    # Structural / misc indoor objects
    38: OBJECT_ID,    # railing
    53: OBJECT_ID,    # stairs, steps
    59: OBJECT_ID,    # stairway, staircase
    95: OBJECT_ID,    # bannister, handrail
    121: OBJECT_ID,   # step
}

# Backward-compatible alias for old config.py naming.
ADE_TO_COARSE = ADE_TO_OCC3D6


def ade_id_to_occ3d6(ade_id: int) -> int:
    """Map one ADE20K numeric id to OCC3D-6. Unmapped ids become unknown."""
    return ADE_TO_OCC3D6.get(int(ade_id), UNKNOWN_ID)


def map_ade_array_to_occ3d6(ade_labels: np.ndarray) -> np.ndarray:
    """Vectorized ADE20K numeric-id mask -> OCC3D-6 mask."""
    ade_labels = np.asarray(ade_labels)
    out = np.full(ade_labels.shape, UNKNOWN_ID, dtype=np.uint8)

    for ade_id, occ_id in ADE_TO_OCC3D6.items():
        out[ade_labels == ade_id] = occ_id

    return out


# ---------------------------------------------------------------------
# ScanNet / NYU40 -> OCC3D-6 mapping
# ---------------------------------------------------------------------
#
# This preserves the old eval.semantic_metrics.SCANNET_NYU40_TO_COARSE behavior.
# ---------------------------------------------------------------------

NYU40_TO_OCC3D6: dict[int, int] = {
    0: UNKNOWN_ID,     # unannotated
    1: WALL_ID,        # wall
    2: FLOOR_ID,       # floor
    3: OBJECT_ID,      # cabinet
    4: OBJECT_ID,      # bed
    5: OBJECT_ID,      # chair
    6: OBJECT_ID,      # sofa
    7: PLATFORM_ID,    # table
    8: OBJECT_ID,      # door
    9: OBJECT_ID,      # window
    10: OBJECT_ID,     # bookshelf
    11: OBJECT_ID,     # picture
    12: PLATFORM_ID,   # counter
    13: OBJECT_ID,     # blinds
    14: PLATFORM_ID,   # desk
    15: PLATFORM_ID,   # shelves
    16: OBJECT_ID,     # curtain
    17: PLATFORM_ID,   # dresser
    18: OBJECT_ID,     # pillow
    19: OBJECT_ID,     # mirror
    20: FLOOR_ID,      # floor mat
    21: OBJECT_ID,     # clothes
    22: CEILING_ID,    # ceiling
    23: OBJECT_ID,     # books
    24: OBJECT_ID,     # refrigerator
    25: OBJECT_ID,     # television
    26: OBJECT_ID,     # paper
    27: OBJECT_ID,     # towel
    28: OBJECT_ID,     # shower curtain
    29: OBJECT_ID,     # box
    30: OBJECT_ID,     # whiteboard
    31: OBJECT_ID,     # person
    32: PLATFORM_ID,   # nightstand
    33: OBJECT_ID,     # toilet
    34: OBJECT_ID,     # sink
    35: OBJECT_ID,     # lamp
    36: OBJECT_ID,     # bathtub
    37: OBJECT_ID,     # bag
    38: OBJECT_ID,     # otherstructure
    39: OBJECT_ID,     # otherfurniture
    40: OBJECT_ID,     # otherprop
}

# Backward-compatible alias for old eval.semantic_metrics naming.
SCANNET_NYU40_TO_COARSE = NYU40_TO_OCC3D6


def nyu40_id_to_occ3d6(nyu40_id: int) -> int:
    """Map one ScanNet NYU40 id to OCC3D-6."""
    return NYU40_TO_OCC3D6.get(int(nyu40_id), UNKNOWN_ID)


def map_nyu40_array_to_occ3d6(nyu40_labels: np.ndarray) -> np.ndarray:
    """Vectorized ScanNet/NYU40 labels -> OCC3D-6."""
    nyu40_labels = np.asarray(nyu40_labels)
    out = np.full(nyu40_labels.shape, UNKNOWN_ID, dtype=np.uint8)

    for nyu40_id, occ_id in NYU40_TO_OCC3D6.items():
        out[nyu40_labels == nyu40_id] = occ_id

    return out


def map_nyu40_array_to_occ3d5(
    nyu40_labels: np.ndarray,
    ignore_label: int = IGNORE_LABEL,
) -> np.ndarray:
    """Vectorized ScanNet/NYU40 labels -> OCC3D-5, unknown becomes ignore_label."""
    occ6 = map_nyu40_array_to_occ3d6(nyu40_labels)
    occ5 = map_occ3d6_array_to_occ3d5(occ6)
    if ignore_label != IGNORE_LABEL:
        occ5 = occ5.copy()
        occ5[occ5 == IGNORE_LABEL] = ignore_label
    return occ5


def map_scannet_2d_label_to_train_mask(
    label_img: np.ndarray,
    ignore_index: int = IGNORE_INDEX_2D,
) -> np.ndarray:
    """
    Convert ScanNet 2D NYU40 label image to 5-class SegFormer training mask.

    Output:
        0 floor
        1 wall
        2 ceiling
        3 platform
        4 object
        ignore_index for unknown/unmapped pixels
    """
    occ5 = map_nyu40_array_to_occ3d5(label_img, ignore_label=IGNORE_LABEL)
    out = np.full(occ5.shape, ignore_index, dtype=np.uint8)

    valid = (occ5 >= 0) & (occ5 < NUM_CLASSES_5)
    out[valid] = occ5[valid].astype(np.uint8)

    return out


# ---------------------------------------------------------------------
# ScanNet20 / Pointcept / PTv3 -> OCC3D mapping
# ---------------------------------------------------------------------

SCANNET20_NAMES = (
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "shower curtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
)

# NYU40 ids in ScanNet20 output-index order.
SCANNET20_NYU40_IDS = np.array(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39],
    dtype=np.int32,
)

NYU40_TO_SCANNET20_INDEX = {
    int(nyu_id): int(index)
    for index, nyu_id in enumerate(SCANNET20_NYU40_IDS)
}

SCANNET20_WALL = 0
SCANNET20_FLOOR = 1
SCANNET20_PLATFORM = (6, 11, 12)  # table, counter, desk
SCANNET20_OBJECT = tuple(
    index
    for index in range(20)
    if index not in {SCANNET20_WALL, SCANNET20_FLOOR, *SCANNET20_PLATFORM}
)

SCANNET20_TO_OCC3D6 = np.array(
    [
        WALL_ID,       # wall
        FLOOR_ID,      # floor
        OBJECT_ID,     # cabinet
        OBJECT_ID,     # bed
        OBJECT_ID,     # chair
        OBJECT_ID,     # sofa
        PLATFORM_ID,   # table
        OBJECT_ID,     # door
        OBJECT_ID,     # window
        OBJECT_ID,     # bookshelf
        OBJECT_ID,     # picture
        PLATFORM_ID,   # counter
        PLATFORM_ID,   # desk
        OBJECT_ID,     # curtain
        OBJECT_ID,     # refrigerator
        OBJECT_ID,     # shower curtain
        OBJECT_ID,     # toilet
        OBJECT_ID,     # sink
        OBJECT_ID,     # bathtub
        OBJECT_ID,     # other furniture
    ],
    dtype=np.uint8,
)

# Backward-compatible alias for old Pointcept code.
SCANNET20_TO_COARSE = SCANNET20_TO_OCC3D6


def nyu40_to_scannet20(labels_nyu40: np.ndarray, ignore_index: int = IGNORE_LABEL) -> np.ndarray:
    """Convert NYU40 ids to ScanNet20 output indices [0, 19]."""
    labels_nyu40 = np.asarray(labels_nyu40)
    out = np.full(labels_nyu40.shape, ignore_index, dtype=np.int32)

    for nyu40_id, index in NYU40_TO_SCANNET20_INDEX.items():
        out[labels_nyu40 == nyu40_id] = index

    return out


def scannet20_index_to_occ3d6(label20: int) -> int:
    """Map one ScanNet20 index to OCC3D-6."""
    label20 = int(label20)
    if 0 <= label20 < len(SCANNET20_TO_OCC3D6):
        return int(SCANNET20_TO_OCC3D6[label20])
    return UNKNOWN_ID


def map_scannet20_array_to_occ3d6(labels20: np.ndarray) -> np.ndarray:
    """Vectorized ScanNet20 index array -> OCC3D-6."""
    labels20 = np.asarray(labels20)
    out = np.full(labels20.shape, UNKNOWN_ID, dtype=np.uint8)

    valid = (labels20 >= 0) & (labels20 < len(SCANNET20_TO_OCC3D6))
    out[valid] = SCANNET20_TO_OCC3D6[labels20[valid].astype(np.int64)]

    return out


def scannet20_to_coarse(labels20: np.ndarray) -> np.ndarray:
    """Backward-compatible alias for Pointcept scripts."""
    return map_scannet20_array_to_occ3d6(labels20)


def safe_normalize_probabilities(probabilities: np.ndarray, n_classes: int) -> np.ndarray:
    """Normalize probability rows safely."""
    probabilities = np.asarray(probabilities, dtype=np.float32)

    if probabilities.ndim != 2 or probabilities.shape[1] != n_classes:
        raise ValueError(
            f"Expected probability array of shape (N, {n_classes}), got {probabilities.shape}"
        )

    probabilities[~np.isfinite(probabilities)] = 0.0
    probabilities = np.clip(probabilities, 0.0, None)

    row_sum = probabilities.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] <= 1e-12

    if bad.any():
        probabilities[bad] = 1.0 / float(n_classes)
        row_sum = probabilities.sum(axis=1, keepdims=True)

    return probabilities / np.maximum(row_sum, 1e-12)


def collapse_scannet20_probabilities_to_occ3d5(prob20: np.ndarray) -> np.ndarray:
    """
    Collapse PTv3/Pointcept ScanNet20 probabilities into OCC3D-5 probabilities.

    ScanNet20 has no ceiling output. Ceiling probability is initialized to zero.
    In the PTv3 5-class head experiment, ceiling is learned from geometry/RGB
    features rather than directly from PTv3 ScanNet20 probabilities.
    """
    prob20 = safe_normalize_probabilities(prob20, n_classes=20)

    coarse5 = np.zeros((len(prob20), NUM_CLASSES_5), dtype=np.float32)
    coarse5[:, FLOOR_ID] = prob20[:, SCANNET20_FLOOR]
    coarse5[:, WALL_ID] = prob20[:, SCANNET20_WALL]
    coarse5[:, CEILING_ID] = 0.0
    coarse5[:, PLATFORM_ID] = prob20[:, SCANNET20_PLATFORM].sum(axis=1)
    coarse5[:, OBJECT_ID] = prob20[:, SCANNET20_OBJECT].sum(axis=1)

    row_sum = coarse5.sum(axis=1, keepdims=True)
    coarse5 /= np.maximum(row_sum, 1e-12)

    return coarse5


def teacher5_predictions_from_scannet20_probabilities(prob20: np.ndarray) -> np.ndarray:
    """Teacher-style 5-class prediction from PTv3 ScanNet20 probabilities."""
    return collapse_scannet20_probabilities_to_occ3d5(prob20).argmax(axis=1).astype(np.uint8)


def scannet20_class_histogram(labels20: np.ndarray) -> dict[str, int]:
    """Count ScanNet20 labels by class name."""
    labels20 = np.asarray(labels20)
    return {
        name: int((labels20 == index).sum())
        for index, name in enumerate(SCANNET20_NAMES)
    }


# ---------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------

def confusion_matrix(pred: np.ndarray, gt: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute confusion matrix. Invalid labels are ignored."""
    pred = np.asarray(pred).reshape(-1).astype(np.int64)
    gt = np.asarray(gt).reshape(-1).astype(np.int64)

    valid = (
        (gt >= 0)
        & (gt < n_classes)
        & (pred >= 0)
        & (pred < n_classes)
    )

    encoded = gt[valid] * n_classes + pred[valid]
    return np.bincount(
        encoded,
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)


def confusion_matrix_5(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Five-class confusion matrix."""
    return confusion_matrix(pred, target, NUM_CLASSES_5)


def confusion_matrix_6(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Six-class confusion matrix."""
    return confusion_matrix(pred, target, NUM_CLASSES_6)


def metrics_from_confusion(
    confusion: np.ndarray,
    class_names: list[str] | tuple[str, ...],
) -> dict:
    """Overall accuracy, mean IoU, and per-class IoU from confusion matrix."""
    confusion = np.asarray(confusion, dtype=np.int64)

    tp = np.diag(confusion).astype(np.float64)
    target = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    union = target + predicted - tp

    iou = np.divide(
        tp,
        union,
        out=np.full_like(tp, np.nan),
        where=union > 0,
    )

    class_acc = np.divide(
        tp,
        target,
        out=np.full_like(tp, np.nan),
        where=target > 0,
    )

    overall = float(tp.sum() / max(confusion.sum(), 1))

    return {
        "overall_accuracy": overall,
        "mean_iou": float(np.nanmean(iou)),
        "mean_class_accuracy": float(np.nanmean(class_acc)),
        "per_class_iou": {
            name: float(iou[index]) if np.isfinite(iou[index]) else None
            for index, name in enumerate(class_names)
        },
        "per_class_accuracy": {
            name: float(class_acc[index]) if np.isfinite(class_acc[index]) else None
            for index, name in enumerate(class_names)
        },
        "confusion": confusion.tolist(),
        "n_valid": int(confusion.sum()),
    }


# ---------------------------------------------------------------------
# Debug / consistency helpers
# ---------------------------------------------------------------------

def class_name_6(class_id: int) -> str:
    class_id = int(class_id)
    if 0 <= class_id < NUM_CLASSES_6:
        return CLASS_NAMES_6[class_id]
    return "invalid"


def class_name_5(class_id: int) -> str:
    class_id = int(class_id)
    if 0 <= class_id < NUM_CLASSES_5:
        return CLASS_NAMES_5[class_id]
    return "ignore"


def assert_mapping_consistency() -> None:
    assert len(CLASS_NAMES_6) == NUM_CLASSES_6
    assert len(CLASS_NAMES_5) == NUM_CLASSES_5
    assert SCANNET20_TO_OCC3D6.shape == (20,)
    assert SCANNET20_NYU40_IDS.shape == (20,)
    assert set(OCC3D6_TO_OCC3D5.keys()) == set(range(NUM_CLASSES_6))

    for value in ADE_TO_OCC3D6.values():
        assert 0 <= value < NUM_CLASSES_6

    for value in NYU40_TO_OCC3D6.values():
        assert 0 <= value < NUM_CLASSES_6

    for value in SCANNET20_TO_OCC3D6:
        assert 0 <= int(value) < NUM_CLASSES_6


def print_summary() -> None:
    assert_mapping_consistency()

    print("OCC3D 6-class taxonomy:")
    for index, name in enumerate(CLASS_NAMES_6):
        print(f"  {index}: {name}")

    print("\nOCC3D 5-class fair taxonomy:")
    for index, name in enumerate(CLASS_NAMES_5):
        print(f"  {index}: {name}")

    print("\nOCC3D-6 -> OCC3D-5:")
    for class6 in range(NUM_CLASSES_6):
        class5 = occ3d6_id_to_occ3d5(class6)
        print(f"  {class6}: {class_name_6(class6)} -> {class5}: {class_name_5(class5)}")

    print("\nScanNet20 -> OCC3D-6:")
    for index, name in enumerate(SCANNET20_NAMES):
        occ_id = scannet20_index_to_occ3d6(index)
        print(f"  {index:02d}: {name:16s} -> {occ_id}: {class_name_6(occ_id)}")

    print("\nNYU40 -> OCC3D-6:")
    for nyu40_id in sorted(NYU40_TO_OCC3D6):
        occ_id = nyu40_id_to_occ3d6(nyu40_id)
        print(f"  {nyu40_id:02d} -> {occ_id}: {class_name_6(occ_id)}")

    print("\nADE20K numeric ids explicitly mapped:")
    for ade_id in sorted(ADE_TO_OCC3D6):
        occ_id = ade_id_to_occ3d6(ade_id)
        print(f"  ADE {ade_id:03d} -> {occ_id}: {class_name_6(occ_id)}")


if __name__ == "__main__":
    print_summary()
