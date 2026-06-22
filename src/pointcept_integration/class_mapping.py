#!/usr/bin/env python3
"""
Pointcept / PTv3 class-mapping compatibility wrapper.

The central source of truth is now:

    semantics/class_mapping.py

This file is kept because existing Pointcept/PTv3 scripts import from:

    pointcept_integration.class_mapping

Keeping this wrapper avoids breaking reproducibility scripts such as:
    - pointcept_integration/export_ptv3_inputs.py
    - pointcept_integration/postprocess_ptv3_predictions.py

It contains no independent mapping logic. All class definitions and mapping
functions are re-exported from semantics.class_mapping.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow direct execution from repo root or from this subfolder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantics.class_mapping import (
    SCANNET20_NAMES,
    SCANNET20_NYU40_IDS,
    NYU40_TO_SCANNET20_INDEX,
    SCANNET20_WALL,
    SCANNET20_FLOOR,
    SCANNET20_PLATFORM,
    SCANNET20_OBJECT,
    SCANNET20_TO_OCC3D6,
    SCANNET20_TO_COARSE,
    nyu40_to_scannet20,
    scannet20_to_coarse,
    map_scannet20_array_to_occ3d6,
    scannet20_class_histogram,
)


def class_histogram(labels20: np.ndarray) -> dict[str, int]:
    """
    Backward-compatible wrapper used by older Pointcept post-processing code.

    Args:
        labels20:
            ScanNet20 prediction labels, shape (N,).

    Returns:
        Dictionary mapping ScanNet20 class name -> count.
    """
    return scannet20_class_histogram(labels20)


__all__ = [
    "SCANNET20_NAMES",
    "SCANNET20_NYU40_IDS",
    "NYU40_TO_SCANNET20_INDEX",
    "SCANNET20_WALL",
    "SCANNET20_FLOOR",
    "SCANNET20_PLATFORM",
    "SCANNET20_OBJECT",
    "SCANNET20_TO_OCC3D6",
    "SCANNET20_TO_COARSE",
    "nyu40_to_scannet20",
    "scannet20_to_coarse",
    "map_scannet20_array_to_occ3d6",
    "class_histogram",
]


if __name__ == "__main__":
    print("Pointcept/PTv3 class mapping wrapper")
    print("Source of truth: semantics/class_mapping.py")
    print()

    print("ScanNet20 classes:")
    for index, name in enumerate(SCANNET20_NAMES):
        coarse = int(SCANNET20_TO_COARSE[index])
        print(f"  {index:02d}: {name:16s} -> OCC3D-6 {coarse}")

    print()
    print("Example NYU40 -> ScanNet20:")
    for nyu40_id in sorted(NYU40_TO_SCANNET20_INDEX):
        print(f"  NYU40 {nyu40_id:2d} -> ScanNet20 {NYU40_TO_SCANNET20_INDEX[nyu40_id]:2d}")
