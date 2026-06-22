#!/usr/bin/env python3
"""Train the existing five-class fusion head with milder class weighting.

This wrapper is intentionally additive: it imports the original trainer unchanged,
replaces only its class-weight calculation, and then executes the original main().
The sampling, architecture, optimizer, validation split, checkpoint selection, and
all command-line arguments remain identical to train_five_class_head.py.

Weighting uses inverse fourth-root frequency (power=0.25) instead of the original
inverse square-root frequency (power=0.50). This reduces excessive rare-class
amplification while retaining some protection for the ceiling class.

The repository root is added to ``sys.path`` so this file works both as:

    python -m ptv3_5class.train_five_class_head_mild_weights

and as a direct script:

    python ptv3_5class/train_five_class_head_mild_weights.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Direct script execution places ``ptv3_5class/`` rather than the repository root
# on sys.path. Add the project root before importing the package so both invocation
# styles behave identically.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ptv3_5class.train_five_class_head as trainer
from ptv3_5class.common import CLASS_NAMES_5


CLASS_WEIGHT_POWER = 0.25
WEIGHT_MIN = 0.50
WEIGHT_MAX = 3.00


def mild_class_weights(labels: np.ndarray):
    counts = np.bincount(labels, minlength=len(CLASS_NAMES_5)).astype(np.float64)
    nonzero = counts > 0
    weights = np.ones_like(counts)

    if nonzero.any():
        weights[nonzero] = counts[nonzero] ** (-CLASS_WEIGHT_POWER)
        weights[nonzero] /= weights[nonzero].mean()

    weights = np.clip(weights, WEIGHT_MIN, WEIGHT_MAX)
    return counts.astype(np.int64), weights.astype(np.float32)


if __name__ == "__main__":
    trainer.class_weights = mild_class_weights
    trainer.main()
