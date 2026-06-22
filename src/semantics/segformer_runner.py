#!/usr/bin/env python3
"""
SegFormer inference for OCC3D.

Supports two modes:

1. ADE20K pretrained SegFormer models, for example:
       nvidia/segformer-b4-finetuned-ade-512-512

   Output:
       ADE20K numeric class ids -> OCC3D-6 project classes

2. Project fine-tuned SegFormer checkpoints with 5 or 6 output labels.

   Output:
       Direct OCC3D ids:
           0 floor
           1 wall
           2 ceiling
           3 platform
           4 object
           optional 5 unknown

The central semantic mapping source is:

    semantics/class_mapping.py

config.py is still used for:
    - SEGFORMER_MODEL
    - SEGFORMER_CONF_THRESH
    - scene_out()
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# Allow direct execution from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from semantics.class_mapping import (
    NUM_CLASSES_5,
    NUM_CLASSES_6,
    UNKNOWN_ID,
    map_ade_array_to_occ3d6,
)


_MODEL = None
_PROC = None
_DEVICE = None
_DIRECT_PROJECT_LABELS = None
_NUM_MODEL_LABELS = None


def _get_model():
    """
    Load SegFormer model and processor once.

    Returns:
        model, processor, device, direct_project_labels, num_model_labels
    """
    global _MODEL, _PROC, _DEVICE, _DIRECT_PROJECT_LABELS, _NUM_MODEL_LABELS

    if _MODEL is None:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        _PROC = SegformerImageProcessor.from_pretrained(
            config.SEGFORMER_MODEL,
            do_reduce_labels=False,
        )

        _MODEL = SegformerForSemanticSegmentation.from_pretrained(
            config.SEGFORMER_MODEL
        ).to(_DEVICE).eval()

        _NUM_MODEL_LABELS = int(getattr(_MODEL.config, "num_labels", 0) or 0)

        # Fine-tuned project checkpoints output OCC3D labels directly.
        # ADE20K checkpoints usually have 150 labels and must be mapped.
        _DIRECT_PROJECT_LABELS = _NUM_MODEL_LABELS in {NUM_CLASSES_5, NUM_CLASSES_6}

        mode = (
            "direct OCC3D project labels"
            if _DIRECT_PROJECT_LABELS
            else "ADE20K numeric ids -> OCC3D-6 mapping"
        )

        print(
            f"[segformer] loaded {config.SEGFORMER_MODEL} on {_DEVICE} "
            f"({mode}, num_labels={_NUM_MODEL_LABELS})"
        )

    return _MODEL, _PROC, _DEVICE, _DIRECT_PROJECT_LABELS, _NUM_MODEL_LABELS


def ade_to_coarse(ade_mask: np.ndarray) -> np.ndarray:
    """
    Backward-compatible wrapper.

    Maps ADE20K numeric prediction ids to OCC3D-6 labels using the central
    mapping in semantics/class_mapping.py.

    Args:
        ade_mask:
            HxW ADE20K numeric class-id mask.

    Returns:
        HxW uint8 OCC3D-6 mask.
    """
    return map_ade_array_to_occ3d6(ade_mask).astype(np.uint8)


def _apply_confidence_unknown(logits: torch.Tensor, pred: np.ndarray) -> np.ndarray:
    """
    Optionally map low-confidence pixels to unknown.

    Controlled by:
        config.SEGFORMER_CONF_THRESH

    Default threshold 0 disables this behavior.
    """
    threshold = float(getattr(config, "SEGFORMER_CONF_THRESH", 0.0))

    if threshold <= 0:
        return pred.astype(np.uint8)

    probs = torch.softmax(logits, dim=1)
    confidence = probs.max(dim=1).values.squeeze(0).detach().cpu().numpy()

    pred = pred.copy()
    pred[confidence < threshold] = UNKNOWN_ID

    return pred.astype(np.uint8)


def _direct_project_prediction(pred: np.ndarray, num_model_labels: int) -> np.ndarray:
    """
    Convert direct fine-tuned SegFormer output to OCC3D-6-compatible labels.

    If the checkpoint has 5 labels, outputs are 0..4.
    If the checkpoint has 6 labels, outputs are 0..5.
    """
    pred = np.asarray(pred)

    if num_model_labels == NUM_CLASSES_5:
        return np.clip(pred, 0, NUM_CLASSES_5 - 1).astype(np.uint8)

    if num_model_labels == NUM_CLASSES_6:
        return np.clip(pred, 0, NUM_CLASSES_6 - 1).astype(np.uint8)

    raise ValueError(
        f"Direct project-label mode expected 5 or 6 labels, got {num_model_labels}"
    )


def segment_image(rgb: np.ndarray) -> np.ndarray:
    """
    Run SegFormer on a single RGB image.

    Args:
        rgb:
            HxWx3 uint8 RGB image.

    Returns:
        HxW uint8 OCC3D-6 semantic mask:
            0 floor
            1 wall
            2 ceiling
            3 platform
            4 object
            5 unknown
    """
    model, processor, device, direct_project_labels, num_model_labels = _get_model()

    rgb = np.asarray(rgb)

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {rgb.shape}")

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    height, width = rgb.shape[:2]

    inputs = processor(images=rgb, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    # Upsample logits to original image resolution.
    upsampled = torch.nn.functional.interpolate(
        logits,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )

    pred = upsampled.argmax(dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)

    if direct_project_labels:
        project_pred = _direct_project_prediction(
            pred=pred,
            num_model_labels=num_model_labels,
        )
        return _apply_confidence_unknown(upsampled, project_pred)

    # ADE20K checkpoint path: convert ADE ids to OCC3D-6 ids.
    coarse = ade_to_coarse(pred)
    return _apply_confidence_unknown(upsampled, coarse)


def segment_batch(rgb_list: list[np.ndarray], batch_size: int = 8) -> list[np.ndarray]:
    """
    Run SegFormer on a list of RGB images.

    This keeps the previous public API but internally calls segment_image().
    """
    outputs: list[np.ndarray] = []

    for start in range(0, len(rgb_list), batch_size):
        batch = rgb_list[start : start + batch_size]
        outputs.extend([segment_image(image) for image in batch])

    return outputs


def save_mask(mask: np.ndarray, scene_id: str, idx: int) -> Path:
    """
    Save a predicted OCC3D semantic mask to the scene output directory.

    Output:
        <OUTPUT_ROOT>/<scene_id>/semantics/<idx:06d>.png
    """
    out_path = config.scene_out(scene_id, "semantics") / f"{idx:06d}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_path), np.asarray(mask, dtype=np.uint8))

    return out_path


if __name__ == "__main__":
    fake = (np.random.rand(120, 160, 3) * 255).astype(np.uint8)
    print("[segformer] testing on synthetic image...")
    output = segment_image(fake)
    print(f"  output shape: {output.shape}")
    print(f"  unique classes: {np.unique(output)}")
