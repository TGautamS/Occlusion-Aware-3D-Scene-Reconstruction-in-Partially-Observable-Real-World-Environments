#!/usr/bin/env python3
"""
Prepare 5-class ScanNet 2D masks for SegFormer fine-tuning.

This script converts ScanNet 2D NYU40 label images into the OCC3D 5-class
training label space:

    0 floor
    1 wall
    2 ceiling
    3 platform
    4 object
    255 ignore

Input per scene:
    scannet/scans/<scene_id>/color/*.jpg
    scannet/scans/<scene_id>/label-filt/*.png   preferred
    scannet/scans/<scene_id>/label/*.png        fallback

Output per scene:
    scannet/scans/<scene_id>/label-scannet6/*.png

Although the folder is historically named label-scannet6, the fine-tuning
mask itself uses 5 known classes plus ignore=255. Unknown/unmapped pixels are
ignored during loss computation instead of being trained as a visual class.

Default usage:
    python training/prepare_scannet6_masks.py

Default split files:
    splits/train_34.txt
    splits/val_8.txt

To prepare only one split:
    python training/prepare_scannet6_masks.py --splits splits/train_34.txt

To include test labels for analysis only:
    python training/prepare_scannet6_masks.py --splits splits/test_8.txt

Do not use test labels for training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantics.class_mapping import (
    CLASS_NAMES_5,
    IGNORE_INDEX_2D,
    NUM_CLASSES_5,
    map_scannet_2d_label_to_train_mask,
)


def read_split(path: Path) -> list[str]:
    """Read one scene-id-per-line split file."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def label_dir_for_scene(scene_dir: Path) -> Optional[Path]:
    """
    Find ScanNet 2D label directory for a scene.

    ScanNet extraction/downloads may produce slightly different folder names.
    Preference order keeps filtered labels first.
    """
    candidate_names = [
        "label-filt",
        "label_filt",
        "label",
        "2d-label-filt",
        "2d-label",
    ]

    for name in candidate_names:
        path = scene_dir / name
        if path.exists() and any(path.glob("*.png")):
            return path

    return None


def find_label_path(label_dir: Path, image_stem: str) -> Optional[Path]:
    """
    Find label PNG corresponding to a color image stem.

    Supports both:
        0.png
        000000.png
    """
    candidates = [label_dir / f"{image_stem}.png"]

    try:
        candidates.append(label_dir / f"{int(image_stem):06d}.png")
    except ValueError:
        pass

    for path in candidates:
        if path.exists():
            return path

    return None


def sorted_frame_paths(color_dir: Path) -> list[Path]:
    """Sort frame paths numerically when possible."""
    def key(path: Path):
        try:
            return int(path.stem)
        except ValueError:
            return path.stem

    return sorted(color_dir.glob("*.jpg"), key=key)


def valid_pixel_hist(mask: np.ndarray) -> np.ndarray:
    """Histogram of valid 5-class pixels, ignoring 255."""
    valid = mask != IGNORE_INDEX_2D

    if not np.any(valid):
        return np.zeros(NUM_CLASSES_5, dtype=np.int64)

    return np.bincount(
        mask[valid].astype(np.int64),
        minlength=NUM_CLASSES_5,
    )


def prepare_scene(
    scannet_root: Path,
    scene_id: str,
    overwrite: bool = False,
    frame_stride: int = 1,
) -> dict:
    """
    Prepare 5-class training masks for one scene.

    Returns a summary dictionary.
    """
    scene_dir = scannet_root / scene_id
    color_dir = scene_dir / "color"
    label_dir = label_dir_for_scene(scene_dir)
    out_dir = scene_dir / "label-scannet6"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "scene": scene_id,
        "scene_dir": str(scene_dir),
        "ok": False,
        "n_color": 0,
        "n_label_found": 0,
        "n_written": 0,
        "n_skipped_existing": 0,
        "class_pixels": {name: 0 for name in CLASS_NAMES_5},
        "ignore_pixels": 0,
        "errors": [],
    }

    if not scene_dir.exists():
        stats["errors"].append(f"missing scene dir: {scene_dir}")
        return stats

    if not color_dir.exists():
        stats["errors"].append(f"missing color dir: {color_dir}")
        return stats

    if label_dir is None:
        stats["errors"].append(f"missing 2D label dir in: {scene_dir}")
        return stats

    frame_stride = max(1, int(frame_stride))
    color_paths = sorted_frame_paths(color_dir)[::frame_stride]
    stats["n_color"] = len(color_paths)

    class_hist = np.zeros(NUM_CLASSES_5, dtype=np.int64)
    ignore_pixels = 0

    for image_path in tqdm(color_paths, desc=f"prepare {scene_id}", leave=False):
        label_path = find_label_path(label_dir, image_path.stem)

        if label_path is None:
            continue

        stats["n_label_found"] += 1
        out_path = out_dir / f"{image_path.stem}.png"

        if out_path.exists() and not overwrite:
            stats["n_skipped_existing"] += 1
            mask = np.array(Image.open(out_path), dtype=np.uint8)
        else:
            label_img = np.array(Image.open(label_path))
            mask = map_scannet_2d_label_to_train_mask(
                label_img,
                ignore_index=IGNORE_INDEX_2D,
            )
            Image.fromarray(mask).save(out_path)
            stats["n_written"] += 1

        hist = valid_pixel_hist(mask)
        class_hist += hist
        ignore_pixels += int((mask == IGNORE_INDEX_2D).sum())

    for class_id, name in enumerate(CLASS_NAMES_5):
        stats["class_pixels"][name] = int(class_hist[class_id])

    stats["ignore_pixels"] = int(ignore_pixels)
    stats["ok"] = stats["n_label_found"] > 0

    if not stats["ok"]:
        stats["errors"].append("no matching label PNGs found for color frames")

    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare OCC3D 5-class ScanNet masks for SegFormer fine-tuning."
    )

    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=Path("scannet/scans"),
        help="Root directory containing ScanNet scene folders. Default: scannet/scans",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        nargs="+",
        default=[Path("splits/train_34.txt"), Path("splits/val_8.txt")],
        help=(
            "One or more split files. Default: train_34 and val_8. "
            "Do not use test_8 for training."
        ),
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Prepare masks only for every Nth color frame. Use 1 for all frames.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing label-scannet6 masks.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("logs/prepare_scannet6_masks_summary.json"),
        help="Output summary JSON path.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    all_scenes: list[str] = []

    for split_path in args.splits:
        scenes = read_split(split_path)
        all_scenes.extend(scenes)

    # Preserve order but remove duplicates.
    scenes = list(dict.fromkeys(all_scenes))

    print("============================================================")
    print("Prepare ScanNet 5-class masks for SegFormer fine-tuning")
    print("============================================================")
    print(f"ScanNet root       : {args.scannet_root}")
    print(f"Split files        : {[str(p) for p in args.splits]}")
    print(f"Number of scenes   : {len(scenes)}")
    print(f"Frame stride       : {args.frame_stride}")
    print(f"Overwrite existing : {args.overwrite}")
    print(f"Output summary     : {args.summary_json}")
    print("Classes            :", ", ".join(CLASS_NAMES_5))
    print(f"Ignore index       : {IGNORE_INDEX_2D}")

    summaries: list[dict] = []

    for scene_id in scenes:
        stats = prepare_scene(
            scannet_root=args.scannet_root,
            scene_id=scene_id,
            overwrite=args.overwrite,
            frame_stride=args.frame_stride,
        )

        summaries.append(stats)

        status = "OK" if stats["ok"] else "FAILED"
        print(
            f"{scene_id}: {status}  "
            f"color={stats['n_color']}  "
            f"labels={stats['n_label_found']}  "
            f"written={stats['n_written']}  "
            f"skipped={stats['n_skipped_existing']}"
        )

        if stats["errors"]:
            for error in stats["errors"]:
                print(f"  ERROR: {error}")

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summaries, indent=2))

    n_ok = sum(1 for item in summaries if item["ok"])
    n_failed = len(summaries) - n_ok

    print("============================================================")
    print("Mask preparation finished")
    print("============================================================")
    print(f"Scenes OK     : {n_ok}")
    print(f"Scenes failed : {n_failed}")
    print(f"Saved summary : {args.summary_json}")

    if n_failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
