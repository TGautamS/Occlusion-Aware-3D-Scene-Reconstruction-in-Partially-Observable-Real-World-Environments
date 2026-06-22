#!/usr/bin/env python3
"""Create diagnostic variants of exported Pointcept inputs.

The exporter writes both Pointcept .pth files and sidecar .npy folders. This
helper copies an existing export and applies lightweight feature variants without
rerunning RGB projection or nearest-label assignment. It is useful for diagnosing
pretrained PTv3 domain-shift failures on reconstructed meshes.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch


def read_split(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def normalize_normals(normal: np.ndarray) -> np.ndarray:
    normal = normal.astype(np.float32)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    return normal / np.maximum(length, 1e-8)


def transform_scene(scene: str, args: argparse.Namespace) -> dict:
    in_split = args.input_root / args.pointcept_split
    out_split = args.output_root / args.pointcept_split
    in_dir = in_split / scene
    out_dir = out_split / scene
    in_pth = in_split / f"{scene}.pth"
    out_pth = out_split / f"{scene}.pth"

    if not in_dir.exists():
        raise FileNotFoundError(f"Missing sidecar directory: {in_dir}")
    if not in_pth.exists():
        raise FileNotFoundError(f"Missing Pointcept .pth file: {in_pth}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_split.mkdir(parents=True, exist_ok=True)

    for src in in_dir.iterdir():
        if src.is_file():
            shutil.copy2(src, out_dir / src.name)

    data = torch.load(in_pth, map_location="cpu")

    coord = np.load(in_dir / "coord.npy")
    color = np.load(in_dir / "color.npy")
    normal = np.load(in_dir / "normal.npy")
    segment = np.load(in_dir / "segment20.npy")
    instance = np.load(in_dir / "instance.npy")

    changes: list[str] = []

    if args.flip_normals:
        normal = -normal.astype(np.float32)
        changes.append("flip_normals")

    if args.unit_normals:
        normal = normalize_normals(normal)
        changes.append("unit_normals")

    if args.gray_color:
        color = np.full_like(color, 127, dtype=np.uint8)
        changes.append("gray_color")

    if args.zero_color:
        color = np.zeros_like(color, dtype=np.uint8)
        changes.append("zero_color")

    np.save(out_dir / "coord.npy", coord.astype(np.float32))
    np.save(out_dir / "color.npy", color.astype(np.uint8))
    np.save(out_dir / "normal.npy", normal.astype(np.float32))
    np.save(out_dir / "segment20.npy", segment.astype(np.int32))
    np.save(out_dir / "instance.npy", instance.astype(np.int32))

    data["coord"] = coord.astype(np.float32)
    data["color"] = color.astype(np.float32)
    data["normal"] = normal.astype(np.float32)
    data["semantic_gt20"] = segment.astype(np.int32)
    data["instance_gt"] = instance.astype(np.int32)
    data["scene_id"] = scene
    torch.save(data, out_pth)

    meta_path = out_dir / "export_meta.json"
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    meta["variant_source_root"] = str(args.input_root)
    meta["variant_changes"] = changes or ["copy_only"]
    meta["pointcept_pth"] = str(out_pth)
    meta_path.write_text(json.dumps(meta, indent=2))

    return {
        "scene": scene,
        "input_pth": str(in_pth),
        "output_pth": str(out_pth),
        "changes": changes or ["copy_only"],
        "normal_mean": normal.mean(axis=0).tolist(),
        "normal_min": normal.min(axis=0).tolist(),
        "normal_max": normal.max(axis=0).tolist(),
        "color_mean": color.mean(axis=0).tolist(),
        "color_min": color.min(axis=0).tolist(),
        "color_max": color.max(axis=0).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--pointcept-split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--flip-normals", action="store_true")
    parser.add_argument("--unit-normals", action="store_true")
    parser.add_argument("--gray-color", action="store_true")
    parser.add_argument("--zero-color", action="store_true")
    args = parser.parse_args()

    if args.gray_color and args.zero_color:
        raise ValueError("Choose only one of --gray-color or --zero-color")

    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    scenes = read_split(args.split)

    print("Create PTv3 input variant")
    print(f"Input root:      {args.input_root}")
    print(f"Output root:     {args.output_root}")
    print(f"Pointcept split: {args.pointcept_split}")
    print(f"Scenes:          {len(scenes)}")

    summary = {}
    for scene in scenes:
        print(f"\n[variant] {scene}")
        summary[scene] = transform_scene(scene, args)
        print(f"  changes: {', '.join(summary[scene]['changes'])}")
        print(f"  output:  {summary[scene]['output_pth']}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "variant_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary -> {summary_path}")


if __name__ == "__main__":
    main()
