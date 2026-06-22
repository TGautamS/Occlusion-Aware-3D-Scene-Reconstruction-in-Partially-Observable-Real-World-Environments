#!/usr/bin/env python3
"""
Create final OCC3D visual panels and contact sheets.

Input per scene:
    outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply
    outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels.npy
    outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.png
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.png
    outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_mesh_ablation.json
    outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_projection_metrics.json
    outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_eval.json

Output:
    results/occ3d_visuals/per_scene/<scene_id>_panel.png
    results/occ3d_visuals/contact_sheet.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont


LABEL_COLORS = np.array(
    [
        [128, 76, 25],     # floor
        [179, 179, 179],   # wall
        [230, 230, 255],   # ceiling
        [51, 153, 230],    # platform
        [230, 102, 51],    # object
        [77, 77, 77],      # unknown
    ],
    dtype=np.uint8,
)

CLASS_NAMES = ["floor", "wall", "ceiling", "platform", "object", "unknown"]


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)

    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def safe_get(obj: dict[str, Any] | None, keys: list[str], default=None):
    cur: Any = obj

    if cur is None:
        return default

    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]

    return cur


def safe_float(value) -> float | None:
    try:
        value = float(value)
    except Exception:
        return None

    if math.isnan(value) or math.isinf(value):
        return None

    return value


def fmt(value, digits: int = 4, suffix: str = "") -> str:
    value = safe_float(value)

    if value is None:
        return "--"

    return f"{value:.{digits}f}{suffix}"


def fmt_cm(value_m) -> str:
    value = safe_float(value_m)

    if value is None:
        return "--"

    return f"{value * 100.0:.2f} cm"


def title_image(img: Image.Image, title: str, height: int = 36) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + height), "white")
    out.paste(img, (0, height))

    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, height], fill=(245, 245, 245))
    draw.text((10, 11), title, fill=(0, 0, 0), font=font)

    return out


def blank_tile(title: str, size: int = 512, message: str = "missing") -> Image.Image:
    img = Image.new("RGB", (size, size), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((20, size // 2 - 10), message, fill=(80, 80, 80), font=font)
    return title_image(img, title)


def load_cloud_points(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 3), dtype=np.float32)

    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points).astype(np.float32)


def square_xy_bounds(points: np.ndarray, pad_ratio: float = 0.05):
    xy = points[:, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)

    center = (lo + hi) / 2.0
    extent = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1e-6)
    extent *= 1.0 + 2.0 * pad_ratio

    half = extent / 2.0
    return center - half, center + half


def rasterize_points(
    points: np.ndarray,
    labels: np.ndarray | None = None,
    size: int = 512,
) -> Image.Image:
    img = np.full((size, size, 3), 255, dtype=np.uint8)

    if len(points) == 0:
        return Image.fromarray(img)

    lo, hi = square_xy_bounds(points)
    denom = np.maximum(hi - lo, 1e-6)

    xy = points[:, :2]
    uv = (xy - lo[None, :]) / denom[None, :]
    px = np.clip((uv[:, 0] * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip(((1.0 - uv[:, 1]) * (size - 1)).astype(np.int32), 0, size - 1)

    if labels is None:
        z = points[:, 2]
        z_norm = (z - np.percentile(z, 1)) / max(np.percentile(z, 99) - np.percentile(z, 1), 1e-6)
        z_norm = np.clip(z_norm, 0, 1)
        colors = (50 + 180 * z_norm[:, None]).repeat(3, axis=1).astype(np.uint8)
    else:
        labels = np.asarray(labels).astype(np.int64)
        labels = np.where((labels >= 0) & (labels < len(LABEL_COLORS)), labels, 5)
        colors = LABEL_COLORS[labels]

    img[py, px] = colors

    return Image.fromarray(img)


def load_and_resize_image(path: Path, size: int = 512, title: str = "") -> Image.Image:
    if not path.exists():
        return blank_tile(title, size=size)

    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size), "white")
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))

    return title_image(canvas, title)


def make_metrics_tile(scene_id: str, root: Path, size: int = 512) -> Image.Image:
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    ablation = load_json(root / scene_id / "eval" / "semantic_mesh_ablation.json")
    semantic = load_json(root / scene_id / "eval" / "semantic_projection_metrics.json")
    nav = load_json(root / scene_id / "navigation" / "navigation_eval.json")

    lines = [
        f"Scene: {scene_id}",
        "",
        "Mesh F1",
        f"  single poisson        : {fmt(safe_get(ablation, ['metrics', 'single_poisson', 'trimmed', 'f1']))}",
        f"  single poisson trimmed: {fmt(safe_get(ablation, ['metrics', 'single_poisson_trimmed', 'trimmed', 'f1']))}",
        f"  semantic mesh         : {fmt(safe_get(ablation, ['metrics', 'semantic_mesh', 'trimmed', 'f1']))}",
        f"  semantic mesh trimmed : {fmt(safe_get(ablation, ['metrics', 'semantic_mesh_trimmed', 'trimmed', 'f1']))}",
        "",
        "Geometry error",
        f"  acc semantic trimmed  : {fmt_cm(safe_get(ablation, ['metrics', 'semantic_mesh_trimmed', 'trimmed', 'acc']))}",
        f"  comp semantic trimmed : {fmt_cm(safe_get(ablation, ['metrics', 'semantic_mesh_trimmed', 'trimmed', 'comp']))}",
        "",
        "Semantic projection",
        f"  overall accuracy      : {fmt(safe_get(semantic, ['metrics', 'overall_accuracy']))}",
        f"  mean IoU              : {fmt(safe_get(semantic, ['metrics', 'mean_iou']))}",
        "",
        "Navigation",
        f"  occluded reduction    : {fmt(safe_get(nav, ['comparison', 'occluded_cell_reduction']), 2)} cells",
        f"  extra path length     : {fmt(safe_get(nav, ['comparison', 'extra_path_length_m']), 3)} m",
    ]

    y = 18
    for line in lines:
        draw.text((18, y), line, fill=(0, 0, 0), font=font)
        y += 20

    return title_image(img, "Metrics")


def make_scene_panel(scene_id: str, output_root: Path, out_dir: Path, size: int = 512) -> Path:
    scene_dir = output_root / scene_id

    cloud_path = scene_dir / "geometry" / "baseline_sparse_only.ply"
    labels_path = scene_dir / "semantics" / "point_labels.npy"
    occupancy_png = scene_dir / "occupancy" / "grid_2p5d.png"
    nav_png = scene_dir / "navigation" / "navigation_paths.png"

    points = load_cloud_points(cloud_path)

    geom_tile = title_image(rasterize_points(points, labels=None, size=size), "Geometry top-down")

    if labels_path.exists() and len(points) > 0:
        labels = np.load(labels_path)
        if len(labels) == len(points):
            sem_img = rasterize_points(points, labels=labels, size=size)
            sem_tile = title_image(sem_img, "3D semantic labels")
        else:
            sem_tile = blank_tile("3D semantic labels", size=size, message="label/point mismatch")
    else:
        sem_tile = blank_tile("3D semantic labels", size=size)

    occ_tile = load_and_resize_image(occupancy_png, size=size, title="2.5D occupancy")
    nav_tile = load_and_resize_image(nav_png, size=size, title="Navigation paths")
    metrics_tile = make_metrics_tile(scene_id, output_root, size=size)

    tiles = [geom_tile, sem_tile, occ_tile, nav_tile, metrics_tile]

    gap = 12
    width = sum(t.width for t in tiles) + gap * (len(tiles) - 1)
    height = max(t.height for t in tiles)

    panel = Image.new("RGB", (width, height), "white")
    x = 0
    for tile in tiles:
        panel.paste(tile, (x, 0))
        x += tile.width + gap

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scene_id}_panel.png"
    panel.save(out_path)

    return out_path


def make_contact_sheet(panel_paths: list[Path], out_path: Path, columns: int = 2, thumb_width: int = 1200) -> None:
    if not panel_paths:
        return

    thumbs = []

    for path in panel_paths:
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / img.width
        thumb_height = int(img.height * ratio)
        img = img.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        thumbs.append(img)

    gap = 20
    rows = math.ceil(len(thumbs) / columns)

    sheet_width = columns * thumb_width + (columns - 1) * gap
    sheet_height = rows * thumbs[0].height + (rows - 1) * gap

    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")

    for idx, img in enumerate(thumbs):
        r = idx // columns
        c = idx % columns
        x = c * (thumb_width + gap)
        y = r * (img.height + gap)
        sheet.paste(img, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create OCC3D final visual panels.")

    parser.add_argument(
        "--scene-list",
        type=Path,
        default=Path("splits/scenes_all_50.txt"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/geometry_sparse_stride10"),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results/occ3d_visuals"),
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Optional limit for quick testing.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Tile size in pixels.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    scenes = read_scene_list(args.scene_list)

    if args.max_scenes is not None:
        scenes = scenes[: args.max_scenes]

    per_scene_dir = args.results_root / "per_scene"
    panel_paths = []

    print("============================================================")
    print("OCC3D final visualization generation")
    print("============================================================")
    print(f"Scenes      : {len(scenes)}")
    print(f"Output root : {args.output_root}")
    print(f"Results root: {args.results_root}")

    for scene_id in scenes:
        print(f"[visual] {scene_id}")
        try:
            path = make_scene_panel(
                scene_id=scene_id,
                output_root=args.output_root,
                out_dir=per_scene_dir,
                size=args.size,
            )
            panel_paths.append(path)
            print(f"  saved -> {path}")
        except Exception as exc:
            print(f"  failed: {exc}")

    contact_path = args.results_root / "contact_sheet.png"
    make_contact_sheet(panel_paths, contact_path)

    print("============================================================")
    print("Visualization generation complete")
    print("============================================================")
    print(f"Per-scene panels: {per_scene_dir}")
    print(f"Contact sheet   : {contact_path}")


if __name__ == "__main__":
    main()
