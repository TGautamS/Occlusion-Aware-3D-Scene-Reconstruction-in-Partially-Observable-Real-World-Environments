#!/usr/bin/env python3
"""Post-process Pointcept/PTv3 ScanNet20 predictions for OCC3D.

This script is aligned with the cleaned OCC3D geometry + SegFormer setup and is
kept as an optional comparison path. It reads Pointcept predictions and the
sidecar files produced by ``pointcept_integration/export_ptv3_inputs.py``, maps
ScanNet20 predictions to OCC3D coarse labels through ``semantics/class_mapping.py``
via the compatibility wrapper, and writes PTv3-specific outputs without touching
SegFormer or main navigation outputs.

Default roots:
    pointcept input : outputs/pointcept_ptv3_occ3d50/test
    pointcept run   : outputs/pointcept_ptv3_run_occ3d50_pretrained
    geometry root   : outputs/geometry_sparse_stride10
    result summary  : results/pointcept_ptv3_occ3d50/pretrained_test_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from eval.semantic_metrics import eval_semantic_vs_gt
from pointcept_integration.class_mapping import (
    SCANNET20_NAMES,
    class_histogram,
    scannet20_to_coarse,
)
from semantics.geometric_refine import refine_semantic_labels
from semantics.semantic3d_features import colorize_project_labels


SCANNET20_PALETTE = np.array(
    [
        [174, 199, 232], [152, 223, 138], [31, 119, 180], [255, 187, 120],
        [188, 189, 34], [140, 86, 75], [255, 152, 150], [214, 39, 40],
        [197, 176, 213], [148, 103, 189], [196, 156, 148], [23, 190, 207],
        [247, 182, 210], [219, 219, 141], [255, 127, 14], [158, 218, 229],
        [44, 160, 44], [112, 128, 144], [227, 119, 194], [82, 84, 163],
    ],
    dtype=np.uint8,
)


MESH_FILES = {
    "baseline_sparse_only": ("geometry", "baseline_sparse_only.ply"),
    "single_poisson_trimmed": ("mesh", "single_poisson_mesh_trimmed.ply"),
    "single_poisson": ("mesh", "single_poisson_mesh.ply"),
    "semantic_mesh_trimmed": ("mesh", "semantic_mesh_trimmed.ply"),
    "semantic_mesh": ("mesh", "semantic_mesh.ply"),
}


def read_split(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def mesh_path(output_root: Path, scene: str, source: str) -> Path:
    subdir, filename = MESH_FILES[source]
    path = output_root / scene / subdir / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing mesh for {scene}: {path}")
    return path


def report20(pred: np.ndarray, target: np.ndarray) -> dict:
    valid = (target >= 0) & (target < 20) & (pred >= 0) & (pred < 20)
    cm = np.bincount(target[valid] * 20 + pred[valid], minlength=400).reshape(20, 20)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    return {
        "overall_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mean_iou": float(np.nanmean(iou)),
        "per_class_iou": {
            SCANNET20_NAMES[i]: None if np.isnan(iou[i]) else float(iou[i])
            for i in range(20)
        },
        "valid_vertices": int(valid.sum()),
        "confusion": cm.tolist(),
    }


def save_colored(mesh: o3d.geometry.TriangleMesh, colors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    o3d.io.write_triangle_mesh(str(path), mesh)


def process_scene(scene: str, args):
    pred_path = args.pointcept_run_root / "result" / f"{scene}_pred.npy"
    input_dir = args.pointcept_input_root / args.pointcept_split / scene
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    pred20 = np.load(pred_path).reshape(-1).astype(np.int32)
    coord = np.load(input_dir / "coord.npy").astype(np.float32)
    target20 = np.load(input_dir / "segment20.npy").reshape(-1).astype(np.int32)
    if len(pred20) != len(coord):
        raise ValueError(f"{scene}: prediction length {len(pred20)} != vertices {len(coord)}")

    source_mesh_path = mesh_path(args.project_output_root, scene, args.mesh_source)
    mesh = o3d.io.read_triangle_mesh(str(source_mesh_path))
    if len(mesh.vertices) != len(coord):
        raise ValueError(f"{scene}: source mesh order/length differs from exported coord")

    coarse_raw = scannet20_to_coarse(pred20)
    np.random.seed(args.seed)
    try:
        o3d.utility.random.seed(args.seed)
    except AttributeError:
        pass

    if args.no_refine:
        coarse_refined = coarse_raw.copy()
        refine_stats = {"enabled": False}
    else:
        coarse_refined, refine_stats = refine_semantic_labels(coord, coarse_raw, verbose=True)

    metrics20 = report20(pred20, target20)
    gt_path = config.SCANNET_ROOT / scene / f"{scene}_vh_clean_2.labels.ply"
    coarse_raw_metrics = eval_semantic_vs_gt(coord, coarse_raw, gt_path)
    coarse_ref_metrics = eval_semantic_vs_gt(coord, coarse_refined, gt_path)

    mesh_dir = args.project_output_root / scene / "mesh"
    sem_dir = args.project_output_root / scene / "semantics"
    eval_dir = args.project_output_root / scene / "eval"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    sem_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    save_colored(mesh, SCANNET20_PALETTE[np.clip(pred20, 0, 19)], mesh_dir / "ptv3_scannet20_mesh.ply")
    save_colored(mesh, colorize_project_labels(coarse_raw), mesh_dir / "ptv3_occ3d6_raw_mesh.ply")
    save_colored(mesh, colorize_project_labels(coarse_refined), mesh_dir / "ptv3_occ3d6_refined_mesh.ply")
    np.save(sem_dir / "point_labels_ptv3_scannet20.npy", pred20)
    np.save(sem_dir / "point_labels_ptv3_occ3d6_raw.npy", coarse_raw)
    np.save(sem_dir / "point_labels_ptv3_occ3d6_refined.npy", coarse_refined)

    result = {
        "scene": scene,
        "mesh_source": args.mesh_source,
        "source_mesh": str(source_mesh_path),
        "scannet20": metrics20,
        "coarse_raw": coarse_raw_metrics,
        "coarse_refined": coarse_ref_metrics,
        "refinement": refine_stats,
        "predicted_scannet20_histogram": class_histogram(pred20),
        "outputs": {
            "scannet20_mesh": str(mesh_dir / "ptv3_scannet20_mesh.ply"),
            "coarse_raw_mesh": str(mesh_dir / "ptv3_occ3d6_raw_mesh.ply"),
            "coarse_refined_mesh": str(mesh_dir / "ptv3_occ3d6_refined_mesh.ply"),
        },
    }
    write_json(eval_dir / "ptv3_pretrained_metrics.json", result)
    print(
        f"{scene}: 20-class mIoU={metrics20['mean_iou']:.4f} | "
        f"coarse raw={coarse_raw_metrics['mean_iou']:.4f} | "
        f"coarse refined={coarse_ref_metrics['mean_iou']:.4f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-process optional Pointcept/PTv3 predictions.")
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--project-output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--split", type=Path, default=Path("splits/test_8.txt"))
    parser.add_argument("--pointcept-input-root", type=Path, default=Path("outputs/pointcept_ptv3_occ3d50"))
    parser.add_argument("--pointcept-run-root", type=Path, default=Path("outputs/pointcept_ptv3_run_occ3d50_pretrained"))
    parser.add_argument("--pointcept-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--mesh-source", choices=sorted(MESH_FILES), default="single_poisson_trimmed")
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-json", type=Path, default=Path("results/pointcept_ptv3_occ3d50/pretrained_test_summary.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.project_output_root.resolve()
    args.project_output_root = args.project_output_root.resolve()
    args.pointcept_input_root = args.pointcept_input_root.resolve()
    args.pointcept_run_root = args.pointcept_run_root.resolve()

    results = {}
    for scene in read_split(args.split):
        try:
            results[scene] = process_scene(scene, args)
        except Exception as exc:
            print(f"ERROR {scene}: {exc}")
            results[scene] = {"error": str(exc)}

    write_json(args.summary_json, results)

    valid = [r for r in results.values() if "error" not in r]
    if valid:
        print("\nPTv3 pretrained semantic table")
        print(f"  {'scene':<15} {'20_mIoU':>9} {'raw_oAcc':>9} {'raw_mIoU':>9} {'ref_oAcc':>9} {'ref_mIoU':>9}")
        for scene, result in results.items():
            if "error" in result:
                continue
            print(
                f"  {scene:<15} {result['scannet20']['mean_iou']:>9.4f} "
                f"{result['coarse_raw']['overall_accuracy']:>9.4f} "
                f"{result['coarse_raw']['mean_iou']:>9.4f} "
                f"{result['coarse_refined']['overall_accuracy']:>9.4f} "
                f"{result['coarse_refined']['mean_iou']:>9.4f}"
            )
        for key, title in [("coarse_raw", "MEAN RAW"), ("coarse_refined", "MEAN REFINED")]:
            print(
                f"{title}: oAcc={np.mean([r[key]['overall_accuracy'] for r in valid]):.4f} "
                f"mIoU={np.mean([r[key]['mean_iou'] for r in valid]):.4f}"
            )
        print(f"MEAN SCANNET20 mIoU={np.mean([r['scannet20']['mean_iou'] for r in valid]):.4f}")

    print(f"Summary -> {args.summary_json}")


if __name__ == "__main__":
    main()
