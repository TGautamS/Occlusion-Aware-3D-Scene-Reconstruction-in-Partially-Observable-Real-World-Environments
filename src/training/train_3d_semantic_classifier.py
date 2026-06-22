#!/usr/bin/env python3
"""Train a supervised 3D semantic classifier from ScanNet 3D labels.

This is the next-stage semantic module after diagnostics showed that 2D->3D
projection is unreliable, while 3D oracle labels can achieve high semantic scores.

Default training source is the ScanNet GT mesh labels. The classifier learns
coarse project classes from geometry features and can later be applied to the
project's reconstructed/baseline/final meshes.

Example:
    python training/train_3d_semantic_classifier.py \
      --scannet-root /home/lodestargpu/Gautam/occ3d/scannet/scans \
      --train-split splits/train_20.txt \
      --val-split splits/val_5.txt \
      --output-dir checkpoints/semantic3d_extra_trees \
      --max-samples-per-class-scene 8000 \
      --n-estimators 300
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import open3d as o3d
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from semantics.semantic3d_features import (
    FEATURE_NAMES,
    TRAIN_CLASS_IDS,
    TRAIN_CLASS_NAMES,
    class_balanced_sample,
    ensure_vertex_normals,
    extract_features,
    load_gt_mesh,
    load_gt_vertices_and_labels,
    nearest_gt_labels,
    scene_geometry_context,
)


def read_split(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def set_scannet_root(root: Path):
    config.SCANNET_ROOT = Path(root)


def load_gt_training_scene(scene_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = load_gt_mesh(scene_id)
    points = np.asarray(mesh.vertices).astype(np.float32)
    normals = ensure_vertex_normals(mesh)
    gt_verts, labels = load_gt_vertices_and_labels(scene_id)

    # GT mesh and labels.ply normally share vertices, but align defensively if not.
    if len(gt_verts) != len(points) or np.max(np.abs(gt_verts[: min(len(gt_verts), len(points))] - points[: min(len(gt_verts), len(points))])) > 1e-4:
        labels = nearest_gt_labels(scene_id, points, k=1)

    return points, normals, labels.astype(np.uint8)


def reconstructed_mesh_path(scene_id: str, source: str) -> Path | None:
    geom_dir = config.scene_out(scene_id, "geometry")
    mesh_dir = config.scene_out(scene_id, "mesh")
    mapping = {
        "baseline_mesh": mesh_dir / "baseline_sparse_only.ply",
        "single_poisson_trimmed": mesh_dir / "single_poisson_mesh_trimmed.ply",
        "single_poisson": mesh_dir / "single_poisson_mesh.ply",
        "semantic_mesh_trimmed": mesh_dir / "semantic_mesh_trimmed.ply",
        "semantic_mesh": mesh_dir / "semantic_mesh.ply",
        "baseline_cloud": geom_dir / "baseline_sparse_only.ply",
        "fused_cloud": geom_dir / "fused_cloud.ply",
    }
    p = mapping.get(source)
    return p if p is not None and p.exists() else None


def load_reconstructed_training_scene(scene_id: str, source: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    path = reconstructed_mesh_path(scene_id, source)
    if path is None:
        return None

    # Try mesh first; fallback to point cloud.
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh is not None and len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
        points = np.asarray(mesh.vertices).astype(np.float32)
        normals = ensure_vertex_normals(mesh)
    else:
        pcd = o3d.io.read_point_cloud(str(path))
        points = np.asarray(pcd.points).astype(np.float32)
        if len(points) == 0:
            return None
        if not pcd.has_normals():
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        normals = np.asarray(pcd.normals).astype(np.float32)

    labels = nearest_gt_labels(scene_id, points, k=1).astype(np.uint8)
    return points, normals, labels


def scene_to_samples(scene_id: str, args, rng: np.random.Generator):
    if args.train_source == "gt_mesh":
        points, normals, labels = load_gt_training_scene(scene_id)
        used_source = "gt_mesh"
    else:
        loaded = load_reconstructed_training_scene(scene_id, args.train_source)
        if loaded is None:
            if args.fallback_gt_mesh:
                print(f"  [train3d] {scene_id}: missing {args.train_source}; fallback to GT mesh")
                points, normals, labels = load_gt_training_scene(scene_id)
                used_source = "gt_mesh_fallback"
            else:
                print(f"  [train3d] {scene_id}: missing {args.train_source}; skipping")
                return None
        else:
            points, normals, labels = loaded
            used_source = args.train_source

    sample_idx = class_balanced_sample(labels, args.max_samples_per_class_scene, rng)
    if len(sample_idx) == 0:
        return None

    ctx = scene_geometry_context(points)
    X = extract_features(points[sample_idx], normals[sample_idx], context=ctx)
    y = labels[sample_idx].astype(np.uint8)

    counts = {config.CLASS_NAMES[int(c)]: int((y == c).sum()) for c in TRAIN_CLASS_IDS}
    return {
        "scene": scene_id,
        "source": used_source,
        "X": X,
        "y": y,
        "n_vertices": int(len(points)),
        "n_samples": int(len(y)),
        "class_counts": counts,
    }


def report_from_confusion(cm: np.ndarray) -> Dict:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0).astype(np.float64) - tp
    fn = cm.sum(1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    return {
        "overall_accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "mean_iou": float(np.nanmean(iou)),
        "per_class_iou": {TRAIN_CLASS_NAMES[i]: float(0.0 if np.isnan(iou[i]) else iou[i]) for i in range(len(TRAIN_CLASS_IDS))},
        "confusion": cm.tolist(),
    }


def evaluate_on_scenes(model, scenes: List[str], args, rng: np.random.Generator):
    cm_total = np.zeros((len(TRAIN_CLASS_IDS), len(TRAIN_CLASS_IDS)), dtype=np.int64)
    scene_reports = {}
    label_to_small = {int(c): i for i, c in enumerate(TRAIN_CLASS_IDS)}

    for scene_id in scenes:
        data = scene_to_samples(scene_id, args, rng)
        if data is None:
            continue
        X, y_project = data["X"], data["y"]
        valid = np.isin(y_project, TRAIN_CLASS_IDS)
        X = X[valid]
        y_project = y_project[valid]
        if len(y_project) == 0:
            continue

        pred = model.predict(X).astype(np.uint8)
        y_small = np.array([label_to_small[int(v)] for v in y_project], dtype=np.int64)
        p_small = np.array([label_to_small[int(v)] for v in pred], dtype=np.int64)
        cm = confusion_matrix(y_small, p_small, labels=list(range(len(TRAIN_CLASS_IDS))))
        cm_total += cm
        scene_reports[scene_id] = report_from_confusion(cm)
        print(f"  [val3d] {scene_id}: oAcc={scene_reports[scene_id]['overall_accuracy']:.4f} mIoU={scene_reports[scene_id]['mean_iou']:.4f}")

    return report_from_confusion(cm_total), scene_reports


def make_model(args):
    if args.model_type == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth if args.max_depth > 0 else None,
            min_samples_leaf=args.min_samples_leaf,
            max_features=args.max_features,
            class_weight="balanced_subsample",
            n_jobs=args.n_jobs,
            random_state=args.seed,
            verbose=1 if args.verbose_model else 0,
        )
    if args.model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth if args.max_depth > 0 else None,
            min_samples_leaf=args.min_samples_leaf,
            max_features=args.max_features,
            class_weight="balanced_subsample",
            n_jobs=args.n_jobs,
            random_state=args.seed,
            verbose=1 if args.verbose_model else 0,
        )
    if args.model_type == "hist_gbdt":
        return make_pipeline(
            StandardScaler(),
            HistGradientBoostingClassifier(
                max_iter=args.n_estimators,
                max_leaf_nodes=31,
                learning_rate=0.08,
                l2_regularization=0.01,
                random_state=args.seed,
            ),
        )
    raise ValueError(args.model_type)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/home/lodestargpu/Gautam/occ3d/scannet/scans"))
    parser.add_argument("--train-split", type=Path, default=Path("splits/train_20.txt"))
    parser.add_argument("--val-split", type=Path, default=Path("splits/val_5.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/semantic3d_extra_trees"))
    parser.add_argument("--train-source", choices=["gt_mesh", "baseline_mesh", "baseline_cloud", "fused_cloud", "single_poisson", "single_poisson_trimmed", "semantic_mesh", "semantic_mesh_trimmed"], default="gt_mesh")
    parser.add_argument("--fallback-gt-mesh", action="store_true", default=True)
    parser.add_argument("--model-type", choices=["extra_trees", "random_forest", "hist_gbdt"], default="extra_trees")
    parser.add_argument("--max-samples-per-class-scene", type=int, default=8000)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=32, help="Use <=0 for unlimited depth")
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--max-features", type=str, default="sqrt")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose-model", action="store_true")
    args = parser.parse_args()

    set_scannet_root(args.scannet_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_scenes = read_split(args.train_split)
    val_scenes = read_split(args.val_split) if args.val_split.exists() else []
    rng = np.random.default_rng(args.seed)

    print("Training 3D semantic classifier")
    print(f"ScanNet root: {config.SCANNET_ROOT}")
    print(f"Train scenes: {len(train_scenes)} from {args.train_split}")
    print(f"Val scenes:   {len(val_scenes)} from {args.val_split}")
    print(f"Output dir:   {args.output_dir}")
    print(f"Source:       {args.train_source}")
    print(f"Model:        {args.model_type}")

    t0 = time.time()
    X_parts, y_parts = [], []
    scene_summary = {}

    for scene_id in train_scenes:
        print(f"\n[train3d] loading {scene_id}...")
        data = scene_to_samples(scene_id, args, rng)
        if data is None:
            continue
        X_parts.append(data["X"])
        y_parts.append(data["y"])
        scene_summary[scene_id] = {
            "source": data["source"],
            "n_vertices": data["n_vertices"],
            "n_samples": data["n_samples"],
            "class_counts": data["class_counts"],
        }
        print(f"  samples={data['n_samples']:,}, vertices={data['n_vertices']:,}, counts={data['class_counts']}")

    if not X_parts:
        raise RuntimeError("No training samples collected")

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0).astype(np.uint8)
    valid = np.isin(y, TRAIN_CLASS_IDS)
    X, y = X[valid], y[valid]

    print(f"\nTraining matrix: X={X.shape}, y={y.shape}")
    print("Class counts:")
    for cls in TRAIN_CLASS_IDS:
        print(f"  {config.CLASS_NAMES[int(cls)]:>10}: {int((y == cls).sum()):,}")

    model = make_model(args)
    print("\nFitting model...")
    model.fit(X, y)

    model_path = args.output_dir / "model.joblib"
    joblib.dump(model, model_path)
    print(f"Saved model -> {model_path}")

    train_time = time.time() - t0
    summary = {
        "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "feature_names": FEATURE_NAMES,
        "class_ids": [int(x) for x in TRAIN_CLASS_IDS],
        "class_names": TRAIN_CLASS_NAMES,
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "n_train_samples": int(len(y)),
        "scene_summary": scene_summary,
        "train_time_sec": float(train_time),
    }

    if val_scenes:
        print("\nEvaluating on validation scenes...")
        val_global, val_by_scene = evaluate_on_scenes(model, val_scenes, args, rng)
        summary["val_global"] = val_global
        summary["val_by_scene"] = val_by_scene
        print(f"\nVAL GLOBAL: oAcc={val_global['overall_accuracy']:.4f} mIoU={val_global['mean_iou']:.4f}")
        for k, v in val_global["per_class_iou"].items():
            print(f"  {k:>10}: {v:.4f}")

    write_json(args.output_dir / "train_summary.json", summary)
    write_json(args.output_dir / "feature_metadata.json", {
        "feature_names": FEATURE_NAMES,
        "class_ids": [int(x) for x in TRAIN_CLASS_IDS],
        "class_names": TRAIN_CLASS_NAMES,
    })
    print(f"Saved summary -> {args.output_dir / 'train_summary.json'}")


if __name__ == "__main__":
    main()
