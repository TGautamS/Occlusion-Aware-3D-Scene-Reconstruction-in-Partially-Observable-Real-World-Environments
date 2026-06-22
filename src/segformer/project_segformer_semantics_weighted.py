#!/usr/bin/env python3
"""
Confidence-weighted SegFormer 2D-to-3D semantic projection for OCC3D.

This is a new tuning script and does not modify or overwrite the original
projection outputs unless you explicitly choose the same output names.

Difference from segformer/project_segformer_semantics.py:

    Original: one hard class vote per projected pixel.
    This file: soft class probabilities weighted by confidence and depth consistency.

Default outputs per scene:

    semantics/point_labels_weighted.npy
    semantics/votes_weighted.npy
    semantics/weight_sums_weighted.npy
    semantics/labeled_cloud_weighted.ply
    eval/semantic_projection_metrics_weighted.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open3d as o3d
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from data.scannet_loader import (
    is_valid_pose,
    list_frames,
    load_depth,
    load_intrinsic_color,
    load_intrinsic_depth,
    load_pose,
    load_rgb,
)
from eval.semantic_metrics import eval_semantic_vs_gt, eval_semantic_vs_gt_5class
from semantics.class_mapping import (
    ADE_TO_OCC3D6,
    CLASS_NAMES_6,
    NUM_CLASSES_5,
    NUM_CLASSES_6,
    UNKNOWN_ID,
)
from semantics.semantic3d_features import colorize_project_labels


_MODEL = None
_PROCESSOR = None
_DEVICE = None
_NUM_MODEL_LABELS = None
_DIRECT_PROJECT_LABELS = None


def read_scene_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Scene list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def scene_out(output_root: Path, scene_id: str, subdir: str) -> Path:
    path = output_root / scene_id / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_geometry_cloud(output_root: Path, scene_id: str) -> tuple[o3d.geometry.PointCloud, Path]:
    candidates = [
        output_root / scene_id / "geometry" / "baseline_sparse_only.ply",
        output_root / scene_id / "geometry" / "fused_cloud.ply",
        output_root / scene_id / "geometry" / "fused.ply",
    ]
    for path in candidates:
        if path.exists():
            cloud = o3d.io.read_point_cloud(str(path))
            if len(cloud.points) > 0:
                return cloud, path
    raise FileNotFoundError(
        f"No reconstructed cloud found for {scene_id}. Expected one of:\n"
        + "\n".join(f"  - {p}" for p in candidates)
    )


def _get_model():
    global _MODEL, _PROCESSOR, _DEVICE, _NUM_MODEL_LABELS, _DIRECT_PROJECT_LABELS

    if _MODEL is None:
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _PROCESSOR = SegformerImageProcessor.from_pretrained(
            config.SEGFORMER_MODEL,
            do_reduce_labels=False,
        )
        _MODEL = SegformerForSemanticSegmentation.from_pretrained(
            config.SEGFORMER_MODEL,
        ).to(_DEVICE).eval()

        _NUM_MODEL_LABELS = int(getattr(_MODEL.config, "num_labels", 0) or 0)
        _DIRECT_PROJECT_LABELS = _NUM_MODEL_LABELS in {NUM_CLASSES_5, NUM_CLASSES_6}

        mode = (
            "direct OCC3D labels"
            if _DIRECT_PROJECT_LABELS
            else "ADE20K probabilities collapsed to OCC3D-6"
        )
        print(
            f"[weighted-segformer] loaded {config.SEGFORMER_MODEL} on {_DEVICE} "
            f"({mode}, num_labels={_NUM_MODEL_LABELS})"
        )

    return _MODEL, _PROCESSOR, _DEVICE, _NUM_MODEL_LABELS, _DIRECT_PROJECT_LABELS


def _collapse_ade_probabilities(probs: np.ndarray) -> np.ndarray:
    """Collapse CxHxW ADE20K probability maps to OCC3D-6 probability maps."""
    n_labels, height, width = probs.shape
    out = np.zeros((NUM_CLASSES_6, height, width), dtype=np.float32)

    mapped_ids: set[int] = set()
    for ade_id, occ_id in ADE_TO_OCC3D6.items():
        if 0 <= ade_id < n_labels:
            out[int(occ_id)] += probs[int(ade_id)]
            mapped_ids.add(int(ade_id))

    if mapped_ids:
        unmapped = [i for i in range(n_labels) if i not in mapped_ids]
    else:
        unmapped = list(range(n_labels))

    if unmapped:
        out[UNKNOWN_ID] += probs[unmapped].sum(axis=0)

    denom = np.maximum(out.sum(axis=0, keepdims=True), 1e-8)
    return out / denom


def predict_occ3d_probabilities(rgb: np.ndarray) -> np.ndarray:
    """Run SegFormer and return OCC3D-6 class probabilities as 6xHxW float32."""
    model, processor, device, num_model_labels, direct_project_labels = _get_model()

    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    height, width = rgb.shape[:2]
    inputs = processor(images=rgb, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    upsampled = torch.nn.functional.interpolate(
        logits,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )

    probs = torch.softmax(upsampled, dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)

    if direct_project_labels:
        occ = np.zeros((NUM_CLASSES_6, height, width), dtype=np.float32)
        if num_model_labels == NUM_CLASSES_5:
            occ[:NUM_CLASSES_5] = probs[:NUM_CLASSES_5]
        elif num_model_labels == NUM_CLASSES_6:
            occ[:NUM_CLASSES_6] = probs[:NUM_CLASSES_6]
        else:
            raise ValueError(f"Unsupported direct project label count: {num_model_labels}")
        denom = np.maximum(occ.sum(axis=0, keepdims=True), 1e-8)
        occ = occ / denom
    else:
        occ = _collapse_ade_probabilities(probs)

    threshold = float(getattr(config, "SEGFORMER_CONF_THRESH", 0.0))
    if threshold > 0:
        max_conf = occ.max(axis=0)
        low = max_conf < threshold
        if low.any():
            occ[:, low] = 0.0
            occ[UNKNOWN_ID, low] = 1.0

    return occ.astype(np.float32)


def save_probability_argmax_mask(prob: np.ndarray, path: Path) -> None:
    mask = prob.argmax(axis=0).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask)


def load_or_run_probabilities(
    scene_id: str,
    frame_idx: int,
    prob_dir: Path,
    mask_dir: Path,
    force_2d: bool,
) -> np.ndarray:
    prob_path = prob_dir / f"{frame_idx:06d}.npy"
    mask_path = mask_dir / f"{frame_idx:06d}.png"

    if prob_path.exists() and not force_2d:
        prob = np.load(prob_path)
        if prob.shape[0] != NUM_CLASSES_6:
            raise ValueError(f"Cached probability file has invalid shape {prob.shape}: {prob_path}")
        return prob.astype(np.float32)

    rgb = load_rgb(scene_id, frame_idx)
    prob = predict_occ3d_probabilities(rgb)

    prob_dir.mkdir(parents=True, exist_ok=True)
    np.save(prob_path, prob.astype(np.float16))
    save_probability_argmax_mask(prob, mask_path)

    return prob.astype(np.float32)


def project_points_to_frame_weighted(
    points: np.ndarray,
    pose_c2w: np.ndarray,
    k_color: np.ndarray,
    k_depth: np.ndarray,
    color_shape: tuple[int, int],
    depth: np.ndarray,
    depth_tolerance: float,
    accept_missing_depth: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points to one frame and return depth residual information."""
    n_points = len(points)
    points_h = np.concatenate(
        [points.astype(np.float32), np.ones((n_points, 1), dtype=np.float32)],
        axis=1,
    )

    t_w2c = np.linalg.inv(pose_c2w).astype(np.float32)
    pts_cam = (points_h @ t_w2c.T)[:, :3]
    z = pts_cam[:, 2]
    in_front = z > 0.10
    z_safe = np.where(in_front, z, 1.0)

    height_color, width_color = color_shape
    u_color = (k_color[0, 0] * pts_cam[:, 0] / z_safe + k_color[0, 2]).astype(np.int32)
    v_color = (k_color[1, 1] * pts_cam[:, 1] / z_safe + k_color[1, 2]).astype(np.int32)

    in_color = (
        in_front
        & (u_color >= 0)
        & (u_color < width_color)
        & (v_color >= 0)
        & (v_color < height_color)
    )

    height_depth, width_depth = depth.shape
    u_depth = (k_depth[0, 0] * pts_cam[:, 0] / z_safe + k_depth[0, 2]).astype(np.int32)
    v_depth = (k_depth[1, 1] * pts_cam[:, 1] / z_safe + k_depth[1, 2]).astype(np.int32)

    in_depth = (
        in_front
        & (u_depth >= 0)
        & (u_depth < width_depth)
        & (v_depth >= 0)
        & (v_depth < height_depth)
    )

    valid = in_color & in_depth
    valid_idx = np.flatnonzero(valid)
    if len(valid_idx) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return valid_idx, u_color[valid_idx], v_color[valid_idx], empty, empty.astype(bool), empty

    observed_depth = depth[v_depth[valid_idx], u_depth[valid_idx]]
    point_depth = z[valid_idx]
    has_depth = observed_depth > 0.05
    depth_error = np.abs(point_depth - observed_depth)
    depth_match = depth_error <= depth_tolerance

    if accept_missing_depth:
        keep_mask = (~has_depth) | depth_match
    else:
        keep_mask = has_depth & depth_match

    keep_idx = valid_idx[keep_mask]
    return (
        keep_idx,
        u_color[keep_idx],
        v_color[keep_idx],
        depth_error[keep_mask].astype(np.float32),
        has_depth[keep_mask].astype(bool),
        point_depth[keep_mask].astype(np.float32),
    )


def semantic_vote_scene(
    scene_id: str,
    output_root: Path,
    frame_stride: int,
    depth_tolerance: float,
    depth_sigma: float,
    accept_missing_depth: bool,
    missing_depth_weight: float,
    confidence_power: float,
    distance_power: float,
    force_2d: bool,
    max_frames: int | None,
    labels_name: str,
    votes_name: str,
    weight_sums_name: str,
    labeled_cloud_name: str,
    prob_subdir: str,
    mask_subdir: str,
    metrics_name: str,
) -> dict[str, Any]:
    scene_start = time.time()

    sem_dir = scene_out(output_root, scene_id, "semantics")
    eval_dir = scene_out(output_root, scene_id, "eval")
    prob_dir = sem_dir / prob_subdir
    mask_dir = sem_dir / mask_subdir
    prob_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    cloud, cloud_path = load_geometry_cloud(output_root, scene_id)
    points = np.asarray(cloud.points).astype(np.float32)
    if len(points) == 0:
        raise RuntimeError(f"Empty cloud: {cloud_path}")

    print(f"[weighted] cloud: {cloud_path}")
    print(f"[weighted] points: {len(points):,}")

    frame_indices = list_frames(scene_id, stride=frame_stride)
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    k_color = load_intrinsic_color(scene_id)
    k_depth = load_intrinsic_depth(scene_id)

    votes = np.zeros((len(points), NUM_CLASSES_6), dtype=np.float32)
    weight_sums = np.zeros(len(points), dtype=np.float32)

    n_frames_used = 0
    n_total_votes = 0
    frame_stats: list[dict[str, Any]] = []

    depth_sigma = max(float(depth_sigma), 1e-6)
    missing_depth_weight = float(np.clip(missing_depth_weight, 0.0, 1.0))

    for frame_count, frame_idx in enumerate(frame_indices):
        try:
            pose = load_pose(scene_id, frame_idx)
            if not is_valid_pose(pose):
                continue

            depth = load_depth(scene_id, frame_idx).astype(np.float32)
            prob = load_or_run_probabilities(
                scene_id=scene_id,
                frame_idx=frame_idx,
                prob_dir=prob_dir,
                mask_dir=mask_dir,
                force_2d=force_2d,
            )

            keep_idx, u_color, v_color, depth_error, has_depth, point_depth = project_points_to_frame_weighted(
                points=points,
                pose_c2w=pose,
                k_color=k_color,
                k_depth=k_depth,
                color_shape=prob.shape[1:],
                depth=depth,
                depth_tolerance=depth_tolerance,
                accept_missing_depth=accept_missing_depth,
            )

            if len(keep_idx) == 0:
                frame_stats.append({"frame": int(frame_idx), "votes": 0, "status": "no_valid_projection"})
                continue

            pix_prob = prob[:, v_color, u_color].T.astype(np.float32)
            pix_prob /= np.maximum(pix_prob.sum(axis=1, keepdims=True), 1e-8)

            confidence = pix_prob.max(axis=1)
            depth_weight = np.exp(-((depth_error / depth_sigma) ** 2)).astype(np.float32)
            depth_weight[~has_depth] = missing_depth_weight

            if distance_power > 0:
                dist_weight = np.power(np.maximum(point_depth, 0.25), -float(distance_power)).astype(np.float32)
            else:
                dist_weight = np.ones_like(depth_weight, dtype=np.float32)

            weight = depth_weight * np.power(confidence, float(confidence_power)).astype(np.float32) * dist_weight
            weight = np.clip(weight, 0.0, 1e6).astype(np.float32)

            np.add.at(votes, keep_idx, pix_prob * weight[:, None])
            np.add.at(weight_sums, keep_idx, weight)

            n_frames_used += 1
            n_total_votes += int(len(keep_idx))

            if frame_count % 25 == 0:
                print(
                    f"[weighted] frame {frame_count + 1}/{len(frame_indices)} "
                    f"idx={frame_idx}: votes={len(keep_idx):,}, mean_w={float(weight.mean()):.4f}"
                )

            frame_stats.append(
                {
                    "frame": int(frame_idx),
                    "votes": int(len(keep_idx)),
                    "mean_weight": float(weight.mean()) if len(weight) else 0.0,
                    "status": "ok",
                }
            )

        except Exception as exc:
            print(f"[weighted] frame {frame_idx} failed: {exc}")
            frame_stats.append({"frame": int(frame_idx), "votes": 0, "status": "exception", "error": str(exc)})
            continue

    no_vote = weight_sums <= 1e-8
    point_labels = votes.argmax(axis=1).astype(np.uint8)
    point_labels[no_vote] = UNKNOWN_ID

    n_voted_points = int((~no_vote).sum())
    print(
        f"[weighted] voted points: {n_voted_points:,}/{len(points):,} "
        f"({100.0 * n_voted_points / max(len(points), 1):.2f}%)"
    )

    class_counts = {}
    print("[weighted] class distribution:")
    for class_id, name in enumerate(CLASS_NAMES_6):
        count = int((point_labels == class_id).sum())
        class_counts[name] = count
        print(f"  {name:>10}: {count:>10,}")

    labels_path = sem_dir / labels_name
    votes_path = sem_dir / votes_name
    weight_sums_path = sem_dir / weight_sums_name
    labeled_cloud_path = sem_dir / labeled_cloud_name

    np.save(labels_path, point_labels)
    np.save(votes_path, votes.astype(np.float32))
    np.save(weight_sums_path, weight_sums.astype(np.float32))

    colors = colorize_project_labels(point_labels).astype(np.float64) / 255.0
    cloud.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(labeled_cloud_path), cloud)

    metrics = {}
    metrics5 = {}
    gt_labels_path = config.SCANNET_ROOT / scene_id / f"{scene_id}_vh_clean_2.labels.ply"
    if gt_labels_path.exists():
        try:
            metrics = eval_semantic_vs_gt(points, point_labels, gt_labels_path)
            metrics5 = eval_semantic_vs_gt_5class(points, point_labels, gt_labels_path)
            print(f"[eval] 6-class overall accuracy: {metrics['overall_accuracy']:.4f}")
            print(f"[eval] 6-class mean IoU        : {metrics['mean_iou']:.4f}")
            print(f"[eval] 5-class overall accuracy: {metrics5['overall_accuracy']:.4f}")
            print(f"[eval] 5-class mean IoU        : {metrics5['mean_iou']:.4f}")
        except Exception as exc:
            print(f"[eval] failed: {exc}")
            metrics = {"error": str(exc)}
            metrics5 = {"error": str(exc)}
    else:
        metrics = {"warning": f"GT labels not found: {gt_labels_path}"}
        metrics5 = {"warning": f"GT labels not found: {gt_labels_path}"}

    result = {
        "scene": scene_id,
        "status": "ok",
        "cloud_path": str(cloud_path),
        "labels_path": str(labels_path),
        "votes_path": str(votes_path),
        "weight_sums_path": str(weight_sums_path),
        "labeled_cloud_path": str(labeled_cloud_path),
        "prob_dir": str(prob_dir),
        "mask_dir": str(mask_dir),
        "frame_stride": int(frame_stride),
        "depth_tolerance": float(depth_tolerance),
        "depth_sigma": float(depth_sigma),
        "accept_missing_depth": bool(accept_missing_depth),
        "missing_depth_weight": float(missing_depth_weight),
        "confidence_power": float(confidence_power),
        "distance_power": float(distance_power),
        "n_points": int(len(points)),
        "n_frames_candidate": int(len(frame_indices)),
        "n_frames_used": int(n_frames_used),
        "n_total_votes": int(n_total_votes),
        "n_voted_points": int(n_voted_points),
        "class_counts": class_counts,
        "metrics": metrics,
        "metrics_5class": metrics5,
        "frame_stats": frame_stats,
        "runtime_sec": float(time.time() - scene_start),
    }

    metrics_path = eval_dir / metrics_name
    metrics_path.write_text(json.dumps(result, indent=2))
    print(f"[eval] saved -> {metrics_path}")

    return result


def process_scene(
    scene_id: str,
    output_root: Path,
    force: bool,
    **kwargs,
) -> dict[str, Any]:
    sem_dir = scene_out(output_root, scene_id, "semantics")
    eval_dir = scene_out(output_root, scene_id, "eval")
    labels_path = sem_dir / kwargs["labels_name"]
    metrics_path = eval_dir / kwargs["metrics_name"]

    if labels_path.exists() and metrics_path.exists() and not force:
        print(f"[SKIP] {scene_id}: weighted semantic labels already exist: {labels_path}")
        return {"scene": scene_id, "status": "skipped_existing", "labels_path": str(labels_path)}

    return semantic_vote_scene(scene_id=scene_id, output_root=output_root, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Weighted SegFormer 2D-to-3D semantic projection.")
    parser.add_argument("--scene-list", type=Path, default=Path("splits/val_8.txt"))
    parser.add_argument("--scannet-root", type=Path, default=Path("scannet/scans"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--depth-tolerance", type=float, default=0.10)
    parser.add_argument("--depth-sigma", type=float, default=0.07)
    parser.add_argument("--accept-missing-depth", action="store_true")
    parser.add_argument("--missing-depth-weight", type=float, default=0.25)
    parser.add_argument("--confidence-power", type=float, default=1.0)
    parser.add_argument("--distance-power", type=float, default=0.0)
    parser.add_argument("--labels-name", default="point_labels_weighted.npy")
    parser.add_argument("--votes-name", default="votes_weighted.npy")
    parser.add_argument("--weight-sums-name", default="weight_sums_weighted.npy")
    parser.add_argument("--labeled-cloud-name", default="labeled_cloud_weighted.ply")
    parser.add_argument("--prob-subdir", default="segformer_probs_weighted")
    parser.add_argument("--mask-subdir", default="segformer_masks_weighted")
    parser.add_argument("--metrics-name", default="semantic_projection_metrics_weighted.json")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-2d", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stop-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.SCANNET_ROOT = args.scannet_root.resolve()
    config.OUTPUT_ROOT = args.output_root.resolve()
    config.FRAME_STRIDE = int(args.frame_stride)

    scenes = read_scene_list(args.scene_list)
    Path("logs").mkdir(exist_ok=True)

    print("============================================================")
    print("OCC3D weighted SegFormer semantic projection")
    print("============================================================")
    print(f"Scene list          : {args.scene_list}")
    print(f"Scenes              : {len(scenes)}")
    print(f"ScanNet root        : {config.SCANNET_ROOT}")
    print(f"Output root         : {config.OUTPUT_ROOT}")
    print(f"Frame stride        : {config.FRAME_STRIDE}")
    print(f"Depth tolerance     : {args.depth_tolerance}")
    print(f"Depth sigma         : {args.depth_sigma}")
    print(f"Accept missing depth: {args.accept_missing_depth}")
    print(f"Labels name         : {args.labels_name}")

    summaries: list[dict[str, Any]] = []
    failed: list[str] = []

    common_kwargs = {
        "frame_stride": config.FRAME_STRIDE,
        "depth_tolerance": args.depth_tolerance,
        "depth_sigma": args.depth_sigma,
        "accept_missing_depth": args.accept_missing_depth,
        "missing_depth_weight": args.missing_depth_weight,
        "confidence_power": args.confidence_power,
        "distance_power": args.distance_power,
        "force_2d": args.force_2d,
        "max_frames": args.max_frames,
        "labels_name": args.labels_name,
        "votes_name": args.votes_name,
        "weight_sums_name": args.weight_sums_name,
        "labeled_cloud_name": args.labeled_cloud_name,
        "prob_subdir": args.prob_subdir,
        "mask_subdir": args.mask_subdir,
        "metrics_name": args.metrics_name,
    }

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")
        try:
            result = process_scene(
                scene_id=scene_id,
                output_root=config.OUTPUT_ROOT,
                force=args.force,
                **common_kwargs,
            )
            summaries.append(result)
            if result.get("status") not in {"ok", "skipped_existing"}:
                failed.append(scene_id)
        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed.append(scene_id)
            summaries.append({"scene": scene_id, "status": "exception", "error": str(exc)})
            if args.stop_on_error:
                raise

    summary = {
        "config": {
            "scene_list": str(args.scene_list),
            "num_scenes": len(scenes),
            "scannet_root": str(config.SCANNET_ROOT),
            "output_root": str(config.OUTPUT_ROOT),
            **common_kwargs,
        },
        "failed_scenes": failed,
        "scenes": summaries,
    }

    summary_path = Path("logs") / f"project_segformer_semantics_weighted_{Path(args.labels_name).stem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Weighted semantic projection finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if failed:
        print("Failed scenes:")
        for scene_id in failed:
            print(f"  - {scene_id}")
        raise SystemExit(1)

    print("All scenes processed successfully.")


if __name__ == "__main__":
    main()
