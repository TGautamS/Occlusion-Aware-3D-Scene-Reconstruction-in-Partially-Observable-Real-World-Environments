#!/usr/bin/env python3
"""Train a new five-class head on frozen PTv3 probabilities and geometry cues.

The pretrained PTv3 model is never updated. This prevents catastrophic forgetting
and preserves every previous checkpoint/result for comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv3_5class.common import (
    CLASS_NAMES_5,
    FEATURE_DIM,
    FEATURE_NAMES,
    confusion_matrix_5,
    metrics_from_confusion,
    read_split,
    write_json,
)


class FiveClassFusionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden1: int = 256,
        hidden2: int = 128,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden1),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, len(CLASS_NAMES_5)),
        )

    def forward(self, features):
        return self.network(features)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cache_path(cache_root: Path, split: str, scene: str) -> Path:
    return cache_root / split / f"{scene}.npz"


def sample_training_data(
    cache_root: Path,
    scenes: list[str],
    max_per_class_per_scene: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    feature_parts = []
    label_parts = []
    scene_statistics = {}

    for scene_index, scene in enumerate(scenes, 1):
        path = cache_path(cache_root, "train", scene)
        if not path.exists():
            raise FileNotFoundError(f"Missing training cache: {path}")
        data = np.load(path)
        features = data["features"]
        labels = data["labels5"].astype(np.int64)

        selected_parts = []
        class_counts = {}
        for class_index, class_name in enumerate(CLASS_NAMES_5):
            indices = np.flatnonzero(labels == class_index)
            class_counts[class_name] = int(len(indices))
            if len(indices) > max_per_class_per_scene:
                indices = rng.choice(
                    indices, size=max_per_class_per_scene, replace=False
                )
            selected_parts.append(indices.astype(np.int64))

        selected = np.concatenate(selected_parts) if selected_parts else np.zeros(0, np.int64)
        rng.shuffle(selected)
        if len(selected) == 0:
            raise RuntimeError(f"{scene}: no valid five-class training vertices")

        feature_parts.append(np.asarray(features[selected], dtype=np.float32))
        label_parts.append(labels[selected])
        scene_statistics[scene] = {
            "available_counts": class_counts,
            "sampled": int(len(selected)),
            "sampled_counts": {
                class_name: int((labels[selected] == class_index).sum())
                for class_index, class_name in enumerate(CLASS_NAMES_5)
            },
        }
        print(
            f"Training cache {scene_index}/{len(scenes)} {scene}: "
            f"sampled={len(selected):,}"
        )

    features = np.concatenate(feature_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)
    order = rng.permutation(len(labels))
    return features[order], labels[order], scene_statistics


def standardization_statistics(features: np.ndarray):
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)
    return mean, std


def class_weights(labels: np.ndarray):
    counts = np.bincount(labels, minlength=len(CLASS_NAMES_5)).astype(np.float64)
    nonzero = counts > 0
    weights = np.ones_like(counts)
    if nonzero.any():
        weights[nonzero] = 1.0 / np.sqrt(counts[nonzero])
        weights[nonzero] /= weights[nonzero].mean()
    weights = np.clip(weights, 0.50, 3.0)
    return counts.astype(np.int64), weights.astype(np.float32)


def soft_dice_loss(logits, target, epsilon=1e-5):
    probabilities = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target, num_classes=len(CLASS_NAMES_5)).float()
    intersection = (probabilities * one_hot).sum(dim=0)
    denominator = probabilities.sum(dim=0) + one_hot.sum(dim=0)
    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)
    present = one_hot.sum(dim=0) > 0
    return 1.0 - dice[present].mean() if present.any() else logits.sum() * 0.0


@torch.no_grad()
def predict_chunks(model, features, mean, std, device, chunk_size, amp):
    predictions = []
    model.eval()
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        batch = np.asarray(features[start:end], dtype=np.float32)
        batch = (batch - mean) / std
        tensor = torch.from_numpy(batch).to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = model(tensor)
        predictions.append(logits.argmax(dim=1).cpu().numpy().astype(np.uint8))
    return np.concatenate(predictions) if predictions else np.zeros(0, np.uint8)


@torch.no_grad()
def evaluate_cache(
    model,
    cache_root,
    split,
    scenes,
    mean,
    std,
    device,
    chunk_size,
    amp,
):
    global_confusion = np.zeros((5, 5), dtype=np.int64)
    global_teacher_confusion = np.zeros((5, 5), dtype=np.int64)
    scene_results = {}

    for scene in scenes:
        path = cache_path(cache_root, split, scene)
        if not path.exists():
            raise FileNotFoundError(f"Missing validation cache: {path}")
        data = np.load(path)
        features = data["features"]
        labels = data["labels5"].astype(np.int64)
        teacher = data["teacher5"].argmax(axis=1).astype(np.uint8)
        prediction = predict_chunks(
            model, features, mean, std, device, chunk_size, amp
        )

        confusion = confusion_matrix_5(prediction, labels)
        teacher_confusion = confusion_matrix_5(teacher, labels)
        global_confusion += confusion
        global_teacher_confusion += teacher_confusion
        scene_results[scene] = {
            "head": metrics_from_confusion(confusion),
            "teacher": metrics_from_confusion(teacher_confusion),
        }

    head_global = metrics_from_confusion(global_confusion)
    teacher_global = metrics_from_confusion(global_teacher_confusion)
    per_scene_oacc = [item["head"]["overall_accuracy"] for item in scene_results.values()]
    per_scene_miou = [item["head"]["mean_iou"] for item in scene_results.values()]
    head_global["mean_scene_overall_accuracy"] = float(np.mean(per_scene_oacc))
    head_global["mean_scene_miou"] = float(np.mean(per_scene_miou))
    return {
        "head_global": head_global,
        "teacher_global": teacher_global,
        "scenes": scene_results,
    }


def save_checkpoint(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-scenes", type=Path, required=True)
    parser.add_argument("--val-scenes", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ptv3_5class/head"),
    )
    parser.add_argument("--max-per-class-per-scene", type=int, default=15000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--val-chunk-size", type=int, default=200000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--hidden1", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=128)
    parser.add_argument("--dice-weight", type=float, default=0.20)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--early-stopping", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    cache_root = args.cache_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_scenes = read_split(args.train_scenes)
    val_scenes = read_split(args.val_scenes)

    overlap = sorted(set(train_scenes).intersection(val_scenes))
    if overlap:
        raise RuntimeError(f"Train/validation overlap: {overlap}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    print("Five-class frozen-PTv3 fusion-head training")
    print(f"Device:              {device}")
    print(f"Train scenes:        {len(train_scenes)}")
    print(f"Validation scenes:   {len(val_scenes)}")
    print(f"Feature dimension:   {FEATURE_DIM}")

    started = time.time()
    features, labels, sampling_statistics = sample_training_data(
        cache_root,
        train_scenes,
        args.max_per_class_per_scene,
        args.seed,
    )
    if features.shape[1] != FEATURE_DIM:
        raise RuntimeError(
            f"Cache feature dimension {features.shape[1]} != expected {FEATURE_DIM}"
        )

    mean, std = standardization_statistics(features)
    features = ((features - mean) / std).astype(np.float32)
    counts, weights = class_weights(labels)
    print(f"Training samples:     {len(labels):,}")
    print(
        "Sample counts:       "
        + str({name: int(counts[i]) for i, name in enumerate(CLASS_NAMES_5)})
    )
    print(
        "Loss weights:        "
        + str({name: float(weights[i]) for i, name in enumerate(CLASS_NAMES_5)})
    )

    tensor_dataset = TensorDataset(
        torch.from_numpy(features), torch.from_numpy(labels.astype(np.int64))
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        tensor_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )

    model = FiveClassFusionHead(
        FEATURE_DIM,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")
    weight_tensor = torch.from_numpy(weights).to(device)

    history = []
    best_score = -math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    best_path = output_dir / "model_best.pth"
    last_path = output_dir / "model_last.pth"

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        model.train()
        loss_sum = 0.0
        ce_sum = 0.0
        dice_sum = 0.0
        seen = 0

        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
                logits = model(batch_features)
                ce = F.cross_entropy(
                    logits,
                    batch_labels,
                    weight=weight_tensor,
                    label_smoothing=args.label_smoothing,
                )
                dice = soft_dice_loss(logits, batch_labels)
                loss = ce + args.dice_weight * dice
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            batch_n = len(batch_labels)
            seen += batch_n
            loss_sum += float(loss.item()) * batch_n
            ce_sum += float(ce.item()) * batch_n
            dice_sum += float(dice.item()) * batch_n

        validation = evaluate_cache(
            model,
            cache_root,
            "val",
            val_scenes,
            mean,
            std,
            device,
            args.val_chunk_size,
            amp,
        )
        head = validation["head_global"]
        teacher = validation["teacher_global"]
        score = 0.5 * head["overall_accuracy"] + 0.5 * head["mean_iou"]
        scheduler.step(score)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_result = {
            "epoch": epoch,
            "train_loss": loss_sum / max(seen, 1),
            "train_ce": ce_sum / max(seen, 1),
            "train_dice": dice_sum / max(seen, 1),
            "validation_score": float(score),
            "validation": validation,
            "learning_rate": float(current_lr),
            "elapsed_seconds": float(time.time() - epoch_started),
        }
        history.append(epoch_result)
        print(
            f"Epoch {epoch:02d}: loss={epoch_result['train_loss']:.4f}, "
            f"head oAcc={head['overall_accuracy']:.4f}, "
            f"mIoU={head['mean_iou']:.4f}, score={score:.4f}, "
            f"teacher oAcc={teacher['overall_accuracy']:.4f}, "
            f"mIoU={teacher['mean_iou']:.4f}, lr={current_lr:.2e}"
        )

        checkpoint = {
            "model_state": model.state_dict(),
            "epoch": epoch,
            "feature_names": FEATURE_NAMES,
            "feature_dim": FEATURE_DIM,
            "class_names": CLASS_NAMES_5,
            "mean": mean,
            "std": std,
            "model_config": {
                "hidden1": args.hidden1,
                "hidden2": args.hidden2,
                "dropout": args.dropout,
            },
            "training_args": vars(args),
            "validation": validation,
            "validation_score": float(score),
        }
        save_checkpoint(last_path, checkpoint)

        if score > best_score + 1e-6:
            best_score = float(score)
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(best_path, checkpoint)
            print(f"  New best checkpoint -> {best_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stopping:
                print(
                    f"Early stopping after {args.early_stopping} epochs without improvement"
                )
                break

    summary = {
        "cache_root": str(cache_root),
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "feature_dim": FEATURE_DIM,
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES_5,
        "sample_counts": {
            name: int(counts[index]) for index, name in enumerate(CLASS_NAMES_5)
        },
        "loss_weights": {
            name: float(weights[index]) for index, name in enumerate(CLASS_NAMES_5)
        },
        "sampling_statistics": sampling_statistics,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
        "elapsed_minutes": float((time.time() - started) / 60.0),
    }
    write_json(output_dir / "training_summary.json", summary)
    print(f"Best epoch:          {best_epoch}")
    print(f"Best score:          {best_score:.4f}")
    print(f"Best checkpoint:     {best_path}")
    print(f"Training summary:    {output_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
