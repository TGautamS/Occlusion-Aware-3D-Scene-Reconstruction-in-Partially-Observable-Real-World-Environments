#!/usr/bin/env python3
"""Train PointNeXt-lite on exported 3D semantic blocks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from models.pointnext_lite import PointNeXtLiteSeg

NUM_CLASSES = 5
CLASS_NAMES = [config.CLASS_NAMES[i] for i in range(NUM_CLASSES)]


class BlockDataset(Dataset):
    def __init__(self, root: Path, split: str, augment: bool = False):
        self.root = root
        self.split = split
        self.augment = augment
        self.files = sorted((root / split).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No npz blocks found in {root / split}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        pos = d["pos"].astype(np.float32)
        x = d["x"].astype(np.float32)
        y = d["y"].astype(np.int64)

        # Project labels are already 0..4. Unknown/invalid would be ignored as 255.
        y = np.where((y >= 0) & (y < NUM_CLASSES), y, 255).astype(np.int64)

        if self.augment:
            theta = np.random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            pos = pos @ R.T
            pos += np.random.normal(0, 0.005, size=pos.shape).astype(np.float32)
            # Light feature noise except binary-ish indicators.
            x = x.copy()
            x[:, :-2] += np.random.normal(0, 0.01, size=x[:, :-2].shape).astype(np.float32)

        # Model expects x as C,N.
        return {
            "pos": torch.from_numpy(pos),
            "x": torch.from_numpy(x.T.copy()),
            "y": torch.from_numpy(y),
        }


def confusion_update(cm: np.ndarray, pred: np.ndarray, target: np.ndarray):
    valid = (target >= 0) & (target < NUM_CLASSES)
    pred = pred[valid]
    target = target[valid]
    for t, p in zip(target.reshape(-1), pred.reshape(-1)):
        cm[int(t), int(p)] += 1


def metrics_from_cm(cm: np.ndarray):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0).astype(np.float64) - tp
    fn = cm.sum(1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
    acc = tp.sum() / max(cm.sum(), 1)
    return {
        "overall_accuracy": float(acc),
        "mean_iou": float(np.nanmean(iou)),
        "per_class_iou": {CLASS_NAMES[i]: float(0.0 if np.isnan(iou[i]) else iou[i]) for i in range(NUM_CLASSES)},
        "confusion": cm.tolist(),
    }


def class_weights_from_dataset(ds: BlockDataset):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for f in ds.files:
        y = np.load(f)["y"].astype(np.int64)
        for c in range(NUM_CLASSES):
            counts[c] += int((y == c).sum())
    freq = counts / max(counts.sum(), 1)
    weights = 1.0 / np.log(1.2 + np.maximum(freq, 1e-6))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32), counts


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    losses = []
    for batch in loader:
        pos = batch["pos"].to(device, non_blocking=True)
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(pos, x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

        losses.append(float(loss.item()))
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        target = y.detach().cpu().numpy()
        confusion_update(cm, pred, target)
    m = metrics_from_cm(cm)
    m["loss"] = float(np.mean(losses)) if losses else 0.0
    return m


def save_checkpoint(path: Path, model, optimizer, epoch, best_miou, args, in_channels):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "best_miou": best_miou,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "in_channels": in_channels,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("outputs/pointnext_lite_blocks"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/pointnext_lite_scannet6"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = BlockDataset(args.data_root, "train", augment=True)
    val_ds = BlockDataset(args.data_root, "val", augment=False)
    sample = train_ds[0]
    in_channels = int(sample["x"].shape[0])

    weights, counts = class_weights_from_dataset(train_ds)
    print("PointNeXt-lite training")
    print(f"Device: {device}")
    print(f"Train blocks: {len(train_ds)} | Val blocks: {len(val_ds)}")
    print(f"Input channels: {in_channels}")
    print("Class counts:")
    for c, name in enumerate(CLASS_NAMES):
        print(f"  {name:>10}: {int(counts[c]):,} weight={float(weights[c]):.3f}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = PointNeXtLiteSeg(in_channels=in_channels, num_classes=NUM_CLASSES, width=args.width, depth=args.depth, k=args.k, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=255)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_miou = -1.0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        history.append({"epoch": epoch, "train": tr, "val": va, "lr": optimizer.param_groups[0]["lr"]})

        is_best = va["mean_iou"] > best_miou
        if is_best:
            best_miou = va["mean_iou"]
            save_checkpoint(args.output_dir / "best.pth", model, optimizer, epoch, best_miou, args, in_channels)
        save_checkpoint(args.output_dir / "latest.pth", model, optimizer, epoch, best_miou, args, in_channels)

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={tr['loss']:.4f} train_mIoU={tr['mean_iou']:.4f} "
            f"val_loss={va['loss']:.4f} val_oAcc={va['overall_accuracy']:.4f} val_mIoU={va['mean_iou']:.4f} "
            f"best={best_miou:.4f}"
        )
        with open(args.output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"DONE in {(time.time() - t0)/60:.1f} min")
    print(f"Best checkpoint -> {args.output_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
