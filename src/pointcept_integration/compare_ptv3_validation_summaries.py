#!/usr/bin/env python3
"""Compare pretrained, head-adapted, and decoder-adapted PTv3 summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use LABEL=PATH for --run")
    label, path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("Run label cannot be empty")
    return label, Path(path)


def mean(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def summarize(label: str, path: Path) -> dict:
    if not path.exists():
        return {
            "label": label,
            "path": str(path),
            "available": False,
        }

    data = json.loads(path.read_text())
    valid_scenes = {
        scene: metrics
        for scene, metrics in data.items()
        if isinstance(metrics, dict)
        and "scannet20" in metrics
        and "coarse_raw" in metrics
    }
    if not valid_scenes:
        raise RuntimeError(f"No valid scene metrics found in {path}")

    return {
        "label": label,
        "path": str(path),
        "available": True,
        "n_scenes": len(valid_scenes),
        "scene_ids": sorted(valid_scenes),
        "scannet20_miou": mean(
            metrics["scannet20"]["mean_iou"] for metrics in valid_scenes.values()
        ),
        "raw_oacc": mean(
            metrics["coarse_raw"]["overall_accuracy"]
            for metrics in valid_scenes.values()
        ),
        "raw_miou": mean(
            metrics["coarse_raw"]["mean_iou"] for metrics in valid_scenes.values()
        ),
        "refined_oacc": mean(
            metrics["coarse_refined"]["overall_accuracy"]
            for metrics in valid_scenes.values()
        ),
        "refined_miou": mean(
            metrics["coarse_refined"]["mean_iou"]
            for metrics in valid_scenes.values()
        ),
    }


def fmt(value):
    return "   n/a" if value is None else f"{value:7.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        help="Run specification LABEL=PATH. May be repeated.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    runs = args.run or [
        (
            "pretrained",
            Path("outputs/pointcept_ptv3_recon_val_pretrained_summary.json"),
        ),
        ("head", Path("outputs/pointcept_ptv3_recon_val_head_summary.json")),
        (
            "decoder",
            Path("outputs/pointcept_ptv3_recon_val_decoder_summary.json"),
        ),
    ]

    summaries = [summarize(label, path) for label, path in runs]

    print("\nPTV3 VALIDATION CHECKPOINT COMPARISON")
    print(
        f"  {'run':<14} {'scenes':>6} {'20_mIoU':>9} "
        f"{'raw_oAcc':>9} {'raw_mIoU':>9} {'ref_oAcc':>9} {'ref_mIoU':>9}"
    )
    for item in summaries:
        if not item["available"]:
            print(f"  {item['label']:<14} {'n/a':>6}   missing: {item['path']}")
            continue
        print(
            f"  {item['label']:<14} {item['n_scenes']:>6d} "
            f"{fmt(item['scannet20_miou'])} "
            f"{fmt(item['raw_oacc'])} "
            f"{fmt(item['raw_miou'])} "
            f"{fmt(item['refined_oacc'])} "
            f"{fmt(item['refined_miou'])}"
        )

    available = [item for item in summaries if item["available"]]
    if available:
        best = max(available, key=lambda item: item["raw_miou"])
        print(
            f"\nValidation-selected run by raw coarse mIoU: "
            f"{best['label']} ({best['raw_miou']:.4f})"
        )

        scene_sets = {tuple(item["scene_ids"]) for item in available}
        if len(scene_sets) != 1:
            print("WARNING: compared summaries do not contain identical scene sets.")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summaries, indent=2))
        print(f"Comparison JSON: {args.output_json}")


if __name__ == "__main__":
    main()
