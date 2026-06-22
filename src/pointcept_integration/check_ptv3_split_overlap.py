#!/usr/bin/env python3
"""Check whether project scenes belong to Pointcept's official ScanNet train/val split.

A released Pointcept ScanNet checkpoint was trained on the official ScanNet train
split and selected/evaluated on the official val split. Scenes in official train are
not valid held-out evaluation scenes for that checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def read_lines(path: Path):
    return {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-split", type=Path, default=Path("splits/test_15.txt"))
    parser.add_argument(
        "--pointcept-root",
        type=Path,
        default=Path("/home/lodestargpu/Gautam/occ3d/Pointcept-v1.5.1"),
    )
    args = parser.parse_args()

    meta = (
        args.pointcept_root
        / "pointcept/datasets/preprocessing/scannet/meta_data"
    )
    train_path = meta / "scannetv2_train.txt"
    val_path = meta / "scannetv2_val.txt"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Pointcept ScanNet split files not found. Check --pointcept-root.\n"
            f"Expected: {train_path}\nExpected: {val_path}"
        )

    project = sorted(read_lines(args.project_split))
    train = read_lines(train_path)
    val = read_lines(val_path)

    counts = {"official_train": 0, "official_val": 0, "official_test_or_unknown": 0}
    print("Pointcept pretrained-checkpoint split audit")
    print(f"Project split: {args.project_split} ({len(project)} scenes)\n")
    for scene in project:
        if scene in train:
            status = "OFFICIAL TRAIN  <-- checkpoint training overlap"
            counts["official_train"] += 1
        elif scene in val:
            status = "OFFICIAL VAL    <-- held out from training"
            counts["official_val"] += 1
        else:
            status = "OFFICIAL TEST/UNKNOWN"
            counts["official_test_or_unknown"] += 1
        print(f"  {scene:<15} {status}")

    print("\nSummary")
    for key, value in counts.items():
        print(f"  {key:>24}: {value}")

    if counts["official_train"] > 0:
        print(
            "\nWARNING: Do not include OFFICIAL TRAIN scenes in the primary held-out "
            "PTv3 result. Report them only as diagnostic/upper-bound scenes."
        )
    else:
        print("\nNo official-train overlap detected.")


if __name__ == "__main__":
    main()
