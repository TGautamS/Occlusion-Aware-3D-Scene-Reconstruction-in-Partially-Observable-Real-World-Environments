#!/usr/bin/env python3
"""Build baseline sparse-only clouds/meshes for scenes in one or more split files.

This is needed for domain-matched 3D semantic training where the classifier is
trained on reconstructed baseline meshes rather than clean GT meshes.

Example:
    python training/build_baseline_meshes_for_split.py \
      --scannet-root /home/lodestargpu/Gautam/occ3d/scannet/scans \
      --splits splits/train_20.txt splits/val_5.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from run_pipeline import stage_data, stage_baseline


def read_split(path: Path):
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scannet-root", type=Path, default=Path("/home/lodestargpu/Gautam/occ3d/scannet/scans"))
    parser.add_argument("--splits", type=Path, nargs="+", default=[Path("splits/train_20.txt"), Path("splits/val_5.txt")])
    parser.add_argument("--force", action="store_true", help="Rebuild even if baseline mesh already exists.")
    args = parser.parse_args()

    config.SCANNET_ROOT = args.scannet_root
    print("Build baseline sparse-only meshes")
    print(f"ScanNet root: {config.SCANNET_ROOT}")
    print(f"Output root:  {config.OUTPUT_ROOT}")

    scenes = []
    for split in args.splits:
        part = read_split(split)
        print(f"{split}: {len(part)} scenes")
        scenes.extend(part)
    scenes = list(dict.fromkeys(scenes))
    print(f"Unique scenes: {len(scenes)}")

    t0 = time.time()
    built = 0
    skipped = 0
    failed = 0

    for i, scene in enumerate(scenes, 1):
        out_mesh = config.scene_out(scene, "mesh") / "baseline_sparse_only.ply"
        out_cloud = config.scene_out(scene, "geometry") / "baseline_sparse_only.ply"
        if out_mesh.exists() and out_cloud.exists() and not args.force:
            print(f"[{i}/{len(scenes)}] SKIP {scene}: baseline exists")
            skipped += 1
            continue

        print(f"\n[{i}/{len(scenes)}] BUILD {scene}")
        try:
            scene_dir = config.SCANNET_ROOT / scene
            required = [
                scene_dir / "color",
                scene_dir / "depth",
                scene_dir / "pose",
                scene_dir / "intrinsic",
                scene_dir / f"{scene}_vh_clean_2.ply",
            ]
            missing = [str(p) for p in required if not p.exists()]
            if missing:
                raise FileNotFoundError("Missing required inputs: " + "; ".join(missing))

            ctx = {}
            ctx = stage_data(scene, ctx)
            ctx = stage_baseline(scene, ctx)
            if not out_mesh.exists():
                raise RuntimeError(f"Baseline mesh was not created: {out_mesh}")
            built += 1
        except Exception as e:
            failed += 1
            print(f"FAILED {scene}: {e}")

    print("\n" + "=" * 70)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min")
    print(f"Built:   {built}")
    print(f"Skipped: {skipped}")
    print(f"Failed:  {failed}")
    print("=" * 70)


if __name__ == "__main__":
    main()
