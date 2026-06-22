#!/usr/bin/env python3
"""
Download or check the 50 ScanNet scenes used by OCC3D.

This script is a clean OCC3D wrapper around the official ScanNet downloader.
It does not contain ScanNet URLs. It calls the official ScanNet downloader:

    scannet/download-scannet.py

Expected local layout:

    scannet/
      download-scannet.py
      scans/
        sceneXXXX_XX/

    splits/
      scenes_all_50.txt

Usage:

    # Check whether all scenes/files are already present.
    python scripts/download_scannet50.py --check-only

    # Download all missing files.
    python scripts/download_scannet50.py

    # Download missing files but do not unzip 2D label/instance archives.
    python scripts/download_scannet50.py --no-unzip-archives
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScanNetFile:
    file_type: str
    description: str


ALL_SCAN_FILE_TYPES: list[ScanNetFile] = [
    # RGB-D sensor package, later extracted into color/depth/pose/intrinsic.
    ScanNetFile(".sens", "RGB-D sensor package"),

    # Scene metadata.
    ScanNetFile(".txt", "camera/scene metadata"),

    # Geometry and semantic evaluation files used in OCC3D.
    ScanNetFile("_vh_clean_2.ply", "clean mesh used for geometry evaluation"),
    ScanNetFile("_vh_clean_2.labels.ply", "3D semantic labels used for evaluation"),

    # Segmentation / aggregation metadata used for semantic mapping and audits.
    ScanNetFile("_vh_clean_2.0.010000.segs.json", "ScanNet segmentation JSON used in OCC3D"),
    ScanNetFile(".aggregation.json", "ScanNet aggregation JSON"),

    # 2D labels and instances for SegFormer fine-tuning / ablation experiments.
    ScanNetFile("_2d-label.zip", "2D semantic labels"),
    ScanNetFile("_2d-label-filt.zip", "filtered 2D semantic labels"),
    ScanNetFile("_2d-instance.zip", "2D instance labels"),
    ScanNetFile("_2d-instance-filt.zip", "filtered 2D instance labels"),
]

LABEL_MAP_CANDIDATES = [
    "scannetv2-labels.combined.tsv",
    "scannet-labels.combined.tsv",
]


def read_scene_list(scene_list_path: Path) -> list[str]:
    if not scene_list_path.exists():
        raise FileNotFoundError(
            f"Scene list not found: {scene_list_path}\n"
            "Expected a text file with one ScanNet scene id per line."
        )

    scenes: list[str] = []
    for line in scene_list_path.read_text().splitlines():
        scene_id = line.strip()
        if not scene_id or scene_id.startswith("#"):
            continue
        scenes.append(scene_id)

    if not scenes:
        raise ValueError(f"No scene ids found in {scene_list_path}")

    return scenes


def find_downloader(scannet_root: Path, explicit_downloader: str | None) -> Path:
    if explicit_downloader:
        downloader = Path(explicit_downloader)
    else:
        downloader = scannet_root / "download-scannet.py"

    if downloader.exists():
        return downloader

    raise FileNotFoundError(
        "Official ScanNet downloader not found.\n"
        f"Expected: {downloader}\n\n"
        "Please place the official ScanNet downloader at:\n"
        "  scannet/download-scannet.py\n\n"
        "Or pass it explicitly with:\n"
        "  --downloader /path/to/download-scannet.py"
    )


def expected_scene_file(scene_id: str, scans_root: Path, file_type: str) -> Path:
    return scans_root / scene_id / f"{scene_id}{file_type}"


def expected_label_map_files(scannet_root: Path) -> list[Path]:
    return [scannet_root / name for name in LABEL_MAP_CANDIDATES]


def label_map_present(scannet_root: Path) -> bool:
    return any(path.exists() for path in expected_label_map_files(scannet_root))


def run_command(cmd: list[str]) -> int:
    print(" ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


def download_label_map(
    *,
    python_exe: str,
    downloader: Path,
    scannet_root: Path,
) -> bool:
    print("\n============================================================")
    print("Downloading ScanNet label mapping files")
    print("============================================================")

    cmd = [
        python_exe,
        str(downloader),
        "-o",
        str(scannet_root),
        "--label_map",
    ]

    code = run_command(cmd)

    if code == 0 and label_map_present(scannet_root):
        print("[OK] Label map is present.")
        return True

    print("[WARN] Label map missing or download failed.")
    return False


def check_scene_file(scene_id: str, scans_root: Path, item: ScanNetFile) -> bool:
    path = expected_scene_file(scene_id, scans_root, item.file_type)
    if path.exists():
        print(f"[OK] {scene_id}: {item.file_type} ({item.description})")
        return True

    print(f"[MISSING] {scene_id}: {item.file_type} ({item.description})")
    return False


def download_scene_file(
    *,
    python_exe: str,
    downloader: Path,
    scans_root: Path,
    scene_id: str,
    item: ScanNetFile,
) -> bool:
    path = expected_scene_file(scene_id, scans_root, item.file_type)

    if path.exists():
        print(f"[SKIP] {scene_id}: {item.file_type} already exists")
        return True

    cmd = [
        python_exe,
        str(downloader),
        "-o",
        str(scans_root),
        "--id",
        scene_id,
        "--type",
        item.file_type,
        "--skip_existing",
    ]

    code = run_command(cmd)

    if code == 0 and path.exists():
        print(f"[OK] Downloaded {scene_id}: {item.file_type}")
        return True

    print(f"[MISSING-AFTER-DOWNLOAD] {scene_id}: {item.file_type} ({item.description})")
    return False


def unzip_scene_archives(scene_dir: Path) -> list[str]:
    zip_files = sorted(scene_dir.glob("*_2d-*.zip"))
    extracted: list[str] = []

    if not zip_files:
        print(f"[UNZIP] No 2D archives found in {scene_dir}")
        return extracted

    for zip_path in zip_files:
        print(f"[UNZIP] {zip_path}")
        extracted.append(str(zip_path))

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(scene_dir)

    return extracted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check or download all ScanNet files for the 50 OCC3D scenes."
    )

    parser.add_argument(
        "--scene-list",
        default="splits/scenes_all_50.txt",
        help="Text file containing one ScanNet scene id per line.",
    )
    parser.add_argument(
        "--scannet-root",
        default="scannet",
        help="Local ScanNet root folder. Default: scannet",
    )
    parser.add_argument(
        "--scans-root",
        default=None,
        help="Output folder for scene directories. Default: <scannet-root>/scans",
    )
    parser.add_argument(
        "--downloader",
        default=None,
        help="Path to official download-scannet.py. Default: <scannet-root>/download-scannet.py",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check whether all expected files exist. Do not download.",
    )
    parser.add_argument(
        "--skip-label-map",
        action="store_true",
        help="Skip checking/downloading ScanNet label mapping files.",
    )
    parser.add_argument(
        "--no-unzip-archives",
        dest="unzip_archives",
        action="store_false",
        help="Do not unzip downloaded 2D label/instance ZIP files.",
    )
    parser.set_defaults(unzip_archives=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    scene_list_path = Path(args.scene_list)
    scannet_root = Path(args.scannet_root)
    scans_root = Path(args.scans_root) if args.scans_root else scannet_root / "scans"
    downloader = find_downloader(scannet_root, args.downloader)
    scenes = read_scene_list(scene_list_path)

    scans_root.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    mode = "CHECK ONLY" if args.check_only else "DOWNLOAD MISSING"

    print("============================================================")
    print("OCC3D ScanNet 50-scene dataset acquisition")
    print("============================================================")
    print(f"Mode                : {mode}")
    print(f"Scene list          : {scene_list_path}")
    print(f"Number of scenes    : {len(scenes)}")
    print(f"ScanNet root        : {scannet_root}")
    print(f"Scans output root   : {scans_root}")
    print(f"Downloader          : {downloader}")
    print(f"Unzip archives      : {args.unzip_archives}")
    print("File policy         : check/download all supported per-scene ScanNet file types")

    summary: dict[str, object] = {
        "config": {
            "mode": mode,
            "scene_list": str(scene_list_path),
            "num_scenes": len(scenes),
            "scannet_root": str(scannet_root),
            "scans_root": str(scans_root),
            "downloader": str(downloader),
            "file_types": [item.file_type for item in ALL_SCAN_FILE_TYPES],
            "unzip_archives": args.unzip_archives,
        },
        "label_map": {},
        "scenes": {},
        "missing_files": [],
        "missing_scenes": [],
    }

    missing_files: list[str] = []
    missing_scenes: set[str] = set()

    if not args.skip_label_map:
        if args.check_only:
            ok = label_map_present(scannet_root)
            summary["label_map"] = {
                "ok": ok,
                "checked_paths": [str(p) for p in expected_label_map_files(scannet_root)],
            }
            if ok:
                print("[OK] Label map exists.")
            else:
                print("[MISSING] Label map file not found.")
                missing_files.append("label_map")
        else:
            ok = download_label_map(
                python_exe=sys.executable,
                downloader=downloader,
                scannet_root=scannet_root,
            )
            summary["label_map"] = {"ok": ok}
            if not ok:
                missing_files.append("label_map")

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")

        scene_dir = scans_root / scene_id
        scene_record: dict[str, object] = {
            "scene_dir": str(scene_dir),
            "files": {},
            "unzipped_archives": [],
        }

        if not scene_dir.exists():
            print(f"[MISSING-SCENE-DIR] {scene_dir}")
            missing_scenes.add(scene_id)

        for item in ALL_SCAN_FILE_TYPES:
            if args.check_only:
                ok = check_scene_file(scene_id, scans_root, item)
            else:
                ok = download_scene_file(
                    python_exe=sys.executable,
                    downloader=downloader,
                    scans_root=scans_root,
                    scene_id=scene_id,
                    item=item,
                )

            scene_record["files"][item.file_type] = {
                "ok": ok,
                "description": item.description,
                "path": str(expected_scene_file(scene_id, scans_root, item.file_type)),
            }

            if not ok:
                missing_files.append(f"{scene_id}:{item.file_type}")
                missing_scenes.add(scene_id)

        if (not args.check_only) and args.unzip_archives:
            scene_record["unzipped_archives"] = unzip_scene_archives(scene_dir)

        summary["scenes"][scene_id] = scene_record

    summary["missing_files"] = missing_files
    summary["missing_scenes"] = sorted(missing_scenes)

    summary_path = Path("logs/download_scannet50_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Dataset acquisition step finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if missing_scenes:
        print("\nMissing/incomplete scenes:")
        for scene_id in sorted(missing_scenes):
            print(f"  - {scene_id}")

    if missing_files:
        print("\nMissing files:")
        for item in missing_files:
            print(f"  - {item}")

        if args.check_only:
            print("\nCHECK FAILED: some expected files are missing.")
        else:
            print("\nDOWNLOAD FINISHED WITH MISSING FILES: check warnings above.")

        raise SystemExit(1)

    print("All listed scenes and expected files are present.")


if __name__ == "__main__":
    main()