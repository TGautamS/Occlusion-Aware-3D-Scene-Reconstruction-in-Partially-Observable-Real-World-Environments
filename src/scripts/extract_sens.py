#!/usr/bin/env python3
"""
Extract ScanNet .sens files into the directory layout expected by OCC3D.

Default batch usage:
    python scripts/extract_sens.py

This reads:
    splits/scenes_all_50.txt

and extracts each scene from:
    scannet/scans/<scene_id>/<scene_id>.sens

into:
    scannet/scans/<scene_id>/
        color/      0.jpg, 1.jpg, ...        RGB frames
        depth/      0.png, 1.png, ...        uint16 depth PNGs in millimeters
        pose/       0.txt, 1.txt, ...        4x4 camera-to-world matrices
        intrinsic/  intrinsic_color.txt
                    intrinsic_depth.txt
                    extrinsic_color.txt
                    extrinsic_depth.txt

Other examples:
    python scripts/extract_sens.py --check-only
    python scripts/extract_sens.py --scene-list splits/train_34.txt
    python scripts/extract_sens.py --scene-list splits/val_8.txt
    python scripts/extract_sens.py --scene-list splits/test_8.txt
    python scripts/extract_sens.py --force

This is a self-contained reimplementation of ScanNet's SensReader for
ScanNet v2 .sens format version 4.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


COMPRESSION_COLOR = {0: "raw", 1: "png", 2: "jpeg"}
COMPRESSION_DEPTH = {0: "raw_ushort", 1: "zlib_ushort", 2: "occi"}


def _unpack(f, fmt: str):
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise EOFError(f"Could not read {size} bytes for format {fmt!r}")
    return struct.unpack(fmt, data)


def _read_mat4(f) -> np.ndarray:
    return np.asarray(_unpack(f, "f" * 16), dtype=np.float32).reshape(4, 4)


class SensReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)

        with open(self.path, "rb") as f:
            (self.version,) = _unpack(f, "I")
            if self.version != 4:
                raise ValueError(f"Unsupported .sens version {self.version}; expected 4")

            (strlen,) = _unpack(f, "Q")
            self.sensor_name = f.read(strlen).decode("utf-8", errors="ignore")

            self.intrinsic_color = _read_mat4(f)
            self.extrinsic_color = _read_mat4(f)
            self.intrinsic_depth = _read_mat4(f)
            self.extrinsic_depth = _read_mat4(f)

            (color_compression_id,) = _unpack(f, "I")
            (depth_compression_id,) = _unpack(f, "I")

            if color_compression_id not in COMPRESSION_COLOR:
                raise ValueError(f"Unknown color compression id: {color_compression_id}")
            if depth_compression_id not in COMPRESSION_DEPTH:
                raise ValueError(f"Unknown depth compression id: {depth_compression_id}")

            self.color_compression = COMPRESSION_COLOR[color_compression_id]
            self.depth_compression = COMPRESSION_DEPTH[depth_compression_id]

            (self.color_width,) = _unpack(f, "I")
            (self.color_height,) = _unpack(f, "I")
            (self.depth_width,) = _unpack(f, "I")
            (self.depth_height,) = _unpack(f, "I")
            (self.depth_shift,) = _unpack(f, "f")

            (num_frames,) = _unpack(f, "Q")

            self.frames = []
            for _ in range(num_frames):
                pose = _read_mat4(f)
                _timestamp_color, _timestamp_depth = _unpack(f, "QQ")
                (color_num_bytes,) = _unpack(f, "Q")
                (depth_num_bytes,) = _unpack(f, "Q")

                color_bytes = f.read(color_num_bytes)
                depth_bytes = f.read(depth_num_bytes)

                if len(color_bytes) != color_num_bytes:
                    raise EOFError("Unexpected EOF while reading color frame bytes")
                if len(depth_bytes) != depth_num_bytes:
                    raise EOFError("Unexpected EOF while reading depth frame bytes")

                self.frames.append(
                    {
                        "pose": pose,
                        "color_bytes": color_bytes,
                        "depth_bytes": depth_bytes,
                    }
                )

    def decode_color(self, frame: dict) -> np.ndarray:
        color_bytes = frame["color_bytes"]

        if self.color_compression in {"jpeg", "png"}:
            return np.asarray(Image.open(io.BytesIO(color_bytes)).convert("RGB"))

        return np.frombuffer(color_bytes, dtype=np.uint8).reshape(
            self.color_height, self.color_width, 3
        )

    def decode_depth(self, frame: dict) -> np.ndarray:
        depth_bytes = frame["depth_bytes"]

        if self.depth_compression == "zlib_ushort":
            raw = zlib.decompress(depth_bytes)
            return np.frombuffer(raw, dtype=np.uint16).reshape(
                self.depth_height, self.depth_width
            )

        if self.depth_compression == "raw_ushort":
            return np.frombuffer(depth_bytes, dtype=np.uint16).reshape(
                self.depth_height, self.depth_width
            )

        raise NotImplementedError(
            f"Depth compression {self.depth_compression!r} is not supported"
        )


def read_scene_list(scene_list_path: Path) -> list[str]:
    if not scene_list_path.exists():
        raise FileNotFoundError(
            f"Scene list not found: {scene_list_path}\n"
            "Expected one scene id per line."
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


def expected_scene_paths(scans_root: Path, scene_id: str) -> dict[str, Path]:
    scene_dir = scans_root / scene_id
    return {
        "scene_dir": scene_dir,
        "sens": scene_dir / f"{scene_id}.sens",
        "color": scene_dir / "color",
        "depth": scene_dir / "depth",
        "pose": scene_dir / "pose",
        "intrinsic": scene_dir / "intrinsic",
        "intrinsic_color": scene_dir / "intrinsic" / "intrinsic_color.txt",
        "intrinsic_depth": scene_dir / "intrinsic" / "intrinsic_depth.txt",
        "extrinsic_color": scene_dir / "intrinsic" / "extrinsic_color.txt",
        "extrinsic_depth": scene_dir / "intrinsic" / "extrinsic_depth.txt",
    }


def count_files(path: Path, suffix: str) -> int:
    if not path.exists():
        return 0
    return len(list(path.glob(f"*{suffix}")))


def extraction_status(scans_root: Path, scene_id: str) -> dict[str, object]:
    paths = expected_scene_paths(scans_root, scene_id)

    color_count = count_files(paths["color"], ".jpg")
    depth_count = count_files(paths["depth"], ".png")
    pose_count = count_files(paths["pose"], ".txt")

    missing: list[str] = []

    if not paths["scene_dir"].exists():
        missing.append("scene_dir")
    if not paths["sens"].exists():
        missing.append(f"{scene_id}.sens")
    for folder_name in ["color", "depth", "pose", "intrinsic"]:
        if not paths[folder_name].exists():
            missing.append(f"{folder_name}/")

    for file_name in [
        "intrinsic_color",
        "intrinsic_depth",
        "extrinsic_color",
        "extrinsic_depth",
    ]:
        if not paths[file_name].exists():
            missing.append(paths[file_name].name)

    if color_count == 0:
        missing.append("color/*.jpg")
    if depth_count == 0:
        missing.append("depth/*.png")
    if pose_count == 0:
        missing.append("pose/*.txt")

    if color_count and depth_count and pose_count:
        if not (color_count == depth_count == pose_count):
            missing.append(
                f"frame_count_mismatch color={color_count}, depth={depth_count}, pose={pose_count}"
            )

    ok = len(missing) == 0

    return {
        "ok": ok,
        "missing": missing,
        "color_count": color_count,
        "depth_count": depth_count,
        "pose_count": pose_count,
        "scene_dir": str(paths["scene_dir"]),
        "sens": str(paths["sens"]),
    }


def extract_one_scene(sens_path: Path, out_dir: Path, force: bool = False) -> dict[str, object]:
    if not sens_path.exists():
        raise FileNotFoundError(f"Missing .sens file: {sens_path}")

    before_status = extraction_status(out_dir.parent, out_dir.name)

    if before_status["ok"] and not force:
        print(f"[SKIP] Already extracted: {out_dir}")
        return {
            "status": "skipped_existing",
            "frames_written": before_status["color_count"],
            "output_dir": str(out_dir),
        }

    print(f"Reading {sens_path} ...")
    reader = SensReader(sens_path)
    num_frames = len(reader.frames)

    print(f"  sensor={reader.sensor_name}")
    print(f"  frames={num_frames}")
    print(f"  color={reader.color_width}x{reader.color_height} ({reader.color_compression})")
    print(f"  depth={reader.depth_width}x{reader.depth_height} ({reader.depth_compression})")
    print(f"  depth_shift={reader.depth_shift}")

    for subdir in ("color", "depth", "pose", "intrinsic"):
        (out_dir / subdir).mkdir(parents=True, exist_ok=True)

    np.savetxt(
        out_dir / "intrinsic" / "intrinsic_color.txt",
        reader.intrinsic_color,
        fmt="%.10f",
    )
    np.savetxt(
        out_dir / "intrinsic" / "intrinsic_depth.txt",
        reader.intrinsic_depth,
        fmt="%.10f",
    )
    np.savetxt(
        out_dir / "intrinsic" / "extrinsic_color.txt",
        reader.extrinsic_color,
        fmt="%.10f",
    )
    np.savetxt(
        out_dir / "intrinsic" / "extrinsic_depth.txt",
        reader.extrinsic_depth,
        fmt="%.10f",
    )

    for i, frame in enumerate(reader.frames):
        if i % 100 == 0:
            print(f"  writing frame {i}/{num_frames} ...")

        color = reader.decode_color(frame)
        depth = reader.decode_depth(frame)

        Image.fromarray(color).save(out_dir / "color" / f"{i}.jpg", quality=90)
        Image.fromarray(depth).save(out_dir / "depth" / f"{i}.png")
        np.savetxt(out_dir / "pose" / f"{i}.txt", frame["pose"], fmt="%.10f")

    print(f"Done. Output in {out_dir}")
    print(f"  {num_frames} frames written")

    return {
        "status": "extracted",
        "frames_written": num_frames,
        "output_dir": str(out_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract ScanNet .sens files for the OCC3D scene splits."
    )

    parser.add_argument(
        "--scene-list",
        default="splits/scenes_all_50.txt",
        help="Scene split text file. Default: splits/scenes_all_50.txt",
    )
    parser.add_argument(
        "--scannet-root",
        default="scannet",
        help="ScanNet root directory. Default: scannet",
    )
    parser.add_argument(
        "--scans-root",
        default=None,
        help="Scene directory root. Default: <scannet-root>/scans",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check whether color/depth/pose/intrinsic extraction exists.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if color/depth/pose/intrinsic already exist.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately when a scene extraction fails.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    scene_list_path = Path(args.scene_list)
    scannet_root = Path(args.scannet_root)
    scans_root = Path(args.scans_root) if args.scans_root else scannet_root / "scans"

    scenes = read_scene_list(scene_list_path)
    Path("logs").mkdir(exist_ok=True)

    mode = "CHECK ONLY" if args.check_only else "EXTRACT"

    print("============================================================")
    print("OCC3D ScanNet .sens extraction")
    print("============================================================")
    print(f"Mode             : {mode}")
    print(f"Scene list       : {scene_list_path}")
    print(f"Number of scenes : {len(scenes)}")
    print(f"ScanNet root     : {scannet_root}")
    print(f"Scans root       : {scans_root}")
    print(f"Force re-extract : {args.force}")

    summary: dict[str, object] = {
        "config": {
            "mode": mode,
            "scene_list": str(scene_list_path),
            "num_scenes": len(scenes),
            "scannet_root": str(scannet_root),
            "scans_root": str(scans_root),
            "force": args.force,
        },
        "scenes": {},
        "missing_or_incomplete_scenes": [],
        "failed_scenes": [],
    }

    missing_or_incomplete: list[str] = []
    failed_scenes: list[str] = []

    for scene_id in scenes:
        print("\n============================================================")
        print(f"Scene: {scene_id}")
        print("============================================================")

        paths = expected_scene_paths(scans_root, scene_id)
        sens_path = paths["sens"]
        scene_dir = paths["scene_dir"]

        try:
            if args.check_only:
                status = extraction_status(scans_root, scene_id)
                summary["scenes"][scene_id] = status

                if status["ok"]:
                    print(
                        f"[OK] {scene_id}: extracted "
                        f"color={status['color_count']}, "
                        f"depth={status['depth_count']}, "
                        f"pose={status['pose_count']}"
                    )
                else:
                    print(f"[MISSING/INCOMPLETE] {scene_id}: {status['missing']}")
                    missing_or_incomplete.append(scene_id)

                continue

            result = extract_one_scene(
                sens_path=sens_path,
                out_dir=scene_dir,
                force=args.force,
            )
            status_after = extraction_status(scans_root, scene_id)

            summary["scenes"][scene_id] = {
                "result": result,
                "status_after": status_after,
            }

            if not status_after["ok"]:
                print(f"[MISSING/INCOMPLETE AFTER EXTRACTION] {scene_id}")
                print(status_after["missing"])
                missing_or_incomplete.append(scene_id)

        except Exception as exc:
            print(f"[ERROR] {scene_id}: {exc}")
            failed_scenes.append(scene_id)
            summary["scenes"][scene_id] = {
                "error": str(exc),
                "sens_path": str(sens_path),
                "scene_dir": str(scene_dir),
            }

            if args.stop_on_error:
                raise

    summary["missing_or_incomplete_scenes"] = missing_or_incomplete
    summary["failed_scenes"] = failed_scenes

    summary_path = Path("logs/extract_sens_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n============================================================")
    print("Extraction step finished")
    print("============================================================")
    print(f"Summary written to: {summary_path}")

    if missing_or_incomplete:
        print("\nMissing or incomplete scenes:")
        for scene_id in missing_or_incomplete:
            print(f"  - {scene_id}")

    if failed_scenes:
        print("\nFailed scenes:")
        for scene_id in failed_scenes:
            print(f"  - {scene_id}")

    if missing_or_incomplete or failed_scenes:
        raise SystemExit(1)

    print("All listed scenes have color/depth/pose/intrinsic extraction.")


if __name__ == "__main__":
    main()
