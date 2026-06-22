#!/usr/bin/env python3
"""
Generate a fresh OCC3D geometry + SegFormer final report.

This writes:
    reports/final_report.md

It reads available local result artifacts from:
    results/occ3d_aggregate/
    results/occ3d_aggregate_segformer_ade/
    results/occ3d_aggregate_segformer_ft_test/
    results/segformer_2d_eval/

Missing files are reported as N/A instead of failing.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


MESH_VARIANTS = [
    "single_poisson",
    "single_poisson_trimmed",
    "semantic_mesh",
    "semantic_mesh_trimmed",
]

CLASS_NAMES_5 = ["floor", "wall", "ceiling", "platform", "object"]
CLASS_NAMES_6 = ["floor", "wall", "ceiling", "platform", "object", "unknown"]


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def read_split(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def safe_get(obj: Any, keys: list[str], default=None):
    cur = obj
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "N/A"


def fmt_cm(value, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "N/A"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def result_path_status(path: Path) -> str:
    return "found" if path.exists() else "missing"


def mesh_rows(title: str, aggregate: dict[str, Any] | None) -> str:
    rows = []
    for variant in MESH_VARIANTS:
        block = safe_get(aggregate, ["mesh", variant], {}) or {}
        rows.append(
            [
                variant,
                block.get("n_scenes", "N/A"),
                fmt(block.get("mean_f1")),
                fmt_cm(block.get("mean_acc_cm")),
                fmt_cm(block.get("mean_comp_cm")),
                fmt_cm(block.get("mean_chamfer_cm")),
            ]
        )

    return (
        f"### {title}\n\n"
        + md_table(
            ["Variant", "Scenes", "F1", "Accuracy cm", "Completeness cm", "Chamfer cm"],
            rows,
        )
    )


def semantic_aggregate_row(name: str, aggregate: dict[str, Any] | None) -> list[str]:
    block = safe_get(aggregate, ["semantics"], {}) or {}
    return [
        name,
        block.get("n_scenes", "N/A"),
        fmt(block.get("mean_overall_accuracy")),
        fmt(block.get("mean_iou")),
        fmt(block.get("mean_iou_floor")),
        fmt(block.get("mean_iou_wall")),
        fmt(block.get("mean_iou_ceiling")),
        fmt(block.get("mean_iou_platform")),
        fmt(block.get("mean_iou_object")),
        fmt(block.get("mean_iou_unknown")),
    ]


def navigation_row(name: str, aggregate: dict[str, Any] | None) -> list[str]:
    block = safe_get(aggregate, ["navigation"], {}) or {}
    return [
        name,
        block.get("n_scenes", "N/A"),
        fmt(block.get("mean_risky_path_length_m"), 3),
        fmt(block.get("mean_naive_path_length_m"), 3),
        fmt(block.get("mean_extra_path_length_m"), 3),
        fmt(block.get("mean_risky_occluded_cells"), 2),
        fmt(block.get("mean_naive_occluded_cells"), 2),
        fmt(block.get("mean_occluded_cell_reduction"), 2),
    ]


def segformer_2d_row(name: str, summary: dict[str, Any] | None) -> list[str]:
    block = safe_get(summary, ["global_metrics"], {}) or {}
    cfg = safe_get(summary, ["config"], {}) or {}
    return [
        name,
        cfg.get("scene_list", "N/A"),
        cfg.get("frame_stride", "N/A"),
        fmt(block.get("overall_accuracy")),
        fmt(block.get("mean_iou")),
        fmt(block.get("mean_f1")),
        fmt(block.get("pred_unknown_rate")),
        block.get("valid_pixels", "N/A"),
    ]


def command_block(text: str) -> str:
    return "```bash\n" + text.strip() + "\n```"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/final_report.md"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/geometry_sparse_stride10"))
    parser.add_argument("--ade-aggregate", type=Path, default=Path("results/occ3d_aggregate_segformer_ade/final_aggregate_summary.json"))
    parser.add_argument("--ade-aggregate-fallback", type=Path, default=Path("results/occ3d_aggregate/final_aggregate_summary.json"))
    parser.add_argument("--ft-aggregate", type=Path, default=Path("results/occ3d_aggregate_segformer_ft_test/final_aggregate_summary.json"))
    parser.add_argument("--visuals-root", type=Path, default=Path("results/occ3d_visuals"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.exists() and not args.force:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = args.output.with_suffix(f".backup_{stamp}.md")
        shutil.copy2(args.output, backup)
        print(f"[backup] existing report copied to {backup}")

    ade_aggregate = load_json(args.ade_aggregate)
    ade_aggregate_path = args.ade_aggregate
    if ade_aggregate is None:
        ade_aggregate = load_json(args.ade_aggregate_fallback)
        ade_aggregate_path = args.ade_aggregate_fallback

    ft_aggregate = load_json(args.ft_aggregate)

    ade_val_stride10 = load_json(Path("results/segformer_2d_eval/ade_b4_val_stride10/summary.json"))
    ade_val_full = load_json(Path("results/segformer_2d_eval/ade_b4_val_full/summary.json"))
    ade_test_full = load_json(Path("results/segformer_2d_eval/ade_b4_test_full/summary.json"))

    ft_val_full = load_json(Path("results/segformer_2d_eval/segformer_b4_occ3d5_val_full/summary.json"))
    ft_test_full = load_json(Path("results/segformer_2d_eval/segformer_b4_occ3d5_test_full/summary.json"))

    scenes_all = read_split(Path("splits/scenes_all_50.txt"))
    train_scenes = read_split(Path("splits/train_34.txt"))
    val_scenes = read_split(Path("splits/val_8.txt"))
    test_scenes = read_split(Path("splits/test_8.txt"))

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []

    lines.append("# OCC3D Final Report — Geometry and SegFormer Reproducibility\n")
    lines.append(f"Generated: `{generated}`\n")
    lines.append(
        "This report summarizes the fresh reproducibility implementation for the "
        "geometry, occupancy, SegFormer, semantic split/merge, fine-tuning, navigation, "
        "aggregation, and visualization pipeline. Pointcept/PTv3 experiments are treated "
        "as optional and are not required for the main submission path.\n"
    )

    lines.append("## 1. Scope\n")
    lines.append(
        "The submitted reproducibility pipeline focuses on ScanNet RGB-D scenes with sparse depth "
        "anchors and SegFormer-based semantic labeling. The implemented stages are:\n"
    )
    lines.append(
        "- ScanNet file download/check wrapper and `.sens` extraction.\n"
        "- Sparse-depth geometry reconstruction using approximately 500 valid depth pixels per frame.\n"
        "- 3D occupancy generation with free / occupied / occluded states.\n"
        "- Visibility-aware Poisson mesh trimming.\n"
        "- SegFormer ADE semantic projection to the reconstructed 3D cloud.\n"
        "- Semantic split/merge mesh ablation.\n"
        "- Risk-aware navigation compared with a naive unknown-as-free policy.\n"
        "- SegFormer 5-class fine-tuning and validation/test evaluation.\n"
        "- Result aggregation and final visualization generation.\n"
    )

    lines.append("## 2. Environment and repository setup\n")
    lines.append("Recommended environment:\n")
    lines.append(command_block("""
python3.11 -m venv occ_env
source occ_env/bin/activate
pip install --upgrade pip
pip install -r requirements_main.txt
"""))

    lines.append(
        "The project was organized so that semantic mappings are centralized in "
        "`semantics/class_mapping.py`, while `config.py` stores paths and numeric runtime "
        "hyperparameters only.\n"
    )

    lines.append("## 3. Dataset and split protocol\n")
    lines.append(
        "The project uses 50 ScanNet scenes. ScanNet data is not redistributed in the repository. "
        "Users must obtain ScanNet through the official ScanNet terms and place the official "
        "`download-scannet.py` downloader locally.\n"
    )
    lines.append(
        md_table(
            ["Split", "File", "Number of scenes"],
            [
                ["All scenes", "`splits/scenes_all_50.txt`", len(scenes_all)],
                ["Train", "`splits/train_34.txt`", len(train_scenes)],
                ["Validation", "`splits/val_8.txt`", len(val_scenes)],
                ["Test", "`splits/test_8.txt`", len(test_scenes)],
            ],
        )
    )
    lines.append("")

    lines.append("Validation scenes are used for model selection. Test scenes are used for final reporting.\n")

    lines.append("## 4. Reproducibility command flow\n")

    lines.append("### 4.1 Download ScanNet scene files\n")
    lines.append(command_block("python scripts/download_scannet50.py"))

    lines.append("### 4.2 Extract `.sens` files\n")
    lines.append(command_block("python scripts/extract_sens.py"))

    lines.append("### 4.3 Geometry reconstruction\n")
    lines.append(command_block("""
python scripts/reconstruct_geometry.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --frame-stride 10
"""))

    lines.append("### 4.4 Occupancy generation\n")
    lines.append(command_block("""
python scripts/generate_occupancy.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --frame-stride 10
"""))

    lines.append("### 4.5 Visibility-trimmed mesh generation\n")
    lines.append(command_block("""
python scripts/trim_visibility_mesh.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10
"""))

    lines.append("### 4.6 SegFormer ADE projection to 3D\n")
    lines.append(command_block("""
python segformer/project_segformer_semantics.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --frame-stride 10
"""))

    lines.append("### 4.7 Semantic split/merge mesh ablation\n")
    lines.append(command_block("""
python meshing/build_semantic_meshes.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --labels-name point_labels.npy
"""))

    lines.append("### 4.8 Navigation evaluation\n")
    lines.append(command_block("""
python nav/evaluate_navigation.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10
"""))

    lines.append("### 4.9 Aggregate results\n")
    lines.append(command_block("""
python scripts/aggregate_results.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --results-root results/occ3d_aggregate
"""))

    lines.append("### 4.10 Generate visualizations\n")
    lines.append(command_block("""
python scripts/make_final_visuals.py \\
  --scene-list splits/scenes_all_50.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --results-root results/occ3d_visuals
"""))

    lines.append("## 5. Methods\n")

    lines.append("### 5.1 Sparse-depth geometry reconstruction\n")
    lines.append(
        "For each scene, RGB-D frames are loaded with ScanNet intrinsics and camera poses. "
        "A sparse set of valid depth pixels is sampled from each keyframe and unprojected into "
        "world coordinates. The fused sparse point cloud is voxel-downsampled, cleaned with "
        "statistical outlier removal, normal-estimated, and meshed with Poisson reconstruction. "
        "This creates the geometry baseline `single_poisson_mesh.ply`.\n"
    )

    lines.append("### 5.2 Occupancy and visibility trimming\n")
    lines.append(
        "The reconstructed cloud defines a 3D voxel grid. Depth frames are used for ray-carving, "
        "and each voxel is labeled as free, occupied, or occluded/unknown. The 3D grid is also "
        "collapsed into a robot-height 2.5D navigation grid. The Poisson mesh is then visibility-"
        "trimmed by removing filled mesh vertices that fall in known-free space, producing "
        "`single_poisson_mesh_trimmed.ply`.\n"
    )

    lines.append("### 5.3 SegFormer ADE semantic baseline\n")
    lines.append(
        "The ADE-pretrained SegFormer-B4 model is run on RGB frames. ADE class IDs are mapped to "
        "the OCC3D six-class taxonomy using `semantics/class_mapping.py`. Semantic labels are then "
        "projected to the reconstructed 3D cloud using camera projection and depth consistency, "
        "followed by point-wise voting.\n"
    )

    lines.append("### 5.4 Semantic split/merge mesh ablation\n")
    lines.append(
        "The semantic split/merge ablation separates the labeled point cloud by class. Structural "
        "classes such as floor, wall, and ceiling are fit with RANSAC planes, while platform and "
        "object points are clustered with DBSCAN and meshed independently. The class-specific meshes "
        "are merged and optionally visibility-trimmed. This ablation tests whether semantic-aware "
        "meshing improves or degrades geometry relative to the single-Poisson baseline.\n"
    )

    lines.append("### 5.5 SegFormer fine-tuning\n")
    lines.append(
        "SegFormer-B4 is fine-tuned on the OCC3D five-class indoor taxonomy: floor, wall, ceiling, "
        "platform, and object. Unknown/unmapped pixels are ignored using label `255`. Training uses "
        "`train_34`, validation uses `val_8`, and final evaluation uses `test_8`.\n"
    )

    lines.append("Fine-tuning command:\n")
    lines.append(command_block("""
python segformer/finetune_segformer_5class.py \\
  --epochs 20 \\
  --train-frame-stride 2 \\
  --val-frame-stride 5 \\
  --batch-size 16 \\
  --grad-accum-steps 1 \\
  --lr 7.5e-5 \\
  --run-name segformer_b4_occ3d5_bs16 \\
  --amp
"""))

    lines.append("Fine-tuned test evaluation command:\n")
    lines.append(command_block("""
OCC3D_SEGFORMER_MODEL=checkpoints/segformer_5class/segformer_b4_occ3d5_bs16/best \\
python segformer/evaluate_segformer_2d.py \\
  --scene-list splits/test_8.txt \\
  --frame-stride 1 \\
  --run-name segformer_b4_occ3d5_test_full \\
  --force-2d
"""))

    lines.append("Fine-tuned 3D reprojection command:\n")
    lines.append(command_block("""
OCC3D_SEGFORMER_MODEL=checkpoints/segformer_5class/segformer_b4_occ3d5_bs16/best \\
python segformer/project_segformer_semantics.py \\
  --scene-list splits/test_8.txt \\
  --output-root outputs/geometry_sparse_stride10 \\
  --frame-stride 10 \\
  --force \\
  --force-2d
"""))

    lines.append("### 5.6 Navigation\n")
    lines.append(
        "The 2.5D occupancy grid is converted into two cost maps: a risk-aware map where occluded "
        "cells are high-cost but traversable, and a naive map where occluded cells are treated as free. "
        "A* is run on both maps to compare path length and the number of occluded cells crossed.\n"
    )

    lines.append("## 6. Available result artifact status\n")
    lines.append(
        md_table(
            ["Artifact", "Path", "Status"],
            [
                ["ADE aggregate", str(ade_aggregate_path), result_path_status(ade_aggregate_path)],
                ["Fine-tuned aggregate", str(args.ft_aggregate), result_path_status(args.ft_aggregate)],
                ["ADE val stride-10 2D", "results/segformer_2d_eval/ade_b4_val_stride10/summary.json", result_path_status(Path("results/segformer_2d_eval/ade_b4_val_stride10/summary.json"))],
                ["ADE val full 2D", "results/segformer_2d_eval/ade_b4_val_full/summary.json", result_path_status(Path("results/segformer_2d_eval/ade_b4_val_full/summary.json"))],
                ["ADE test full 2D", "results/segformer_2d_eval/ade_b4_test_full/summary.json", result_path_status(Path("results/segformer_2d_eval/ade_b4_test_full/summary.json"))],
                ["Fine-tuned val full 2D", "results/segformer_2d_eval/segformer_b4_occ3d5_val_full/summary.json", result_path_status(Path("results/segformer_2d_eval/segformer_b4_occ3d5_val_full/summary.json"))],
                ["Fine-tuned test full 2D", "results/segformer_2d_eval/segformer_b4_occ3d5_test_full/summary.json", result_path_status(Path("results/segformer_2d_eval/segformer_b4_occ3d5_test_full/summary.json"))],
            ],
        )
    )
    lines.append("")

    lines.append("## 7. Results\n")

    lines.append("### 7.1 SegFormer 2D semantic results\n")
    lines.append(
        md_table(
            ["Run", "Scene list", "Frame stride", "oAcc", "mIoU", "mF1", "Pred unknown rate", "Valid pixels"],
            [
                segformer_2d_row("ADE B4 val stride-10", ade_val_stride10),
                segformer_2d_row("ADE B4 val full", ade_val_full),
                segformer_2d_row("ADE B4 test full", ade_test_full),
                segformer_2d_row("Fine-tuned B4 val full", ft_val_full),
                segformer_2d_row("Fine-tuned B4 test full", ft_test_full),
            ],
        )
    )
    lines.append("")

    lines.append("### 7.2 Mesh geometry and semantic mesh ablations\n")
    lines.append(mesh_rows("ADE / baseline aggregate", ade_aggregate))
    lines.append("")
    lines.append(mesh_rows("Fine-tuned SegFormer test aggregate", ft_aggregate))
    lines.append("")

    lines.append("### 7.3 3D semantic projection aggregate\n")
    lines.append(
        md_table(
            [
                "Run",
                "Scenes",
                "oAcc",
                "mIoU",
                "IoU floor",
                "IoU wall",
                "IoU ceiling",
                "IoU platform",
                "IoU object",
                "IoU unknown",
            ],
            [
                semantic_aggregate_row("ADE / baseline", ade_aggregate),
                semantic_aggregate_row("Fine-tuned SegFormer test", ft_aggregate),
            ],
        )
    )
    lines.append("")

    lines.append("### 7.4 Navigation aggregate\n")
    lines.append(
        md_table(
            [
                "Run",
                "Scenes",
                "Risk-aware path m",
                "Naive path m",
                "Extra path m",
                "Risk-aware occluded cells",
                "Naive occluded cells",
                "Occluded-cell reduction",
            ],
            [
                navigation_row("ADE / baseline", ade_aggregate),
                navigation_row("Fine-tuned SegFormer test", ft_aggregate),
            ],
        )
    )
    lines.append("")

    lines.append("## 8. Interpretation\n")
    lines.append(
        "- The stable geometry path is the sparse-depth single-Poisson reconstruction followed by "
        "visibility-aware trimming. This is the geometry result that should be used as the main "
        "geometry baseline unless an ablation explicitly compares semantic meshes.\n"
        "- The semantic split/merge mesh is an ablation. It can improve semantic structure in some "
        "cases, but it can also degrade geometry if 3D semantic labels are noisy. Therefore, it is "
        "reported separately rather than silently replacing the single-Poisson trimmed geometry.\n"
        "- SegFormer fine-tuning is evaluated first in 2D on all validation/test frames and then "
        "optionally reprojected to 3D. The 2D and 3D semantic metrics should not be conflated, "
        "because 2D-to-3D projection can introduce calibration and voting errors.\n"
        "- Navigation uses occupancy, not semantic labels. Therefore navigation results are stable "
        "as long as the geometry and occupancy grids are unchanged.\n"
    )

    lines.append("## 9. Main output locations\n")
    lines.append(
        md_table(
            ["Output type", "Path"],
            [
                ["Geometry cloud", "`outputs/geometry_sparse_stride10/<scene>/geometry/baseline_sparse_only.ply`"],
                ["Single Poisson mesh", "`outputs/geometry_sparse_stride10/<scene>/mesh/single_poisson_mesh.ply`"],
                ["Visibility-trimmed mesh", "`outputs/geometry_sparse_stride10/<scene>/mesh/single_poisson_mesh_trimmed.ply`"],
                ["3D occupancy", "`outputs/geometry_sparse_stride10/<scene>/occupancy/grid_3d.npz`"],
                ["2.5D occupancy", "`outputs/geometry_sparse_stride10/<scene>/occupancy/grid_2p5d.npz`"],
                ["3D semantic labels", "`outputs/geometry_sparse_stride10/<scene>/semantics/point_labels.npy`"],
                ["Semantic mesh", "`outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh.ply`"],
                ["Trimmed semantic mesh", "`outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh_trimmed.ply`"],
                ["Navigation metrics", "`outputs/geometry_sparse_stride10/<scene>/navigation/navigation_eval.json`"],
                ["Aggregate CSV/JSON", "`results/occ3d_aggregate*/`"],
                ["Visual panels", "`results/occ3d_visuals*/`"],
            ],
        )
    )
    lines.append("")

    lines.append("## 10. Known limitations and future work\n")
    lines.append(
        "- 2D-to-3D semantic projection remains sensitive to RGB/depth calibration and depth "
        "consistency thresholds. Diagnostic scripts are kept for projection calibration sweeps and "
        "oracle checks.\n"
        "- Semantic split/merge meshing is intentionally reported as an ablation because semantic "
        "label noise can cause geometry fragmentation or overfitting to incorrect class regions.\n"
        "- Pointcept/PTv3 experiments are separated from this report and can be added later as a "
        "separate 3D semantic backend comparison.\n"
        "- Future improvements include better depth/color alignment, confidence-weighted semantic "
        "voting, temporal smoothing, and learned 3D semantic refinement.\n"
    )

    report = "\n".join(lines).rstrip() + "\n"
    args.output.write_text(report)

    print(f"[ok] wrote {args.output}")


if __name__ == "__main__":
    main()
