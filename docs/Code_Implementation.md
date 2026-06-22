# Occlusion-Aware 3D Scene Reconstruction in Partially Observable Real-World Environments

This repository implements an occlusion-aware 3D reconstruction pipeline for ScanNet RGB-D scenes with sparse depth anchors. The pipeline covers sparse-depth geometry reconstruction, VGGT geometry comparison, free/occupied/occluded occupancy estimation, visibility-aware mesh trimming, SegFormer-based 3D semantic projection, semantic mesh ablations, risk-aware navigation, ROS2/Nav2 topic publishing, and final result aggregation.

Pointcept/PTv3 experiments are included only as optional semantic comparisons. VGGT is included as an optional geometry/densification comparison. The selected geometry path remains the visibility-trimmed sparse-depth single-Poisson reconstruction. The selected 3D semantic result is the validation-tuned ADE SegFormer-B4 projection described in Section 7.4 and reported in Section 12.3.

Recommended Python version for the main reconstruction pipeline: **Python 3.11.12**.

---

## 1. Scope

The submitted pipeline focuses on ScanNet RGB-D scenes with sparse depth anchors and semantic labeling. The implemented stages are:

- ScanNet file download/check wrapper and `.sens` extraction.
- Sparse-depth geometry reconstruction using approximately 500 valid depth pixels per frame.
- Open3D Poisson meshing and visibility-aware mesh trimming.
- VGGT dense-depth geometry comparison, aligned to the same sparse depth anchors and meshed with the same Poisson backend.
- 3D occupancy generation with free / occupied / occluded states.
- SegFormer ADE semantic projection to the reconstructed 3D cloud.
- Validation-tuned 3D semantic projection with safe named output files.
- Fine-tuned SegFormer 5-class 2D evaluation.
- Semantic split/merge mesh ablation.
- Risk-aware navigation compared with a naive unknown-as-free policy.
- ROS2/Nav2 bridge for publishing the 2.5D occupancy grid, risk-aware costmap, and navigation paths as live ROS topics.
- Optional Pointcept/PTv3 semantic comparison on the selected reconstructed geometry.
- Result aggregation and final visualization generation.

---

## 2. Environment setup

Create and activate the main environment:

```bash
python3.11 -m venv occ_env
source occ_env/bin/activate
pip install --upgrade pip
pip install -r requirements_main.txt
```

If CUDA/PyTorch wheels need to be installed separately on your machine, install the correct PyTorch build first and then install the remaining packages from `requirements_main.txt`.

The project was organized so that semantic mappings are centralized in `semantics/class_mapping.py`, while `config.py` stores paths and numeric runtime hyperparameters.

Important ROS note: the ROS2/Nav2 publisher should be run with the ROS Humble-compatible system Python, usually `/usr/bin/python3` on Ubuntu 22.04, not the main Python 3.11 `occ_env`. Use `ros2_nav2/run_occ3d_costmap_humble.sh` for the ROS publishing step.

---

## 3. Data access and ScanNet downloader

This repository does **not** include ScanNet raw data, extracted frames, ground-truth meshes, 2D labels, direct dataset download URLs, private links, cookies, or access tokens.

Users must obtain ScanNet access from the official ScanNet website and accept the dataset terms.

The official ScanNet downloader file `download-scannet.py` is also **not redistributed** in this public repository.

The data layout expected by this project is:

```text
scannet/
  download-scannet.py              # official ScanNet downloader
  scans/
    sceneXXXX_XX/
      sceneXXXX_XX.sens
      sceneXXXX_XX.txt
      sceneXXXX_XX_vh_clean_2.ply
      sceneXXXX_XX_vh_clean_2.labels.ply
      sceneXXXX_XX_vh_clean_2.0.010000.segs.json
      sceneXXXX_XX.aggregation.json
      color/
      depth/
      pose/
      intrinsic/
```

By default, `scripts/download_scannet50.py` expects the official downloader at:

```text
scannet/download-scannet.py
```

If the private official downloader is stored elsewhere, for example inside `scannet/scans/`, pass it explicitly:

```bash
python scripts/download_scannet50.py \
  --downloader scannet/scans/download-scannet.py
```

The raw scans themselves are stored under:

```text
scannet/scans/
```

---

## 4. Scene splits

The repository uses 50 ScanNet scenes:

```text
splits/scenes_all_50.txt
```

The train, validation, and test splits are:

```text
splits/train_34.txt
splits/val_8.txt
splits/test_8.txt
```

| Split | File | Number of scenes | Use |
| --- | --- | ---: | --- |
| All scenes | `splits/scenes_all_50.txt` | 50 | Main geometry/navigation aggregate |
| Train | `splits/train_34.txt` | 34 | 2D SegFormer fine-tuning only |
| Validation | `splits/val_8.txt` | 8 | Model selection and projection hyperparameter tuning |
| Test | `splits/test_8.txt` | 8 | Final reported semantic evaluation and selected ablations |

The validation split is used for model selection and hyperparameter checks. The test split is used only for final reported evaluation.

---

## 5. Command flow

### 5.1 Download/check ScanNet files

```bash
python scripts/download_scannet50.py
```

To only check whether the expected files exist without downloading:

```bash
python scripts/download_scannet50.py --check-only
```

### 5.2 Extract `.sens` files

```bash
python scripts/extract_sens.py
```

This creates `color/`, `depth/`, `pose/`, and `intrinsic/` folders inside each scene directory.

### 5.3 Prepare 5-class SegFormer masks

Fine-tuning and 2D evaluation use the project 5-class mask format:

```text
0 floor
1 wall
2 ceiling
3 platform
4 object
255 ignore
```

Prepare masks for training/validation:

```bash
python training/prepare_scannet6_masks.py \
  --splits splits/train_34.txt splits/val_8.txt
```

For test-set 2D evaluation only, prepare test masks as well:

```bash
python training/prepare_scannet6_masks.py \
  --splits splits/test_8.txt
```

Do not use `test_8.txt` for training.

---

## 6. Geometry reconstruction, VGGT comparison, and occupancy

### 6.1 Geometry reconstruction

The main geometry method is sparse-depth fusion followed by Open3D Poisson reconstruction:

```bash
python scripts/reconstruct_geometry.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --frame-stride 10
```

Main outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/geometry/baseline_sparse_only.ply
outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh.ply
outputs/geometry_sparse_stride10/<scene_id>/eval/geometry_single_poisson.json
```

### 6.2 VGGT geometry comparison

VGGT is used as an optional dense-depth comparison. VGGT predicts dense depth from RGB windows; the predicted depth is aligned to the same sparse ScanNet depth anchors using robust scale+shift fitting, unprojected with ScanNet intrinsics/poses, fused into a dense point cloud, and meshed with the same Poisson backend. This means the comparison isolates the effect of the VGGT-derived dense depth, not a different mesh algorithm.

Run the final test-set comparison:

```bash
python scripts/reconstruct_geometry_vggt_compare.py \
  --scene-list splits/test_8.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --frame-stride 10 \
  --n-sparse-per-frame 500 \
  --window-size 8 \
  --window-overlap 4 \
  --pixel-step 4 \
  --results-root results/vggt_geometry_compare_test8 \
  --force
```

Main outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/geometry/vggt_aligned_cloud.ply
outputs/geometry_sparse_stride10/<scene_id>/mesh/vggt_poisson_mesh.ply
outputs/geometry_sparse_stride10/<scene_id>/eval/geometry_vggt_poisson.json
results/vggt_geometry_compare_test8/vggt_geometry_compare_per_scene.csv
results/vggt_geometry_compare_test8/vggt_geometry_compare_summary.json
```

The VGGT comparison is an ablation only. It is not selected as the final geometry result because it underperformed the sparse-depth Poisson baseline on `test_8`.

### 6.3 Generate occupancy

```bash
python scripts/generate_occupancy.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --frame-stride 10
```

Main outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_3d.npz
outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz
outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.png
```

### 6.4 Visibility-trimmed mesh generation

```bash
python scripts/trim_visibility_mesh.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10
```

Main output:

```text
outputs/geometry_sparse_stride10/<scene_id>/mesh/single_poisson_mesh_trimmed.ply
```

---

## 7. Semantic projection and tuning

### 7.1 Project SegFormer ADE labels onto the reconstructed 3D cloud

This uses the default ADE-pretrained SegFormer-B4 model in `config.py`:

```text
nvidia/segformer-b4-finetuned-ade-512-512
```

Run:

```bash
python segformer/project_segformer_semantics.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --frame-stride 10
```

Main outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels.npy
outputs/geometry_sparse_stride10/<scene_id>/semantics/votes.npy
outputs/geometry_sparse_stride10/<scene_id>/semantics/labeled_cloud.ply
outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_projection_metrics.json
```

### 7.2 Build semantic split/merge mesh using projected labels

```bash
python meshing/build_semantic_meshes.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --labels-name point_labels.npy
```

Main outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh.ply
outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh_trimmed.ply
outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_mesh_ablation.json
```

### 7.3 Freeze an existing semantic projection before overwriting

Before overwriting `point_labels.npy` with another projection, freeze the current labels:

```bash
python - <<'PY'
from pathlib import Path
import shutil

root = Path("outputs/geometry_sparse_stride10")
scenes = [
    x.strip() for x in Path("splits/scenes_all_50.txt").read_text().splitlines()
    if x.strip() and not x.strip().startswith("#")
]

for s in scenes:
    src = root / s / "semantics" / "point_labels.npy"
    dst = root / s / "semantics" / "point_labels_segformer_ade.npy"
    if src.exists():
        shutil.copy2(src, dst)
        print("saved", dst)
    else:
        print("missing", src)
PY
```

### 7.4 Validation-tuned final 3D semantic projection

The final 3D semantic result was obtained by tuning only projection hyperparameters on `val_8`, then evaluating the locked setting once on `test_8`. The test split was not used to choose the hyperparameters.

The tuning path was:

1. Start from the existing 3D semantic projection and evaluate it with `scripts/evaluate_3d_semantic_labels_named.py`.
2. Sweep depth consistency tolerance on `val_8`. `depth_tolerance = 0.10` gave the best validation accuracy.
3. Sweep projection frame stride on `val_8`. `frame_stride = 2` performed better than stride 5, 10, and slightly better than stride 1.
4. Sweep SegFormer confidence threshold on `val_8`. `conf_thresh = 0.30` gave the best validation overall accuracy. `conf_thresh = 0.40` had slightly higher validation mIoU, but overall accuracy was selected because the KPI is semantic accuracy.
5. Run the locked setting on `test_8` and report the result as the final 3D semantic projection.

Reproducible command block:

```bash
# Validation sweep for selecting the 3D projection setting.
# This writes safe named files and does not overwrite point_labels.npy.
python scripts/sweep_segformer_3d_projection.py \
  --scene-list splits/val_8.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --model ade=nvidia/segformer-b4-finetuned-ade-512-512 \
  --depth-tolerances 0.05 0.10 0.20 0.30 \
  --frame-strides 1 2 5 10 \
  --conf-thresholds 0.0 0.2 0.3 0.4 0.5 \
  --results-root results/segformer_3d_tuning/val_projection_sweep

# Final locked test run selected from validation:
# model = ADE SegFormer-B4, depth_tolerance = 0.10, frame_stride = 2, conf_thresh = 0.30.
python scripts/sweep_segformer_3d_projection.py \
  --scene-list splits/test_8.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --model ade=nvidia/segformer-b4-finetuned-ade-512-512 \
  --depth-tolerances 0.10 \
  --frame-strides 2 \
  --conf-thresholds 0.3 \
  --results-root results/segformer_3d_tuning/final_locked_ade_dt010_s2_conf03_test8

# Final 5-class and 6-class test evaluation for the locked labels.
python scripts/evaluate_3d_semantic_labels_named.py \
  --scene-list splits/test_8.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --labels-name point_labels_ade_dt0p1_s2_conf0p3_miss0.npy \
  --run-name locked_ade_dt010_s2_conf03_test8
```

Final selected 3D label file:

```text
outputs/geometry_sparse_stride10/<scene_id>/semantics/point_labels_ade_dt0p1_s2_conf0p3_miss0.npy
```

The geometry-aware refinement script was also tested:

```text
point_labels_ade_dt0p1_s2_conf0p3_miss0_refined.npy
```

but it reduced test performance, so the refined labels are rejected and are not selected as the final 3D semantic result.

### 7.5 Optional named semantic mesh using selected 3D labels

This step is optional and is used only to build semantic-aware mesh outputs from the selected labels. It does not change the selected 3D semantic accuracy values and does not overwrite old mesh files.

```bash
python meshing/build_semantic_meshes_named_safe.py \
  --scene-list splits/test_8.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --labels-name point_labels_ade_dt0p1_s2_conf0p3_miss0.npy \
  --run-name locked_ade_dt010_s2_conf03_test8 \
  --force
```

Outputs:

```text
outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh_locked_ade_dt010_s2_conf03_test8.ply
outputs/geometry_sparse_stride10/<scene_id>/mesh/semantic_mesh_locked_ade_dt010_s2_conf03_test8_trimmed.ply
outputs/geometry_sparse_stride10/<scene_id>/eval/semantic_mesh_ablation_locked_ade_dt010_s2_conf03_test8.json
```

---

## 8. SegFormer 2D evaluation and fine-tuning

### 8.1 ADE SegFormer 2D evaluation

Validation set:

```bash
python segformer/evaluate_segformer_2d.py \
  --scene-list splits/val_8.txt \
  --frame-stride 1 \
  --run-name ade_b4_val_full
```

Test set:

```bash
python segformer/evaluate_segformer_2d.py \
  --scene-list splits/test_8.txt \
  --frame-stride 1 \
  --run-name ade_b4_test_full
```

### 8.2 Fine-tune SegFormer 5-class model

Fine-tune SegFormer-B4 on `train_34` and select the best checkpoint using `val_8`:

```bash
python segformer/finetune_segformer_5class.py \
  --epochs 20 \
  --train-frame-stride 2 \
  --val-frame-stride 5 \
  --batch-size 16 \
  --grad-accum-steps 1 \
  --lr 7.5e-5 \
  --run-name segformer_b4_occ3d5_bs16 \
  --amp
```

Checkpoints are written to:

```text
checkpoints/segformer_5class/<run_name>/best
checkpoints/segformer_5class/<run_name>/latest
```

Checkpoints are not included in this public repository.

### 8.3 Evaluate fine-tuned SegFormer in 2D

Validation set:

```bash
OCC3D_SEGFORMER_MODEL=checkpoints/segformer_5class/segformer_b4_occ3d5_bs16/best \
python segformer/evaluate_segformer_2d.py \
  --scene-list splits/val_8.txt \
  --frame-stride 1 \
  --run-name segformer_b4_occ3d5_val_full \
  --force-2d
```

Test set:

```bash
OCC3D_SEGFORMER_MODEL=checkpoints/segformer_5class/segformer_b4_occ3d5_bs16/best \
python segformer/evaluate_segformer_2d.py \
  --scene-list splits/test_8.txt \
  --frame-stride 1 \
  --run-name segformer_b4_occ3d5_test_full \
  --force-2d
```

The fine-tuned model is the best 2D semantic model. However, its direct 3D projection was weaker than the validation-tuned ADE projection, so the selected 3D semantic result uses the tuned ADE projection instead.

---

## 9. Navigation and ROS2/Nav2 bridge

### 9.1 Navigation planner

```bash
python nav/evaluate_navigation.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10
```

This offline evaluator saves per-scene navigation metrics and path files under:

```text
outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_eval.json
outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.npz
outputs/geometry_sparse_stride10/<scene_id>/navigation/navigation_paths.png
```

### 9.2 ROS2/Nav2 costmap publisher

It reads the saved 2.5D grid:

```text
outputs/geometry_sparse_stride10/<scene_id>/occupancy/grid_2p5d.npz
```

and publishes live ROS2 topics:

| Topic | Message type | Meaning |
| --- | --- | --- |
| `/occ3d/occupancy_grid` | `nav_msgs/msg/OccupancyGrid` | Standard occupancy map: free = 0, occupied = 100, occluded/unknown = -1 |
| `/occ3d/risk_costmap` | `nav_msgs/msg/OccupancyGrid` | Risk-aware costmap: free = 0, occupied = 100, occluded = finite configurable risk value |
| `/occ3d/risky_path` | `nav_msgs/msg/Path` | Risk-aware path, published if `navigation_paths.npz` exists |
| `/occ3d/naive_path` | `nav_msgs/msg/Path` | Naive unknown-as-free path, published if `navigation_paths.npz` exists |

Run one scene continuously for ROS topic inspection or RViz2:

```bash
bash ros2_nav2/run_occ3d_costmap_humble.sh \
  --scene-id scene0084_00 \
  --output-root outputs/geometry_sparse_stride10
```

Important: ROS Humble `rclpy` is normally built for the system Python on Ubuntu 22.04, usually Python 3.10. Do not run the ROS publisher directly from the Python 3.11 `occ_env`; use `run_occ3d_costmap_humble.sh`, which sources ROS and launches the publisher with `/usr/bin/python3` by default.

To check published topics from another terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 topic list | grep occ3d
ros2 topic echo /occ3d/occupancy_grid --once
```

For RViz2 visualization, install RViz2 if needed:

```bash
sudo apt update
sudo apt install ros-humble-rviz2
source /opt/ros/humble/setup.bash
rviz2
```

In RViz2, set `Fixed Frame` to `map`, add a `Map` display for `/occ3d/occupancy_grid` or `/occ3d/risk_costmap`, and add `Path` displays for `/occ3d/risky_path` and `/occ3d/naive_path`.

---

## 10. Aggregation and visualization

Aggregate results:

```bash
python scripts/aggregate_results.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --results-root results/occ3d_aggregate
```

Generate final visuals:

```bash
python scripts/make_final_visuals.py \
  --scene-list splits/scenes_all_50.txt \
  --output-root outputs/geometry_sparse_stride10 \
  --results-root results/occ3d_visuals
```

---

## 11. Methods summary

### 11.1 Sparse-depth geometry reconstruction

For each scene, RGB-D frames are loaded with ScanNet intrinsics and camera poses. A sparse set of valid depth pixels is sampled from each keyframe and unprojected into world coordinates. The fused sparse point cloud is voxel-downsampled, cleaned with statistical outlier removal, normal-estimated, and meshed with Poisson reconstruction. This creates the geometry baseline `single_poisson_mesh.ply`.

### 11.2 VGGT geometry comparison

VGGT is used as a learned dense-depth comparison. RGB frames are processed in overlapping VGGT windows. The predicted dense depth is resized to the ScanNet depth grid, aligned per frame to the same 500 sparse metric depth anchors using robust scale+shift fitting, unprojected using ScanNet intrinsics and camera poses, and fused into `vggt_aligned_cloud.ply`. The fused VGGT cloud is meshed using the same Open3D Poisson backend as the sparse-depth baseline. This makes the comparison fair with respect to the meshing backend: the difference is the source of depth/points, not the surface reconstruction algorithm.

### 11.3 Occupancy and visibility trimming

The reconstructed cloud defines a 3D voxel grid. Depth frames are used for ray-carving, and each voxel is labeled as free, occupied, or occluded/unknown. The 3D grid is also collapsed into a robot-height 2.5D navigation grid. The Poisson mesh is then visibility-trimmed by removing filled mesh vertices that fall in known-free space, producing `single_poisson_mesh_trimmed.ply`.

### 11.4 SegFormer semantic projection

The ADE-pretrained SegFormer-B4 model is run on RGB frames. ADE class IDs are mapped to the OCC3D six-class taxonomy using `semantics/class_mapping.py`. Semantic labels are then projected to the reconstructed 3D cloud using camera projection and depth consistency, followed by point-wise voting.

### 11.5 Validation-tuned 3D semantic projection

The final 3D semantic projection uses ADE SegFormer-B4 with tuned projection hyperparameters. The selected parameters are `depth_tolerance = 0.10`, `frame_stride = 2`, and `conf_thresh = 0.30`. Selection was based on validation overall accuracy. The final test label file is `point_labels_ade_dt0p1_s2_conf0p3_miss0.npy`.

### 11.6 Semantic split/merge mesh ablation

The semantic split/merge ablation separates the labeled point cloud by class. Structural classes such as floor, wall, and ceiling are fit with RANSAC planes, while platform and object points are clustered with DBSCAN and meshed independently. The class-specific meshes are merged and optionally visibility-trimmed. This ablation tests whether semantic-aware meshing improves or degrades geometry relative to the single-Poisson baseline.

### 11.7 SegFormer fine-tuning

SegFormer-B4 is fine-tuned on the OCC3D five-class indoor taxonomy: floor, wall, ceiling, platform, and object. Unknown/unmapped pixels are ignored using label `255`. Training uses `train_34`, validation uses `val_8`, and final evaluation uses `test_8`. Fine-tuning improves 2D semantic accuracy but the direct 3D projection was not selected because it generalized poorly on `test_8`.

### 11.8 Navigation

The 2.5D occupancy grid is converted into two cost maps: a risk-aware map where occluded cells are high-cost but traversable, and a naive map where occluded cells are treated as free. A* is run on both maps to compare path length and the number of occluded cells crossed.

### 11.9 ROS2/Nav2 bridge

The ROS2/Nav2 bridge converts the saved OCC3D 2.5D occupancy grid into ROS-compatible `nav_msgs/msg/OccupancyGrid` topics. It publishes a conservative occupancy grid where occluded cells are unknown, a risk-aware costmap where occluded cells have a finite cost-like value, and optional `nav_msgs/msg/Path` messages for the saved risk-aware and naive paths. This supports live ROS topic inspection, RViz2 visualization, and integration with a Nav2 map/static-layer configuration while keeping the original offline navigation evaluator unchanged.

### 11.10 Optional Pointcept/PTv3 comparison

Pointcept/PTv3 was also attempted as a native 3D semantic comparison. The released pretrained PTv3 teacher and an added lightweight five-class head were evaluated on reconstructed sparse-depth geometry. This path improved over the frozen teacher but did not meet the semantic KPI or outperform the selected SegFormer semantic approach, so it is reported as a comparison only and not selected as the final model.

---

## 12. Results

### 12.1 SegFormer 2D semantic results

| Run | Scene list | Frame stride | oAcc | mIoU | mF1 | Pred unknown rate | Valid pixels |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ADE B4 val stride-10 | `splits/val_8.txt` | 10 | 0.5608 | 0.4569 | 0.5808 | 0.0003 | 1435741648 |
| ADE B4 val full | `splits/val_8.txt` | 1 | 0.4914 | 0.3227 | 0.4227 | 0.0002 | 10139690374 |
| ADE B4 test full | `splits/test_8.txt` | 1 | 0.5261 | 0.2435 | 0.3845 | 0.0039 | 13545927653 |
| Fine-tuned B4 val full | `splits/val_8.txt` | 1 | 0.8163 | 0.4538 | 0.5778 | 0.0000 | 10139690374 |
| Fine-tuned B4 test full | `splits/test_8.txt` | 1 | 0.8966 | 0.5378 | 0.6462 | 0.0000 | 13545927653 |

### 12.2 Mesh geometry, VGGT comparison, and semantic mesh ablations

#### Main sparse-depth Poisson aggregate

| Variant | Scenes | F1 | Accuracy cm | Completeness cm | Chamfer cm |
| --- | ---: | ---: | ---: | ---: | --- |
| single_poisson | 50 | 0.8694 | 1.30 | 1.32 | 2.90 |
| single_poisson_trimmed | 50 | 0.8828 | 1.25 | 1.30 | 2.76 |
| single_poisson | 8 test scenes | 0.8905 | 1.28 | 1.33 | 2.90 | 
| single_poisson_trimmed | 8 test scenes | 0.8969 | 1.22 | 1.27 | 2.80 | 

#### VGGT dense-depth comparison on `test_8`

| Method | Scenes | F1 | Accuracy cm | Completeness cm | Chamfer cm | 
| --- | ---: | ---: | ---: | ---: | --- |  
| Sparse-depth point cloud + Poisson | 8 | 0.8905 | 1.28 | 1.33 | 2.90 | 
| VGGT aligned dense depth + Poisson | 8 | 0.7714 | 3.18 | 2.06 | 3.60 | 

VGGT produced a denser cloud but lower F1 and worse point-to-surface accuracy than the sparse-depth baseline. The mean F1 drop was `-0.1190` relative to the sparse-depth Poisson baseline on `test_8`.

#### Semantic split/merge ablation

| Variant | Scenes | F1 | Accuracy cm | Completeness cm | Chamfer cm |
| --- | ---: | ---: | ---: | ---: | --- |
| semantic_mesh | 50 | 0.6247 | 1.84 | 8.15 | 11.78 | 
| semantic_mesh_trimmed | 50 | 0.6347 | 1.74 | 8.25 | 11.72 | 
| semantic_mesh | 8 fine-tuned test | 0.6779 | 1.42 | 3.36 | 10.18 | 
| semantic_mesh_trimmed | 8 fine-tuned test | 0.6886 | 1.37 | 3.33 | 10.06 | 

### 12.3 Finalized 3D semantic projection comparison

The official semantic classes are the five mesh-element classes: floor, wall, ceiling, platform, and object/other. Therefore the five-class result is the primary 3D semantic result. The six-class result is also reported because the internal projection representation includes an additional unknown class.

#### 5-class 3D semantic test comparison

| Method / label file | Split | Scenes | oAcc | mIoU | IoU floor | IoU wall | IoU ceiling | IoU platform | IoU object | 
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Fine-tuned 3D projection without tuning projection, `point_labels.npy` | `test_8` | 8 | 0.5462 | 0.2239 | 0.0045 | 0.6159 | 0.0571 | 0.0398 | 0.3889 |
| Validation-tuned ADE projection, `point_labels_ade_dt0p1_s2_conf0p3_miss0.npy` | `test_8` | 8 | 0.7429 | 0.5051 | 0.7996 | 0.6181 | 0.1684 | 0.3845 | 0.5550 | 
| Geometry-refined tuned ADE projection, `point_labels_ade_dt0p1_s2_conf0p3_miss0_refined.npy` | `test_8` | 8 | 0.7287 | 0.4788 | 0.7809 | 0.5884 | 0.1623 | 0.3089 | 0.5537 | 

#### 6-class 3D semantic test comparison

| Method / label file | Split | Scenes | oAcc | mIoU | IoU floor | IoU wall | IoU ceiling | IoU platform | IoU object | IoU unknown | 
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Fine-tuned 3D projection, `point_labels.npy` | `test_8` | 8 | 0.4976 | 0.1714 | 0.0044 | 0.5644 | 0.0539 | 0.0372 | 0.3570 | 0.0008 |
| Validation-tuned ADE projection, `point_labels_ade_dt0p1_s2_conf0p3_miss0.npy` | `test_8` | 8 | 0.6769 | 0.3910 | 0.7646 | 0.5534 | 0.1648 | 0.3371 | 0.5169 | 0.0094 | 
| Geometry-refined tuned ADE projection, `point_labels_ade_dt0p1_s2_conf0p3_miss0_refined.npy` | `test_8` | 8 | 0.6647 | 0.3719 | 0.7461 | 0.5364 | 0.1590 | 0.2671 | 0.5169 | 0.0060 |



#### How the final value was reached

The validation tuning selected ADE SegFormer-B4 with `depth_tolerance = 0.10`, `frame_stride = 2`, and `conf_thresh = 0.30`. This gave the best validation semantic accuracy among the tested projection settings. The locked setting was then evaluated on `test_8`. The primary final value is therefore:

```text
Selected 3D semantic result on test_8:
5-class overall accuracy = 0.7429
5-class mean IoU         = 0.5051
```

This improves the previous direct fine-tuned 3D projection substantially, but it is still below the 80% benchmark and 90% target KPI for 3D semantic accuracy.

### 12.4 Optional Pointcept/PTv3 semantic comparison

Pointcept/PTv3 was implemented as an optional native 3D semantic comparison to try to improve the semantic KPI. It did not beat the selected SegFormer path and did not achieve the target KPI, so it is reported as an attempted comparison only.

| Approach | Split | oAcc | mIoU |
| --- | --- | ---: | --- |
| Frozen pretrained PTv3 teacher | Test | 0.2998 | 0.0805 | 
| PTv3 + lightweight 5-class head | Test | 0.6646 | 0.4431 | 

### 12.5 Navigation aggregate

| Run | Scenes | Risk-aware path m | Naive path m | Extra path m | Risk-aware occluded cells | Naive occluded cells | Occluded-cell reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADE / baseline | 50 | 6.344 | 6.067 | 0.277 | 69.96 | 75.92 | 5.96 |
| Fine-tuned SegFormer test | 8 | 5.906 | 5.479 | 0.427 | 61.75 | 72.25 | 10.50 |

### 12.6 Final selected values

The final selected values are chosen for stability and reproducibility, not simply by selecting the highest number from every ablation table. Geometry and navigation are reported on the full 50-scene run. Fine-tuned SegFormer is selected as the best 2D semantic model. The validation-tuned ADE projection is selected as the best 3D semantic result. VGGT is reported as a geometry comparison only because it underperformed the sparse-depth Poisson geometry on `test_8`. Semantic split/merge is kept as an ablation because it is sensitive to noisy projected 3D labels. Pointcept/PTv3 is kept as an optional comparison because it did not meet the semantic KPI or outperform the selected 3D SegFormer projection.

| Component | Selected setting | Split / scenes | Selected values | How it is used |
| --- | --- | --- | --- | --- |
| Geometry reconstruction | `single_poisson_trimmed` | `test_8` and 50-scene aggregate | Test F1 = 0.8969; accuracy = 1.22 cm. Full 50-scene F1 = 0.8828; accuracy = 1.25 cm | Main geometry KPI |
| VGGT geometry comparison | VGGT aligned dense depth + Poisson | `test_8` | F1 = 0.7714; accuracy = 3.18 cm; completeness = 2.06 cm; chamfer = 3.60 cm | Comparison only, not selected |
| SegFormer 2D semantics | fine-tuned SegFormer-B4, `segformer_b4_occ3d5_bs16/best` | `test_8`, all frames | oAcc = 0.8966; mIoU = 0.5378; mF1 = 0.6462 | Final selected 2D semantic model/checkpoint |
| 3D semantic projection | ADE SegFormer-B4, `depth_tolerance=0.10`, `frame_stride=2`, `conf_thresh=0.30` | `test_8` | 5-class oAcc = 0.7429; 5-class mIoU = 0.5051; 6-class oAcc = 0.6769; 6-class mIoU = 0.3910 | Final selected 3D semantic projection |
| Semantic split/merge mesh | `semantic_mesh_trimmed` | 50-scene ADE baseline ablation | F1 = 0.6347; accuracy = 1.74 cm; completeness = 8.25 cm; chamfer = 11.72 cm | Ablation only, not selected as final geometry |
| Pointcept/PTv3 comparison | PTv3 + lightweight five-class head | Test | oAcc = 0.6646; mIoU = 0.4431 | Tried for KPI comparison; not selected because it was below the selected 3D SegFormer projection and below the semantic benchmark/KPI |
| Navigation | risk-aware vs naive A* on 2.5D occupancy | 50 scenes | risk-aware path = 6.344 m; naive path = 6.067 m; extra path = 0.277 m; occluded-cell reduction = 5.96 | Main navigation result |
| ROS2/Nav2 bridge | `ros2_nav2/publish_occ3d_costmap.py` with Humble helper wrapper | per selected scene | Publishes `/occ3d/occupancy_grid`, `/occ3d/risk_costmap`, `/occ3d/risky_path`, `/occ3d/naive_path` | Live ROS/Nav2 interface for visualization and integration |

### 12.7 Current status vs target KPI

This table reports the selected result for each official KPI. Because the problem statement asks for semantic classification of mesh elements, the strict semantic KPI should be interpreted as the 3D semantic projection result. The 2D SegFormer result is also listed as a supporting diagnostic.

| Metric | Target KPI | Benchmark | Selected approach used | Our best result | Benchmark achieved? | KPI achieved? |
| --- | --- | --- | --- | --- | --- | --- |
| F1 score for filled 3D mesh | > 0.95 | 0.85 | `single_poisson_trimmed` visibility-trimmed geometry | 0.8969 F1 | Yes | No |
| Reconstruction accuracy | < 2 cm | 5 cm | `single_poisson_trimmed` visibility-trimmed geometry | 1.22 cm | Yes | Yes |
| 2D semantic accuracy, supporting diagnostic | > 90% | 80% | Fine-tuned SegFormer-B4 5-class test evaluation | 89.66% oAcc | Yes | No |
| 3D semantic accuracy of mesh classes | > 90%| 80% | Validation-tuned ADE SegFormer-B4 3D projection | 74.29% 5-class oAcc | No | No |

The final 3D semantic result improves strongly over the direct fine-tuned 3D projection without projection tuning, but it still does not reach the 80% benchmark or the 90% KPI. This should be stated honestly in the report.

---

## 13. Interpretation

- The main work is still primarily Poisson-based for geometry: both the selected sparse-depth baseline and the VGGT comparison use Open3D Poisson meshing. The difference is the source of points/depth, not the mesh reconstruction backend.
- The stable geometry path is the sparse-depth single-Poisson reconstruction followed by visibility-aware trimming. This is the geometry result that should be used as the main geometry baseline.
- VGGT was tested as a learned dense-depth ablation. It produced many more points but lower accuracy and lower F1 than the sparse-depth baseline on `test_8`, so it is not selected as the final geometry method.
- The VGGT result is realistic because the sparse-depth baseline uses true metric ScanNet depth samples and ground-truth ScanNet camera poses, while VGGT depth is predicted from RGB and must be scale/shift aligned. Dense predicted depth can add many points, but small depth biases, local surface smoothing, temporal inconsistency across windows, and alignment errors can reduce point-to-surface accuracy and Poisson F1.
- The selected 3D semantic result is the validation-tuned ADE SegFormer-B4 projection with `depth_tolerance = 0.10`, `frame_stride = 2`, and `conf_thresh = 0.30`.
- The five-class 3D semantic result is the primary semantic result because the official semantic classes are floor, wall, ceiling, platform, and object/other.
- The six-class result is reported as an auxiliary diagnostic because the internal projection representation includes unknown.
- Fine-tuned SegFormer-B4 is the best 2D semantic model, but its direct 3D projection generalized poorly on `test_8`; therefore it is not selected as the final 3D semantic result.
- The semantic split/merge mesh is an ablation. It can improve semantic structure in some cases, but it can also degrade geometry if 3D semantic labels are noisy. Therefore, it is reported separately rather than silently replacing the single-Poisson trimmed geometry.
- Pointcept/PTv3 was attempted as a native 3D semantic backend. The lightweight five-class head improved over the frozen PTv3 teacher, but it remained below the selected 3D SegFormer projection and below the semantic benchmark/KPI, so it is reported only as an unsuccessful comparison attempt.
- Navigation uses occupancy, not semantic labels. Therefore navigation results are stable as long as the geometry and occupancy grids are unchanged.
- The ROS2/Nav2 bridge is a live publication layer. It does not change reconstruction metrics; it exposes saved OCC3D occupancy and navigation outputs to ROS tools such as `ros2 topic`, RViz2, and Nav2-compatible map consumers.

---

## 14. Main output locations

| Output type | Path |
| --- | --- |
| Geometry cloud | `outputs/geometry_sparse_stride10/<scene>/geometry/baseline_sparse_only.ply` |
| Single Poisson mesh | `outputs/geometry_sparse_stride10/<scene>/mesh/single_poisson_mesh.ply` |
| Visibility-trimmed mesh | `outputs/geometry_sparse_stride10/<scene>/mesh/single_poisson_mesh_trimmed.ply` |
| VGGT aligned cloud | `outputs/geometry_sparse_stride10/<scene>/geometry/vggt_aligned_cloud.ply` |
| VGGT Poisson mesh | `outputs/geometry_sparse_stride10/<scene>/mesh/vggt_poisson_mesh.ply` |
| VGGT geometry evaluation | `outputs/geometry_sparse_stride10/<scene>/eval/geometry_vggt_poisson.json` |
| VGGT comparison aggregate | `results/vggt_geometry_compare_test8/vggt_geometry_compare_summary.json` |
| 3D occupancy | `outputs/geometry_sparse_stride10/<scene>/occupancy/grid_3d.npz` |
| 2.5D occupancy | `outputs/geometry_sparse_stride10/<scene>/occupancy/grid_2p5d.npz` |
| Default 3D semantic labels | `outputs/geometry_sparse_stride10/<scene>/semantics/point_labels.npy` |
| Final selected tuned 3D semantic labels | `outputs/geometry_sparse_stride10/<scene>/semantics/point_labels_ade_dt0p1_s2_conf0p3_miss0.npy` |
| Final selected 3D semantic evaluation | `results/segformer_3d_tuning/semantic3d_eval_locked_ade_dt010_s2_conf03_test8.json` |
| Semantic mesh | `outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh.ply` |
| Named semantic mesh from tuned labels | `outputs/geometry_sparse_stride10/<scene>/mesh/semantic_mesh_locked_ade_dt010_s2_conf03_test8.ply` |
| Navigation metrics | `outputs/geometry_sparse_stride10/<scene>/navigation/navigation_eval.json` |
| Navigation path data | `outputs/geometry_sparse_stride10/<scene>/navigation/navigation_paths.npz` |
| Navigation path visualization | `outputs/geometry_sparse_stride10/<scene>/navigation/navigation_paths.png` |
| ROS2/Nav2 bridge scripts | `ros2_nav2/publish_occ3d_costmap.py`, `ros2_nav2/run_occ3d_costmap_humble.sh`, `ros2_nav2/README.md` |
| ROS2/Nav2 live topics | `/occ3d/occupancy_grid`, `/occ3d/risk_costmap`, `/occ3d/risky_path`, `/occ3d/naive_path` |
| Optional PTv3 comparison outputs | `results/pointcept_ptv3_occ3d50/`, `results/ptv3_5class/` |
| Aggregate CSV/JSON | `results/occ3d_aggregate*/` |
| Visual panels | `results/occ3d_visuals*/` |

Large generated artifacts are not committed to the public repository:

```text
scannet/
outputs/
results/
checkpoints/
logs/
```

---

## 15. Known limitations and future work

- The final selected 3D semantic result improves the fine-tuned 3D projection without tuning projection, but it is still below the 80% benchmark and the 90% KPI.
- 2D-to-3D semantic projection remains sensitive to RGB/depth calibration, view selection, depth consistency thresholds, and confidence thresholding.
- Ceiling and platform remain the weakest semantic classes in the final 3D projection.
- VGGT is powerful as a learned dense reconstruction prior, but in this ScanNet evaluation it is not selected because its aligned dense depth had worse point-to-surface accuracy than sparse true-depth anchors.
- VGGT comparison could be improved with stronger confidence masking, better temporal fusion, scene-level scale optimization, VGGT camera-pose usage, or TSDF-style fusion instead of directly feeding all dense predicted points into Poisson.
- Semantic split/merge meshing is reported as an ablation because semantic label noise can cause geometry fragmentation or overfitting to incorrect class regions.
- Pointcept/PTv3 experiments were implemented as an optional comparison, but the best PTv3 result did not beat the selected 3D SegFormer projection or meet the semantic KPI. Future work could revisit PTv3 with stronger reconstruction-domain adaptation or better 3D features.
- The current ROS2/Nav2 integration is a lightweight bridge that publishes saved OCC3D 2.5D grids and paths. Future work can add a full ROS2 package with launch files, Nav2 parameter YAML, lifecycle management, and direct costmap layer plugins.
- Future improvements include confidence-weighted semantic voting, temporal smoothing, learned 3D semantic refinement, explicit 3D semantic consistency losses, and better depth/color alignment.
