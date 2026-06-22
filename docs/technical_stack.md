# Technical Stack and Open-Source Dependencies

This document summarizes the technology stack, major open-source libraries, and external projects used in OCC3D.

## Core language and runtime

| Layer | Choice | Role |
| --- | --- | --- |
| Language | Python 3.11.12 | Main reconstruction, evaluation, training, visualization, and reporting code. |
| GPU backend | CUDA + PyTorch | Deep-learning inference/training for SegFormer and VGGT. |
| ROS runtime | ROS2 Humble with system Python | Optional ROS2/Nav2 publishing layer. |
| Dataset format | ScanNet RGB-D | RGB images, depth maps, camera poses, intrinsics, meshes, and semantic labels. |

## Main open-source libraries and projects

| Library / project | Link | Used for |
| --- | --- | --- |
| PyTorch | https://pytorch.org/ | SegFormer/VGGT inference and SegFormer fine-tuning. |
| TorchVision | https://pytorch.org/vision/stable/index.html | Vision utilities and PyTorch ecosystem support. |
| Hugging Face Transformers | https://github.com/huggingface/transformers | Loading SegFormer image processors and segmentation models. |
| Hugging Face Hub | https://huggingface.co/ | Open-weight model distribution for SegFormer and VGGT. |
| Open3D | https://www.open3d.org/ | Point clouds, Poisson meshing, mesh I/O, normal estimation, and point-cloud filtering. |
| OpenCV | https://opencv.org/ | RGB/depth loading, image resizing, mask writing, and image preprocessing. |
| NumPy | https://numpy.org/ | Array processing, geometry transforms, masks, and metrics. |
| SciPy | https://scipy.org/ | KD-tree and geometric utilities used by refinement/evaluation components. |
| scikit-learn | https://scikit-learn.org/ | Clustering and ML utilities for optional/ablation paths. |
| scikit-image | https://scikit-image.org/ | Image processing utilities. |
| Matplotlib | https://matplotlib.org/ | Charts and visualizations. |
| pandas | https://pandas.pydata.org/ | CSV aggregation and tabular reporting. |
| trimesh | https://trimsh.org/ | Mesh utilities and compatibility checks. |
| plyfile | https://github.com/dranjan/python-plyfile | PLY metadata parsing where needed. |
| VGGT | https://github.com/facebookresearch/vggt | Optional learned dense-depth / geometry comparison. |
| Pointcept | https://github.com/Pointcept/Pointcept | Optional PTv3 3D semantic comparison. |
| ROS2 Humble | https://docs.ros.org/en/humble/ | ROS2 runtime for map/path publishing. |
| RViz2 | https://docs.ros.org/en/humble/Tutorials/Intermediate/RViz/RViz-Main.html | Visualization of published occupancy grids and paths. |

## Internal module stack

| Repository area | Main role |
| --- | --- |
| `data/` | ScanNet loading, sparse-depth sampling, and point unprojection. |
| `geometry/` | VGGT runner and geometry fusion utilities. |
| `scripts/` | User-facing reconstruction, VGGT comparison, aggregation, tuning, and evaluation scripts. |
| `occupancy/` | 3D ray-carving occupancy and 2.5D navigation-grid conversion. |
| `meshing/` | Poisson meshing, visibility trimming, semantic split/merge ablations, and safe semantic mesh builder. |
| `segformer/` | SegFormer inference, projection, 2D evaluation, and fine-tuning. |
| `semantics/` | Semantic mapping, 3D label refinement, and class-color utilities. |
| `eval/` | Geometry and semantic metrics. |
| `nav/` | Risk-aware and naive navigation evaluation. |
| `ros2_nav2/` | ROS2/Nav2-compatible map and path publisher. |
| `reports/` | Comprehensive report documents. |

## Important design decisions

1. **Keep geometry metric evaluation reproducible.** The selected geometry pipeline uses ScanNet metric depth and poses to avoid scale ambiguity.
2. **Use Poisson as the common meshing backend.** Sparse-depth and VGGT comparison both use Poisson, so differences mainly reflect the depth/point source.
3. **Do not overwrite old outputs during tuning.** New tuning scripts write named outputs such as `point_labels_ade_dt0p1_s2_conf0p3_miss0.npy`.
4. **Separate final selection from ablations.** VGGT, PTv3, semantic split/merge, and geometry refinement are documented as comparisons unless they outperform the selected pipeline.
5. **Keep ROS separate from the Python 3.11 environment.** ROS2 Humble uses system Python, so the bridge uses a helper script.
