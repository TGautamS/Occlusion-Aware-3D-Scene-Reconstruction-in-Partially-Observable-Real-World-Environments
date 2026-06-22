# Datasets Used

This document lists the datasets used in the OCC3D project and how they are handled in the repository.

## Primary dataset

| Dataset | Link | Used for | Notes |
| --- | --- | --- | --- |
| ScanNet | http://www.scan-net.org/ | RGB-D frames, depth maps, camera poses, intrinsics, ground-truth meshes, semantic labels, 2D/3D evaluation. | Access requires accepting ScanNet terms. The repository does not redistribute raw data or downloader credentials. |

## Dataset layout expected by the code

```text
scannet/
  download-scannet.py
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

## Scene splits used

| Split file | Number of scenes | Usage |
| --- | ---: | --- |
| `splits/scenes_all_50.txt` | 50 | Main geometry and navigation aggregate. |
| `splits/train_34.txt` | 34 | Fine-tuning 2D SegFormer only. |
| `splits/val_8.txt` | 8 | Hyperparameter and model selection. |
| `splits/test_8.txt` | 8 | Final semantic evaluation and selected ablations. |

## Derived labels

The project derives 5-class segmentation masks from ScanNet labels using:

```text
training/prepare_scannet6_masks.py
```

The project semantic classes are:

```text
0 floor
1 wall
2 ceiling
3 platform
4 object
255 ignore
```

These generated masks are local artifacts and are not committed to the repository.

## Dataset used indirectly through pretrained models

| Dataset | Link | How it appears in the project |
| --- | --- | --- |
| ADE20K | https://groups.csail.mit.edu/vision/datasets/ADE20K/ | The selected SegFormer-B4 model is pretrained/fine-tuned on ADE20K. The project does not download ADE20K directly; it uses the Hugging Face SegFormer checkpoint. |

## Data governance and redistribution policy

- The repository does not include ScanNet raw data.
- The repository does not include extracted ScanNet RGB-D frames.
- The repository does not include ScanNet credentials, cookies, downloader tokens, or private links.
- The repository does not redistribute generated large artifacts such as `outputs/`, `results/`, `checkpoints/`, or `logs/`.
- Users must obtain dataset access from official dataset sources and follow their terms.

## Public-access and license notes

- ScanNet is publicly accessible after registration and terms acceptance. It is commonly used in academic research, but users should review the official terms before redistribution or commercial use.
- ADE20K is not downloaded by this repository; it is only relevant because the Hugging Face SegFormer checkpoint was trained/fine-tuned on ADE20K.
- Any additional datasets for future work should be added only if their licenses permit the intended use and redistribution conditions.

## Dataset role in each pipeline stage

| Pipeline stage | Dataset files used |
| --- | --- |
| Geometry reconstruction | `depth/`, `pose/`, `intrinsic/`, GT mesh for evaluation |
| VGGT comparison | `color/`, `depth/`, `pose/`, `intrinsic/`, GT mesh for evaluation |
| Semantic projection | `color/`, `depth/`, `pose/`, `intrinsic/`, semantic label mesh for evaluation |
| SegFormer fine-tuning | Derived 5-class masks from ScanNet labels |
| Occupancy | `depth/`, `pose/`, `intrinsic/` |
| Navigation | Generated 2.5D occupancy grid |
| ROS2/Nav2 | Generated 2.5D occupancy grid and navigation path outputs |

## Reproducibility notes

To reproduce the reported results:

1. Use the same scene split files in `splits/`.
2. Extract ScanNet frames with the same folder structure.
3. Use 500 sparse depth samples per selected frame.
4. Use validation split only for hyperparameter selection.
5. Use test split only for final reported semantic evaluation and selected ablations.
