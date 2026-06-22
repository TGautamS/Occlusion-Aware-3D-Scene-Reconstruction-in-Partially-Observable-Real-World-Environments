# Models Used

This document lists the models used in the project. The final selected pipeline uses open-weight models available through Hugging Face where applicable. Some comparison-only baselines use open-source project checkpoints/code outside Hugging Face; these are clearly marked.

## Selected / primary models

| Role | Model | Link | Usage in project | Selection status |
| --- | --- | --- | --- | --- |
| 3D semantic projection | NVIDIA SegFormer-B4 fine-tuned on ADE20K | https://huggingface.co/nvidia/segformer-b4-finetuned-ade-512-512 | RGB semantic segmentation; ADE labels are mapped to OCC3D classes and projected into 3D. | **Selected for final 3D semantic projection** |
| VGGT comparison | Facebook VGGT-1B | https://huggingface.co/facebook/VGGT-1B | Dense-depth / geometry comparison. VGGT depth is aligned to sparse anchors and meshed with Poisson. | Comparison only, not selected |

## Locally trained model

| Role | Model | Source | Usage | Notes |
| --- | --- | --- | --- | --- |
| 2D semantic model | Fine-tuned SegFormer-B4 5-class checkpoint | Derived from `nvidia/segformer-b4-finetuned-ade-512-512` | 2D semantic evaluation on floor/wall/ceiling/platform/object classes. | Checkpoint stored locally under `checkpoints/segformer_5class/...`; not committed to repo. Strong 2D result but direct 3D projection was not selected. |

## Optional comparison models / projects

| Role | Model/project | Link | Usage | Notes |
| --- | --- | --- | --- | --- |
| Native 3D semantic comparison | Pointcept / Point Transformer V3 (PTv3) | https://github.com/Pointcept/Pointcept | Optional comparison for 3D semantic labeling on reconstructed point clouds. | Not selected. Domain gap from clean 3D point-cloud benchmarks to sparse/noisy reconstructed clouds reduced performance. |

## Open-weight usage notes

- The selected final 3D semantic model is an open-weight Hugging Face SegFormer model.
- VGGT-1B is an open-weight Hugging Face model and was used as a comparison/ablation only.
- The fine-tuned SegFormer checkpoint was produced locally from an open-weight base model and is not redistributed in the repository.
- PTv3/Pointcept was used as an optional open-source comparison, not as the selected final model.
- Users should verify each model license before using the project commercially or redistributing derived checkpoints.

## Model-specific implementation points

### SegFormer-B4 ADE

Implementation files:

```text
segformer/project_segformer_semantics.py
scripts/sweep_segformer_3d_projection.py
scripts/evaluate_3d_semantic_labels_named.py
semantics/class_mapping.py
```

Final selected projection setting:

```text
model = nvidia/segformer-b4-finetuned-ade-512-512
depth_tolerance = 0.10
frame_stride = 2
conf_thresh = 0.30
```

Why selected:

- Better 3D generalization than direct projection from the locally fine-tuned 2D SegFormer checkpoint.
- Best validation overall accuracy among tested projection settings.
- Final 5-class test accuracy: 0.7429.

### Fine-tuned SegFormer-B4

Implementation files:

```text
training/prepare_scannet6_masks.py
segformer/finetune_segformer_5class.py
segformer/evaluate_segformer_2d.py
```

Why not selected for 3D:

- It achieved strong 2D accuracy.
- Direct 3D projection produced poor test performance.
- The likely cause was label noise, limited training scenes, and unstable class mapping after projection.

### VGGT-1B

Implementation files:

```text
geometry/vggt_runner.py
scripts/reconstruct_geometry_vggt_compare.py
```

Why not selected:

- Produced dense point clouds but worse geometry metrics than sparse true-depth fusion.
- Off-the-shelf predicted depth introduced depth bias and alignment noise.
- Final VGGT comparison on test_8: F1 = 0.7714, accuracy = 3.18 cm.

### Pointcept/PTv3

Why not selected:

- Reconstructed point clouds are sparse, partial, and noisy.
- Native 3D models typically perform best on clean and consistently sampled point clouds.
- RGB appearance cues projected from multiple views were more reliable in this setup.

## Model links checklist

| Model | Hugging Face link |
| --- | --- |
| SegFormer-B4 ADE | https://huggingface.co/nvidia/segformer-b4-finetuned-ade-512-512 |
| VGGT-1B | https://huggingface.co/facebook/VGGT-1B |

Non-Hugging Face optional comparison:

| Project | Link |
| --- | --- |
| Pointcept/PTv3 | https://github.com/Pointcept/Pointcept |
