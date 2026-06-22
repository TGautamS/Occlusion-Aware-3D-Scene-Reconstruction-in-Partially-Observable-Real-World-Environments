# Agentic AI and AI-Assisted Development Workflow

This document explains how open-weight models and agentic / AI-assisted development tools were used to implement the OCC3D solution.

## 1. Overview

The solution was implemented through a human-in-the-loop agentic workflow. The project owner ran code locally, inspected outputs, and reported logs/results. The AI assistant helped with planning, code review, debugging, result interpretation, documentation, and safe repository updates.

The final system uses open-weight / open-source computer-vision models for the technical pipeline, and AI coding assistance for engineering acceleration.

## 2. Open-weight models used in the solution

| Model | Source | Role |
| --- | --- | --- |
| SegFormer-B4 ADE | https://huggingface.co/nvidia/segformer-b4-finetuned-ade-512-512 | Main selected 3D semantic projection model after validation-tuned projection. |
| VGGT-1B | https://huggingface.co/facebook/VGGT-1B | Optional dense-depth geometry comparison. |
| Fine-tuned SegFormer-B4 | Locally fine-tuned from SegFormer-B4 | 2D semantic baseline; not selected for final 3D projection. |
| Pointcept/PTv3 | https://github.com/Pointcept/Pointcept | Optional native 3D semantic comparison. |

The selected final 3D semantic approach uses open-weight SegFormer-B4 from Hugging Face. VGGT and PTv3 are ablations/comparisons, not final selected components.

## 3. Agentic AI setup

The workflow was not a fully autonomous multi-agent system. It was a controlled, human-in-the-loop engineering setup with the following components:

| Component | Role |
| --- | --- |
| Human researcher/developer | Ran commands, reported logs, selected research direction, validated results manually. |
| AI assistant | Planned workflows, reviewed code, generated scripts, interpreted results, and created documentation. |
| GitHub connector/tool | Searched the repository, fetched files, created/updated scripts and documentation. |
| Local terminal/runtime | Executed heavy GPU jobs, ScanNet processing, VGGT, SegFormer, and ROS2 commands. |
| Python/document tooling | Used for report generation, charts, and structured documentation. |
| Memory/context handling | Prior results, metrics, model choices, and failure reasons were tracked across iterations. |

## 4. Agentic workflow pattern

The project used an iterative plan-run-observe-update loop:

```mermaid
flowchart LR
    A[Define next research goal] --> B[Inspect existing repo/code]
    B --> C[Plan minimal safe change]
    C --> D[Create new script or doc]
    D --> E[User runs locally]
    E --> F[User reports logs/metrics]
    F --> G[Interpret results]
    G --> H[Select/reject method]
    H --> A
```

This was especially important because the project included GPU-heavy and data-heavy tasks that should not be run blindly.

## 5. Reasoning and planning pipelines

The AI reasoning pipeline followed this structure:

1. **Understand the project objective.** The target was not just best model accuracy; it required geometry, semantics, occupancy, and navigation deliverables.
2. **Identify the current implementation.** Existing scripts were inspected before adding new code.
3. **Avoid destructive edits.** New experimental scripts wrote named outputs rather than overwriting previous outputs.
4. **Tune only on validation.** Projection hyperparameters were selected on `val_8`, then locked and evaluated on `test_8`.
5. **Separate final selection from ablations.** VGGT, PTv3, semantic split/merge, and fine-tuned 3D projection were treated as comparisons unless they improved the selected metric.
6. **Use evidence-based decisions.** Methods were selected or rejected based on logged metrics, not assumed novelty.

## 6. Tool use and tool chaining

### Repository inspection

The GitHub connector was used to:

- Search for files such as `vggt_runner.py`, `reconstruct_geometry.py`, and `README.md`.
- Fetch code for review.
- Identify missing or risky components.
- Add new scripts without modifying old files.

### Code generation and safe integration

The assistant added new files instead of changing core old scripts whenever possible. Examples:

| New file | Purpose |
| --- | --- |
| `scripts/evaluate_3d_semantic_labels_named.py` | Evaluate any named semantic label file safely. |
| `scripts/sweep_segformer_3d_projection.py` | Run validation sweeps without overwriting old labels. |
| `segformer/project_segformer_semantics_weighted.py` | Experimental weighted projection. |
| `semantics/refine_projected_semantics_3d.py` | Experimental geometry-aware semantic refinement. |
| `meshing/build_semantic_meshes_named_safe.py` | Safe semantic mesh builder avoiding Qhull crashes. |
| `scripts/reconstruct_geometry_vggt_compare.py` | VGGT geometry comparison. |
| `ros2_nav2/publish_occ3d_costmap.py` | ROS2/Nav2 topic publisher. |

### Local execution loop

The user executed generated commands locally because they required:

- ScanNet data stored outside the repository.
- GPU inference/training.
- ROS2 Humble environment.
- Large outputs not suitable for repository upload.

The assistant then interpreted the logs and guided the next step.

## 7. Coding assistants, agents, harness, MCP servers, and skills

This project did not use a standalone autonomous coding-agent framework or a custom multi-agent orchestration system. Instead, it used a practical agentic workflow with the AI assistant and tools.

| Item | Used? | Notes |
| --- | --- | --- |
| AI coding assistant | Yes | Used for planning, code generation, debugging, documentation, and report writing. |
| GitHub tool/connector | Yes | Used for repo inspection and safe file creation/update. |
| Local terminal harness | Yes | User executed scripts and reported logs/results. |
| MCP servers | No custom MCP server used | The workflow relied on available connectors/tools rather than a custom MCP server. |
| `agents.md` | Not used | Could be added in future to define repo-specific autonomous-agent rules. |
| Skills/tooling | Yes | Documentation/report tools and GitHub tooling were used. |
| Multi-agent orchestration | Not formally used | The workflow was single-assistant plus human-in-the-loop. |
| Memory/context handling | Yes | Project results, metrics, failures, and decisions were tracked through the conversation and reflected in docs. |

## 8. Agentic workflows used in this project

### 8.1 Geometry workflow

1. Inspect existing sparse-depth Poisson reconstruction.
2. Confirm geometry is mainly Poisson-based.
3. Add VGGT comparison as a new script.
4. Run VGGT on `test_8`.
5. Compare VGGT+Poisson against sparse-depth+Poisson.
6. Reject VGGT as final geometry because it underperformed.

### 8.2 3D semantic workflow

1. Evaluate current `point_labels.npy` on validation/test.
2. Add named evaluator and projection sweep scripts.
3. Tune depth tolerance, frame stride, and confidence threshold on `val_8`.
4. Lock the best validation setting.
5. Evaluate once on `test_8`.
6. Reject geometry-aware refinement when it reduced metrics.
7. Select tuned ADE projection as final 3D semantic result.

### 8.3 ROS2 workflow

1. Add a lightweight ROS2 publisher.
2. Debug Python ABI mismatch between Python 3.11 venv and ROS Humble Python 3.10.
3. Add a helper wrapper using system Python.
4. Verify live ROS topics and RViz2 visualization.

### 8.4 Documentation workflow

1. Keep `README.md` as the concise execution reference.
2. Generate a comprehensive report.
3. Add additional `docs/` markdown files for technical stack, architecture, installation, models, datasets, and agentic AI.

## 9. What worked well

### Incremental safe scripts

Adding new scripts instead of editing old ones worked very well. It preserved previous outputs and made ablation comparison easier.

### Validation-only tuning

The 3D semantic result improved after using validation sweeps for projection settings. This avoided selecting parameters directly on the test set.

### Named outputs

Named labels such as:

```text
point_labels_ade_dt0p1_s2_conf0p3_miss0.npy
```

made it clear which settings produced which result.

### Human-in-the-loop execution

The user ran heavy GPU and ROS commands locally, which avoided unrealistic assumptions about compute, dataset access, and environment constraints.

### Tool chaining

The workflow combined repository search, file reading, script creation, user-side execution, log interpretation, and documentation updates.

## 10. What did not work well

### Blind SegFormer fine-tuning for 3D

Fine-tuning improved 2D accuracy, but direct 3D projection did not generalize. This showed that strong 2D metrics do not automatically imply strong 3D projected semantics.

### Geometry-aware semantic refinement

The refinement script reduced final test performance, so it was rejected. Simple geometry heuristics were not enough to improve projected semantics reliably.

### Semantic split/merge meshing

Splitting the cloud by semantic class reduced point density per class and made Poisson unstable. It caused high completeness and Chamfer errors.

### VGGT off-the-shelf dense depth

VGGT produced denser geometry, but dense predicted depth was less metric-accurate than sparse true ScanNet depth samples. Off-the-shelf VGGT therefore underperformed in this specific benchmark.

### One-shot large changes

Large, complex changes are harder to debug. Smaller scripts with isolated outputs were more reliable.

## 11. Lessons learned

- For geometry, true sparse metric depth plus good fusion can outperform dense predicted depth.
- For 3D semantics, projection and voting details matter as much as the 2D model.
- For semantic meshing, label quality is not enough; per-class point density and boundary stability are critical.
- For ROS integration, environment compatibility matters as much as Python code.
- For agentic development, small verifiable steps are better than large autonomous changes.

## 12. Future agentic improvements

Future versions could add:

- `agents.md` with project-specific rules: never overwrite baseline outputs, always write named ablation outputs, always evaluate on validation before test.
- A reproducible experiment harness that records every command and metric.
- A local dashboard agent that reads result JSON/CSV files and summarizes changes.
- A CI-style smoke test using tiny synthetic or sample scenes.
- A formal MCP server or tool layer for ScanNet run management, output discovery, and metric aggregation.
- Multi-agent roles such as geometry agent, semantics agent, documentation agent, and benchmark agent.

## 13. Final agentic AI statement

Agentic AI was used as a development accelerator, not as an unsupervised replacement for research judgment. The human researcher controlled execution, validated logs, and selected final results. The AI assistant helped plan, write, debug, compare, and document the pipeline while preserving reproducibility and avoiding destructive edits.
