# cvlib developer documentation

Start here to work on cvlib. User-facing commands are in [USAGE.md](USAGE.md); this section explains how the
code works and how to change it.

## Overview

cvlib reproduces computer-vision papers in pure PyTorch and compares them with the published numbers. Its
web GUI runs the whole loop in one place: edit a model graph, queue training, benchmark, annotate,
pre-label, analyse errors and retrain. Supported tasks are object detection, instance segmentation,
single-label image classification, semantic segmentation, top-down 2D keypoint estimation and
skeleton-based action recognition, with multi-object tracking on top of detectors, and the tasks of
[task kits](features/task-kits.md).

- Models are YAML graphs of named components plus a recipe for data, loss, optimiser and schedule.
- Every run records its provenance; benchmarks never mix hardware.
- One program runs the job queue: the background service that the terminal interface starts, or `cvlib serve`, which also
  holds the API and the GUI. Jobs run as separate processes.

Status, pending verification and next steps are tracked in [HANDOFF.md](../../HANDOFF.md). Product scope and the
roadmap are in [PLAN.md](PLAN.md).

## Architecture summary

```mermaid
flowchart LR
  CLI[cvlib CLI] & TUI[terminal interface] & GUI["web GUI → server"] --> SCH[scheduler] --> JOB["job processes (cvlib train / eval / pipeline …)"]
  JOB --> ENG[engine] --> DET["detectors = graph + criterion + postprocess"]
  GUI --> ANN[annotation] --> SNAP[snapshots] --> JOB
  JOB --> PIPE[pipelines] --> TRK[tracking]
```

Details: [architecture.md](architecture.md).

## Feature documents

| Module | Code | Document |
|---|---|---|
| Registry, model graphs, components, tasks, recipes | `cvlib/core`, `cvlib/graph`, `cvlib/modules`, `cvlib/tasks.py` | [features/model-graph.md](features/model-graph.md) |
| Own losses, metrics and experiments; trying one batch | `cvlib/detectors/losses.py`, `cvlib/engine/own_metrics.py`, `cvlib/experiment.py`, `cvlib/kits/own.py`, `cvlib/engine/trial.py`, `examples/own_training` | [features/own-training.md](features/own-training.md) |
| Own modules as components | `cvlib/custom`, `examples/own_modules` | [features/own-modules.md](features/own-modules.md) |
| Detector families (YOLOX, RT-DETR, D-FINE, FCOS, RTMDet, YOLOX-Seg) | `cvlib/detectors`, `cvlib/ops` | [features/detectors.md](features/detectors.md) |
| Datasets, augmentation, trainer | `cvlib/data`, `cvlib/engine` | [features/data-and-training.md](features/data-and-training.md) |
| COCO evaluation, error breakdown, benchmarks | `cvlib/engine`, `benchmarks/` | [features/evaluation-and-benchmarks.md](features/evaluation-and-benchmarks.md) |
| Models from outside cvlib | `cvlib/external` | [features/external-models.md](features/external-models.md) |
| Comparison report | `cvlib/compare.py`, `cvlib/fairness.py` | [features/comparison-report.md](features/comparison-report.md) |
| Inference, ONNX export, official weights | `cvlib/engine/predictor.py`, `cvlib/export`, `cvlib/weights` | [features/inference-export-weights.md](features/inference-export-weights.md) |
| Experiment scheduler | `cvlib/scheduler` | [features/scheduler.md](features/scheduler.md) |
| Seeds, ablations, early stopping, significance, tables | `cvlib/study.py`, `cvlib/study_report.py`, `cvlib/stats.py`, `cvlib/scheduler/stopping.py` | [features/experiment-design.md](features/experiment-design.md) |
| Sample-by-sample comparison, robustness, feature maps, heat maps, figures | `cvlib/analysis/`, `cvlib/engine/probe.py`, `cvlib/server/analysis_api.py` | [features/model-analysis.md](features/model-analysis.md) |
| ViT and DINO backbones, LoRA, distillation | `cvlib/modules/vit.py`, `cvlib/weights/lora.py`, `cvlib/distill.py` | [features/fine-tuning.md](features/fine-tuning.md) |
| Input preview, data exploration, profile of a training | `cvlib/engine/preview.py`, `cvlib/analysis/explore.py`, `cvlib/analysis/profile.py` | [features/data-exploration.md](features/data-exploration.md) |
| 3-D scenes: cameras, new views, surfaces, viewer | `cvlib/scene/`, `cvlib/server/scenes_api.py`, `web/src/lib/viewer3d.ts` | [features/scenes.md](features/scenes.md) |
| Desktop app, other machines over SSH | `cvlib/app` | [features/desktop-app.md](features/desktop-app.md) |
| Installation, updates, added packages | `cvlib/selfinstall.py`, `install.sh`, `install.ps1`, `packaging/` | [guides/install.md](guides/install.md) |
| Terminal interface | `cvlib/tui` | [features/terminal-interface.md](features/terminal-interface.md) |
| Live streams (camera, RTSP, video file) | `cvlib/stream.py`, `web/src/pages/Live.tsx` | [features/live-stream.md](features/live-stream.md) |
| Server and web GUI | `cvlib/server`, `web/` | [features/server-and-gui.md](features/server-and-gui.md) |
| Annotation tool | `cvlib/annotate` | [features/annotation.md](features/annotation.md) |
| Multi-object tracking | `cvlib/tracking` | [features/tracking.md](features/tracking.md) |
| Inference pipelines | `cvlib/pipeline` | [features/pipelines.md](features/pipelines.md) |
| Image classification (task, trainer, class map, crop / classify nodes) | `cvlib/engine/classify.py`, `cvlib/data/classification.py`, `cvlib/pipeline/classify_nodes.py` | [features/classification.md](features/classification.md) |
| Semantic segmentation (mask encoding, segmenter, mIoU report, mask editor, mask nodes) | `cvlib/data/segmentation.py`, `cvlib/engine/segment.py`, `cvlib/annotate/semseg.py`, `cvlib/pipeline/seg_nodes.py` | [features/semantic-segmentation.md](features/semantic-segmentation.md) |
| Keypoint estimation (skeletons, crop geometry, PCK / OKS report, keypoint editor, keypoint node) | `cvlib/data/keypoints.py`, `cvlib/engine/keypoint.py`, `cvlib/annotate/keypoints.py`, `cvlib/pipeline/kpt_nodes.py` | [features/keypoint-estimation.md](features/keypoint-estimation.md) |
| Video pose tracking (keypoints per track, pose JSON Lines and series, skeleton result page) | `cvlib/pipeline/pose.py`, `cvlib/pipeline/classify_nodes.py` (track crops), `cvlib/tracking/synthetic_pose.py` | [features/video-pose-tracking.md](features/video-pose-tracking.md) |
| Skeleton action recognition (track segments, windows, temporal CNN, action nodes, end-to-end score) | `cvlib/data/action.py`, `cvlib/engine/action.py`, `cvlib/annotate/actions.py`, `cvlib/pipeline/action_nodes.py`, `cvlib/pipeline/action_eval.py` | [features/action-recognition.md](features/action-recognition.md) |
| Task kits: the trainer, report, prediction and GUI pages shared by the tasks below | `cvlib/kits/base.py`, `cvlib/kits/run.py` | [features/task-kits.md](features/task-kits.md) |
| Multi-label classification | `cvlib/kits/multilabel.py` | [features/multi-label.md](features/multi-label.md) |
| Image retrieval (Proxy-Anchor) | `cvlib/kits/retrieval.py`, `cvlib/modules/embed.py` | [features/image-retrieval.md](features/image-retrieval.md) |
| Anomaly detection (PatchCore) | `cvlib/kits/anomaly.py`, `cvlib/modules/patchcore.py` | [features/anomaly-detection.md](features/anomaly-detection.md) |
| Monocular depth (MiDaS) | `cvlib/kits/depth.py`, `cvlib/modules/depth.py`, `efficientnet.py` | [features/depth.md](features/depth.md) |
| Optical flow (RAFT) | `cvlib/kits/flow.py`, `cvlib/modules/raft.py` | [features/optical-flow.md](features/optical-flow.md) |
| Video classification, actions from pixels (R(2+1)D) | `cvlib/kits/video.py`, `cvlib/modules/video.py`, `cvlib/pipeline/person_nodes.py` | [features/video-classification.md](features/video-classification.md) |
| Two-person interaction (ST-GCN) | `cvlib/kits/interaction.py`, `cvlib/modules/stgcn.py`, `cvlib/pipeline/person_nodes.py` | [features/interaction.md](features/interaction.md) |
| Rotated object detection (Rotated FCOS, KLD) | `cvlib/kits/rotated.py`, `cvlib/modules/rotated.py`, `cvlib/ops/rotated.py` | [features/rotated-detection.md](features/rotated-detection.md) |
| Panoptic segmentation (Panoptic-DeepLab) | `cvlib/kits/panoptic.py`, `cvlib/modules/panoptic.py` | [features/panoptic-segmentation.md](features/panoptic-segmentation.md) |
| Segmentation and depth from one model (uncertainty weighting) | `cvlib/kits/multitask.py` | [features/multi-task.md](features/multi-task.md) |
| Text recognition (CRAFT and CRNN) | `cvlib/kits/ocr.py`, `cvlib/modules/ocr.py` | [features/text-recognition.md](features/text-recognition.md) |
| Video object segmentation (STCN) | `cvlib/kits/vos.py`, `cvlib/modules/stcn.py` | [features/video-object-segmentation.md](features/video-object-segmentation.md) |
| 3-D human pose (lifting) | `cvlib/kits/pose3d.py`, `cvlib/modules/lifting.py` | [features/pose-3d.md](features/pose-3d.md) |

## Directory structure

```text
cvlib/          Python package (see the table above); cli/main.py is the `cvlib` command
configs/        built-in model graphs (models/) and recipes (recipes/)
web/            React + TypeScript GUI, built into cvlib/server/static/
tests/          pytest suites and fixtures (tests/data/)
packaging/      the files of a release, the Windows installer
scripts/        dataset preparation, config generators (gen/), TrackEval cross-check
benchmarks/     result records, generated tables, published targets (paper.yaml), real-footage check (real_action/)
docs/           user guide, design and developer documentation: English in en/, Traditional Chinese in zh-TW/, shared pictures in images/
```

## Guides and design

- [guides/install.md](guides/install.md): installing, updating and removing cvlib; making a release.
- [guides/setup.md](guides/setup.md): environment, extras, GUI development, `CVLIB_HOME`.
- [guides/testing.md](guides/testing.md): pytest, Vitest, CI, cross-checks with reference implementations.
- [guides/gpu-verification.md](guides/gpu-verification.md): everything that needs a GPU, and what is prepared for reproducing paper numbers.
- [guides/real-action-check.md](guides/real-action-check.md): repeat the action recognition check on real footage.
- [design/decisions.md](design/decisions.md): technical decisions, their reasons and trade-offs.
- [PLAN.md](PLAN.md): product decisions, licence rules, benchmark rules, roadmap.
- [design/delivery-plan.md](design/delivery-plan.md): milestones with deliverables, acceptance and status.
- [COMPARISON.md](COMPARISON.md): cvlib next to similar projects.
- [../AGENTS.md](../../AGENTS.md): documentation rules and definition of done for every change.

## Reading order

1. This page, then [architecture.md](architecture.md).
2. [guides/setup.md](guides/setup.md) and [guides/testing.md](guides/testing.md) to get a working copy.
3. [features/model-graph.md](features/model-graph.md) and [features/detectors.md](features/detectors.md): the
   core abstractions everything else builds on.
4. The feature document for the area you are changing, and [design/decisions.md](design/decisions.md) before
   changing behaviour that follows a reference implementation.
