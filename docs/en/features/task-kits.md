# Task kits

A *kit* is the small part of a task that differs from the others. Everything else (trainer, evaluation record, report,
prediction, scheduler jobs, GUI pages) is shared, so a new task is one module, a model graph and a recipe.

| File | Role |
|---|---|
| [`cvlib/kits/base.py`](../../../cvlib/kits/base.py) | `Kit` (what a task implements), `Prediction`, `Metric`, `Sample`, the report format |
| [`cvlib/kits/run.py`](../../../cvlib/kits/run.py) | `KitTrainer`, `KitModel` (a model with weights), `evaluate` and the `predict` command |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | `Task.kit` names the class (`module:Class`); allowed criteria and output heads |
| [`web/src/components/TaskReport.tsx`](../../../web/src/components/TaskReport.tsx) | Report on the experiment page |
| [`tests/test_kits.py`](../../../tests/test_kits.py), [`test_kit_tasks.py`](../../../tests/test_kit_tasks.py) | The shared code; every task from data to prediction with its smoke recipe |
| [`scripts/make_synthetic_kits.py`](../../../scripts/make_synthetic_kits.py) | Tiny datasets for the smoke recipes |

The older tasks (detection, instance and semantic segmentation, single-label classification, keypoints, skeleton
actions) keep their own trainers and pages.

## Tasks

| Task | Document |
|---|---|
| `multilabel` | [Multi-label classification](multi-label.md) |
| `retrieval` | [Image retrieval](image-retrieval.md) |
| `anomaly` | [Anomaly detection](anomaly-detection.md) |
| `depth` | [Monocular depth](depth.md) |
| `flow` | [Optical flow](optical-flow.md) |
| `video` | [Video classification, actions from pixels](video-classification.md) |
| `interaction` | [Two-person interaction](interaction.md) |
| `rotated` | [Rotated object detection](rotated-detection.md) |
| `panoptic` | [Panoptic segmentation](panoptic-segmentation.md) |
| `multitask` | [Segmentation and depth from one model](multi-task.md) |
| `ocr` | [Text recognition (OCR)](text-recognition.md) |
| `vos` | [Video object segmentation](video-object-segmentation.md) |
| `pose3d` | [3-D human pose](pose-3d.md) |

## How a kit runs

```mermaid
flowchart LR
  R[recipe + graph] --> K[Kit]
  K -->|dataset, collate| T[KitTrainer]
  T -->|evaluate| REP[report.json + samples/]
  T --> C["best.pt, last.pt (with Kit.state)"]
  C --> M[KitModel] -->|predict| P["Prediction: JSON, picture, tables"]
  REP --> E[Experiment page]
  P --> I[Inference page / output file]
```

1. `check_recipe` compares the graph's task with the criterion, the augmentation pipeline (named like the task) and the
   output head, then calls `Kit.check`. A job that cannot run is refused when it is queued.
2. `KitTrainer` builds the datasets, lets the kit take over the class map (`Kit.adopt`), and trains with the same AMP,
   EMA, accumulation, resume and DDP code as the other trainers. The main process evaluates the whole validation set.
3. `best.pt` follows `Kit.best`, up or down as `metric_info` says. Checkpoints hold `task` and `Kit.state()` (class map,
   skeleton, ...); a checkpoint of another task or class map is refused.
4. `cvlib eval --save x/result.json` writes the record and `x/report.json`; `cvlib predict` writes the picture or video and
   the JSON.

Own metrics ([own training](own-training.md)) watch the model while `Kit.evaluate` runs it. A kit that runs it several times
per sample implements `Kit.merge_runs`; one whose evaluation does not call the model on the batch sets `own_metrics = False`.

`report.json` holds `metrics`, `metric_info`, `tables` and the 24 worst validation samples as pictures in `samples/`. The
GUI draws it without knowing the task.

## Commands and API

```bash
cvlib train   configs/recipes/<recipe>.yaml --work-dir runs/x
cvlib eval    configs/recipes/<recipe>.yaml --weights runs/x/best.pt --save runs/x_eval/result.json
cvlib predict configs/recipes/<recipe>.yaml input.jpg --weights runs/x/best.pt --output out.jpg --save out.json
cvlib bench   configs/recipes/<recipe>.yaml
```

- `GET /api/tasks`: every task with its metric and what prediction reads (`inputs`: `image`, `pair`, `video`,
  `video_mask`, `poses`).
- `POST /api/predict` answers with `output: {data, tables, image_jpg}` for a kit; `second` is the second image of a pair.
- `GET /api/jobs/{id}/files/report.json`: the report.

In the GUI: **Experiments → New experiment** (choose the recipe; dataset paths go into the overrides, for example
`data.train.ann_file=/data/train.json`), the experiment page, and **Inference**.

## Add a task

1. A component for the model, if the existing ones do not cover it, and a graph in `configs/models/` with `task: <name>`.
2. `cvlib/kits/<name>.py` with a `Kit` subclass: `dataset`, `evaluate`, `predict`, and the criterion.
3. An entry in `TASKS` with `kit="<name>:<Class>"`, and the task's name in `web/src/locales/*.json` (`task.<name>`).
4. A recipe for the paper's setting and a `*_synthetic_smoke` one, tests, and a document linked above.

## Limits

Every kit but `vos` can be [exported to ONNX](inference-export-weights.md#onnx-export). Projects for labelling, and pre-labelling, exist for `rotated`, `ocr`, `anomaly`,
`panoptic` and `vos` ([Annotation](annotation.md)). The rest is refused with a message.
