# Architecture

How cvlib's packages fit together and how data flows through training, the queue, the GUI and pipelines.
Each component is described in its own [feature document](DEVELOPMENT.md#feature-documents).

## Layers

```mermaid
flowchart TB
  subgraph Entry["Entry points"]
    CLI["cli (cvlib …)"]
    TUI["tui (cvlib alone: terminal interface)"]
    SRV["server (FastAPI + web GUI)"]
  end
  subgraph Services
    SCH[scheduler]
    ANN[annotate]
    PIPE[pipeline]
  end
  subgraph Engine
    ENG["engine (trainer, evaluator, predictor, bench)"]
    EXP[export]
    TRK[tracking]
  end
  subgraph Models
    API["api (recipe → detector)"]
    DET[detectors]
    MOD[modules]
    GR[graph]
    TASK[tasks]
    W[weights]
  end
  subgraph Foundation
    CORE["core (registry, recipes, schema)"]
    DATA[data]
    OPS[ops]
  end
  CLI --> SCH & ANN & PIPE & ENG & EXP & TRK
  SRV --> SCH & ANN & PIPE & ENG
  TUI --> SCH & ANN
  SCH -. "subprocess: python -m cvlib" .-> CLI
  PIPE --> ENG & TRK
  ANN --> ENG
  ENG --> API & DATA & TASK
  API --> DET & GR & W
  DET --> MOD & OPS
  MOD --> GR
  GR --> CORE
  DATA --> CORE & OPS
```

Arrows point from user to dependency. The entry points (`server`, `cli`, `tui`, `app`) stand on the rest; nothing below imports
one of them, the server imports none of the others, and FastAPI is imported only by `server`, `cli` and `app`
(`tests/test_layers.py`). So what an interface offers is written below it: a route or a command reads its input, calls the function and
shows the answer. The packages `annotate`, `assist`, `data`, `engine`, `graph` and `weights` import their public names on first use
([D53](design/decisions.md#d53-pytorch-loads-only-where-it-is-used)). Below that line some imports go upward inside functions (lazy imports), for example `scheduler` imports
`pipeline.spec` and `tasks` to validate jobs.

The GUI in `web/` is a program of its own that knows only the API
([Server and GUI apart](features/server-and-gui.md#server-and-gui-apart)).

| Package | Role | Document |
|---|---|---|
| `core` | Registries (`MODULES`, `CRITERIA`, `POSTPROCESS`, `TRANSFORMS`, `DATASETS`, `TRACKERS`, `PIPELINE_NODES`), recipe loading and overrides, `Args` schemas; `files`: replacing and reading files that others have open (Windows) | [Model graphs](features/model-graph.md) |
| `graph`, `modules`, `tasks` | Graph YAML → validated, shape-inferred `GraphModel`; components; task table | [Model graphs](features/model-graph.md) |
| `detectors`, `ops` | Criterion + postprocess per family; box and mask operations | [Detectors](features/detectors.md) |
| `data` | COCO datasets, augmentation pipelines, loaders; class-id masks; skeletons and keypoint crops; windows of pose tracks | [Training](features/data-and-training.md), [Semantic segmentation](features/semantic-segmentation.md), [Keypoints](features/keypoint-estimation.md), [Actions](features/action-recognition.md) |
| `engine` | Trainer, evaluator, error breakdown, bench, provenance, predictor, `inference` (loaded models for the server, `cvlib stream` and pre-labelling); classification, segmentation, keypoint and action trainers and reports | [Training](features/data-and-training.md), [Evaluation](features/evaluation-and-benchmarks.md), [Classification](features/classification.md), [Semantic segmentation](features/semantic-segmentation.md), [Keypoints](features/keypoint-estimation.md), [Actions](features/action-recognition.md) |
| `weights`, `export`, `api` | Official checkpoints and converters, ONNX, recipe → detector | [Inference and export](features/inference-export-weights.md) |
| `kits` | Newer tasks as one class each, with one shared trainer, evaluation, prediction and report | [Task kits](features/task-kits.md) |
| `stream` | Newest-frame reading and a worker thread per live picture; used by the server and `cvlib stream` | [Live streams](features/live-stream.md) |
| `scheduler` | SQLite job queue, the one scheduler per queue and its background service, worker processes, GPUs | [Scheduler](features/scheduler.md) |
| `annotate` | Annotation store, formats, pre-labelling, video tracks, pixel masks, panoptic segments, object masks of videos, texts, anomalies, keypoint instances, action segments of tracks | [Annotation](features/annotation.md), [Actions](features/action-recognition.md) |
| `assist` | Segment Anything as a labelling assistant, called by the server | [Semantic segmentation](features/semantic-segmentation.md) |
| `tracking` | Trackers, MOT files, metrics, synthetic videos | [Tracking](features/tracking.md) |
| `pipeline` | Node graphs for video inference and tracking; crop, classification, segmentation and keypoint nodes; action nodes on finished pose tracks and their end-to-end score | [Pipelines](features/pipelines.md), [Classification](features/classification.md), [Semantic segmentation](features/semantic-segmentation.md), [Keypoints](features/keypoint-estimation.md), [Actions](features/action-recognition.md) |
| `server`, `web/` | REST API, WebSocket, React GUI | [Server and GUI](features/server-and-gui.md) |
| `tui` | Terminal interface on the scheduler database; no port | [Terminal interface](features/terminal-interface.md) |
| `projects.py` | Formats, fitting models and first recipes of each kind of annotation project; used by `annotate`, `cli` and `server` | [Server and GUI](features/server-and-gui.md) |
| `first_steps.py` | Which of the four first steps are done; used by `server`, `tui` and `cli` | [Server and GUI](features/server-and-gui.md) |
| `evaluation.py` | `evaluate`: the score of a model for every task, as a value; used by `cli` and `analysis` | [Evaluation](features/evaluation-and-benchmarks.md) |
| `run_folder.py` | What a job left in its folder: the weights to use, and records that may be missing or half written; used by every interface | |
| `job_model.py` | Which model a job is about, or why it has none; used by `tui`, `annotate`, `analysis` and `pipeline` | [Scheduler](features/scheduler.md) |
| `errors.py` | Wrong input or defect: what shows a traceback | |
| `catalog.py` | Recipes, graphs, weights and published results; used by `server` and `tui` | [Evaluation](features/evaluation-and-benchmarks.md) |
| `compare.py`, `fairness.py` | Several jobs and published models side by side, with what differs between them; used by `server` and `tui` | [Comparison report](features/comparison-report.md) |
| `study.py`, `study_report.py`, `stats.py` | Several seeds and variants of a recipe as one table with intervals and tests; used by `server`, `cli` and `tui` | [Experiment design](features/experiment-design.md) |
| `analysis` | How trained models behave: disturbances, features, heat maps, figures; runs the ordinary evaluation and listens to it through `engine/probe.py`. What is in the data, and what a training spends its time on; used by `server`, `cli` and `tui` | [Model analysis](features/model-analysis.md), [Data exploration](features/data-exploration.md) |
| `distill.py` | A teacher model beside a training; its terms join the recipe's losses in `detectors/losses.py` | [Fine-tuning](features/fine-tuning.md) |
| `scene` | Photos with cameras: import, check, snapshots, COLMAP jobs; metrics of new views and surfaces; 3-D files for the viewer; used by `external`, `server` and `cli` | [3-D scenes](features/scenes.md) |
| `app` | Desktop window around the GUI; starts the server here or through `ssh` on another machine | [Desktop app](features/desktop-app.md) |
| `custom` | The user's own `nn.Module` files as components, own functions called by argument names, the copy of their code per run | [Own modules](features/own-modules.md) |
| `experiment`, `kits/own` | Experiments outside the built-in tasks: a class of the user's in cvlib's training loop | [Own training](features/own-training.md) |
| `external` | Scores of models from outside cvlib: prediction files and ONNX files | [External models](features/external-models.md) |
| `cli` | `cvlib` command (`cvlib/cli/main.py`) | [USAGE.md](USAGE.md) |

## Model construction

```mermaid
flowchart LR
  R["recipe YAML"] --> L["load_recipe (paths, ${CVLIB_HOME}, --set)"]
  L --> G["graph YAML (+ scale)"] --> RS["resolve: shapes and strides"] --> GM[GraphModel]
  L --> C["criterion (CRITERIA)"] & P["postprocess (POSTPROCESS)"] & IS[InputSpec]
  GM & C & P & IS --> D[Detector]
  W["weights (source / path:converter / checkpoint)"] --> LP[load_pretrained] --> D
```

## Training

`cvlib train` → `Trainer` (every task's trainer derives from `BaseTrainer` in `engine/base.py`): data and augmentation from the recipe, effective batch planning, AMP, EMA, schedule,
periodic `COCOEvaluator` → `metrics.jsonl`, `last.pt` / `best.pt`, `run_info.json`, `errors.json` in the
work directory. DDP runs through `torch.distributed.run` on Linux. A graph with the `classify` task trains with
`ClassificationTrainer` instead (same loop, optimiser, schedule and checkpoint layout; validation writes top-1,
macro F1, the confusion matrix and `classification.json`). The class map travels with the checkpoint; see
[Image classification](features/classification.md). A `semantic_seg` graph trains with `SegmentationTrainer`
(a subclass of it): validation runs on the original image size and writes mIoU, pixel accuracy, per-class IoU,
`segmentation.json` and the predicted masks of the validation images; `best.pt` follows mIoU. See
[Semantic segmentation](features/semantic-segmentation.md). A `keypoint` graph trains with `KeypointTrainer`
(top-down: every instance is cropped at its box through one affine transform, the head predicts heatmaps,
points are mapped back with the inverse); validation writes PCK, per-keypoint errors and `keypoints.json`,
`best.pt` follows PCK, and the skeleton and crop settings travel with the checkpoint. See
[Keypoint estimation](features/keypoint-estimation.md).

Tasks with a *kit* (`Task.kit` in `tasks.py`) share `KitTrainer` instead; the kit supplies the data, the metrics and the
prediction. See [Task kits](features/task-kits.md) and [D28](design/decisions.md).

## Queue and GUI

```mermaid
sequenceDiagram
  participant B as Browser
  participant S as Server (FastAPI)
  participant Q as Scheduler thread
  participant DB as SQLite ($CVLIB_HOME/cvlib.db)
  participant W as Worker process
  B->>S: POST /api/jobs
  S->>Q: add() (recipe checked)
  Q->>DB: job queued
  loop every tick
    Q->>DB: free GPUs, next job by priority
    Q->>W: python -m cvlib.scheduler.worker dir -- cvlib train …
    W-->>W: .job.lock, job.log, metrics.jsonl
    Q->>DB: ingest metrics, reap exit code (.job_exit)
  end
  S-->>B: WebSocket /api/ws: jobs, metrics, gpus
```

The same database holds the annotation tables. Restarting the server does not stop jobs: the new scheduler
adopts them through their lock files.

## Pipelines and tracking

```mermaid
flowchart LR
  V[video_input] --> M["detection_model / instance_seg_model"] --> T["sort / bytetrack"]
  M <-. cache .-> C[("$CVLIB_HOME/cache/detections")]
  T --> VZ[visualization] --> VO[video_output]
  T --> MO[mot_output] & JO[json_output]
  MO --> E["track eval: HOTA / CLEAR / IDF1"]
  JO --> A["to-annotation: keyframe tracks"]
```

Still-image pipelines use the same runtime:

```mermaid
flowchart LR
  I[image_input] --> D[detection_model] --> CR[crop] --> CL[classification_model]
  I --> CR
  I -. "classify-images" .-> CL
  CL --> VZ[visualization] --> IO[image_output]
  CL --> JO["json_output (objects: box ↔ class)"]
  I -. "segment-images" .-> SG[segmentation_model] --> MO["mask_output (masks, overlays, classes.json)"]
```

## Data on disk

| Path | Content |
|---|---|
| `configs/models/`, `configs/recipes/` | Built-in graphs and recipes (`builtin/…` config ids); an installed cvlib has them in `cvlib/share/` of the wheel, or in `share/<n>/` of the [installation](guides/install.md#where-things-are) |
| `$CVLIB_HOME` (default `~/.cvlib`, private to its owner when cvlib creates it) | `cvlib.db`, `cvlib.db.scheduler.*` (lock, status and log of the program that runs the queue), `server_token`, `tui.json`, `tui_history`, `app.json` (machines used before) and `app/` (what the window keeps), `modules.json` (own modules), `trusted_code/`, `runs/`, `weights/`, `datasets/`, `configs/` (user graphs and recipes), `pipelines/`, `annotate/`, `uploads/`, `cache/` |
| `benchmarks/results/` | Result records; `benchmarks/TABLE.md` is generated from them |
| `cvlib/server/static/` | Built GUI (git-ignored, produced by `npm run build`) |
