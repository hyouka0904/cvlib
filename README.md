# cvlib

[繁體中文](README.zh-TW.md)

cvlib reimplements object detection papers in plain PyTorch, compares them under
one set of benchmark rules, and comes with a web GUI for experiment scheduling,
inference, image and video annotation and a visual model editor.

> Status: early development (milestones P1-P5). Accuracy against COCO is not
> verified yet. See
> [docs/PLAN.md](docs/PLAN.md) for the full plan (in Traditional Chinese).

## What works today

- **Graph models.** A model is a YAML graph of registered components with named
  connections. Graphs are validated statically (connections, port counts,
  channel / stride inference) and built into an `nn.Module`.
- **YOLOX** (nano, tiny, s, m, l, x). Parameter counts match the
  official models, and the official COCO checkpoints load with every tensor
  matched.
- **RT-DETR** (ResNet-18 / 34 / 50 / 50-M / 101-vd). Hybrid encoder,
  deformable-attention decoder in pure PyTorch (no custom CUDA ops),
  contrastive denoising and the official training recipes. Every official COCO
  checkpoint loads with every tensor matched.
- **D-FINE** (N / S / M / L / X, HGNetv2 backbones). Fine-grained distribution
  refinement, GO-LSD self-distillation (FGL + DDF losses) and the official
  two-stage schedule (strong augmentation, then a restart from the best
  checkpoint with a fresh EMA). Every official COCO checkpoint loads with every
  tensor matched.
- **FCOS** (ResNet-50 FPN) in torchvision's layout: GroupNorm head shared
  across P3-P7, centre sampling, focal / GIoU / centre-ness losses, keep-ratio
  resizing (short side 800, long side up to 1333) and a multi-step schedule.
  Head outputs, losses and detections match torchvision's implementation
  numerically, and its COCO weights convert one to one.
- **RTMDet** (tiny / s / m / l / x). CSPNeXt backbone and PAFPN, a head with
  convolutions shared across levels and per-level BatchNorm, dynamic
  soft-label assignment, quality focal loss, and MMDetection's two-stage
  augmentation (mosaic + cached mixup, then large-scale jitter). Parameter
  counts match MMDetection's model zoo; parameter names follow MMDetection so
  its checkpoints map directly.
- **Training engine.** Effective-batch planning with gradient accumulation,
  automatic mixed precision, EMA, warmup + cosine, constant, multi-step or flat-cosine schedules,
  per-group learning rates, multi-scale training, YOLOX-style (mosaic / mixup)
  and DETR-style augmentation, checkpoint / resume, DDP (Linux), COCO
  evaluation with pycocotools, and a breakdown of where the AP50 goes
  (wrong class, localisation, duplicates, background, missed objects; in the
  spirit of TIDE) after every training run and with `cvlib eval --errors`.
- **Experiment queue.** Jobs (train / eval / bench / predict / export / prelabel) wait in a
  database (SQLite by default) and start by priority on free GPUs, with
  backfilling, reserved GPUs and multi-GPU DDP jobs (Linux). Jobs survive a
  scheduler restart; interrupted training resumes from its last checkpoint.
  Pause, resume, cancel and hyper-parameter sweeps.
- **Web GUI** (`cvlib serve`): overview with live experiment queue, GPU status
  and a leaderboard of published vs cvlib-verified AP; experiments with live
  metric curves, logs and pause / resume / cancel; run comparison; image
  and video inference; model graphs and the component library.
  English and Traditional Chinese, dark and light themes; phones get a
  monitoring view.
- **Annotation tool** (Data page, or `cvlib annotate`): projects with box
  and polygon labels, per-label attributes and image tags; datasets of uploaded images or
  server folders referenced in place; a keyboard-driven box editor with
  autosave and undo; image status (unlabeled / in progress / done / reviewed,
  where "done" without boxes means background); COCO / YOLO / VOC import and
  export; statistics and automatic checks. A model pre-labels images as
  predictions to accept or reject, and an error-analysis run marks missed
  boxes and false positives. Snapshots freeze the finished images into
  train / val files and queue training on them, which closes the loop
  label -> train -> pre-label -> fix.
  Videos (mp4, avi, mov, mkv, webm) are annotated with tracks: draw a box,
  move it on a later frame to add a keyframe, and the frames in between are
  interpolated; a track can end and come back. Exports and snapshots take
  the keyframes plus every Nth frame a track covers (`--frame-step`).
  Pre-labelling runs the model every Nth frame of a video and links the
  boxes into pending tracks (`cvlib prelabel --video-step`).
  Polygons (G) are placed point by point and edited by vertex; detection
  training uses their box, and COCO export also writes the polygon as
  segmentation (`cvlib annotate import --polygons` keeps them on import).
- **Component editor** (Models page -> Open in editor, or `/editor`): edit a
  model graph as a flow chart. Drag components from the palette, wire outputs
  to inputs, edit arguments in a form generated from each component's schema,
  and see channels, strides, parameters and wiring errors update as you type;
  the YAML view stays in sync. Nodes are framed by group (backbone / neck /
  head); select several with Shift+drag and copy, cut, paste or duplicate
  them, also into another graph. Comments in the YAML survive saving. Save the graph under `$CVLIB_HOME/configs/models`,
  then Train derives a recipe from an existing one (same data, schedule and
  augmentations, new model) and opens the queue dialog with it.
- **CLI** for graph checks, training, evaluation, image / video inference,
  weight download, the experiment queue, annotation projects and pre-labelling.

## Install

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

`pip install -e ".[dev]"` works too. Add the `server` extra for the web GUI.

### Web GUI

```bash
uv pip install -e ".[server]"
cd web && npm ci && npm run build && cd ..   # builds into cvlib/server/static
cvlib serve                                  # http://127.0.0.1:8765, API docs at /docs
```

The server runs the experiment scheduler in the background; jobs are separate
processes and keep running when the server restarts. `--reserve 0` keeps GPU 0
free for GUI inference. There is no login yet: keep the default `127.0.0.1`, or
use an SSH tunnel to reach a remote server (the annotation tool can register any
folder the server can read). For frontend development run
`npm run dev` in `web/` next to `cvlib serve` (Vite proxies `/api`).

## Quick start

```bash
# Validate a graph and print per-node shapes and parameters
cvlib graph configs/models/yolox.yaml --scale s --summary

# Inference with the official YOLOX-S weights (downloaded on first use)
cvlib predict configs/recipes/yolox_s_coco.yaml path/to/image.jpg --weights yolox_s --output out.jpg
cvlib predict configs/recipes/rtdetr_r18vd_coco.yaml path/to/image.jpg --weights rtdetr_r18vd --output out.jpg
# Videos too; --save writes per-frame detections as JSON
cvlib predict configs/recipes/yolox_s_coco.yaml clip.mp4 --weights yolox_s --output out.mp4 --save dets.json

# CPU smoke run on a synthetic dataset
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke

# Evaluate official weights on COCO val2017 (--errors adds the error breakdown)
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --errors

# Size and speed, then Markdown tables from saved records
cvlib bench configs/recipes/yolox_s_coco.yaml --save benchmarks/results/local
cvlib report benchmarks/results --output benchmarks/TABLE.md

# ONNX export (pip install -e ".[export]"), checked against onnxruntime
cvlib export configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd -o rtdetr_r18vd.onnx --check

# Experiment queue: add jobs, then run the scheduler (Ctrl+C leaves running jobs alone)
cvlib queue add configs/recipes/yolox_s_voc.yaml --gpus 1
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue sweep configs/recipes/yolox_s_voc.yaml --grid optim.lr=0.005,0.01 train.batch=16,32
cvlib queue run
cvlib queue ls          # also: show / log / pause / resume / cancel <id>

# Annotation from the command line (the Data page in the GUI does the same)
cvlib annotate new traffic --labels car person bike     # project 1 with dataset 1
cvlib annotate add-images 1 /data/traffic/images        # referenced in place
cvlib annotate import 1 labels.zip --format yolo
cvlib annotate snapshot 1 --val 0.2                     # prints the --set entries to train on it
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --conf 0.4
cvlib annotate export 1 out.json --format coco
cvlib annotate export 1 out.zip --format coco --frame-step 5   # datasets with videos: frames go into the zip
cvlib annotate export 1 mot.zip --format mot                    # video tracks as MOTChallenge ground truth
```

The exported graph takes `images` (float32 `[B, 3, H, W]`, BGR, 0-255) and
does its own normalisation. YOLOX returns raw `predictions` (cxcywh, objectness,
class probabilities; NMS left to the runtime). RT-DETR and D-FINE return `labels`, `boxes`
(xyxy pixels) and `scores`, and need no NMS. FCOS and RTMDet return `boxes` (xyxy pixels) and
per-class `scores` for every point, before thresholding and NMS.

Datasets and weights live outside the repository, under `$CVLIB_HOME`
(default `~/.cvlib`).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
