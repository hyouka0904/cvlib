# HANDOFF

## Task goal
Build cvlib: an object-detection paper-reproduction and benchmark framework (pure PyTorch) with a web GUI for component editing, experiment scheduling, and image/video annotation and inference. Full plan: `docs/PLAN.md`.

## Completed items
- Planning: `docs/PLAN.md` v0.1, home page mockup (https://claude.ai/artifact/ESsC1KRJMWUwYNqXuWpRAG).
- P1 (in progress) on branch `feat/p1-core-framework`:
  - Project scaffolding: `pyproject.toml`, Apache-2.0 `LICENSE`, `NOTICE`, `.gitignore`, READMEs (en, zh-TW).
  - Component registry with pydantic argument schemas (width / depth scaling markers) — `cvlib/core/`.
  - Graph YAML (named connections), static validation with per-node errors, (channels, stride) shape inference, `GraphModel` — `cvlib/graph/`.
  - YOLOX components, SimOTA criterion, postprocess, official checkpoint converter — `cvlib/modules/`, `cvlib/detectors/`, `cvlib/weights/`, `configs/models/yolox.yaml`.
  - Data pipeline (COCO format, mosaic / affine / mixup / HSV / flip), trainer (effective batch + accumulation, AMP, EMA, warmup-cosine, checkpoint / resume, DDP), pycocotools evaluator, JSONL / TensorBoard loggers, CLI (`graph`, `train`, `eval`, `predict`, `weights`).
  - Recipes: `yolox_s_coco` (paper setting), `yolox_s_voc` (unified), `yolox_synthetic_smoke` (CPU).
  - RT-DETR-R18: `ResNetStem` / `ResStage` (ResNet-vd), `ConvNorm`, `CSPRepLayer`, `AIFI`, `RTDETRDecoder` (pure-PyTorch deformable attention via `grid_sample`, query selection, contrastive denoising) — `cvlib/modules/resnet.py`, `cvlib/modules/rtdetr.py`; Hungarian matcher, VFL + L1 + GIoU criterion, top-k postprocess — `cvlib/detectors/rtdetr.py`; converters `rtdetr_official`, `presnet_imagenet`; weight sources `rtdetr_r18vd`, `resnet18_vd_imagenet`; `configs/models/rtdetr_r18vd.yaml`; recipes `rtdetr_r18vd_coco` (paper "6x" setting), `rtdetr_r18vd_voc`, `rtdetr_synthetic_smoke`.
  - RT-DETR R34 / R50 / R50-M / R101: graphs generated from the R18 layout (`configs/models/rtdetr_*.yaml`), `freeze_norm` (FrozenBatchNorm2d) on ResNet nodes, weight sources for every official COCO checkpoint and ImageNet ResNet-vd backbone, COCO recipes for each variant and `rtdetr_r50vd_voc`.
  - Engine features added for DETR training: nodes with `uses_targets = True` receive `targets` and `image_size`; `input.resize: letterbox | stretch`; `augment.pipeline: yolox | detr` (photometric distort, zoom-out, IoU crop, flip); `optim.group_lr_mult` per graph node group; `schedule.type: cosine | constant`; `train.multi_scale` (batch-level resize); `train.freeze_nodes` (official `freeze_at: 0` freezes the stem); `train.find_unused_parameters` for DDP; the trainer rejects a recipe `num_classes` that differs from the training set.
  - YOLOX-Nano (depthwise graph `configs/models/yolox_nano.yaml`) and weight sources / COCO recipes for every official YOLOX size (nano, tiny, s, m, l, x).
  - Benchmark tooling: `cvlib bench` (params, GFLOPs via `FlopCounterMode`, batch-1 latency including postprocess), provenance records (git commit / dirty, recipe hash, GPU / driver / CUDA / torch), `cvlib eval --save`, `cvlib report` builds `benchmarks/TABLE.md`; size records for 11 models in `benchmarks/results/size/`.
  - ONNX export: `cvlib export <recipe> --weights ... -o m.onnx --check` (`cvlib/export/onnx.py`, extra `export`). Postprocess classes expose a traceable `deploy()`; normalisation is inside the graph.
  - Scripts: synthetic dataset, VOC to COCO, COCO subset.
  - CI: GitHub Actions, Ubuntu (py3.10, 3.12) and Windows (py3.12), ruff + pytest with CPU PyTorch.

## Unfinished items
- D-FINE, RTMDet, FCOS (P2).
- COCO val2017 weight verification for YOLOX-S and the RT-DETR variants (needs images.cocodataset.org, or a GPU machine with COCO).
- RT-DETR full-schedule reproduction (72 epochs on COCO; GPU required).
- RT-DETR Objects365-pretrained checkpoints are not registered (not needed for the COCO-only benchmark).
- GPU speed numbers (this container has no GPU); TensorRT export not attempted.
- Server, scheduler, web GUI, annotation tool (P3+).

## Key decisions
- Detection only in phase 1; pure PyTorch, own framework; Apache-2.0.
- Hardware-agnostic; Windows supports single GPU, multi-GPU DDP on Linux only.
- Web GUI (FastAPI + React), single user now with multi-user hooks.
- Weights and datasets never go into the repo; they live under `$CVLIB_HOME` (default `~/.cvlib`).
- Global overview home page, dark theme by default, mobile only for monitoring experiments; UI in English and Traditional Chinese.
- FCOS as the classic baseline (RetinaNet later); Python 3.12 (supports 3.10-3.13) with uv.
- Checkpoints are always loaded with `torch.load(..., weights_only=True)`.
- Smoke tests use a generated synthetic dataset or a COCO subset cut by `scripts/make_coco_subset.py`, instead of a third-party COCO128 download.
- Parameters live under `nodes.<node_id>.*`, so official checkpoints map by renaming prefixes.
- RT-DETR follows the v1 code (`rtdetr_pytorch`): eval input is stretched to 640x640 (no letterbox), RGB / 255, no mean / std. Our resize uses OpenCV bilinear; the official code uses PIL bilinear with antialiasing, which may shift COCO AP by a small amount. Check this first if AP is off.
- The RT-DETR hybrid encoder is expressed as graph nodes (proj / aifi / lat / fpn / down / pan) so the GUI can edit it; the backbone is split into one node per stage.
- Third-party reference code is read, not executed.

## Test commands and results
- `uv run --no-sync ruff check .` — passes.
- `uv run --no-sync pytest` — 76 passed (CPU; export tests skip without onnxruntime).
- Official YOLOX nano / tiny / m / l / x checkpoints load fully (642 / 462 / 606 / 750 / 894 tensors).
- GFLOPs at 640 (measured vs official): YOLOX-Nano 1.05 vs 1.08 (416), Tiny 6.41 vs 6.45 (416), S 26.69 vs 26.8, L 155.3 vs 155.6; RT-DETR R18 61.5 vs 60, R50 137.8 vs 136, R101 260.6 vs 259.
- ONNX (opset 18, dynamo exporter) with official weights at 640: YOLOX-S max abs diff 0.0055 px; RT-DETR-R18 boxes 0.001 px, labels identical.
- Official YOLOX-S checkpoint: 462 / 462 tensors loaded; detections on YOLOX's `assets/dog.jpg` match the official demo (bicycle 0.95, dog 0.91, truck 0.61).
- Official RT-DETR-R18 checkpoint: 464 / 464 tensors loaded (missing 0, unexpected 0); 20,184,464 parameters; on `dog.jpg`: dog 0.93, bicycle 0.93, truck 0.61. ImageNet ResNet-18-vd: 115 / 115 backbone tensors loaded.
- Official RT-DETR R34 / R50 / R50-M / R101 checkpoints: 574 / 736 / 714 / 991 tensors loaded, none missing or unexpected; learnable parameters 31.4M / 42.9M / 36.6M / 76.6M (paper: 31 / 42 / 36 / 76M). ImageNet R34 / R50 / R101 backbones load fully. On `dog.jpg` every variant finds dog, bicycle and truck (truck 0.84 for R34, 0.92 for R50 and R101).
- R50 recipe smoke run (3 steps, CPU): frozen stem weights and frozen BatchNorm statistics stay unchanged; other backbone convolutions update.
- RT-DETR fine-tuning from the COCO weights on the synthetic set (40 epochs, CPU, evaluated on the train split as an overfit check): AP 0.32 at epoch 10, 0.95 at 20, 0.99 at 40.

## Next steps
- Run on COCO val2017 once COCO is reachable: `cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s` (target AP 40.5 ± 0.3) and `cvlib eval configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd` (target AP 46.4 ± 0.3); likewise R34 48.9, R50-M 51.3, R50 53.1, R101 54.3.
- Then P2 models (D-FINE, RTMDet, FCOS), the scheduler, server and GUI.
- On a GPU machine: `cvlib bench <recipe> --save benchmarks/results/<gpu>` then `cvlib report benchmarks/results -o benchmarks/TABLE.md`.
- Open a PR from `feat/p1-core-framework` to `main` when P1 is done.
