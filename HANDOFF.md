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
  - Engine features added for DETR training: nodes with `uses_targets = True` receive `targets` and `image_size`; `input.resize: letterbox | stretch`; `augment.pipeline: yolox | detr` (photometric distort, zoom-out, IoU crop, flip); `optim.group_lr_mult` per graph node group; `schedule.type: cosine | constant`; `train.multi_scale` (batch-level resize).
  - Scripts: synthetic dataset, VOC to COCO, COCO subset.
  - CI: GitHub Actions, Ubuntu (py3.10, 3.12) and Windows (py3.12), ruff + pytest with CPU PyTorch.

## Unfinished items
- D-FINE, RTMDet, FCOS (P2). RT-DETR R34 / R50 / R101 graphs (only R18 is written and verified).
- COCO val2017 weight verification for YOLOX-S and RT-DETR-R18 (needs images.cocodataset.org, or a GPU machine with COCO).
- RT-DETR full-schedule reproduction (72 epochs on COCO; GPU required).
- YOLOX-nano (needs depthwise variants of the graph YAML).
- Speed / FLOPs measurement tooling.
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
- `uv run --no-sync pytest` — 41 passed (CPU).
- Official YOLOX-S checkpoint: 462 / 462 tensors loaded; detections on YOLOX's `assets/dog.jpg` match the official demo (bicycle 0.95, dog 0.91, truck 0.61).
- Official RT-DETR-R18 checkpoint: 464 / 464 tensors loaded (missing 0, unexpected 0); 20,184,464 parameters; on `dog.jpg`: dog 0.93, bicycle 0.93, truck 0.61. ImageNet ResNet-18-vd: 115 / 115 backbone tensors loaded.
- RT-DETR fine-tuning from the COCO weights on the synthetic set (40 epochs, CPU, evaluated on the train split as an overfit check): AP 0.32 at epoch 10, 0.95 at 20, 0.99 at 40.

## Next steps
- Run on COCO val2017 once COCO is reachable: `cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s` (target AP 40.5 ± 0.3) and `cvlib eval configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd` (target AP 46.4 ± 0.3).
- Optional: RT-DETR R34 / R50 graphs and sources (same converter; R50 uses bottleneck blocks and encoder expansion 1.0, 6 decoder layers).
- Then P2 models (D-FINE, RTMDet, FCOS) or speed / FLOPs tooling.
- Open a PR from `feat/p1-core-framework` to `main` when P1 is done.
