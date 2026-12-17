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
  - Benchmark tooling: `cvlib bench` (params, GFLOPs via `FlopCounterMode`, batch-1 latency including postprocess), provenance records (git commit / dirty, recipe hash, GPU / driver / CUDA / torch), `cvlib eval --save`, `cvlib report` builds `benchmarks/TABLE.md`; size records for 17 models in `benchmarks/results/size/`.
  - ONNX export: `cvlib export <recipe> --weights ... -o m.onnx --check` (`cvlib/export/onnx.py`, extra `export`). Postprocess classes expose a traceable `deploy()`; normalisation is inside the graph.
  - D-FINE N / S / M / L / X: HGNetv2 nodes (`HGStem`, `HGStage`), `RepNCSPELAN4`, `SCDown`, `DFINEDecoder` (FDR, LQE, gated cross-attention, per-level sampling points) — `cvlib/modules/dfine.py`; `DFINECriterion` (GO-LSD union matching, FGL, DDF) — `cvlib/detectors/dfine.py`; converters `dfine_official`, `hgnetv2_imagenet`; weight sources `dfine_{n,s,m,l,x}` and `hgnetv2_{b0,b2,b4,b5}_imagenet`; graphs and COCO recipes generated from the official configs (regenerate with `scripts/gen/gen_dfine_yaml.py` and `gen_dfine_recipes.py`; RT-DETR variants with `gen_rtdetr_yaml.py`), `dfine_synthetic_smoke`.
  - Two-stage DETR schedule in the trainer: `train.no_aug_reload_best`, `train.ema_restart_decay`, `train.multi_scale_in_no_aug`, `train.ema_ramp`; the DETR pipeline disables photometric / zoom-out / IoU crop in the no-aug phase.
  - FCOS R50-FPN in torchvision's layout: nodes `ConvBias`, `UpsampleAdd`, `FCOSHead` — `cvlib/modules/fcos.py`; `FCOSCriterion`, `FCOSPostprocess` — `cvlib/detectors/fcos.py`; converters `fcos_torchvision` (91-row classifier reduced to 80 classes) and `torchvision_resnet`; weight sources `fcos_r50_fpn_torchvision`, `resnet50_imagenet_tv`; `configs/models/fcos_r50_fpn.yaml`, recipes `fcos_r50_fpn_coco` (torchvision reference setting), `fcos_synthetic_smoke`.
  - Engine features added for FCOS: `input.resize: keep_ratio` (`img_size: [short, max_long]`, padded to 32 with the mean colour), padding collate for different-sized images, `schedule.type: multistep` (`milestones` in epochs, `warmup_steps`, `warmup_factor`). The evaluator now clips boxes to the original image before scoring.
  - RTMDet tiny / s / m / l / x: nodes `CSPNeXtLayer`, `RTMDetHead` (convs shared across levels, per-level BN) — `cvlib/modules/rtmdet.py`; `Conv` / `SPPBottleneck` gained `bn: yolox | torch`; `RTMDetCriterion` (dynamic soft-label assignment, QFL, IoU-weighted GIoU), `RTMDetPostprocess` — `cvlib/detectors/rtmdet.py`; converters `rtmdet_official`, `cspnext_imagenet`; weight sources `rtmdet_{tiny,s,m,l,x}`; `configs/models/rtmdet.yaml` (scale presets), COCO recipes generated by `scripts/gen/gen_rtmdet_recipes.py`, `rtmdet_synthetic_smoke`.
  - Engine features added for RTMDet: `augment.pipeline: rtmdet` (`RTMDetTrainDataset`: mosaic on a 2x canvas, random resize, crop with retries, HSV, flip, pad, cached mixup; large-scale jitter in the no-aug stage), `schedule.type: flat_cosine` (`flat_epochs`, `warmup_steps`, `warmup_factor`, `min_lr_ratio`). The EMA now updates shared tensors once.
  - Experiment scheduler — `cvlib/scheduler/`: SQLAlchemy models `Job` / `Sweep` / `Metric` (SQLite at `$CVLIB_HOME/cvlib.db` by default, WAL; `owner_id` columns for multi-user later); `Scheduler` with priority + backfilling, GPU allocation via `CUDA_VISIBLE_DEVICES` (`CVLIB_GPUS` overrides detection; `reserved_gpus` stay free for GUI inference), CPU-job limit, multi-GPU train through `torch.distributed.run`, pause / resume / cancel (process-group SIGTERM, SIGKILL after `kill_grace`; `taskkill /T` on Windows), incremental `metrics.jsonl` ingestion, sweeps. Each job runs under `python -m cvlib.scheduler.worker`, which holds `.job.lock` and writes `.job_exit`, so a restarted scheduler adopts live jobs and requeues vanished ones with `--resume last.pt` (up to `max_restarts`). CLI `cvlib queue add|sweep|ls|show|log|cancel|pause|resume|run`; arguments after `--` go to the job's command.
  - Scripts: synthetic dataset, VOC to COCO, COCO subset.
  - CI: GitHub Actions, Ubuntu (py3.10, 3.12) and Windows (py3.12), ruff + pytest with CPU PyTorch.

## Unfinished items
- RTMDet: the COCO checkpoints (download.openmmlab.com) could not be fetched, so `rtmdet_*` sources are checked only by the hash prefix in their file names and the converter is tested on keys written from MMDetection's module layout, not on a real file. The CSPNeXt ImageNet backbones (needed by the tiny / s recipes) have no hash in their file names; the recipes load them from `$CVLIB_HOME/weights/`. RTMDet-X-P6 (P6 backbone, 4 levels) is not implemented; its GitHub weight link now returns Not Found.
- FCOS: the torchvision weights (download.pytorch.org) could not be fetched here, so `fcos_r50_fpn_torchvision` and `resnet50_imagenet_tv` are checked only by the 8-digit hash prefix in their file names, and the conversion has been verified against torchvision's model with random weights, not on the real file. Record the full SHA-256 once downloaded.
- D-FINE Objects365 checkpoints are not registered; `layer_scale` > 1 (wider auxiliary decoder layers) is not implemented (no official COCO model uses it).
- COCO val2017 weight verification for YOLOX-S and the RT-DETR variants (needs images.cocodataset.org, or a GPU machine with COCO).
- RT-DETR full-schedule reproduction (72 epochs on COCO; GPU required).
- RT-DETR Objects365-pretrained checkpoints are not registered (not needed for the COCO-only benchmark).
- GPU speed numbers (this container has no GPU); TensorRT export not attempted.
- FastAPI server, web GUI, annotation tool, component editor (P3+). The scheduler is not yet tested on a real GPU or on Windows (CI runs its tests on Windows with fake / CPU jobs).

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
- D-FINE's RepNCSPELAN4 / SCDown follow D-FINE's Apache-2.0 code; the original YOLOv9 repository is GPL-3.0, so never copy code from it (or from Ultralytics, AGPL-3.0).
- D-FINE optimizer: backbone learning rate via `group_lr_mult` (official per-regex groups). cvlib exempts every norm and bias (including HGNetv2's learnable-affine parameters) from weight decay; the official code applies decay to backbone biases. Small difference, noted in case a reproduction falls short.

- FCOS follows torchvision (not the original AdelaiDet code): anchor points at `x * stride` (no half-stride offset), strides computed as `input_size // feature_size`, P6 from P5, GroupNorm head. This is what makes the torchvision COCO weights (AP 39.2) usable. torchvision applies weight decay to every parameter; cvlib skips norms and biases.
- RTMDet follows MMDetection 3.x: BGR input with mean / std, letterbox to 640 with pad 114 (MMDetection rounds the resized size with +0.5; cvlib truncates, at most 1 px difference), points at `x * stride` without offset. The mosaic picks random dataset images rather than MMDetection's image cache (same distribution, no cache). Only tiny / s start from ImageNet weights; m / l / x train from scratch, as in the official configs.
- Blocked hosts in this container (to open later): images.cocodataset.org, download.pytorch.org, huggingface.co, download.openmmlab.com, cloudstor.aarnet.edu.au, www.dropbox.com. GitHub releases work.

## Test commands and results
- `uv run --no-sync ruff check .` — passes.
- `uv run --no-sync pytest` — 154 passed (CPU; export tests skip without onnxruntime).
- RTMDet: parameters tiny / s / m / l / x 4,896,168 / 8,886,924 / 24,709,188 / 52,315,804 / 94,855,572 (model zoo 4.8 / 8.89 / 24.71 / 52.3 / 94.86M); GFLOPs at 640 16.07 / 29.52 / 78.13 / 159.8 / 282.38, exactly 2x the model zoo's 8.1 / 14.8 / 39.27 / 80.23 / 141.67 (MMDetection reports MACs). QFL matches MMDetection's formula; assignment, criterion, postprocess, both pipeline stages and a two-stage CPU training run are tested.
- FCOS vs torchvision `fcos_resnet50_fpn` (random weights, randomised BatchNorm statistics): anchors identical (also for inputs not divisible by 128), head outputs within 5e-7, classification / GIoU / centre-ness losses and detections (boxes, scores, labels) match. 32,244,245 parameters (torchvision's 91-class model has 25,355 more in the classifier). GFLOPs at 800x1333: 427.8 (counted as 2 x MACs, the convention used for every model here).
- Official YOLOX nano / tiny / m / l / x checkpoints load fully (642 / 462 / 606 / 750 / 894 tensors).
- GFLOPs at 640 (measured vs official): YOLOX-Nano 1.05 vs 1.08 (416), Tiny 6.41 vs 6.45 (416), S 26.69 vs 26.8, L 155.3 vs 155.6; RT-DETR R18 61.5 vs 60, R50 137.8 vs 136, R101 260.6 vs 259.
- Official D-FINE checkpoints: N / S / M / L / X load 670 / 790 / 1049 / 1169 / 1437 tensors, none missing or unexpected; parameters 3.78 / 10.32 / 19.59 / 31.24 / 62.62M (paper 4 / 10 / 19 / 31 / 62M); GFLOPs at 640 7.3 / 25.7 / 58.4 / 93.6 / 207.5 (official 7 / 25 / 57 / 91 / 202). On `dog.jpg` every size finds dog (0.96), bicycle (0.93-0.97) and truck (0.73-0.92).
- D-FINE-S ONNX on `dog.jpg`: identical top-10 labels and scores, boxes within 0.0014 px over 261 detections (noise inputs give near-tied scores, so use `--check-image`).
- ONNX (opset 18, dynamo exporter) with official weights at 640: YOLOX-S max abs diff 0.0055 px; RT-DETR-R18 boxes 0.001 px, labels identical.
- Official YOLOX-S checkpoint: 462 / 462 tensors loaded; detections on YOLOX's `assets/dog.jpg` match the official demo (bicycle 0.95, dog 0.91, truck 0.61).
- Official RT-DETR-R18 checkpoint: 464 / 464 tensors loaded (missing 0, unexpected 0); 20,184,464 parameters; on `dog.jpg`: dog 0.93, bicycle 0.93, truck 0.61. ImageNet ResNet-18-vd: 115 / 115 backbone tensors loaded.
- Official RT-DETR R34 / R50 / R50-M / R101 checkpoints: 574 / 736 / 714 / 991 tensors loaded, none missing or unexpected; learnable parameters 31.4M / 42.9M / 36.6M / 76.6M (paper: 31 / 42 / 36 / 76M). ImageNet R34 / R50 / R101 backbones load fully. On `dog.jpg` every variant finds dog, bicycle and truck (truck 0.84 for R34, 0.92 for R50 and R101).
- R50 recipe smoke run (3 steps, CPU): frozen stem weights and frozen BatchNorm statistics stay unchanged; other backbone convolutions update.
- RT-DETR fine-tuning from the COCO weights on the synthetic set (40 epochs, CPU, evaluated on the train split as an overfit check): AP 0.32 at epoch 10, 0.95 at 20, 0.99 at 40.

## Next steps
- Once download.pytorch.org is reachable: `cvlib weights fetch fcos_r50_fpn_torchvision`, record its full SHA-256, then `cvlib eval configs/recipes/fcos_r50_fpn_coco.yaml --weights fcos_r50_fpn_torchvision` (target AP 39.2).
- Once download.openmmlab.com is reachable: `cvlib weights fetch rtmdet_s`, record its full SHA-256, check that every tensor loads, then `cvlib eval configs/recipes/rtmdet_s_coco.yaml --weights rtmdet_s` (targets tiny 41.1, s 44.6, m 49.4, l 51.5, x 52.8).
- Run on COCO val2017 once COCO is reachable: `cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s` (target AP 40.5 ± 0.3) and `cvlib eval configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd` (target AP 46.4 ± 0.3); likewise R34 48.9, R50-M 51.3, R50 53.1, R101 54.3; D-FINE N 42.8, S 48.5, M 52.3, L 54.0, X 55.8 (`cvlib eval configs/recipes/dfine_s_coco.yaml --weights dfine_s`).
- Next in this container: FastAPI server (`cvlib serve`, scheduler in a background thread), then the web GUI.
- On a GPU machine: `cvlib bench <recipe> --save benchmarks/results/<gpu>/<name>.json` then `cvlib report benchmarks/results --output benchmarks/TABLE.md`.
- Open a PR from `feat/p1-core-framework` to `main` when P1 is done.
