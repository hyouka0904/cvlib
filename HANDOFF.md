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
  - Scripts: synthetic dataset, VOC to COCO, COCO subset.
  - CI: GitHub Actions, Ubuntu (py3.10, 3.12) and Windows (py3.12), ruff + pytest with CPU PyTorch.

## Unfinished items
- RT-DETR, D-FINE, RTMDet, FCOS (P1 needs RT-DETR; the rest are P2).
- COCO val2017 weight verification (needs images.cocodataset.org, or a GPU machine with COCO).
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

## Test commands and results
- `uv run --no-sync ruff check .` — passes.
- `uv run --no-sync pytest` — 27 passed (CPU, ~16 s).
- Official YOLOX-S checkpoint: 462 / 462 tensors loaded; detections on YOLOX's `assets/dog.jpg` match the official demo (bicycle 0.95, dog 0.91, truck 0.61).

## Next steps
- RT-DETR (ResNet-D backbone, hybrid encoder, deformable decoder with a pure-PyTorch fallback, Hungarian matcher, losses) and its official weight converter.
- Run `cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s` on COCO val2017 once COCO is reachable; target AP 40.5 ± 0.3.
- Open a PR from `feat/p1-core-framework` to `main` when P1 is done.
