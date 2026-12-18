# HANDOFF

## Task goal
cvlib: reproduce computer-vision papers in pure PyTorch, compare them with the published numbers, and run the whole loop (graph editor → queue → benchmark → annotation → pre-label → error analysis → retrain) from one web GUI. Design and rules: `docs/PLAN.md`; commands: `docs/USAGE.md`.

## Where things are
| Area | Code |
|---|---|
| Registry, recipes, overrides | `cvlib/core/` |
| Model graphs (YAML → validated, shape-inferred `GraphModel`) | `cvlib/graph/`, `configs/models/` |
| Components | `cvlib/modules/` |
| Detectors: criterion + postprocess per family | `cvlib/detectors/` |
| Data, augmentation | `cvlib/data/` |
| Trainer, evaluator, error breakdown, bench, provenance | `cvlib/engine/` |
| Weight sources and converters | `cvlib/weights/` |
| Queue (SQLAlchemy jobs, worker process, GPU allocation) | `cvlib/scheduler/` |
| Annotation store, formats, video tracks, pre-labelling | `cvlib/annotate/` |
| FastAPI server, catalog, inference cache | `cvlib/server/` |
| React GUI (built into `cvlib/server/static/`) | `web/` |
| Generators for D-FINE / RT-DETR / RTMDet graphs and recipes | `scripts/gen/` |

P1 is merged into `main` (hyouka0904/cvlib#1). Current branch: `feat/instance-segmentation`.

## Unfinished / unverified
- **No COCO accuracy verified yet.** Official checkpoints load tensor for tensor (YOLOX, RT-DETR, D-FINE) and give the right detections on `dog.jpg`, but COCO val2017 is blocked here. GPU speed numbers and TensorRT are not done (no GPU).
- FCOS (`download.pytorch.org`) and RTMDet (`download.openmmlab.com`) weights could not be fetched: sources are checked only by the hash prefix in their file names; FCOS matches torchvision numerically with random weights; the RTMDet converter is tested on keys written from MMDetection's layout. The CSPNeXt ImageNet backbones have no hash; tiny / s recipes load them from `$CVLIB_HOME/weights/`. RTMDet-X-P6 is not implemented.
- Not registered: Objects365 checkpoints (RT-DETR, D-FINE); D-FINE `layer_scale` > 1 (no COCO model uses it).
- Scheduler not yet run on a real GPU or a real Windows machine (CI covers Windows with CPU / fake jobs).
- Annotation editor not tried with hundreds of boxes per image; SAM 2 / masks need weights from blocked hosts. Browser playback of annotated videos depends on OpenCV having avc1 (else mp4v, which browsers will not play; the page offers a download).
- No dependency-licence check in CI yet.

## Key decisions (not obvious from the code)
- Parameters live under `nodes.<node_id>.*`, so official checkpoints map by renaming prefixes. Checkpoints load with `weights_only=True`. Weights and datasets never go into the repo.
- RT-DETR follows `rtdetr_pytorch` (v1): eval input stretched to 640×640, RGB / 255, no mean / std. OpenCV bilinear resize vs the official PIL antialiased resize may shift AP slightly: check this first if AP is off.
- D-FINE: RepNCSPELAN4 / SCDown follow D-FINE's Apache-2.0 code (never YOLOv9's GPL code). cvlib exempts all norms and biases from weight decay; the official code decays backbone biases.
- FCOS follows torchvision, not AdelaiDet: points at `x * stride` (no half-stride offset), strides `input // feature`, P6 from P5, GroupNorm head. torchvision decays every parameter; cvlib skips norms and biases.
- RTMDet follows MMDetection 3.x: BGR with mean / std, letterbox 640 pad 114 (cvlib truncates the resized size, MMDetection rounds: ≤ 1 px), points without offset, mosaic from random images instead of a cache. Only tiny / s start from ImageNet weights.
- Annotation: files are referenced in place; predictions are pending until accepted; a finished image without shapes is a negative sample; videos store keyframes only (linear interpolation, hold after the last, `_outside` ends a track). Pre-labelling is a queue job so it gets a GPU.
- GFLOPs are 2 × MACs everywhere (MMDetection reports MACs, so its numbers are half of ours).

## Verification results
| Check | Result |
|---|---|
| Official checkpoints load | YOLOX nano–x 642 / 462 / 462 / 606 / 750 / 894 tensors; RT-DETR R18 / R34 / R50 / R50-M / R101 464 / 574 / 736 / 714 / 991; D-FINE N–X 670 / 790 / 1049 / 1169 / 1437; none missing or unexpected |
| `dog.jpg` detections | YOLOX-S matches the official demo (bicycle 0.95, dog 0.91, truck 0.61); every RT-DETR and D-FINE size finds dog, bicycle, truck |
| Parameters vs papers | RT-DETR 20.2 / 31.4 / 42.9 / 36.6 / 76.6M (paper 20 / 31 / 42 / 36 / 76); D-FINE 3.78 / 10.32 / 19.59 / 31.24 / 62.62M; RTMDet tiny–x 4.90 / 8.89 / 24.71 / 52.32 / 94.86M (zoo 4.8 / 8.89 / 24.71 / 52.3 / 94.86); FCOS 32,244,245 |
| GFLOPs vs official | within 3 % (e.g. YOLOX-S 26.69 vs 26.8, RT-DETR-R18 61.5 vs 60, D-FINE-L 93.6 vs 91); all in `benchmarks/TABLE.md` |
| FCOS vs torchvision (random weights) | anchors identical, head outputs within 5e-7, losses and detections match |
| ONNX vs PyTorch | YOLOX-S 0.0055 px; RT-DETR-R18 0.001 px; D-FINE-S 0.0014 px over 261 detections (use `--check-image`, noise gives tied scores) |
| RT-DETR fine-tune on the synthetic set | AP 0.32 / 0.95 / 0.99 at epoch 10 / 20 / 40 (overfit check) |

## Gotchas
- pytest under xdist: `tests/conftest.py` gives each worker one torch thread (N workers × N threads ran slower than serial).
- Starlette's `StaticFiles` hands over `os.path`-normalised paths (`api\x` on Windows).
- React Flow (editor): keep `elevateEdgesOnSelect` off; node objects must not depend on measured sizes (a new object is re-measured and hides the nodes); measured sizes come from `useNodesStore`.
- SQLite tables have no AUTOINCREMENT: a deleted last row's id is reused, so caches are keyed by file, not by id.
- Blocked hosts in the cloud container: images.cocodataset.org, download.pytorch.org, huggingface.co, download.openmmlab.com, cloudstor.aarnet.edu.au, www.dropbox.com (GitHub releases work).

## Test commands and results
- `uvx ruff check .` — passes.
- `uv run --no-sync pytest -n auto` — 212 passed (about 1 min on 4 cores; CPU, export tests skip without onnxruntime).
- `cd web && npm run typecheck && npm test && npm run build` — 68 passed.

## Next steps
- With COCO reachable: `cvlib eval configs/recipes/<recipe>.yaml --weights <source>` for every model; targets in `benchmarks/paper.yaml` (accept |ΔAP| ≤ 0.3; RT-DETR-R18 compare with 46.4 from `rtdetr_pytorch`).
- With download.pytorch.org / download.openmmlab.com reachable: fetch `fcos_r50_fpn_torchvision` and `rtmdet_*`, record full SHA-256, check that every tensor loads, evaluate (FCOS 39.2; RTMDet 41.1 / 44.6 / 49.4 / 51.5 / 52.8).
- **Release reminder (tell the user when this comes up):** once COCO AP is verified, suggest tagging `v0.1.0` (GitHub Release with the wheel, GUI prebuilt; no PyPI or standalone installer yet; `0.x` = no compatibility promise). Before that, check how the annotation database handles schema changes (add migrations if needed); recipe / graph YAML and `nodes.<id>.*` names also bind users.
- On a GPU machine: `cvlib bench <recipe> --save benchmarks/results/<gpu>/<name>.json`, then `cvlib report benchmarks/results --output benchmarks/TABLE.md`.
- Doable without blocked hosts: export a graph as standalone PyTorch code, an annotation review workflow, KITTI / CVAT XML export, a licence check in CI.
