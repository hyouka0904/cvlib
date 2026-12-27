# Data and training

Datasets, augmentation pipelines and the `Trainer`: everything `cvlib train` does between a recipe and
`best.pt`.

## Purpose and scope

- One internal annotation format: COCO JSON. VOC and other datasets are converted
  ([`scripts/voc_to_coco.py`](../../../scripts/voc_to_coco.py)); annotation snapshots from the
  [annotation tool](annotation.md) are written as COCO too.
- One trainer for every detector family and for instance segmentation: AMP, EMA, gradient accumulation,
  checkpoint / resume, DDP (Linux only), periodic evaluation, metric logs the scheduler can stream.
- A recipe gives the **effective** total batch; the per-device batch and gradient accumulation are
  derived from the hardware, so one recipe gives comparable runs on a small GPU and on several GPUs.

## Source

| File | Role |
|---|---|
| [`cvlib/data/coco.py`](../../../cvlib/data/coco.py) | `COCODetection`: images, boxes, contiguous labels, optional polygons |
| [`cvlib/data/transforms.py`](../../../cvlib/data/transforms.py) | resizing (`letterbox`, `stretch`, `keep_ratio`, `resize_image`), the training transforms, `MosaicDataset`, `RTMDetTrainDataset` |
| [`cvlib/data/loader.py`](../../../cvlib/data/loader.py) | `build_loader`, `collate` |
| [`cvlib/data/names.py`](../../../cvlib/data/names.py) | `COCO80`, `VOC20`, `recipe_class_names` |
| [`cvlib/engine/base.py`](../../../cvlib/engine/base.py) | `BaseTrainer`: setup, training loop, checkpoints and run records shared by the trainers of every task; `plan_batches`, `steps_per_epoch`, `build_param_groups`, `build_optimizer`, `build_lr_schedule`, `freeze_nodes` |
| [`cvlib/engine/trainer.py`](../../../cvlib/engine/trainer.py) | `Trainer`: detection and instance segmentation |
| [`cvlib/engine/schedule.py`](../../../cvlib/engine/schedule.py) | `WarmupCosine`, `WarmupConstant`, `WarmupMultiStep`, `WarmupFlatCosine` |
| [`cvlib/engine/ema.py`](../../../cvlib/engine/ema.py), [`precision.py`](../../../cvlib/engine/precision.py), [`dist.py`](../../../cvlib/engine/dist.py), [`logger.py`](../../../cvlib/engine/logger.py) | EMA, AMP dtype selection, DDP helpers, metric loggers |

## Data

- `COCODetection(ann_file, img_dir, transform, with_masks)` maps COCO category ids to contiguous labels
  `0..C-1` (`num_classes`). Images are read with OpenCV as BGR.
- Every transform returns `(image CHW float32 BGR 0-255, boxes xyxy, labels, meta)`; the `Detector`
  normalises inside the model ([Detectors](detectors.md#detector)).
- `ValTransform` resizes only. `meta` carries the ratio and original size, used to map predictions back.

### Augmentation pipelines (`augment.pipeline`)

| Pipeline | Used by | Steps |
|---|---|---|
| `yolox` (default) | YOLOX, FCOS | `MosaicDataset` (mosaic, random affine, mixup) → `TrainTransform` (HSV, flip, resize, drop tiny boxes) |
| `detr` | RT-DETR, D-FINE | `DETRTrainTransform`: photometric distortion, zoom-out, SSD IoU crop, flip, stretch resize |
| `rtmdet` | RTMDet | `RTMDetTrainDataset`: stage 1 mosaic on a 2× canvas with a mixup cache, stage 2 without |
| `seg` | YOLOX-Seg | `SegTrainTransform`: HSV, flip, random affine moving polygons with the image (no mosaic / mixup) |

The last `schedule.no_aug_epochs` epochs switch the strong augmentation off (`enable_mosaic`, `strong`);
YOLOX also adds its L1 loss then (`use_l1`).

## Training

```mermaid
flowchart TD
  A[load_recipe + overrides] --> B[Trainer.__init__]
  B --> B1[check_recipe: task, data, masks]
  B --> B2[datasets and augmentation]
  B --> B3["detector_from_recipe; pretrained weights"]
  B --> B4["plan_batches: device batch x world x accumulate"]
  B --> B5[optimizer groups, LR schedule, AMP, EMA, DDP]
  B --> C{epoch loop}
  C --> D[micro-batches: forward, loss / accumulate, backward]
  D --> E[optimizer step, LR, EMA, log every log_interval]
  E --> C
  C --> F[last.pt every epoch]
  C --> G[evaluate every eval_interval]
  G --> H[best.pt by the task's primary metric]
  G --> I[errors.json after the final evaluation]
```

Recipe keys read by the trainer (defaults in [`trainer.py`](../../../cvlib/engine/trainer.py) and [`base.py`](../../../cvlib/engine/base.py)):

| Section | Keys |
|---|---|
| `data` | `img_size`, `num_workers`, `train` / `val` (`ann_file`, `img_dir`) |
| `optim` | `type` (`SGD` / `AdamW` / `Adam` / `Adadelta`), `lr`, `base_batch` (LR scales with the effective batch), `weight_decay`, `momentum`, `nesterov`, `betas`, `rho` and `eps` (Adadelta), `group_lr_mult` |
| `schedule` | `type` (`cosine`, `constant`, `exponential`, `multistep`, `flat_cosine`, `poly`), `epochs`, `warmup_epochs` / `warmup_steps`, `no_aug_epochs`, `min_lr_ratio`, `milestones`, `gamma`, `decay_steps` (`exponential`: steps per factor `gamma`), `flat_epochs`, `power`, `warmup_ratio` (`poly`: warm-up as a share of all steps) |
| `train` | `batch` (effective), `device_batch`, `amp` (`auto` / `bf16` / `fp16` / `fp32`), `ema`, `ema_decay`, `clip_grad`, `multi_scale`, `freeze_nodes`, `eval_interval`, `save_interval`, `log_interval`, `max_steps`, `seed`, `tensorboard` |
| `lora`, `distill` | train a small part beside the pretrained weights; learn from a teacher ([Fine-tuning](fine-tuning.md)) |
| top level | `pretrained` (official source name, or `{path, converter}`), `num_classes` (must match the training set) |

- Norm layers and biases get no weight decay (`build_param_groups`).
- The last partial batch of an epoch is dropped, unless a process would then have no batch at all.
- Numbers may be written `1e-4` in recipes and `--set` (plain YAML 1.1 reads that as text). Paths (`ann_file`,
  `img_dir`, `mask_dir`, `root`, …) are relative to the recipe file.
- `cvlib train --weights <value>` replaces `pretrained`, in the forms of
  [`weights_spec`](inference-export-weights.md#weights); the GUI's initial weights use it.
- `amp: auto` picks bf16 where supported, fp16 on other CUDA devices, fp32 on CPU.
- DDP starts from `torchrun`'s environment (`engine/dist.py`); on Windows training is single-GPU.

### Outputs (`--work-dir`, default `runs/<recipe stem>`)

| File | Contents |
|---|---|
| `metrics.jsonl` | one JSON line per log step (`step`, `phase`, `time`, metric values); the scheduler streams it |
| `last.pt`, `best.pt`, `epoch_<n>.pt` | model, EMA, optimizer, scaler, epoch, step, best AP and RNG states (written atomically) |
| `run_info.json`, `recipe.yaml` | provenance (git commit, recipe hash, hardware, versions, seed, batch plan) and the resolved recipe |
| `errors.json` | error breakdown of the final evaluation ([Evaluation](evaluation-and-benchmarks.md)) |

Resuming (`--resume last.pt`) restores all of it, so the run continues where it stopped (with DDP the RNG
states are rank 0's; the other ranks reseed from the epoch); the scheduler does
this by itself for paused or crashed training jobs ([Scheduler](scheduler.md)).

## Example

```bash
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke --set train.batch=4
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke --resume runs/smoke/last.pt
```

```python
from cvlib.core.config import load_recipe
from cvlib.engine.trainer import Trainer

recipe = load_recipe("configs/recipes/yolox_synthetic_smoke.yaml", ["schedule.epochs=1", "train.max_steps=2"])
metrics = Trainer(recipe, "runs/api-smoke", device="cpu").train()   # last validation metrics
print(metrics["AP"])
```

## Errors

- `Trainer` raises `ValueError` before training for incompatible recipes (`check_recipe`), an unknown
  augment pipeline or `amp` mode, `num_classes` different from the training set, or a `seg` pipeline on a model
  without a mask branch.
- Instance segmentation checks polygon coverage: box-only instances are allowed but warned about.

## Tests

[`tests/test_data_and_engine.py`](../../../tests/test_data_and_engine.py) (transforms, schedules, batch planning,
checkpoints), [`tests/test_train_smoke.py`](../../../tests/test_train_smoke.py) (every family trains on CPU),
[`tests/test_dist.py`](../../../tests/test_dist.py) (DDP helpers, a two-process training run), [`tests/test_instance_seg.py`](../../../tests/test_instance_seg.py).

## Extending

- A new augmentation pipeline: a transform (or dataset wrapper) in `cvlib/data/transforms.py` that keeps
  the output format above, chosen by a new `augment.pipeline` value in `Trainer.__init__`; claim it in
  `TASKS` if it only fits one task.
- A new schedule: a class in `cvlib/engine/schedule.py` with `__call__(step) -> lr`, selected by
  `schedule.type` in `build_lr_schedule`.
- A trainer for a new task: derive from `BaseTrainer` (see its docstring for the setup order) and override
  `_losses`, `_prepare` or `_restore` where the task differs.

## Related

[Model graphs](model-graph.md) · [Detectors](detectors.md) · [Evaluation](evaluation-and-benchmarks.md) ·
[Scheduler](scheduler.md) · [Annotation](annotation.md) (snapshots) ·
[Fine-tuning](fine-tuning.md) · [Preview, data exploration and speed](data-exploration.md)
