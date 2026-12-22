# Evaluation and benchmarks

COCO evaluation, the detection error breakdown, model size and speed measurement, provenance records and
the benchmark tables. Tracking metrics are documented with [Tracking](tracking.md).

## Purpose and scope

- Accuracy uses pycocotools, the same code as the official COCO evaluation, for boxes and (for instance
  segmentation) masks.
- Every result can be traced back: records carry the git commit, recipe hash, hardware and library
  versions.
- Speed is reported per device and precision, never mixed across hardware. Benchmark rules are in
  [`benchmarks/README.md`](../../benchmarks/README.md) and [PLAN.md](../PLAN.md).
- Status: model size is measured for every shipped COCO recipe; **COCO accuracy and GPU speed are pending**
  a GPU machine; the list is in [GPU verification](../guides/gpu-verification.md).

## Source

| File | Role |
|---|---|
| [`cvlib/engine/evaluator.py`](../../cvlib/engine/evaluator.py) | `COCOEvaluator` (`predict`, `score`, `evaluate`, `errors`), `stat_names`, `merge_ranks` |
| [`cvlib/engine/errors.py`](../../cvlib/engine/errors.py) | `analyze`, `format_table`: where the AP50 goes (TIDE-style) |
| [`cvlib/engine/bench.py`](../../cvlib/engine/bench.py) | `count_params`, `count_flops`, `measure_speed` |
| [`cvlib/engine/provenance.py`](../../cvlib/engine/provenance.py) | `provenance`, `recipe_hash`, `git_info`, `gpu_info`, `environment_info` |
| [`cvlib/engine/report.py`](../../cvlib/engine/report.py) | `save_record`, `load_records`, `build_tables` |
| [`benchmarks/`](../../benchmarks/) | `results/` (records), `TABLE.md` (generated), `paper.yaml` (published AP to reproduce) |

## Evaluation

- `COCOEvaluator(ann_file, cat_ids, iou_types=("bbox",))`: `predict(detector, loader, device)` runs the model
  and maps detections back to original pixels as COCO results, `score(results)` runs pycocotools,
  `evaluate(...)` does both, and `errors(results)` gives the breakdown below. Metric names are the COCO stats (`AP`, `AP50`, `AP75`, `APs`, `APm`, `APl`, `AR1`, …);
  mask metrics use the same names with a `mask_` prefix, so detection runs keep their old names.
- For mask evaluation, instances annotated with a box only become ignored (crowd) regions
  (`segm_ground_truth`).
- Under DDP every rank predicts its share; `merge_ranks` removes the images a `DistributedSampler` repeats.

## Error breakdown

`analyze(gt, results)` splits the AP50 gap into `cls`, `loc`, `both`, `dupe`, `bkg` and `miss`, each as the
AP gained by fixing that error type alone (in the spirit of TIDE, Bolya et al. 2020). The trainer writes
it as `errors.json` after the final evaluation, `cvlib eval --errors` prints it, and the experiment page
shows it.

## Size and speed

- `count_params`, and `count_flops` (multiply-add = 2 FLOPs, batch 1, the papers' convention; MMDetection
  reports MACs, so its numbers are half).
- `measure_speed` times normalisation + network + postprocess (NMS included) at batch 1 after warm-up;
  `--half` uses FP16 on CUDA.

## Records and tables

```mermaid
flowchart LR
  E["cvlib eval --save"] --> R[(benchmarks/results/*.json)]
  B["cvlib bench --save"] --> R
  R -->|cvlib report| T[benchmarks/TABLE.md]
  R --> L["GUI leaderboard<br/>GET /api/leaderboard"]
  P[benchmarks/paper.yaml] --> L
```

A record holds `kind` (`eval` / `bench`), `name`, the metrics and a `provenance` block. `build_tables`
groups them into accuracy, size and per-device speed tables. A detection `eval` record also holds `images`, the number of
images evaluated; the table shows it, and the leaderboard compares a record with the paper only when it covers all 5000
images of COCO val2017, so a trial run on a subset never counts as verified.

`cvlib bench` measures a model at its own input: `data.img_size` (square), `data.input_size` for a keypoint model
(`[width, height]` in the record) or `[keypoints, samples]` for an action model. `--size` asks for another square.

## Example

```bash
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --save benchmarks/results/yolox_s.json --errors
cvlib bench configs/recipes/yolox_s_coco.yaml --iters 0 --save benchmarks/results/size/yolox_s.json
cvlib report benchmarks/results --output benchmarks/TABLE.md
```

```python
from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.engine.bench import count_flops, count_params

det = detector_from_recipe(load_recipe("configs/recipes/yolox_s_coco.yaml"), with_criterion=False).eval()
print(count_params(det) / 1e6, count_flops(det, 640) / 1e9)   # about 8.97 M parameters, 26.7 GFLOPs
```

`cvlib eval` needs the recipe's validation set (COCO val2017 for the `*_coco` recipes).

## Tests

[`tests/test_bench.py`](../../tests/test_bench.py) (FLOPs, records, tables), [`tests/test_errors.py`](../../tests/test_errors.py)
(error breakdown), [`tests/test_data_and_engine.py`](../../tests/test_data_and_engine.py) (evaluator),
[`tests/test_instance_seg.py`](../../tests/test_instance_seg.py) (mask metrics).

## Extending

- A new metric for an existing task: compute it in `COCOEvaluator.score` and add its name to
  `stat_names`, so loggers, records and the GUI pick it up.
- A new task's evaluation: give the task its `iou_types` and `primary_metric` in `TASKS`
  ([Model graphs](model-graph.md#tasks)).

## Related

[Training](data-and-training.md) · [Detectors](detectors.md) · [Tracking](tracking.md) (HOTA / CLEAR / IDF1) ·
[`benchmarks/README.md`](../../benchmarks/README.md)
