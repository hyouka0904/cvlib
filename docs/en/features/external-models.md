# External models

Scores a model that was not trained with cvlib: from its prediction file, or by running its ONNX file. The numbers come
from the same evaluation code as cvlib's own models.

## Purpose and scope

- Tasks: detection, instance segmentation, image classification, semantic segmentation, keypoints; new views of a scene and
  surfaces ([3-D scenes](scenes.md#results-from-elsewhere)), from result files only.
- The evaluation data must be on this machine: a snapshot of your own data set, or a public one.
- Results are marked as external everywhere and never count as a reproduced paper, whatever their name or data.
- Not included: running foreign Python code or checkpoints; tasks of the task kits; action recognition.

## Quick start

From a prediction file, or from an ONNX file `cvlib export` wrote:

```bash
cvlib external run results.json --task detect --ann val.json --images val/ --name my-detector
cvlib external run model.onnx --task detect --ann val.json --images val/ --save result.json
```

For anything else, write a description. `template` prints one to fill in, `check` reads the files without scoring them:

```bash
cvlib external template detect --onnx > model.yaml
cvlib external check model.yaml
cvlib external run model.yaml --save result.json --errors
```

- **GUI**: *Compare* → *Evaluate an external model*. *Check the files* does what `check` does; *Evaluate* queues a job.
- **Terminal interface**: `/external` with the arguments of `cvlib external run`, plus `--gpus` and `--priority`.

Queued descriptions are kept in `$CVLIB_HOME/external`.

## Prediction files

| Task | File |
|---|---|
| `detect` | COCO results |
| `instance_seg` | COCO results with `segmentation`: RLE of the image's size, or polygons |
| `classify` | CSV / TSV or JSON |
| `semantic_seg` | folder with one PNG of class numbers per image, named like the image and as large |
| `keypoint` | COCO keypoint results |
| `novel_view` | folder with one picture per test photo ([details](scenes.md#results-from-elsewhere)) |
| `shape` | PLY, OBJ or GLB, or a folder of them |

**Detection.** Boxes are `[x, y, width, height]` in pixels of the original image. `file` may stand in place of `image_id`.

```json
[{"image_id": 1, "category_id": 3, "bbox": [10.5, 20, 40, 32], "score": 0.91}]
```

**Classification.** Scores for each class (columns are named after the classes, in any order), or only the class. Without
scores there is no top-5.

```text
file,cat,dog            file,label
a.jpg,0.9,0.1           a.jpg,cat
b.jpg,0.2,0.8           b.jpg,dog
```

**Keypoints.** With `ann_id`, each result belongs to that labelled instance and the score is PCK, as in `cvlib eval`;
`"keypoints": null` stands for an instance the model did not find. Without it the results are scored by OKS AP over all
persons, the protocol of the papers.

```json
[{"image_id": 1, "category_id": 1, "ann_id": 7, "keypoints": [120, 80, 0.9, 131, 78, 0.8], "score": 0.7}]
```

`cvlib eval … --predictions FILE` writes the predictions of a cvlib model in these formats.

### What is refused

The message names the first cases of each.

- An image without a prediction. A detector that found nothing says so with `allow_empty: true`, or by listing all images
  it looked at: `{"images": [1, 2, 3], "results": […]}`.
- Images, classes or annotations the data does not have; a second prediction for the same image or instance.
- Boxes from 0 to 1, boxes given as corners, masks of another size, scores that are not numbers.

### Class numbers

Numbers in a prediction file are category ids of the data. `labels: index` means positions 0, 1, 2, … in the data's class
order (sorted by id). A model with its own order or other classes lists them; `null` is a class the data lacks, whose
predictions are ignored:

```yaml
classes: [person, null, car]
```

## ONNX files

Files of `cvlib export` carry their preprocessing, classes and thresholds and need no settings. Others are described by
`input` and `output`:

```yaml
task: detect
name: their-yolo
onnx: yolo.onnx
data: {ann_file: instances_val.json, img_dir: val/}
input: {size: 640, resize: letterbox_center, color: rgb, divide: 255}
output: {format: yolo, nms: 0.7, conf: 0.001}
info: {source: "their repository", training: "COCO, 300 epochs"}
```

### `input`

| Key | Default | Meaning |
|---|---|---|
| `size` | the file's | side, or `[height, width]` |
| `resize` | by task | `letterbox_center`, `letterbox` (padding right and below), `stretch`, `center_crop` |
| `color` | `rgb` | order of the channels |
| `divide`, `mean`, `std` | 255, 0, 1 | `(pixel / divide - mean) / std` |
| `pad` | 114 | padding pixel, 0–255 |
| `layout` | `nchw` | or `nhwc` |
| `crop_ratio`, `interpolation` | 0.875, `linear` | classification |
| `padding` | 1.25 | keypoints: size of the crop relative to the box |

### `output`

| `format` | Outputs of the file |
|---|---|
| `yolo` (default) | box and class scores in one table (YOLOv8, v9, v11); masks from prototypes |
| `yolo_obj` | box, objectness, class scores (YOLOv5, v7) |
| `boxes_scores` | boxes and class scores apart |
| `detr` | class logits, boxes `cxcywh` from 0 to 1 |
| `boxes_scores_labels` | finished detections in three outputs (torchvision, RT-DETR, D-FINE) |
| `detections` | finished detections in one table; `columns` gives their order |
| `heatmap` (default), `simcc`, `points` | keypoints |

- `boxes`, `scores`, `labels`, `masks` name the outputs where their shapes do not tell them apart.
- `box` (`xyxy`, `xywh`, `cxcywh`), `coords` (`input`, `normalized`), `activation` (`none`, `sigmoid`, `softmax`),
  `multi_label`, `nms`, `conf`, `max_det` change what the format implies.
- Classification and semantic segmentation take one output of scores (softmax unless told otherwise); segmentation also a
  map of class numbers.
- Keypoint models get the labelled boxes, or the detections in `data.boxes`.

`check` runs the model on one image and says which setting does not fit.

## Record

`--save` writes a record of kind `eval` with `external: {from, file, sha256, info, …}`, `recipe: null`, the usual
`metrics`, `images` and `data`, and for ONNX files `size` and `speed` (ONNX Runtime, preprocessing and postprocessing
included). `info` is shown as declared and never checked. `--limit N` runs an ONNX file on N images and marks the record as
a trial. Detection, classification, segmentation and keypoint reports appear on the job's page as for own models.

## Python

```python
from cvlib.external import load_spec
from cvlib.external.run import check, evaluate, make_record

spec = load_spec("model.yaml")
check(spec)
result = evaluate(spec, device="cpu")
print(result.metrics["AP"], make_record(spec, result)["external"]["from"])
```

`ExternalError` (a `ValueError`) explains what does not fit.

## Source

| File | Role |
|---|---|
| [`spec.py`](../../../cvlib/external/spec.py) | the description, templates |
| [`evalset.py`](../../../cvlib/external/evalset.py) | evaluation data, class order, calls into cvlib's evaluators |
| [`results.py`](../../../cvlib/external/results.py) | prediction files and their checks |
| [`onnx_model.py`](../../../cvlib/external/onnx_model.py) | foreign ONNX files: preprocessing and output formats |
| [`run.py`](../../../cvlib/external/run.py) | `check`, `evaluate`, `make_record` |
| [`jobs.py`](../../../cvlib/external/jobs.py) | the job kind `external`, evaluation data to choose from |

## Limits

- COCO results rounded by another tool can differ from its own report in the last digits.
- Accuracy on real public data and speed on a GPU have not been checked yet
  ([GPU checklist](../guides/gpu-verification.md)).

## Tests

`tests/test_external.py`: one model per task scored by `cvlib eval`, from its predictions and from its ONNX file; every
output format with a hand-made file; every refusal.

## Related

[Evaluation](evaluation-and-benchmarks.md) · [ONNX export](inference-export-weights.md) · [Scheduler](scheduler.md) ·
decision [D36](../design/decisions.md)
