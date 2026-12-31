# Inference, export and weights

Running a trained or official model on images and videos, exporting it to ONNX, and fetching and
converting official checkpoints.

## Purpose and scope

- One inference path for the CLI, the GUI, pre-labelling and pipelines: resize as the detector's
  `InputSpec` says, `Detector.predict`, then `Detections.unresize` back to original pixels.
- Official checkpoints are downloaded from their publishers, checked by SHA-256 and converted to cvlib
  parameter names. Weights are never committed to the repository.
- ONNX export covers every task except video object segmentation, whose memory grows with the video, and own experiments.

## Source

| File | Role |
|---|---|
| [`cvlib/api.py`](../../../cvlib/api.py) | `detector_from_recipe`, `load_pretrained` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `Predictor`, `weights_spec`, `weights_identity`, `model_signature`, `file_sha256` |
| [`cvlib/engine/inference.py`](../../../cvlib/engine/inference.py) | `LoadedModel`: a model of any task that reads one picture; `InferenceService` (GUI, live pictures, pre-labelling; LRU cache of loaded models), `detection_polygons` |
| [`cvlib/export/onnx.py`](../../../cvlib/export/onnx.py) | `export_onnx`, `check_onnx`, `describe`, `load_for_export` |
| [`cvlib/export/runtime.py`](../../../cvlib/export/runtime.py) | `OnnxModel`: run an exported file without PyTorch |
| [`cvlib/weights/download.py`](../../../cvlib/weights/download.py) | `SOURCES`, `WeightSource`, `fetch`, `cvlib_home` |
| [`cvlib/weights/convert.py`](../../../cvlib/weights/convert.py) | `CONVERTERS`, `read_state_dict`, `convert_state_dict`, `load_into`, `LoadReport` |
| [`cvlib/weights/mxnet.py`](../../../cvlib/weights/mxnet.py) | `read_params`, `parse_params`, `is_params` |

## Weights

```mermaid
flowchart LR
  A["--weights value"] --> B[weights_spec]
  B -->|"source name"| C["fetch: download + SHA-256"] --> D["converter (CONVERTERS)"]
  B -->|"path:converter"| D
  B -->|"cvlib checkpoint"| E[read_state_dict]
  D --> F["load_into(detector.model)"]
  E --> F --> G[LoadReport]
```

- `weights_spec(value)` accepts three forms: a name in `SOURCES` (e.g. `yolox_s`), `path:converter` for a
  local official checkpoint, or the path of a cvlib checkpoint (`best.pt`). The `path:converter` form is only
  taken when the converter name is known, so Windows paths with a drive colon still work.
- `SOURCES` (list: `cvlib weights list`) holds COCO detectors (YOLOX, RT-DETR, D-FINE, RTMDet, torchvision FCOS), COCO human keypoint
  models ([SimpleBaseline](keypoint-estimation.md#human-keypoints-with-official-weights)), ImageNet classifiers and backbones,
  [DINO and DINOv2](fine-tuning.md#vit-backbones), and semantic segmenters. Each entry records URL, SHA-256 (or a torchvision file-name prefix of at
  least 8 hex digits), converter and licence. Add an entry only after checking the licence.
- A checkpoint trained with [LoRA](fine-tuning.md#lora) is read with its additions merged; `cvlib weights merge` writes such a file.
- `GET /api/recipes` gives `weights`, the published weights of a built-in recipe (`published_weights` in
  [`cvlib/catalog.py`](../../../cvlib/catalog.py)); the GUI fills them in when the recipe is chosen.
- `fetch(name)` downloads into `$CVLIB_HOME/weights` (default `~/.cvlib/weights`) through a `.part` file and
  keeps it only if the hash matches. Without internet access the error names the file, its address and this folder: put the file
  there by hand.
- `read_state_dict` loads with `weights_only=True` and prefers EMA weights when the checkpoint has them. MXNet
  `.params` files (also inside a zip) go through `cvlib/weights/mxnet.py`, a reader of plain dense arrays that checks
  every length and needs no MXNet. Checkpoints older than PyTorch 1.6 are refused by `weights_only=True`; they go through
  `cvlib/weights/legacy.py`, whose unpickler knows only containers and tensors.
  `read_checkpoint` there reads both formats; a damaged file, or one that holds other objects, is a `ValueError` that
  names it.
- `load_into` loads matching names and shapes and reports the rest (`loaded`, `missing`, `unexpected`,
  `shape_mismatch`), so a changed graph or class count still loads what fits. `LoadReport.complete` is true
  only when nothing is left over.
- `weights_identity` and `model_signature` hash the weights and the prediction-relevant parts of a recipe;
  pipelines use them as the detection cache key ([Pipelines](pipelines.md)).

## Inference

- `Predictor(recipe_path, weights, overrides=None, device=None, conf=0.05, num_classes=None)`: calling it on a
  BGR `uint8` image returns `(Detections, polygons)`, with polygons only for instance segmentation.
- A detection recipe without `num_classes` takes the number from its `class_names` or the annotation files of its data,
  else 80. `cvlib export` refuses weights that do not fit the whole model.
- `cvlib predict <recipe> <image|folder|video> --weights … [--output annotated] [--save all.json] [--conf 0.3]`
  prints one JSON line per image or frame, or writes them all with `--save`. `--conf` replaces the threshold of the recipe. Without `--weights` the model is random
  and a warning is printed.
- GUI: `POST /api/predict` (multipart: `file`, `recipe`, `weights`, `conf`) goes through `InferenceService`,
  which keeps the last two loaded models (`cache_size=2`). Videos run as `predict` jobs in the
  [scheduler](scheduler.md). So does a folder that `cvlib queue add <recipe> --kind predict -- <folder>` queues; the page of the job shows its pictures.

## ONNX export

- CLI: `cvlib export <recipe> --weights <checkpoint> [--size 640] [--dynamic none|batch|size] [--check] [--save r.json]`
  (needs the `export` extra). GUI: a job of kind *Export*; its page shows the comparison with ONNX Runtime and a link to
  `model.onnx`.
- `load_for_export(recipe, weights)` takes classes, skeleton and preprocessing from the checkpoint, as prediction does.
  `export_onnx(detector, path, size, batch=1, opset=18, dynamic="none", meta=None)` writes the file through the dynamo
  exporter; `describe(detector, recipe, size)` makes the metadata.
- **Input.** `images`: float32 `[B, 3, H, W]`, BGR, 0–255; normalisation is inside the graph. Action models take
  `skeletons`: float32 `[B, 3, T, K]` (x, y, known), one window per row, made by `cvlib.data.action.window_input`
  ([how](action-recognition.md)). [Kits](task-kits.md) with another input: `pairs` `[B, 3, 2, H, W]` (optical flow), `clips`
  `[B, 3, T, H, W]` (video), `words` `[B, 1, H, W]` (gray, 0–255), `skeletons` `[B, 3, T, 2K]` (two persons), `keypoints`
  `[B, 2, K, 1]` (normalised with the `mean` and `std` of the metadata).
- **Outputs and what is left to do:**

  | Task | Outputs | After the graph |
  |---|---|---|
  | YOLOX | `predictions` `[B, A, 4 + 1 + C]`: cxcywh, objectness, class probabilities | score = objectness × best class; threshold; NMS per class |
  | FCOS, RTMDet | `boxes` `[B, N, 4]` xyxy, `scores` `[B, N, C]` | threshold every (point, class); clip; NMS per class |
  | RT-DETR, D-FINE | `labels`, `boxes` (xyxy), `scores` | threshold only |
  | Instance segmentation (YOLOX-Seg) | `predictions` as YOLOX, `coefficients` `[B, A, K]`, `prototypes` `[B, K, H/4, W/4]` | as YOLOX; mask = sigmoid(coefficients · prototypes) > 0.5 inside the box |
  | Classification | `probs` `[B, C]` | none |
  | Semantic segmentation | `probs` `[B, C, H, W]` | cut the padding off, resize to the image, argmax |
  | Keypoints | `heatmaps` `[B, K, H/4, W/4]` of each instance crop | peak + quarter cell, × stride, + `shift`, back through the crop |
  | Action | `probs` `[B, C]` per window | join windows to segments |
  | Mask R-CNN | `boxes` `[B, D, 4]` xyxy, `scores`, `labels`, `masks` `[B, D, 28, 28]`; D = `max_det` | rows with score 0 are filling; each mask is resized to its box, > 0.5 |
  | Multi-label | `probs` `[B, C]` | threshold per class |
  | Retrieval | `embedding` `[B, E]` of length 1 | dot product with other embeddings |
  | Anomaly detection | `distances` `[B, 1, h, w]` | highest one against `threshold`; map resized and blurred with `sigma` |
  | Depth | `inverse_depth` `[B, 1, H, W]` | resize; it has no unit |
  | Segmentation and depth | `logits` `[B, C, H, W]`, `inverse_depth` | argmax; depth = 1 / inverse depth, in metres |
  | Panoptic segmentation | `probs`, `centers`, `offsets` `[B, 2, H, W]` | group the pixels of things around the peaks of `centers` |
  | Rotated boxes | `predictions` `[B, A, 5 + C]`: centre, sides, angle, class scores | threshold; NMS of rotated boxes per class |
  | Text recognition | `probs` `[B, T, 1 + characters]` | best character per step, repeats joined, blanks (0) removed |
  | Optical flow | `flow` `[B, 2, H, W]` | none |
  | Video classes, interactions | `probs` `[B, C]` per clip or window | none |
  | 3-D pose | `poses` `[B, K, 3]`, millimetres from the first key point | none |

  Mask R-CNN keeps the best 4000 pairs of box and class for its last NMS; PyTorch keeps all above the threshold.
  Its file has the shape of the recipe, landscape (800×1333). A portrait photo is shrunk to fit and small objects can get lost;
  for such photos export a second file with `--set "data.img_size=[1216,800]"`.
- **Dynamic dimensions.** `--dynamic batch` leaves the batch size free, `size` also height and width (multiples of the
  model's largest stride). FCOS, RT-DETR and D-FINE compute anchors for one input size and an action model has a fixed
  window, so they take `batch` only, as do the kits except depth, segmentation and depth, panoptic, optical
  flow and text recognition (its width). Mask R-CNN
  takes neither: say how many images with `--batch`. A file with a fixed size gets the whole image: shrunk with its edges repeated (depth,
  panoptic, words) or stretched (optical flow), so its results differ from cvlib's, which keep the
  image's own shape: the depth of six photos correlated by 0.96 to 1.00. Take `--dynamic size` for the same results. The word detector
  of a text recognition recipe is not in the file, which reads one word at a time.
- **Metadata.** The key `cvlib` of the file holds JSON: task, input size, resize rule, padding, classes, NMS settings,
  skeleton, crop padding, `shift`, sequence settings.
- **Reference runtime.** [`cvlib/export/runtime.py`](../../../cvlib/export/runtime.py) does the whole of pre- and
  postprocessing with NumPy and OpenCV and imports neither cvlib nor PyTorch, so it can be copied into another program.
  `predict` takes an image, two images for optical flow or a list of frames for video classes; `lift(points, size)` gives 3-D poses.
- `check_onnx(detector, path, size, image=None, batch=1)` returns the largest absolute difference per output between ONNX
  Runtime (CPU) and PyTorch. `--check` also tries another batch (and size) for a dynamic file. Use a real image for top-k
  detectors: with noise the scores tie and positions can swap.

## Example

Verified on CPU with the cached `yolox_s` checkpoint:

```python
import numpy as np
from cvlib.engine.predictor import Predictor
from cvlib.export.onnx import check_onnx, export_onnx

p = Predictor("configs/recipes/yolox_s_coco.yaml", "yolox_s", device="cpu", conf=0.3)
print(p.report.summary())          # loaded 462, missing 0, unexpected 0, shape mismatch 0
dets, polygons = p(np.full((480, 640, 3), 114, np.uint8))
path = export_onnx(p.det, "yolox_s.onnx", size=640)
print(check_onnx(p.det, path, size=640))   # {'predictions': ~0.005}
```

Running a file made by `cvlib export` without PyTorch:

```python
import cv2
from cvlib.export.runtime import OnnxModel

model = OnnxModel("model.onnx")
result = model.predict(cv2.imread("street.jpg"), conf=0.3)   # boxes, scores, labels (and masks)
print([model.names[i] for i in result["labels"]])
```

## Errors

- Unknown source name: `KeyError` from `SOURCES[name]`; `cvlib weights fetch` prints an error and exits with 2.
- Hash mismatch after download: `RuntimeError("checksum mismatch …")`; the partial file is removed.
- Export of a task without `onnx_outputs`: refused with the kit's `no_export` as the reason, by the CLI and the job check. Anomaly
  and 3-D pose models need a trained checkpoint, which holds their memory or statistics.
- `POST /api/predict` turns `KeyError`, `FileNotFoundError`, `RuntimeError` and `ValueError` into HTTP 422.

## Tests

[`tests/test_export.py`](../../../tests/test_export.py) (ONNX against PyTorch, and the reference runtime against each task's predictor) and
[`tests/test_kit_tasks.py`](../../../tests/test_kit_tasks.py) (the same for each kit). Converters and partial loading are
tested with each detector family's tests; see [Detectors](detectors.md#tests).

## Extending

- New official weights: write a converter in `convert.py` with `@register("name")`, add a `WeightSource`
  with URL, hash and licence, then check that `load_into` reports nothing missing.
- Export for a new postprocess: add a static or bound `deploy(out)` and a `deploy_outputs` list. A kit: `onnx_outputs`, `deploy` and `onnx_meta`
  ([`cvlib/kits/base.py`](../../../cvlib/kits/base.py)), and its method in `OnnxModel`.

## Related

[Detectors](detectors.md) · [Pipelines](pipelines.md) · [Server and GUI](server-and-gui.md) ·
[Licence rules in PLAN.md](../PLAN.md)
