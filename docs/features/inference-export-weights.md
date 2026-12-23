# Inference, export and weights

Running a trained or official model on images and videos, exporting it to ONNX, and fetching and
converting official checkpoints.

## Purpose and scope

- One inference path for the CLI, the GUI, pre-labelling and pipelines: resize as the detector's
  `InputSpec` says, `Detector.predict`, then `Detections.unresize` back to original pixels.
- Official checkpoints are downloaded from their publishers, checked by SHA-256 and converted to cvlib
  parameter names. Weights are never committed to the repository.
- ONNX export covers YOLOX, RT-DETR, D-FINE, FCOS and RTMDet. **Instance segmentation (YOLOX-Seg) export is
  not implemented** (`YOLOXSegPostprocess.deploy` raises `NotImplementedError`).

## Source

| File | Role |
|---|---|
| [`cvlib/api.py`](../../cvlib/api.py) | `detector_from_recipe`, `load_pretrained` |
| [`cvlib/engine/predictor.py`](../../cvlib/engine/predictor.py) | `Predictor`, `weights_spec`, `weights_identity`, `model_signature`, `file_sha256` |
| [`cvlib/server/inference.py`](../../cvlib/server/inference.py) | `InferenceService` (GUI, LRU cache of loaded models), `detection_polygons` |
| [`cvlib/export/onnx.py`](../../cvlib/export/onnx.py) | `export_onnx`, `check_onnx`, `ExportWrapper` |
| [`cvlib/weights/download.py`](../../cvlib/weights/download.py) | `SOURCES`, `WeightSource`, `fetch`, `cvlib_home` |
| [`cvlib/weights/convert.py`](../../cvlib/weights/convert.py) | `CONVERTERS`, `read_state_dict`, `convert_state_dict`, `load_into`, `LoadReport` |
| [`cvlib/weights/mxnet.py`](../../cvlib/weights/mxnet.py) | `read_params`, `parse_params`, `is_params` |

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
  models ([SimpleBaseline](keypoint-estimation.md#human-keypoints-with-official-weights)) ImageNet classifiers and backbones, and
  semantic segmenters. Each entry records URL, SHA-256 (or a torchvision file-name prefix of at
  least 8 hex digits), converter and licence. Add an entry only after checking the licence.
- `fetch(name)` downloads into `$CVLIB_HOME/weights` (default `~/.cvlib/weights`) through a `.part` file and
  keeps it only if the hash matches.
- `read_state_dict` loads with `weights_only=True` and prefers EMA weights when the checkpoint has them. MXNet
  `.params` files (also inside a zip) go through `cvlib/weights/mxnet.py`, a reader of plain dense arrays that checks
  every length and needs no MXNet. Checkpoints older than PyTorch 1.6 are refused by `weights_only=True`; they go through
  `cvlib/weights/legacy.py`, whose unpickler knows only containers and tensors.
- `load_into` loads matching names and shapes and reports the rest (`loaded`, `missing`, `unexpected`,
  `shape_mismatch`), so a changed graph or class count still loads what fits. `LoadReport.complete` is true
  only when nothing is left over.
- `weights_identity` and `model_signature` hash the weights and the prediction-relevant parts of a recipe;
  pipelines use them as the detection cache key ([Pipelines](pipelines.md)).

## Inference

- `Predictor(recipe_path, weights, overrides=None, device=None, conf=0.05, num_classes=None)`: calling it on a
  BGR `uint8` image returns `(Detections, polygons)`, with polygons only for instance segmentation.
- `cvlib predict <recipe> <image|video> --weights … [--output annotated] [--save all.json] [--conf 0.3]`
  prints one JSON line per frame, or writes them all with `--save`. Without `--weights` the model is random
  and a warning is printed.
- GUI: `POST /api/predict` (multipart: `file`, `recipe`, `weights`, `conf`) goes through `InferenceService`,
  which keeps the last two loaded models (`cache_size=2`). Videos run as `predict` jobs in the
  [scheduler](scheduler.md).

## ONNX export

- `export_onnx(detector, path, size=640, batch=1, opset=18)` exports with a fixed input size through the
  dynamo exporter. The graph takes `images`: float32 `[B, 3, H, W]`, BGR, 0–255; normalisation is inside.
- Outputs come from the postprocess's `deploy` method and `deploy_outputs` names:

  | Family | Outputs | NMS |
  |---|---|---|
  | YOLOX | `predictions` `[B, A, 4 + 1 + C]` (cxcywh, objectness, class probabilities) | left to the runtime |
  | RT-DETR, D-FINE | `labels`, `boxes` (xyxy), `scores` | not needed |
  | FCOS, RTMDet | `boxes`, `scores` | left to the runtime |

- `check_onnx(detector, path, size, image=None)` runs onnxruntime and returns the largest absolute difference
  per output. Use a real image for top-k detectors: with noise the scores tie and positions can swap.
- CLI: `cvlib export <recipe> --weights yolox_s --check` (needs the `export` extra).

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

## Errors

- Unknown source name: `KeyError` from `SOURCES[name]`; `cvlib weights fetch` prints an error and exits with 2.
- Hash mismatch after download: `RuntimeError("checksum mismatch …")`; the partial file is removed.
- Export of a postprocess without `deploy`: `TypeError`; YOLOX-Seg: `NotImplementedError`.
- `POST /api/predict` turns `KeyError`, `FileNotFoundError`, `RuntimeError` and `ValueError` into HTTP 422.

## Tests

[`tests/test_export.py`](../../tests/test_export.py) (ONNX against PyTorch). Converters and partial loading are
tested with each detector family's tests; see [Detectors](detectors.md#tests).

## Extending

- New official weights: write a converter in `convert.py` with `@register("name")`, add a `WeightSource`
  with URL, hash and licence, then check that `load_into` reports nothing missing.
- Export for a new postprocess: add a static or bound `deploy(out)` and a `deploy_outputs` list.

## Related

[Detectors](detectors.md) · [Pipelines](pipelines.md) · [Server and GUI](server-and-gui.md) ·
[Licence rules in PLAN.md](../PLAN.md)
