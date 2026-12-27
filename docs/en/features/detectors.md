# Detectors and instance segmentation

The model families cvlib reproduces, and the `Detector` wrapper that joins a graph with its loss and
postprocess. For how a graph is described and validated, see [Model graphs](model-graph.md).

## Purpose and scope

- A `Detector` is a `GraphModel` plus a criterion (training loss with label assignment), a postprocess
  (decoding, NMS or top-k) and an `InputSpec` (how pixels are fed to the network).
- Families: YOLOX (nano–x), RT-DETR (R18/R34/R50/R50-M/R101), D-FINE (N–X), FCOS (R50-FPN), RTMDet
  (tiny–x); for instance segmentation Mask R-CNN (R50-FPN) and YOLOX-Seg.
- Status: official checkpoints of YOLOX, RT-DETR and D-FINE load tensor for tensor and give the expected
  detections on a test image. **COCO accuracy has not been verified yet**: that needs a GPU machine
  ([GPU verification](../guides/gpu-verification.md)). The official FCOS and RTMDet files have not been loaded yet.
- Not implemented: RTMDet-X-P6, Objects365 checkpoints.

## Source

| Family | Components (`cvlib/modules/`) | Criterion / postprocess (`cvlib/detectors/`) | Graph | Reference implementation |
|---|---|---|---|---|
| YOLOX | `layers.py`, `yolox.py` | `yolox.py`: `YOLOXCriterion` (SimOTA), `YOLOXPostprocess` (NMS) | `yolox.yaml`, `yolox_nano.yaml` | Megvii YOLOX (Apache-2.0) |
| RT-DETR | `resnet.py`, `rtdetr.py` | `rtdetr.py`: `HungarianMatcher`, `RTDETRCriterion` (VFL + L1 + GIoU, denoising), `RTDETRPostprocess` (top-k, no NMS) | `rtdetr_*.yaml` | `rtdetr_pytorch` v1 (Apache-2.0) |
| D-FINE | `dfine.py` (HGNetv2, RepNCSPELAN4, SCDown, FDR decoder) | `dfine.py`: `DFINECriterion` (adds FGL and DDF / GO-LSD) | `dfine_*.yaml` | Peterande/D-FINE (Apache-2.0) |
| FCOS | `resnet.py`, `fcos.py` | `fcos.py`: `FCOSCriterion`, `FCOSPostprocess` | `fcos_r50_fpn.yaml` | torchvision (BSD) |
| RTMDet | `rtmdet.py` (CSPNeXt, SepBN head) | `rtmdet.py`: `RTMDetCriterion` (dynamic soft labels, QFL, GIoU), `RTMDetPostprocess` | `rtmdet.yaml` | MMDetection 3.x (Apache-2.0) |
| Mask R-CNN | `mask_rcnn.py` (`MaskRCNNHead`: RPN, box and mask head) | `mask_rcnn.py`: `MaskRCNNCriterion`, `MaskRCNNPostprocess` | `mask_rcnn_r50_fpn.yaml` | GluonCV (Apache-2.0) |
| YOLOX-Seg | `yolox_seg.py` (`MaskProto`, `YOLOXSegHead`) | `yolox_seg.py`: `YOLOXSegCriterion`, `YOLOXSegPostprocess` | `yolox_seg.yaml` | written from the YOLACT paper |

Shared: [`cvlib/detectors/base.py`](../../../cvlib/detectors/base.py) (`Detector`, `Detections`, `InputSpec`,
`build_detector`), [`cvlib/ops/boxes.py`](../../../cvlib/ops/boxes.py) (box conversions, IoU, GIoU),
[`cvlib/ops/masks.py`](../../../cvlib/ops/masks.py) (polygons, rasterisation, RLE, mask pasting).

## Detector

```mermaid
flowchart LR
  I["images [B,3,H,W]<br/>BGR 0-255"] --> N[normalize<br/>InputSpec]
  N --> G[GraphModel]
  G -->|training, with targets| C[criterion] --> L["losses dict<br/>loss = total"]
  G -->|predict| P[postprocess] --> D["list of Detections<br/>network pixels"]
```

- Inputs are always BGR, 0–255, as produced by [the data pipeline](data-and-training.md).
  `InputSpec` (recipe key `input`) converts them: `color` (`bgr` / `rgb`), `scale`, optional `mean` /
  `std`, and `resize` (`letterbox`, `stretch` for DETR-style models, `keep_ratio` for FCOS).
- `Detector.forward(images, targets)` returns the criterion's loss dict in training (`loss` is the total);
  without targets it returns the raw graph output.
- `Detector.predict(images)` returns one `Detections` per image: `boxes` (xyxy, network pixels),
  `scores`, `labels` (contiguous class index), and for segmentation `masks` (probabilities at
  `mask_stride`, network coordinates). `unresize(ratio)` maps boxes back to the original image;
  `image_masks(ratio, orig_size)` pastes masks onto it.
- Postprocesses expose `deploy(...)` for export: the part of decoding that goes into an ONNX graph
  (see [Inference, export and weights](inference-export-weights.md)).

## Instance segmentation (YOLOX-Seg)

- YOLOX detections plus YOLACT-style masks: `MaskProto` predicts K prototype masks at stride 4,
  `YOLOXSegHead` predicts one coefficient per prototype for every anchor, and a detection's mask is
  the sigmoid of the coefficient-weighted sum, cropped to its box.
- The mask loss is BCE on the prototype grid against masks rasterised with pycocotools (the same as COCO
  evaluation). Instances annotated with a box only get no mask loss, and are ignored regions in mask
  evaluation.
- YOLOX detection checkpoints warm-start YOLOX-Seg: everything but the prototype and coefficient layers
  loads.
- The task rules (criterion, postprocess, `seg` augment pipeline, head) live in
  [`cvlib/tasks.py`](../../../cvlib/tasks.py), see [Model graphs](model-graph.md#tasks).
- Limits: mosaic / mixup / multi-scale are refused for masks; polygons with holes
  or several parts keep the largest part when masks are turned back into polygons.

## Instance segmentation (Mask R-CNN)

`mask_rcnn_r50_fpn_coco` is Mask R-CNN (He et al., 2017) in the layout of GluonCV's `mask_rcnn_fpn_resnet50_v1b_coco`,
whose weights (Apache-2.0) load completely: published box AP 39.2 and mask AP 35.4 on COCO val2017.

- `MaskRCNNHead` takes P2–P6. One region proposal network runs on every level; RoIAlign takes each proposal from the
  level that fits its size (P2–P5), 14×14, for the box head and the mask head.
- In training the head samples 512 RoIs per image (at most a quarter positive) from the proposals and the ground truth;
  `MaskRCNNCriterion` adds the RPN, box and mask losses. The `seg` augment pipeline makes full-resolution masks for it.
- In inference `MaskRCNNPostprocess` picks the boxes first and computes masks for those only. Its masks are 28×28 inside
  each box (`Detections.roi_masks`), and `image_masks` places them on the original image.
- `mask_rcnn_synthetic_smoke` trains a narrow version on synthetic data on a CPU. An ONNX file of it has one input size and always
  `max_det` rows.

```bash
cvlib predict configs/recipes/mask_rcnn_r50_fpn_coco.yaml photo.jpg --weights mask_rcnn_r50_fpn_coco --output out
```

## Example

```python
import cv2
import torch

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.core.config import load_recipe
from cvlib.data.transforms import resize_image

recipe = load_recipe("configs/recipes/yolox_s_coco.yaml")
det = detector_from_recipe(recipe, with_criterion=False).eval()
print(load_pretrained(det, "yolox_s").summary())   # downloads and converts the official checkpoint

img = cv2.imread("image.jpg")                       # BGR
x, ratio = resize_image(img, (640, 640), "letterbox")
out = det.predict(torch.from_numpy(x).permute(2, 0, 1).float()[None])[0].unresize(ratio)
print(out.boxes, out.scores, out.labels)
```

For everyday use, [`Predictor`](inference-export-weights.md) does the resizing and class names for you.

## Tests

[`tests/test_yolox.py`](../../../tests/test_yolox.py), [`tests/test_rtdetr.py`](../../../tests/test_rtdetr.py),
[`tests/test_dfine.py`](../../../tests/test_dfine.py), [`tests/test_fcos.py`](../../../tests/test_fcos.py) (matches
torchvision numerically with random weights), [`tests/test_rtmdet.py`](../../../tests/test_rtmdet.py),
[`tests/test_instance_seg.py`](../../../tests/test_instance_seg.py), and the CPU training smoke tests in
[`tests/test_train_smoke.py`](../../../tests/test_train_smoke.py).

Mask R-CNN: [`tests/test_mask_rcnn.py`](../../../tests/test_mask_rcnn.py).

## Extending: a new detector family

1. Components in `cvlib/modules/<family>.py`, registered in `MODULES` (see
   [Model graphs](model-graph.md#extending)).
2. Criterion and postprocess in `cvlib/detectors/<family>.py`, registered in `CRITERIA` and `POSTPROCESS`;
   import the file from `cvlib/detectors/__init__.py`. The postprocess returns `list[Detections]` and
   should provide `deploy` if the model is to be exported.
3. A graph in `configs/models/` and recipes in `configs/recipes/` (one `*_synthetic_smoke.yaml` that trains
   on CPU).
4. Official weights: a `WeightSource` in `cvlib/weights/download.py` and a converter in
   `cvlib/weights/convert.py`.
5. Tests: forward shapes, loss decreases on a tiny batch, a converter round trip; paper targets in
   [`benchmarks/paper.yaml`](../../../benchmarks/paper.yaml).
6. Only port code under Apache-2.0, MIT or BSD (see the licence rules in [PLAN.md](../PLAN.md)).

## Related

[Model graphs](model-graph.md) · [Training](data-and-training.md) ·
[Evaluation and benchmarks](evaluation-and-benchmarks.md) · [Inference, export and weights](inference-export-weights.md)
