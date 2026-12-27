# Rotated object detection

Boxes with an angle, for objects that lie in any direction: ships and vehicles from the air, packages, parts on a belt.
The model is Rotated FCOS: FCOS (Tian et al., ICCV 2019) with an angle output and the KLD loss (Yang et al., *Learning
High-Precision Bounding Box for Rotated Object Detection via Kullback-Leibler Divergence*, NeurIPS 2021). A
[task kit](task-kits.md) named `rotated`.

| File | Role |
|---|---|
| [`cvlib/ops/rotated.py`](../../../cvlib/ops/rotated.py) | Box format, corners, rotated IoU and NMS |
| [`cvlib/modules/rotated.py`](../../../cvlib/modules/rotated.py) | `RotatedFCOSHead` |
| [`cvlib/kits/rotated.py`](../../../cvlib/kits/rotated.py) | Data, tiles, `RotatedFCOSCriterion`, AP |
| [`rotated_fcos_r50_dota.yaml`](../../../configs/recipes/rotated_fcos_r50_dota.yaml) | DOTA v1.0, 1x setting |
| [`rotated_fcos_synthetic_smoke.yaml`](../../../configs/recipes/rotated_fcos_synthetic_smoke.yaml) | CPU smoke run |

## Data

- **COCO JSON** (`ann_file`, `img_dir`). A box comes from `obb: [cx, cy, w, h, angle in degrees]`; without it from the
  smallest rectangle around the `segmentation` polygon; without that it is the upright `bbox`. A detection project of the
  GUI can therefore train this model: draw the objects as polygons, then choose the rotated recipe on its page.
- **DOTA text files** (`ann_dir`, `img_dir`): `x1 y1 x2 y2 x3 y3 x4 y4 class difficult`. `classes` fixes the order of the
  names; without it they are sorted. Difficult boxes are trained on but not counted in the evaluation.

An angle turns the width side clockwise on the picture; boxes are stored with the longer side as the width and an angle in
[-90, 90) degrees.

`data.tile: {size, overlap}` cuts large images into windows. A window keeps the boxes of which at least 70 % are visible.
Evaluation and prediction run every window and suppress duplicates over the whole image.

## Settings and metric

`nms`: `score_thr` (0.05, evaluation only; prediction uses the confidence you choose), `iou` (0.1), `topk` per window,
`max_det` per image. `augment`: `hflip`, `vflip`, `rotate` (probability) with `degrees`, `hsv`.

`AP50` (picks the checkpoint) and `AP75` are averages over the classes at a rotated IoU of 0.5 and 0.75. `eval: {ap:
voc07}` computes them with the 11 recall points that DOTA uses. Published DOTA figures come from its server on the test
set, so results on the validation set are not directly comparable.

A prediction lists `obb` (as in the data) and the four corner points as `polygon`. An [exported file](inference-export-weights.md#onnx-export) gives the same boxes.

Label images in a project with the task *Rotated box detection* ([Annotation](annotation.md)); its snapshot trains this model
and the model pre-labels new images.
