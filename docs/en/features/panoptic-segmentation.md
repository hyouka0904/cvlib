# Panoptic segmentation

Every pixel gets a class, and pixels of countable things (people, cars) also belong to one object; stuff (sky, road) is
one region per class. The model is Panoptic-DeepLab (Cheng et al., *Panoptic-DeepLab: A Simple, Strong, and Fast Baseline
for Bottom-Up Panoptic Segmentation*, CVPR 2020). A [task kit](task-kits.md) named `panoptic`.

| File | Role |
|---|---|
| [`cvlib/modules/panoptic.py`](../../../cvlib/modules/panoptic.py) | `ASPP`, `PanopticDeepLabHead` with its two decoders |
| [`cvlib/kits/panoptic.py`](../../../cvlib/kits/panoptic.py) | Data, targets, `PanopticDeepLabCriterion`, merging, PQ |
| [`panoptic_deeplab_r50_coco.yaml`](../../../configs/recipes/panoptic_deeplab_r50_coco.yaml) | COCO panoptic, 133 classes |
| [`panoptic_deeplab_synthetic_smoke.yaml`](../../../configs/recipes/panoptic_deeplab_synthetic_smoke.yaml) | CPU smoke run |

## Data

The COCO panoptic format: `ann_file` (JSON), `img_dir` and `ann_dir` with a PNG per image, whose colour is the segment id
(R + 256 G + 65536 B). `isthing` of a category separates things from stuff. Pixels of id 0 and crowd regions are ignored.
Label your own images in a project with the task *Panoptic segmentation* ([Annotation](annotation.md)); a snapshot writes
this format.

## Output

The head gives class logits, a heat map of the object centres and the offset of each pixel to its centre. `panoptic` in
the recipe sets how they are merged: `center_thr`, `kernel` and `topk` choose the centres, every thing pixel goes to the
nearest one, the object takes the majority class, and stuff below `stuff_area` pixels (at the size of the model) is left
unknown.

`PQ` picks the checkpoint; the report also has PQ of things and stuff, SQ, RQ and all of them per class. A prediction
lists the segments with their share of the image, and saves `segment_ids` as `.npz`.
