# Segmentation and depth from one model

One backbone with two outputs: the class and the distance of every pixel. The weights of the two losses are learned from
their uncertainty (Kendall et al., *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and
Semantics*, CVPR 2018). A [task kit](task-kits.md) named `multitask`.

| File | Role |
|---|---|
| [`cvlib/kits/multitask.py`](../../../cvlib/kits/multitask.py) | Data, `UncertaintyWeightedLoss`, metrics |
| [`multitask_r50.yaml`](../../../configs/models/multitask_r50.yaml) | Shared ResNet-50 and `ASPP`, one small head per task |
| [`multitask_r50_nyu.yaml`](../../../configs/recipes/multitask_r50_nyu.yaml) | NYU Depth v2 |
| [`multitask_synthetic_smoke.yaml`](../../../configs/recipes/multitask_synthetic_smoke.yaml) | CPU smoke run |

The graph has two entries in `outputs`: first the segmentation, then the inverse depth. Any graph with these two outputs
at the input size works.

**Data.** A [semantic segmentation](semantic-segmentation.md) dataset plus `depth_dir`, where each image has a depth map
under the same relative name (formats, `depth_scale` and `max_depth` as for [monocular depth](depth.md)). Images without a
map train the segmentation only. When the augmentation enlarges an image, its depths shrink by the same factor.

**Loss.** `exp(-s1) CE + s1/2 + exp(-s2)/2 L1 + s2/2` with learned `s1`, `s2`; the current weights are in the training
log (`weight_segmentation`, `weight_depth`). `learned: false` fixes them, for comparison.

**Metrics.** `mIoU` picks the checkpoint; `abs_rel`, `rmse` (metres) and `delta1` compare the depth directly, without the
alignment of the relative depth model.

The third task of the paper, instance segmentation, is not included. Its results are for Cityscapes with all three, so
they are no yardstick for this recipe.
