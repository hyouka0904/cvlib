# Fine-tuning: ViT backbones, LoRA and distillation

Starting from a large pretrained model instead of from nothing: put a public backbone under any head, train only a small part beside it,
or let a small model learn from a large one. Everything is set in the recipe and works in studies, comparisons and exports.

## Purpose and scope

| Tool | Works for | Not for |
|---|---|---|
| ViT components with DINO and DINOv2 weights | every task that has a graph: classification, segmentation and detection recipes are included | — |
| LoRA | every built-in task that is trained by a loss, and [your own experiments](own-training.md) | anomaly detection (nothing is trained) |
| Distillation by output | tasks with classes or numbers as output, and the detectors YOLOX, RTMDet, FCOS | models that answer with a set of objects (RT-DETR, D-FINE): match nodes |
| Distillation by nodes | every model graph whose two nodes are of the same kind | video object segmentation, anomaly detection |

Accuracy after real training has not been measured; that needs a GPU. What has been checked is that the numbers of the backbones equal those
of the official code, and that every path trains, resumes, evaluates and exports.

## ViT backbones

| Node | Gives |
|---|---|
| `ViTEmbed` | patches, class token, registers and positions as tokens; the positions are resized to the input |
| `ViTBlocks` | `n` transformer blocks; several in a row make parts that can be frozen or matched one by one |
| `TokenNorm` | the last norm |
| `TokensToMap` | the patch tokens as a feature map, for segmentation and detection |
| `TokensToVector` | the class token, the mean, or both, for classification |
| `MapPyramid` | one level of a pyramid from the only map of a ViT (after ViTDet, Li et al., 2022) |

| Weights | Backbone | Licence |
|---|---|---|
| `dino_vits16`, `dino_vits8`, `dino_vitb16` | DINO (Caron et al., 2021) | Apache-2.0 |
| `dinov2_vits14`, `dinov2_vitb14`, and both with `_reg` (registers) | DINOv2 (Oquab et al., 2023) | Apache-2.0 |

DINOv3 and the medical variants of DINOv2 have other licences and are not offered.

| Graph | Recipe |
|---|---|
| [`dinov2_vit14_cls.yaml`](../../../configs/models/dinov2_vit14_cls.yaml) | [`dinov2_vits14_cls.yaml`](../../../configs/recipes/dinov2_vits14_cls.yaml), with LoRA |
| [`dinov2_vit14_seg.yaml`](../../../configs/models/dinov2_vit14_seg.yaml) | [`dinov2_vits14_seg.yaml`](../../../configs/recipes/dinov2_vits14_seg.yaml) |
| [`dino_vit16_fcos.yaml`](../../../configs/models/dino_vit16_fcos.yaml) | [`dino_vits16_fcos_coco.yaml`](../../../configs/recipes/dino_vits16_fcos_coco.yaml) |
| [`dino_vit16_cls.yaml`](../../../configs/models/dino_vit16_cls.yaml) | — |

The input size must be a multiple of the patch (14 or 16). These recipes are not reproductions of a paper: no published number belongs to
them.

## LoRA

LoRA (Hu et al., 2021) keeps the pretrained weights and learns a small product beside each: `W + alpha / rank * B @ A`. Fewer numbers
train, the optimizer needs less memory, and little of what the model knew is lost.

```yaml
pretrained: {source: dinov2_vits14}
lora: {rank: 8}                          # the layers of the backbone; the neck and the head train as a whole
```

| Setting | Default | Meaning |
|---|---|---|
| `rank` | 8 | size of the product; 0 switches LoRA off, for example in a study |
| `alpha` | the rank | strength: the product is multiplied by `alpha / rank` |
| `layers` | the backbone, or all of an own experiment | names or patterns, for example `["blocks*.attn.qkv"]` |
| `train` | none | parameters that train as a whole although they lie in a frozen part |

- It acts on the weight, not on the layer: every `nn.Linear`, convolution and `nn.MultiheadAttention`, also in own modules. Layers for
  which the product would not be smaller than the weight (depthwise convolutions) are left out and stay frozen.
- The log says how many layers and parameters train.
- `best.pt` and `last.pt` hold both parts so that a run can be resumed. **Evaluation, prediction and export add them together by
  themselves.** For a file with ordinary weights: `cvlib weights merge runs/x/best.pt merged.pt`.

## Distillation

```yaml
distill:
  teacher: {recipe: runs/big/recipe.yaml, path: runs/big/best.pt}   # or {recipe: ..., source: <published weights>}
  output: 1.0                                  # weight of matching the teacher's output; 0: do not
  temperature: 4                               # softens class probabilities
  nodes:                                       # features inside the two models
    - {student: res5, teacher: norm, weight: 1.0, how: cosine}      # or how: mse (default)
```

- The terms are added to the recipe's own loss and drawn as curves of their own (`distill`, `distill_<node>`). For the teacher alone, give the
  usual loss the weight 0: `losses: [{type: criterion, weight: 0}]`.
- By output: softened classes (Hinton et al., 2015) for classification and segmentation, the difference of the numbers for depth, keypoints and
  embeddings. Detectors are compared place by place, weighted by how sure the teacher is; they need the same classes and strides.
- By nodes: a learned linear map brings the channels of the student to those of the teacher; maps are resized. Two maps, two rows of tokens
  or two vectors fit together, a map and a vector do not.
- The teacher sees the same augmented pictures with its own normalisation, is never changed, and is in none of the student's checkpoints.
  Training is slower by one pass through the teacher.

An own experiment calls the teacher itself:

```python
import torch
from torch import nn

from cvlib.distill import FeatureMatch, Teacher


class Small(nn.Module):
    def __init__(self, recipe: str, weights: str):
        super().__init__()
        self.net = nn.Conv2d(3, 32, 3, stride=16, padding=1)
        self.teacher = Teacher(recipe, weights, nodes=["res5"], output=False)  # no part of this module
        self.match = FeatureMatch(32, 512, "cosine")  # channels of the student and of the teacher

    def training_step(self, batch):
        images = batch["images"]  # [B, 3, H, W], BGR from 0 to 255
        self.teacher(images)
        return self.match(self.net(images / 255), self.teacher.nodes["res5"])
```

`soft_targets(student, teacher, temperature)` does the same for class scores.

## In the interfaces

*New experiment* → *Fine-tuning* offers the rank of LoRA and a finished training as teacher; other settings go into the overrides. The
comparison report names both, since a model with a teacher is not comparable without saying so.

## Source

| File | Role |
|---|---|
| [`cvlib/modules/vit.py`](../../../cvlib/modules/vit.py) | the ViT components |
| [`cvlib/weights/convert.py`](../../../cvlib/weights/convert.py), [`download.py`](../../../cvlib/weights/download.py) | names of the official weights; where they come from |
| [`cvlib/weights/lora.py`](../../../cvlib/weights/lora.py) | LoRA: adding, merging, checking |
| [`cvlib/distill.py`](../../../cvlib/distill.py) | teacher, terms, checks |
| [`FineTune.tsx`](../../../web/src/components/FineTune.tsx) | the part of the dialog |

Tests: [`tests/test_vit.py`](../../../tests/test_vit.py); `tests/data/vit_reference.json` holds outputs of the official code for tiny models.
Why it is built like this: [D44](../design/decisions.md).
