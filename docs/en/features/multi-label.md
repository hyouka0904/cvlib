# Multi-label classification

Any number of classes per image, with the asymmetric loss of Ben-Baruch et al., *Asymmetric Loss For Multi-Label
Classification* (ICCV 2021), on a ResNet. A [task kit](task-kits.md).

| File | Role |
|---|---|
| [`cvlib/kits/multilabel.py`](../../../cvlib/kits/multilabel.py) | `MultiLabelKit`, `MultiLabelDataset`, `AsymmetricLoss`, `multilabel_metrics` |
| [`resnet101_multilabel_coco.yaml`](../../../configs/recipes/resnet101_multilabel_coco.yaml) | MS-COCO 2014 at 448 px |
| [`resnet18_multilabel_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_multilabel_synthetic_smoke.yaml) | CPU smoke run on synthetic shapes |

## Data

A COCO detection file is a multi-label dataset as it is: the labels of an image are the categories of its boxes. An
annotation without `bbox` is an image tag. An image without annotations is a negative for every class.

So a **detection project** can train it: dataset page → *Train on it* → choose a multi-label recipe.

```bash
python scripts/make_synthetic.py "$CVLIB_HOME/datasets/synthetic"
cvlib train configs/recipes/resnet18_multilabel_synthetic_smoke.yaml --work-dir runs/multilabel
cvlib predict configs/recipes/resnet18_multilabel_synthetic_smoke.yaml photo.jpg --weights runs/multilabel/best.pt
```

## Loss and metrics

- `AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)`: focusing exponents for negatives and positives; a negative whose
  probability is below `clip` gives no loss. Sum over the classes, mean over the batch. All three at 0 is binary
  cross-entropy.
- `mAP` picks `best.pt`: the mean over the classes of the average precision (precision at every positive, no
  interpolation). Classes without a positive image are left out.
- `CF1` and `OF1`: F1 at a score of 0.5, averaged per class and over all labels.

## Differences from the paper

RandAugment, Cutout and the one-cycle schedule are not implemented; the recipe uses cvlib's crop, flip and colour
augmentation and a cosine schedule. No COCO training has been run.
