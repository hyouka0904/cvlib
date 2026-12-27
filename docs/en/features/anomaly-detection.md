# Anomaly detection

Learns from images of good parts only and finds images and regions that differ. The model is PatchCore (Roth et al.,
*Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022). A [task kit](task-kits.md).

| File | Role |
|---|---|
| [`cvlib/modules/patchcore.py`](../../../cvlib/modules/patchcore.py) | `PatchCoreHead` (patch features, memory bank, distances), `coreset` |
| [`cvlib/kits/anomaly.py`](../../../cvlib/kits/anomaly.py) | `AnomalyKit`, `AnomalyDataset`, `auroc`, `best_threshold` |
| [`patchcore_wrn50_mvtec.yaml`](../../../configs/recipes/patchcore_wrn50_mvtec.yaml) | PatchCore-10% on one MVTec AD category |
| [`patchcore_r18_synthetic_smoke.yaml`](../../../configs/recipes/patchcore_r18_synthetic_smoke.yaml) | CPU smoke run |

## How it works

1. The second and third stage of an ImageNet backbone give two maps. Every position is described by its 3x3
   neighbourhood, pooled to 1024 values.
2. *Training* is one pass over the normal images: a greedy coreset keeps 10 % of the patch features, chosen after a
   random projection so that every patch stays near a kept one. No weights change.
3. The score of a patch is the distance to the nearest kept feature. The score of an image is its largest patch score;
   the map is upsampled and smoothed (`sigma`).

As in the authors' code, the image score is not re-weighted by the neighbourhood of the nearest feature (equation 7 of
the paper).

## Data

The MVTec AD layout, set as `data.train.root` and `data.val.root`:

```text
bottle/train/good/*.png
bottle/test/good/*.png
bottle/test/<defect>/*.png
bottle/ground_truth/<defect>/<name>_mask.png    (optional: needed for the pixel AUROC)
```

Label your own images in a project with the task *Anomaly detection* ([Annotation](annotation.md)); a snapshot writes these
folders.

## Settings, metrics, output

| Setting | Meaning |
|---|---|
| `anomaly.resize`, `data.img_size` | Images are resized to a square of `resize` and the middle `img_size` is analysed |
| `anomaly.coreset` | Share of patch features that is kept |
| `anomaly.sigma` | Smoothing of the map, in pixels |

`image_AUROC` picks the checkpoint, `pixel_AUROC` judges the maps. The threshold with the best image F1 on the test set
is stored in the checkpoint and decides `anomaly: true / false` in predictions; for a real line, set it on images that
are not part of the reported test. `cvlib predict --save x.json` also writes the map to `x.npz`.

```bash
python scripts/make_synthetic_kits.py "$CVLIB_HOME/datasets" --only anomaly
cvlib train configs/recipes/patchcore_r18_synthetic_smoke.yaml --work-dir runs/anomaly
cvlib predict configs/recipes/patchcore_r18_synthetic_smoke.yaml part.png --weights runs/anomaly/best.pt --output out.jpg
```

The published number of MVTec AD is the mean over its 15 categories, each trained by itself.
`wide_resnet50_2_imagenet_tv` is the backbone of the paper; `wide_resnet50_2_racm_in1k` has the same layout with other
ImageNet weights.
