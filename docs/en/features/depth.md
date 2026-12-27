# Monocular depth

Relative inverse depth (near is large) from one image, with MiDaS v2.1 small (Ranftl et al., *Towards Robust Monocular
Depth Estimation*, TPAMI 2022). A [task kit](task-kits.md).

| File | Role |
|---|---|
| [`cvlib/modules/efficientnet.py`](../../../cvlib/modules/efficientnet.py) | EfficientNet-Lite stages |
| [`cvlib/modules/depth.py`](../../../cvlib/modules/depth.py) | `RefineDepthHead`, the decoder |
| [`cvlib/kits/depth.py`](../../../cvlib/kits/depth.py) | Data, `AffineInvariantDepthLoss`, metrics, prediction |
| [`cvlib/kits/dense.py`](../../../cvlib/kits/dense.py) | Augmentation shared by the per-pixel kits |
| [`midas_small_nyu.yaml`](../../../configs/recipes/midas_small_nyu.yaml) | NYU Depth v2 from the published weights |
| [`midas_small_synthetic_smoke.yaml`](../../../configs/recipes/midas_small_synthetic_smoke.yaml) | CPU smoke run |

The published weights are registered as `midas_v21_small` (MIT), so prediction needs no training:

```bash
cvlib predict configs/recipes/midas_small_nyu.yaml photo.jpg --weights midas_v21_small --output depth.jpg --save depth.json
```

`depth.npz` then holds `inverse_depth` at the size of the photo. The numbers have no unit: MiDaS predicts depth up to a
scale and a shift.

## Data

`data.train` and `data.val` are either `img_dir` + `depth_dir` with files of the same name, or `ann_file` with
`<image> <depth map>` per line (`root` is the folder the paths start from). Depth maps are PNG files whose values are
divided by `depth_scale` (1000: millimetres, the default; 256: KITTI) or `.npy` files in metres. 0 means unknown.
`max_depth` drops what is farther.

## Loss and metrics

- The loss compares inverse depth after removing the median and the mean absolute deviation of each map, ignores the
  largest 20 % of the residuals and adds the gradient matching term at four scales.
- Evaluation fits the scale and shift of the prediction to the true inverse depth per image (least squares), inverts it
  and reports `abs_rel` (picks the checkpoint, lower is better), `rmse` in metres and `delta1`.
- Evaluation and prediction keep the aspect ratio: the image is fitted into `data.img_size` with sides that are
  multiples of 32.

The mixed-dataset training of the paper (its datasets and multi-objective optimisation) is not included.
