# 3-D human pose

Lifts the 2-D keypoints of a person to positions in space, in millimetres from the hip. The model is the fully connected
network of Martinez et al., *A simple yet effective baseline for 3d human pose estimation* (ICCV 2017). A
[task kit](task-kits.md) named `pose3d`.

| File | Role |
|---|---|
| [`cvlib/modules/lifting.py`](../../../cvlib/modules/lifting.py) | `LiftingMLP`: residual blocks of linear layers, weight norm limit |
| [`cvlib/kits/pose3d.py`](../../../cvlib/kits/pose3d.py) | Dataset file, normalisation, MPJPE, lifting of a picture |
| [`scripts/convert_human36m.py`](../../../scripts/convert_human36m.py) | Human3.6M → dataset files |
| [`lifting_mlp_h36m.yaml`](../../../configs/recipes/lifting_mlp_h36m.yaml) | Human3.6M with 2-D ground truth as input |
| [`lifting_mlp_synthetic_smoke.yaml`](../../../configs/recipes/lifting_mlp_synthetic_smoke.yaml) | CPU smoke run |

There are no published weights in a form cvlib can use: the model has to be trained before it can predict.

## Data

`ann_file` is an `.npz` of plain arrays (no pickled objects); keypoint 0 is the root.

| Array | Shape | Content |
|---|---|---|
| `pose2d` | N, K, 2 | Pixels |
| `pose3d` | N, K, 3 | Millimetres in the camera's axes: x right, y down, z away |
| `size` | N, 2 | Width and height of the picture |
| `action`, `actions` | N; A | Index and names; the metrics are averaged per action |
| `keypoints`, `edges`, `flip_pairs` | K; E, 2; P, 2 | The skeleton |

Human3.6M is given to registered researchers. With its `D2_Positions` and `D3_Positions_mono` archives unpacked:

```bash
python scripts/convert_human36m.py /data/h36m "$CVLIB_HOME/datasets/human36m"
```

Subjects 1, 5, 6, 7, 8 train and 9, 11 validate. The converter needs `pip install cdflib`. It was tested on files written in
the same layout, not on the original recordings.

## Pictures and videos

`person` names a detector and a 2-D keypoint model (`recipe` and `weights` each), the smallest detection `score`, the class
of people (`class`, 0) and the most people per picture (`max`, 20). Without this section RT-DETR-R18 and SimplePose-R18 are
used with their published weights. Each person is lifted on its own; videos are read frame
by frame without smoothing. When the 2-D model has COCO keypoints and the 3-D one those of Human3.6M, the hip and the thorax
are midpoints, and the spine and the top of the head are estimated from them.

The JSON result lists `people` with their `box`, `score` and `keypoints` (`x`, `y` in pixels, `position` in millimetres). The
picture shows the first two people from the camera and turned by 60 degrees.

## Metrics

`MPJPE` is the mean joint distance in millimetres with the roots aligned (protocol 1) and picks the checkpoint; `P_MPJPE` is
the same after the best rotation, scale and shift (protocol 2). Lower is better.
