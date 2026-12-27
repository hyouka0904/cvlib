# Optical flow

Motion of every pixel between two images, with RAFT (Teed & Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical
Flow*, ECCV 2020). A [task kit](task-kits.md).

| File | Role |
|---|---|
| [`cvlib/modules/raft.py`](../../../cvlib/modules/raft.py) | `RAFTEncoder` (features, context), `RAFTUpdate` (correlation, GRU, upsampling) |
| [`cvlib/kits/flow.py`](../../../cvlib/kits/flow.py) | Datasets, `.flo` / `.pfm` / KITTI files, augmentation, `SequenceFlowLoss`, metrics |
| [`raft_chairs.yaml`](../../../configs/recipes/raft_chairs.yaml), [`raft_things.yaml`](../../../configs/recipes/raft_things.yaml) | The two stages of the C+T schedule |
| [`raft_synthetic_smoke.yaml`](../../../configs/recipes/raft_synthetic_smoke.yaml) | CPU smoke run |

The model reads a pair of images as a clip `[B, 3, 2, H, W]`.

## Use

`raft_things` (BSD-3-Clause) are the weights after FlyingChairs and FlyingThings3D:

```bash
cvlib predict configs/recipes/raft_things.yaml a.png --second b.png --weights raft_things --output flow.jpg --save flow.json
cvlib predict configs/recipes/raft_things.yaml clip.mp4 --weights raft_things --output flow.mp4
```

`flow.npz` holds `flow` `[H, W, 2]` in pixels. For a video the result of a frame is the motion to the next one. On the
**Inference** page, a pair needs a second image.

## Data

`data.train.root` with `format`: `chairs` (default; own data as `<name>_img1.png`, `<name>_img2.png`, `<name>_flow.flo`),
`things`, `sintel` or `kitti`; the layouts are described in `cvlib/kits/flow.py`. `render` picks the Sintel or
FlyingThings3D pass (or KITTI's `flow_noc`), `split_file` is the published split of FlyingChairs, `repeat` lists a small
set several times per epoch. Only one dataset can be trained at a time, so the last stage for the Sintel leaderboard (a
mixture of four datasets) is not available.

## Metrics and settings

- `EPE` (picks the checkpoint): mean end-point error in pixels. `Fl`: share of pixels off by more than 3 px and 5 %.
- `graph_overrides.refine.iters` / `test_iters`: updates while training / predicting (paper: 12, and 32 on Sintel and 24
  on KITTI).
- `graph_overrides.cnet.freeze_norm`: fixed batch-norm statistics, used in every stage after FlyingChairs.
- Training crops are multiples of 8 and at least 128 pixels; other images are padded.
- The correlation volume needs memory that grows with the fourth power of the image side. Use a smaller image when a
  device runs out of memory.
