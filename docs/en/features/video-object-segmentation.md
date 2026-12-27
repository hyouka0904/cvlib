# Video object segmentation

Carries the masks of the first frame through a video: mark one or more objects once, get their masks in every frame. The
model is STCN (Cheng et al., *Rethinking Space-Time Networks with Improved Memory Coverage for Efficient Video Object
Segmentation*, NeurIPS 2021). A [task kit](task-kits.md) named `vos`.

| File | Role |
|---|---|
| [`cvlib/modules/stcn.py`](../../../cvlib/modules/stcn.py) | `STCN`: key and value encoders, memory read-out, decoder |
| [`cvlib/kits/vos.py`](../../../cvlib/kits/vos.py) | Data, `PropagationLoss`, `Propagator`, J and F |
| [`stcn_davis.yaml`](../../../configs/recipes/stcn_davis.yaml) | DAVIS 2017: evaluation of the published weights, fine-tuning |
| [`stcn_synthetic_smoke.yaml`](../../../configs/recipes/stcn_synthetic_smoke.yaml) | CPU smoke run |

The authors' weights are registered as `stcn` (MIT):

```bash
cvlib predict configs/recipes/stcn_davis.yaml clip.mp4 --weights stcn --mask first_frame.png --output out.mp4 --save out.json
```

In the GUI, **Inference** asks for the mask when a recipe of this kind is chosen for a video.

## The mask

A PNG of the size of the video. A palette or gray picture holds the number of the object of each pixel (1 to 254); 0 is
background, 255 is ignored. A black and white picture, or one in colours, is read as a single object: everything that is
not black. The JSON result lists each object per frame with its `area`, `box` and `segmentation` (COCO RLE).

## Data

The DAVIS layout: `img_dir` and `mask_dir` with a folder per video and files of the same name, and `list`, a text file with
the videos to use (default: all). Training takes three frames in order, at most `augment.max_skip` apart, and up to two
objects; `repeat` sets how often a video is used per epoch. Only objects of the first frame are followed.

Label your own videos in a project with the task *Video object masks* ([Annotation](annotation.md)): mark one frame, let this
model carry the masks on, correct frames. A snapshot writes this layout.

## Settings and metrics

`propagation`: `size` (short side, 480), `every` (a frame is remembered every n frames), `top_k` (places compared per
pixel), `max_frames` (remembered frames; 0: no limit). With a limit, the first frame stays and the oldest after it goes.
The default of 64 keeps memory bounded on long videos.

`J` is the overlap of the regions, `F` the agreement of the outlines within 0.8 % of the diagonal, `JF` their mean, which
picks the checkpoint. As in the DAVIS evaluation, the first and last frame are not counted, and the mean is over objects.
