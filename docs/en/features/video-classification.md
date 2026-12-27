# Video classification and action recognition from pixels

Names what happens in a video, or what each tracked person does, from the images themselves. The model is R(2+1)D-18
(Tran et al., *A Closer Look at Spatiotemporal Convolutions for Action Recognition*, CVPR 2018). A
[task kit](task-kits.md) named `video`.

| File | Role |
|---|---|
| [`cvlib/modules/video.py`](../../../cvlib/modules/video.py) | `R2Plus1DStem`, `R2Plus1DStage`, `ClipPool` |
| [`cvlib/kits/video.py`](../../../cvlib/kits/video.py), [`clips.py`](../../../cvlib/kits/clips.py) | Clip sampling, person crops, data, metrics |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | `clip_action_model`: actions per track |
| [`r2plus1d_r18_k400.yaml`](../../../configs/recipes/r2plus1d_r18_k400.yaml), [`r2plus1d_r18_ucf101.yaml`](../../../configs/recipes/r2plus1d_r18_ucf101.yaml) | Kinetics-400; UCF101 split 1 from its weights |
| [`r2plus1d_r18_video.yaml`](../../../configs/recipes/r2plus1d_r18_video.yaml) | A class per whole video, for a GUI video project |
| [`r2plus1d_r18_action.yaml`](../../../configs/recipes/r2plus1d_r18_action.yaml) | Actions of tracked people, for a GUI action project |
| [`r2plus1d_r18_synthetic_smoke.yaml`](../../../configs/recipes/r2plus1d_r18_synthetic_smoke.yaml) | CPU smoke run |

`r2plus1d_r18_k400` are the Kinetics-400 weights of GluonCV (Apache-2.0):

```bash
cvlib predict configs/recipes/r2plus1d_r18_k400.yaml clip.mp4 --weights r2plus1d_r18_k400 --output out.mp4 --save out.json
```

Each frame of the output carries the class of its clip; `summary` in the JSON file averages the whole video.

## Clips

`clip` in the recipe: `frames` per clip, `stride` between them in video frames, or `fps` to sample in seconds of video
time (independent of the frame rate), `test_clips` per video or segment in evaluation, `margin` around a person (1.25: a
quarter larger than the box). A video shorter than a clip repeats its last frame.

## Data

- `root` with a folder per class (`train/<class>/*.mp4`);
- `ann_file` as a text list with paths below `root` (the UCF101 lists); the class is the folder of the video;
- the snapshot of a **video classification project** ([below](#your-own-videos)): one class per whole video, or per labelled segment;
- the snapshot of an **action project** ([action recognition](action-recognition.md)): every labelled segment is a
  sample, cut out in one square that holds the person during the whole clip. Train from the project's dataset page; the
  source videos must still exist.

`top1` picks the checkpoint; `top5` appears from six classes on, `mean_class` averages the accuracy per class.

## Your own videos

A project of the task `video` holds one class per whole video, or [segments](#segments-of-a-long-video) with a class each. For what
single people in the picture do, use an [action project](action-recognition.md).

1. *Data → New project → Video classification*. Leave the classes empty if the videos already lie in one folder per class.
2. *Add images or videos*: name the folder and tick *The sub-folders are the classes* (`run/0001.mp4` gets the class `run`).
   The videos stay where they are. A ZIP with the same layout goes through *Import labels*; its videos are copied.
3. In the annotation tool 1–9 picks the class, A / X accept or reject a suggestion, Space plays, `,` and `.` step by a frame,
   Enter finishes the video.
4. *Train on it* freezes the finished videos with exactly one class, split per class into training and validation, and starts
   with `r2plus1d_r18_video` from the Kinetics-400 weights. Set `augment.hflip: 0` if left and right matter.
5. *Pre-label* with the trained model suggests a class for every video without one, or segments in long ones.

```bash
cvlib annotate new clips --task video --labels run jump
cvlib annotate import 1 clips/ --format folders
cvlib annotate train 1 configs/recipes/r2plus1d_r18_video.yaml
```

### Segments of a long video

The file stays whole: mark the stretches that show something, each with its class. Every segment is one sample for training and
evaluation; what is not marked is not used.

- **I** marks the start, then go on (Shift ← → moves by a second, or drag the slider) and pick a class (**1–9**): the segment ends at the shown
  frame. **O** fixes the end first. Both frames belong to the segment.
- Click a segment on the timeline or in the list to choose it: drag its ends or press I / O to move them, 1–9 changes the class, Delete
  removes it, Esc lets go. `[` and `]` jump between ends.
- Segments do not overlap, and a video with segments has no class of its own; the server refuses both. A frame of the class "nothing
  happens" needs a segment too if the model shall know it.
- *Pre-label → Look for segments in long videos* judges pieces of the given length (`stretch`, `--stretch SECONDS`) and joins neighbours
  of one class into a suggested segment. A classifier gives every piece one of its classes, so raise the confidence to leave parts out.
- All segments of one video go to the same part. With one single video nothing can be held out: label at least two (three with a test
  part).
- Training jumps to a segment only in files where a jump was found to give the same frame as reading from the start; in others it reads
  up to it, which is slow far into a long video.

In files, a segment is an annotation with `"segment": [first frame, last frame]`, counted from 0; in the store a tag with this as its
`geometry`:

```python
store.save_annotations(item_id, [
    {"shape_type": "tag", "geometry": [0, 124], "label_id": 1},
    {"shape_type": "tag", "geometry": [300, 420], "label_id": 2},
], status="done")
```

### Recordings and exports

Pieces of one recording on both sides make the result look better than it is. Name them alike (`gym1_01.mp4`, `gym1_02.mp4`) and
choose *Keep together* → *Names that differ only in the number at the end*, or give them a group
([details](annotation.md#training-validation-and-test)). Classes go out as a COCO-style file (`"task": "video"`, `images` lists the videos); videos are not
packed into an archive.

## Actions per track

*Recognise actions* on a pose-tracking job offers models of this kind next to the skeleton models. The pipeline template
`recognize-actions` then uses the node `clip_action_model`: it reads the source video, classifies overlapping clips of
each track (`stride`: seconds between them, default half a clip) and joins them by the same rule as the skeleton model,
so the timeline, the downloads and the [benchmark](action-recognition.md) work the same. The video is decoded once per
track, which takes long for videos with many tracks.
