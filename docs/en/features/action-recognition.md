# Skeleton action recognition

Which action each tracked object performs, and when. The input is the keypoint series of
[video pose tracking](video-pose-tracking.md); a small temporal network classifies sliding windows of one track, and
the windows are joined into time segments. The video itself is not read by the model.

## Purpose and scope

- **Use cases.**
  - Find when each person, animal or object in a clip performs one of a set of known actions.
  - Separate actions that show the same poses in a different order (sit down / stand up, left / right).
  - Export per-ID action segments for counting, timing or review.
- **Version 1:**
  - labelling time segments of tracks on the tracking page;
  - snapshots split by source video;
  - a temporal CNN that trains on a CPU, editable in the Model Editor;
  - a report whose misclassified windows open in their video;
  - offline recognition on a finished pose-tracking job, with per-track results on the video and as files.
- **Not implemented:** live inference, several labels at once. Actions from the pixels:
  [Video classification](video-classification.md); actions of two people: [Interactions](interaction.md).

## Source

| File | Role |
|---|---|
| [`cvlib/data/action.py`](../../../cvlib/data/action.py) | `SequenceConfig`, `track_windows` (used by training and inference), `ActionDataset`, augmentation, compatibility checks |
| [`cvlib/modules/temporal.py`](../../../cvlib/modules/temporal.py) | graph components `SkeletonEmbed` and `TemporalConv` |
| [`cvlib/engine/action.py`](../../../cvlib/engine/action.py) | `ActionTrainer`, `evaluate_actions`, the report |
| [`cvlib/annotate/actions.py`](../../../cvlib/annotate/actions.py) | segments, sources, recordings, readiness and snapshots of action projects |
| [`cvlib/annotate/action_people.py`](../../../cvlib/annotate/action_people.py) | assignment, second opinions and settling for videos ([several people](annotation.md#several-people)) |
| [`cvlib/pipeline/action_nodes.py`](../../../cvlib/pipeline/action_nodes.py) | `pose_input`, `action_model`, `action_output`, `merge_windows`, `read_actions` |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | The nodes for [actions from pixels](video-classification.md) and [two-person interactions](interaction.md), which use the same projects and results |
| [`cvlib/pipeline/action_eval.py`](../../../cvlib/pipeline/action_eval.py), [`scripts/real_action.py`](../../../scripts/real_action.py) | end-to-end score against labels by person; the check on real footage |
| [`cvlib/pipeline/pose.py`](../../../cvlib/pipeline/pose.py) | `job_poses`, `run_poses`, `open_poses`: the pose tracks of a finished run |
| [`cvlib/tracking/synthetic_action.py`](../../../cvlib/tracking/synthetic_action.py), [`scripts/make_synthetic_action.py`](../../../scripts/make_synthetic_action.py) | seeded synthetic data |
| [`configs/models/pose_tcn.yaml`](../../../configs/models/pose_tcn.yaml), [`configs/recipes/pose_tcn_action.yaml`](../../../configs/recipes/pose_tcn_action.yaml), [`…_synthetic_smoke.yaml`](../../../configs/recipes/pose_tcn_action_synthetic_smoke.yaml) | model graph and recipes |
| [`ActionPanels.tsx`](../../../web/src/components/ActionPanels.tsx), [`ActionDataset.tsx`](../../../web/src/pages/ActionDataset.tsx), [`lib/actions.ts`](../../../web/src/lib/actions.ts) | GUI |

## Flow

```text
track-keypoints job (poses.jsonl) ─→ label segments ─→ snapshot (split by video) ─→ train ─→ classification.json
                │                                                                     │
                └────────→ pose_input → action_model (best.pt) → action_output ←──────┘
                                                   actions.jsonl / .csv / .meta.json
```

In the GUI:

1. **Track.** Run the `track-keypoints` pipeline on each video.
2. **Label.** Data → *New project* → *Action recognition* with the class names. The dataset page lists the videos of
   finished pose jobs. Open one, select a track, set the start and end frame (or take the current frame), pick the
   class and add the segment. The tracking page can also create a dataset.
3. **Edit the model** (optional). Model Editor → `pose_tcn` → change arguments → Save → Train derives a recipe.
4. **Train.** Dataset page → *Train on it*. The queue and the experiment page are the usual ones.
5. **Review.** The experiment page lists the misclassified windows. *See in video* opens the tracking page at the
   window's track and frames.
6. **Recognise.** Open the tracking page of another video → *Recognise actions* → pick the trained model. When the job
   is done, the page shows the selected track's action, time range and score for the current frame, and labels every
   track on the video.

## Segments and labels

- **Frames** are 0-based frames of the source video, as in `poses.jsonl`. `start_frame` and `end_frame` **both belong**
  to the segment: 10 to 19 is 10 frames, and in seconds the segment is `[10 / fps, 20 / fps)`.
- **No overlap on one track.** Segments may touch (19, then 20). An overlapping one is refused, and the message names
  the segment in the way. Different tracks are independent.
- A segment lies within the first and last frame of its track. Frames without a label are not used for training;
  they are not a "background" class.
- **A source** is one video of one pose job. The dataset stores the SHA-256 of its pose file. When the job's result
  changes, track IDs may mean other objects: the source is marked *changed*, takes no new labels and blocks snapshots
  until its labels were checked and the new result is accepted, or the source is removed. Accepting is refused when a
  labelled track or frame range is not in the new result.
- A segment under 1.6 s, the time the built-in skeleton models look at, gives a warning (`short`): it may leave no window.
- All sources of a dataset need the same skeleton (names and order).

## Snapshots and the split

A snapshot holds `train.json`, `val.json`, with a test share `test.json` (from three recordings on), and a copy of every labelled track (`poses/<source>.json`), so a training job
reads the same data again even after the pose job was deleted or repeated.

```json
{"task": "action", "info": {"description": "kite actions", "frames": "0-based; start_frame and end_frame both belong to the segment"},
 "skeleton": {"name": "kite", "keypoints": ["top", "left", "right", "bottom", "centre"], "edges": [[0, 1], [0, 2]]},
 "categories": [{"id": 1, "name": "left_to_right"}, {"id": 2, "name": "right_to_left"}],
 "sources": [{"id": 3, "job": 12, "node": "json", "sequence": "clip", "video": "/videos/clip.mp4", "video_sha256": "…",
              "poses_sha256": "…", "group": "9f2c…", "fps": 15.0, "frames": 90, "step": 1, "poses": "poses/00003.json"}],
 "segments": [{"id": 7, "source": 3, "track_id": 2, "start_frame": 4, "end_frame": 39, "category_id": 2}]}
```

- **Grouping.** Sources are one *recording* when their videos have the same content (SHA-256), the same path, or the
  same *group* text. The first two are automatic. Re-encoded or cut copies differ in content, so give them the same
  group text on the dataset page; the page warns when different recordings have the same file name.
- A recording is entirely in training or entirely in validation. So are all its tracks, windows and repeated exports.
- At least two recordings are needed. Among 300 seeded random choices the split keeps every class in training first,
  then covers most classes in validation, then comes closest to the requested share of segments. `missing_classes` in
  the snapshot's counts names classes one side lacks.
- `group` in the files names a recording by the hash (or path) of one of its videos, so it means the same in every
  snapshot. Training refuses data whose two sides share a group, also when the files were written by hand.

## From a track to windows

`track_windows` is the only code that cuts windows; training and inference both call it with the recipe's `sequence`
section, which is stored in the checkpoint.

| Key | Default | Meaning |
|---|---|---|
| `fps` | 10 | samples per second of video time, whatever the frame rate of the video |
| `window` | 16 | samples per window |
| `stride` | 8 | samples between windows, at most `window` (`pose_tcn_action`: 4) |
| `normalize` | `window` | `window`: relative to the window's mean box centre, so movement across the image is kept; `frame`: relative to each sample's own box centre, pose only |
| `min_point_score` | 0.2 | points below this confidence are missing |
| `max_gap` | 0.5 | seconds without any valid point before the track is cut |
| `min_valid` | 0.5 | share of valid points a window needs |

1. **Missing points.** A point is valid when it was estimated on that frame, is finite and reaches `min_point_score`.
   Anything else stays masked.
2. **Gaps.** A stretch without any valid point longer than `max_gap` cuts the track; no window crosses the cut. In a
   shorter gap the samples stay in the window as missing. Nothing is filled in.
3. **Frame rate.** Samples lie at `fps` per second. Between two frames a point is interpolated when it is valid in
   both, else taken from the nearer frame if valid there, else missing.
4. **Windows** never mix tracks. The last window of a run is moved back to end at the run's end. A run shorter than a
   window gives one window with masked padding.
5. **Scale**: divided by the median of `max(w, h)` of the window's keypoint boxes.
6. **Tensor** `[3, window, K]`: x, y and the validity mask. Missing points have x = y = 0 **and** mask 0; a real point
   at the centre has mask 1, so the two differ.

A window with fewer valid points than `min_valid` (padding counts as missing) is left out of training and is *unknown*
at inference. In training, windows are cut inside the labelled segment only. Segments that give no window are counted
in the report.

Python:

```python
from cvlib.data.action import SequenceConfig, track_windows
from cvlib.pipeline.pose import read_pose_series

series = read_pose_series("runs/poses/outputs/poses.jsonl")["pose-000"][1]
windows = track_windows(series, 5, fps=10.0, cfg=SequenceConfig(window=12, stride=4, max_gap=0.4))
w = windows[0]
w.start_frame, w.end_frame, w.valid_ratio, w.x.shape     # x: [3, 12, 5]
```

## Model

`pose_tcn` is a 1D temporal CNN written as an ordinary graph:

```text
pose [3, T, K] → SkeletonEmbed (all points of a sample, plus their change since the last one) → TemporalConv × 3 → GlobalPool → ClassifierHead
```

- After `SkeletonEmbed` the feature map is `[C, T, 1]`, so every other image component still applies.
- `num_keypoints` and `num_classes` come from the dataset. The recipe's `num_classes`, when given, must match.
- Augmentation (`augment.pipeline: action`): `scale`, `noise` (in object sizes), `drop` (share of points hidden) and
  `hflip`. `hflip` is 0 by default because mirroring turns "to the left" into "to the right"; it needs flip pairs.

## Training and metrics

```bash
python scripts/make_synthetic_action.py $CVLIB_HOME/datasets/synthetic_action
cvlib train configs/recipes/pose_tcn_action_synthetic_smoke.yaml --work-dir runs/action
cvlib eval configs/recipes/pose_tcn_action_synthetic_smoke.yaml --weights runs/action/best.pt
```

- **Unit.** Top-1, macro F1, validation loss, the confusion matrix and class counts all count **windows**. A long
  segment gives more windows than a short one, so the report also has `segment_top1`: each labelled segment once, by
  the mean of its windows' probabilities.
- **`best.pt`** is the epoch with the highest macro F1 over the validation windows; on a tie the lower validation loss.
- **`classification.json`** has the layout of [image classification](classification.md) with `task: "action"`,
  `unit: "window"`, segment and window counts per class, the number of source videos per side, and, per prediction,
  `job`, `node`, `sequence`, `track_id`, `start_frame`, `end_frame`, `start_time`, `end_time` and the labelled segment.

**Compatibility.** The checkpoint holds the skeleton, the class map and the `sequence` section. Resume, evaluation and
inference compare them and name the difference: the first keypoint index whose name differs, the first class that
differs, or for example `sequence.fps is 10 in the checkpoint but 15 in the recipe`. `stride` is the only sequence key
that may differ; it does not change a window's content.

## Recognition on a pose job

```bash
cvlib pipeline template recognize-actions -o actions.yaml --poses runs/poses/outputs/poses.jsonl \
    --action-recipe runs/action/recipe.yaml --action-weights runs/action/best.pt      # or --pose-job 12
cvlib pipeline run actions.yaml --out runs/actions
```

| Node | Parameters |
|---|---|
| `pose_input` | `job` (a finished pose job) or `path`; `node`; `sequence` (default: every video) |
| `action_model` | `recipe` + `weights`, or `job`; `threshold` (0.6); `stride` (default: the model's; at most its window); `min_duration` (0.3 s); `batch`; `device` |
| `action_output` | `filename` (`actions.jsonl`) |

**Merging windows into segments.** For every video frame from a track's first to its last:

1. average the class probabilities of the judged windows that cover it;
2. the best class wins when its average reaches `threshold`;
3. otherwise the frame is **unknown**, with a reason.

When the pose job read only every n-th frame, the frames in between take the result of the read frame before them, so a
segment always starts on a frame with tracks. Consecutive frames with the same result form a segment, so each frame of a track is in exactly one segment. The score
is the mean over the segment's frames.

| Reason | Meaning |
|---|---|
| `low_score` | the best class is below the threshold (`candidate` names it) |
| `not_enough_data` | the windows here have fewer valid points than `min_valid` |
| `no_data` | no keypoints for longer than `max_gap` |
| `too_short` | an action shorter than `min_duration` |

**Files.** `actions.jsonl` has one line per track: `video`, `sequence`, `track_id`, `name`, `fps`, `first_frame`,
`last_frame`, its `segments` and the `windows` they came from. `actions.csv` has one row per segment
(`action` is `unknown` when `reason` is set). `actions.meta.json`
holds the rules above, the classes, skeleton and sequence settings, the source pose file with its SHA-256 and the model's
provenance.

```python
from cvlib.pipeline.action_nodes import read_actions

for track in read_actions("runs/actions/outputs/actions.jsonl"):
    for s in track["segments"]:
        print(track["track_id"], s["start_frame"], s["end_frame"], s["action"] or s["reason"], s["score"])
```

If the pose job's file changes after a recognition run, the page says that the track IDs may no longer match.

## API

| Route | Use |
|---|---|
| `GET /api/pose-jobs` | finished jobs with keypoints of tracks, and their sequences |
| `GET /api/annotate/datasets/{id}/actions` | sources with state and recording, counts per class, warnings |
| `GET`, `POST /api/annotate/datasets/{id}/actions/segments` | segments of one video (`job_id`, `sequence`, `node`); add one |
| `POST /api/annotate/datasets/{id}/actions/sources` | take videos of a pose job in without labels (`job_id`, `node`, `sequences`; none: all) |
| `PUT`, `DELETE /api/annotate/actions/segments/{id}` | change or delete a segment |
| `PATCH`, `DELETE /api/annotate/actions/sources/{id}` | `group`, `finished`, `accept` a changed result (also takes over the video's new content, frame rate and frame count); remove a source with its labels |
| `GET /api/jobs/{pose job}/tracking/actions` | recognition runs on this job, with files and `stale` |
| `GET /api/jobs/{action job}/actions` | segments per track (`sequence`, `node`, `windows=false`) |

## Measured

### Real footage

`walking` / `standing`, trained on six public videos and tested on one minute from two cameras of another recording
(4-core CPU, no GPU), with the official person detector and
[human keypoint weights](keypoint-estimation.md#human-keypoints-with-official-weights):

| End to end on the test videos | |
|---|---|
| macro F1 (missed people count as misses) | 0.820 |
| labelled person-frames: correct / wrong / unknown / no track | 1684 / 291 / 68 / 80 of 2123 |
| segments correct | 25 of 28 |

It is one small round. Setup, confusion matrix, failures and timing are in
[`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md), the steps in
[the guide](../guides/real-action-check.md). The main weakness found: every training segment of `standing` showed
people from behind, and both test segments of `standing` seen from the front failed.

`evaluate_action_runs` ([`cvlib/pipeline/action_eval.py`](../../../cvlib/pipeline/action_eval.py)) gives these numbers. It
compares recognition with labels that name people by box, not by track ID, so people who were never detected count too:

```python
import json
from cvlib.pipeline.action_eval import evaluate_action_runs, format_scores

truth = json.load(open("benchmarks/real_action/test_truth.json"))
runs = [("G330/poses.jsonl", "G330/actions.jsonl"), ("G299/poses.jsonl", "G299/actions.jsonl")]
print(format_scores(evaluate_action_runs(runs, truth, iou=0.3)))
```

Every video of the truth needs exactly one run, and the actions must belong to the pose file (checked by SHA-256).

### Synthetic data

These numbers (4-core CPU, no GPU) show that the pieces work together, not how well a model does on people.

**Data.** Kites with five keypoints and four actions in two pairs: `left_to_right` / `right_to_left` and `grow` /
`shrink`. The two actions of a pair show the same poses in opposite order. Videos last 6 s at 10, 15 or 30 fps with three
tracks and two actions per track; tracks have noise, weak points, short dropouts, and in some videos a 1 s gap.

| Run | Training / validation | Result |
|---|---|---|
| A. smoke recipe on generated tracks, 15 epochs, about 20 s | 24 / 8 source videos, 144 / 48 segments, 184 validation windows | top-1, macro F1 and segment top-1 1.000 |
| B. labelled in the GUI on tracks from a real pipeline run, edited graph (`conv3` 96 channels), 30 epochs | 4 / 2 videos, 24 / 12 segments, 94 / 42 windows | top-1 0.810, macro F1 0.744, segment top-1 0.750 |

**On two new videos** (mp4 → trained YOLOX-tiny → ByteTrack → ResNet-18 keypoints → actions, threshold 0.6; 15 and
30 fps, 6 tracks). Counted over the 609 tracked frames that lie inside a true action:

| Model | Right | Wrong | Unknown |
|---|---|---|---|
| A | 599 | 0 | 10 |
| B | 381 | 53 | 175 |

To repeat it with real video files: `python scripts/make_synthetic_action.py OUT --videos 400-407 --pose-train-seeds
500-511 --pose-val-seeds 520-521 --every 6` writes the videos and the frames for the detector
(`yolox_tiny_pose_synthetic`, 16 epochs) and the keypoint model (`resnet18_kpt_synthetic_smoke`, 14 epochs). Videos
400–405 were labelled, 406 and 407 were only used for recognition.

The same pipeline and videos give both rows, so the difference comes from the models: B saw four short videos.

## Limits

- The model learns whatever separates the classes in the training videos, the camera's view included. Show every action
  from every side.
- Only the skeleton is seen: actions that differ in an object held or in the scene look the same.
- Quality follows the tracks. After an ID switch the segments belong to two IDs, and nothing joins them.
- One action per frame and track. A frame between two actions may be unknown or go to either.
- A segment cannot be found more precisely than windows allow: at the edges, windows of two actions are averaged.
- Every window gets one of the known classes, so an unseen action can score above the threshold. Label such movement as
  a class of its own when it matters.
