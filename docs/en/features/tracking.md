# Multi-object tracking

Tracking by detection: per-frame detections from any cvlib detector are linked into tracks with stable IDs by
SORT or ByteTrack, written as MOTChallenge files and evaluated with HOTA, CLEAR MOT and Identity metrics.

## Purpose and scope

- Trackers are inference components: parameters, no weights, no training. They run inside
  [pipelines](pipelines.md); `cvlib track` builds that pipeline for you.
- Metrics follow TrackEval's definitions and are cross-checked against it.
- An error analysis lists ID switches, lost tracks and other failures by frame, so the GUI can jump to them
  and send the tracks to the [annotation tool](annotation.md) for correction.
- Status: **verified on synthetic videos on CPU only**. Not implemented: appearance-based trackers (DeepSORT,
  BoT-SORT), mask-IoU matching (instance-segmentation tracks match by box). MOT17 / MOT20 / DanceTrack have
  not been evaluated.

## Source

| File | Role |
|---|---|
| [`cvlib/tracking/base.py`](../../../cvlib/tracking/base.py) | `Tracker` contract, `TrackState`, `FrameDetections`, `TrackOutput`, `build_tracker`, `tracker_schema` |
| [`cvlib/tracking/sort.py`](../../../cvlib/tracking/sort.py), [`bytetrack.py`](../../../cvlib/tracking/bytetrack.py) | The two trackers and their `Params` |
| [`cvlib/tracking/kalman.py`](../../../cvlib/tracking/kalman.py) | Constant-velocity Kalman filter (`xysr` for SORT, `xyah` for ByteTrack) |
| [`cvlib/tracking/matching.py`](../../../cvlib/tracking/matching.py) | `iou_matrix`, `gate_classes`, `linear_assignment` |
| [`cvlib/tracking/mot.py`](../../../cvlib/tracking/mot.py) | MOTChallenge read / write, `SequenceTracks`, `from_outputs` |
| [`cvlib/tracking/metrics.py`](../../../cvlib/tracking/metrics.py) | `evaluate`: HOTA, CLEAR, Identity |
| [`cvlib/tracking/errors.py`](../../../cvlib/tracking/errors.py) | `analyze`: error events by type and frame |
| [`cvlib/tracking/synthetic.py`](../../../cvlib/tracking/synthetic.py) | Synthetic videos with exact ground truth, simulated detections |
| [`cvlib/tracking/annotation.py`](../../../cvlib/tracking/annotation.py) | `add_tracks`: tracker results as annotation keyframe tracks, and into a dataset |

## Tracker contract

- `reset(frame_rate=30.0)` starts a new video; IDs restart at 1.
- `update(dets: FrameDetections, frame: int) -> TrackOutput` takes one frame's detections (xyxy, original
  pixels). Frame indices must increase; a gap advances the motion model over the skipped frames.
- States: `tentative` → `tracked` ↔ `lost` → `removed`. Only confirmed tracks get a public ID, so IDs have no
  gaps.
- Durations in parameters are given in frames at 30 fps and scaled to the video's frame rate (`frames()`).
- Trackers register in `TRACKERS` with a `Params` schema; the CLI, pipelines and the GUI form read them
  from there. `DEFAULT_TRACKER` is `bytetrack`.

## Parameters

| Tracker | Parameter (default) |
|---|---|
| `sort` | `det_thresh` 0.5, `iou_thresh` 0.3, `min_hits` 3, `max_age` 1, `class_aware` true |
| `bytetrack` | `track_thresh` 0.5, `track_low_thresh` 0.1, `new_track_thresh` 0.6, `match_thresh` 0.8, `second_match_thresh` 0.5, `unconfirmed_match_thresh` 0.7, `track_buffer` 30, `fuse_score` true, `class_aware` true |

The detector's confidence floor must stay below ByteTrack's `track_low_thresh`, or the second association
never sees low-score detections. The pipeline default floor is 0.05.

**Differences from the reference ByteTrack** (documented in the module docstring): classes are never mixed
(`class_aware`), IDs are given on confirmation, skipped frames advance the filter. Known and kept: lost tracks
keep their height velocity (the reference zeroes it).

## Metrics and errors

- `evaluate(gts, preds, class_names)` returns `{"all", "per_class", "per_sequence"}` with `HOTA`, `DetA`,
  `AssA`, `LocA`, `MOTA`, `MOTP`, `IDF1`, `IDSW`, `Frag` and more (`SUMMARY`). Classes in MOT files are
  numbered from 1.
- `errors.analyze(gt, pred)` reports `id_switch`, `lost_track`, `fragmentation`, `false_negative`,
  `false_positive` and `localization` events.
- [`scripts/check_trackeval.py`](../../../scripts/check_trackeval.py) compares the metrics with TrackEval; see
  [Testing](../guides/testing.md).

## Usage

Python, verified on CPU (no model needed):

```python
from cvlib.tracking.base import build_tracker
from cvlib.tracking.metrics import evaluate
from cvlib.tracking.mot import from_outputs, from_synthetic
from cvlib.tracking.synthetic import CLASSES, SyntheticSequence, simulate_detections

seq = SyntheticSequence(seed=0, frames=120)
dets = simulate_detections(seq, seed=0)
tracker = build_tracker("bytetrack")
outputs = [tracker.update(d, i) for i, d in enumerate(dets)]
print(evaluate(from_synthetic(seq), from_outputs(outputs, seq.n), CLASSES)["all"]["HOTA"])  # about 0.69
```

CLI:

```bash
cvlib track synth runs/synth --seeds 0 1 2            # videos + MOTChallenge ground truth
cvlib track run runs/synth/synth-000.mp4 --recipe <recipe> --weights <weights> --tracker bytetrack \
    --gt runs/synth/synth-000/gt/gt.txt --out runs/track
cvlib track eval <gt.txt or folder> <pred.txt or folder>
cvlib track compare <video> --model <recipe>=<weights> --tracker sort bytetrack --gt <gt.txt> --out runs/cmp
```

`cvlib track synth --detection-dataset <dir>` also writes a COCO training set from other seeds, to train a
detector for the synthetic videos.

## Tests

[`tests/test_tracking.py`](../../../tests/test_tracking.py), [`tests/test_tracking_metrics.py`](../../../tests/test_tracking_metrics.py)
(fixture `tests/data/trackeval/`: values produced by TrackEval), [`tests/test_tracking_errors.py`](../../../tests/test_tracking_errors.py),
[`tests/test_tracking_annotation.py`](../../../tests/test_tracking_annotation.py).

## Extending

A new tracker: subclass `Tracker`, declare a `Params` (`Args`) class, implement `reset`, `update` and
`min_score`, and register it with `@TRACKERS.register("name", category=..., paper=...)`. Appearance features
arrive in `FrameDetections.features`. A pipeline node is created for every registered tracker
(`_register_trackers` in `cvlib/pipeline/nodes.py`), so nothing else is needed for pipelines and the GUI.

## Related

[Pipelines](pipelines.md) · [Video pose tracking](video-pose-tracking.md) · [Annotation](annotation.md) · [Evaluation](evaluation-and-benchmarks.md) ·
[NOTICE](../../../NOTICE) (ByteTrack reference, MIT)
