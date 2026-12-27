# Video pose tracking

Keypoints per track over time: a video goes through a detector and a tracker (ByteTrack or SORT). Each track
matched on a frame is cropped, a top-down keypoint model estimates its skeleton, and the result is one keypoint
time series per track ID. It builds on [multi-object tracking](tracking.md), [keypoint
estimation](keypoint-estimation.md) and [pipelines](pipelines.md). Nothing new is trained: any detector and any
keypoint checkpoint can be combined.

## Purpose and scope

- **Use cases.**
  - Follow each animal, person or object and its pose through a clip.
  - Export per-ID keypoint sequences for a downstream model (gait, behaviour), or
    for cvlib's own [action recognition](action-recognition.md).
  - Check a keypoint model on video, and see where tracking breaks.
- **Version 1:** inference, viewing and export:
  - the `track-keypoints` template (association on boxes) and `track-keypoints-pose` (boxes and skeletons, smoothed);
  - the JSON Lines output with a meta file;
  - the result page with skeletons and track IDs;
  - per-track CSV / JSON / zip downloads;
  - `read_pose_series` for Python.
- **Not implemented:** filling in keypoints on frames without a detection. Positions in space are a task of their own
  ([3-D human pose](pose-3d.md)).

## Source

| File | Role |
|---|---|
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop` takes `tracks` (or `detections`): `track_crops` crops each track matched on the frame |
| [`cvlib/tracking/bytetrack_pose.py`](../../../cvlib/tracking/bytetrack_pose.py) | ByteTrack that also compares skeletons |
| [`cvlib/pipeline/kpt_nodes.py`](../../../cvlib/pipeline/kpt_nodes.py) | `keypoint_model`, `keypoint_smoothing`; checks that keypoints and tracks come from the same tracker |
| [`cvlib/pipeline/types.py`](../../../cvlib/pipeline/types.py) | `KeypointResult.objects()`: one record per track, with keypoints or a `skip_reason` |
| [`cvlib/pipeline/nodes.py`](../../../cvlib/pipeline/nodes.py) | `visualization` (skeletons in track colours), `json_output` (meta file via `Node.finish`) |
| [`cvlib/pipeline/pose.py`](../../../cvlib/pipeline/pose.py) | `pose_meta`, `iter_frames`, `read_pose_series`, `series_array`, `series_csv`, `evaluate_pose` |
| [`cvlib/pipeline/templates.py`](../../../cvlib/pipeline/templates.py) | the `track-keypoints` template |
| [`cvlib/tracking/synthetic_pose.py`](../../../cvlib/tracking/synthetic_pose.py), [`scripts/make_synthetic_pose.py`](../../../scripts/make_synthetic_pose.py) | seeded synthetic videos with keypoint ground truth, and training frames from other seeds |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | `/jobs/{id}/tracking/poses`, `/poses/series`, `/poses/export` |
| [`web/src/pages/Tracking.tsx`](../../../web/src/pages/Tracking.tsx), [`web/src/lib/tracking.ts`](../../../web/src/lib/tracking.ts) | skeleton overlay, track picking, keypoint panel, downloads |

## Pipeline

```text
video → detector → tracker (ByteTrack / SORT) → crop (tracks) → keypoints → visualization → video output
                                     │                                  └→ JSON output (poses.jsonl + poses.meta.json)
                                     └→ MOT output (tracks, metrics when given a ground truth)
```

- **Two models.** The detector and the keypoint model each have their own recipe and weights, or a training
  job. The run records both in its provenance.
- **Detections for ByteTrack.** The template sets the detector's `conf` to 0.05, so ByteTrack still gets the
  low-score boxes of its second association. The check warns when a model filters out scores the tracker
  would use.
- **Crop.** `crop` takes the tracker's `tracks` and crops only the tracks **matched to a detection on this
  frame**. Lost tracks are listed with no keypoints. The crop box is set by `track_box`:
  - `detection` (default): the matched detection's box. The Kalman box lags behind the object.
  - `track`: the tracker's box.

  The box is not clipped, so a kite that leaves the image keeps its geometry, and the affine crop maps the
  points back to original pixels. Crops are batched by the keypoint node's `batch` (bounded memory). A crop
  index maps back to its track, also when boxes are skipped. `classes` limits the crop to some classes; with a
  multi-class detector the check warns when it is not set.
- **Checks** name the node, the weight or the skeleton:
  - keypoints of another tracker than the visualization or JSON output's tracks (error);
  - keypoints of detections next to tracks (warning);
  - a crop fed by both detections and tracks;
  - the keypoint checkpoint's skeleton against its recipe (deep check).
- **Display threshold.** `keypoint_model.min_score` (template: 0.3) hides low-confidence points in the rendered
  video. The JSON keeps every point with its score. `visualization.show_keypoints` turns skeletons off.
- **Streaming.** Frames are streamed with progress, cancel and partial outputs like any pipeline. Every video
  starts a new tracker with IDs from 1.

From the CLI:

```bash
cvlib pipeline template track-keypoints -o poses.yaml --video clip.mp4 \
    --recipe DET.yaml --weights det.pt --keypoint-recipe KPT.yaml --keypoint-weights kpt.pt \
    [--tracker sort] [--ground-truth gt/gt.txt]
cvlib pipeline run poses.yaml --device cpu
```

In the GUI:
1. Pipelines → *Track objects and their keypoints in a video*.
2. Upload the video on the input node, pick the two recipes and weights (or jobs), and Check, Save, Run.
3. The run opens on its result page.

## Skeleton-assisted association

`track-keypoints-pose` estimates the keypoints first and tracks afterwards, so that skeletons help where boxes overlap:

```text
video → detector → crop (detections) → keypoints → bytetrack_pose → keypoint_smoothing → visualization, JSON, MOT
```

`bytetrack_pose` is ByteTrack with `similarity = (1 - pose_weight) · IoU + pose_weight · OKS`. The OKS (COCO's keypoint
similarity, with the skeleton's sigmas) compares the detection with the track's last pose, moved and scaled with its
predicted box ([Simple Baselines](https://arxiv.org/abs/1804.06208), section 3, uses OKS with optical flow instead).

| Parameter | Default | Effect |
|---|---|---|
| `pose_weight` | 0.5 | share of the OKS; 0 is ByteTrack |
| `keypoint_thresh` | 0.3 | points below this confidence are not compared |
| `min_keypoints` | 3 | with fewer points in common, only the box counts |

The other parameters are ByteTrack's. Keypoints are estimated for every detection, also for those that never become a
track, so a run costs more than `track-keypoints`. To compare the two associations on a video, give both templates the
same `--ground-truth` and look at IDF1 and IDSW on the result pages.

## Smoothing

`keypoint_smoothing` takes keypoints of tracks from either template and applies the
[One Euro filter](https://gery.casiez.net/1euro/) to every point: it removes jitter at rest and follows fast motion with
little lag. It only looks back, never forward. In `track-keypoints` add the node between the keypoint model and the
visualization and JSON nodes; `track-keypoints-pose` contains it.

| Parameter | Default | Effect |
|---|---|---|
| `min_cutoff` | 1.0 Hz | lower: less jitter, more lag |
| `beta` | 5.0 | higher: less lag in fast motion. Speed is measured in object sizes per second |
| `d_cutoff` | 1.0 Hz | smoothing of the speed estimate |
| `min_score` | 0.1 | points below it pass unchanged |
| `max_gap` | 0.5 s | after a longer gap the filter starts again |

The estimated points stay in the JSON as `keypoints_raw`; `keypoints` holds the smoothed ones, and those are what the
video, action recognition and annotation use. On the result page *Original points* switches the view and the track's CSV.
In Python: `read_pose_series(path, raw=True)`; API: `raw=true` on `/tracking/poses` and `/poses/series`.

## Output: `poses.jsonl`

One JSON line per frame, also for frames without any track. Each line holds `sequence`, `frame`, `time`,
`source`, `width`, `height`, `skeleton` (names), `skeleton_edges` and `tracks` (the raw tracker rows). Its
`keypoints` list has one record per track the tracker reports on that frame:

```json
{"sequence": "pose-000", "frame": 22, "time": 2.2, "width": 320, "height": 192,
 "skeleton": ["top", "left", "right", "bottom", "centre"], "skeleton_edges": [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 3]],
 "keypoints": [
  {"track_id": 1, "state": "lost", "class": 0, "name": "kite", "track_box": [100.25, 38.47, 127.31, 84.17],
   "det_index": -1, "det_box": null, "box": null, "keypoints": null, "score": null, "skip_reason": "no_detection"},
  {"track_id": 2, "state": "tracked", "class": 0, "name": "kite", "track_box": [93.25, 33.69, 119.52, 77.82],
   "det_index": 2, "det_box": [94.29, 34.57, 119.56, 78.37], "det_score": 0.5118, "box": [94.29, 34.57, 25.27, 43.8],
   "keypoints": [{"name": "top", "x": 100.94, "y": 36.79, "score": 0.8034}, "…"], "score": 0.7056}]}
```

**Conventions** (also written into the meta file):

- `frame` is the 0-based index of the frame in its video file, also when the run starts later or reads every
  n-th frame. MOTChallenge files count from 1 (`frame + 1`). `time = frame / fps` in seconds.
- Coordinates are continuous original-image pixels: `(0, 0)` is the top-left corner of the image, and the centre
  of pixel `(i, j)` is `(i + 0.5, j + 0.5)`. Boxes:
  - `track_box`, `det_box`: `[x1, y1, x2, y2]`;
  - `box`: `[x, y, w, h]`, the region the keypoints were estimated in (unclipped).
- **Tracked**: matched to a detection on this frame. It has `keypoints` in skeleton order, each with its
  `score`, also below the display threshold. `score` is the mean point confidence.
- **No keypoints** (`keypoints: null`, with a `skip_reason`):
  - `no_detection`: the track is `lost`. The tracker keeps it, but no detection matched. `track_box` is the
    motion model's prediction, and `det_box` is `null`.
  - a crop reason for a matched track: `outside`, `empty`, `small`, `limit`, `class` or `invalid`.

  Keypoints are never filled in from other frames.
- `keypoints_raw`: only after smoothing, the points as estimated on this frame.
- A frame with no tracks has `keypoints: []`. Tracks that are still tentative or already removed are not listed.

**`poses.meta.json`** holds:
- `format` (`cvlib-pose-tracks/1`), `by_track`, the full `skeleton` (names, edges, flip pairs, sigmas) and
  `conventions`;
- the sequences (path, fps, size, frames);
- the pipeline name and hash;
- for every upstream node, its type, parameters and provenance (weights SHA-256, recipe, tracker);
- the environment.

## IDs: kept, new, missing

The tracker owns the IDs. The table is for association on boxes (`track-keypoints`).

| Situation | Result |
|---|---|
| Short full occlusion (3 frames behind a bar, ByteTrack `track_buffer` 30 at 30 fps = 10 frames at 10 fps) | ID kept; the hidden frames are `lost` with `keypoints: null` |
| Gap longer than the buffer (16 frames) | the object comes back with a **new ID** |
| Object leaving through the border | ID kept while it is detected; its box can reach past the image |
| Two objects crossing | IDs kept when both stay detected. A detector that merges the pair into one box creates an extra track (seen with the CPU-trained detector below) |
| A new object | gets an ID (and keypoints) once its track is confirmed: from its second matched frame, except on the first frame of the video |
| Object entering through an edge as a thin strip | ByteTrack's Kalman filter (aspect ratio + height) can overshoot its width as it grows. The ID may switch once (seen with exact boxes) |
| Partial occlusion, then reappearance | the motion model can drift while the box shrinks, and the object may come back with a new ID (seen with the CPU-trained detector) |

These rows come from `tests/test_pose_tracking.py` (exact boxes) and from the CPU run below.

## Reading the sequences

```python
from cvlib.pipeline.pose import read_pose_series, series_array, series_csv

series = read_pose_series("runs/pipeline-poses/outputs/poses.jsonl")   # {sequence: {track_id: track}}
track = series["pose-000"][2]
track["frames"], track["time"], track["state"]      # aligned lists, one entry per frame the track was reported
track["keypoints"]                                  # per frame [[x, y, score] * K] or None
frames, xyz = series_array(track, K=5)              # contiguous frames; NaN where the track has no keypoints
csv = series_csv(track, ["top", "left", "right", "bottom", "centre"])
```

- `series_array` gives a `[T, K, 3]` array on a contiguous frame range. Missing frames are NaN, so a model can
  mask them or interpolate them on purpose.
- Normalise per track (for example by the box size, or around a root keypoint) before feeding a sequence model.
  Keep `score` as an input channel or a mask.
- From the server:
  - `GET /api/jobs/{id}/tracking/poses?sequence=` gives every track per frame;
  - `GET /api/jobs/{id}/tracking/poses/series?sequence=&track=&format=csv|json` gives one track;
  - `GET /api/jobs/{id}/tracking/poses/export` gives a zip with the JSON Lines file, the meta file,
    `series/<sequence>.json` and `series/<sequence>/track-<id>.csv`.

## Result page

The tracking result page shows skeletons over the original frame, in each track's colour, with `#ID` labels.
- Frame stepping, the slider and playback keep the selected track.
- Click a box on the video, or a row of the track list, to select a track.
- The *Keypoints of the selected track* panel shows that track's points on the current frame, read from
  `poses.jsonl`. It names the file, sequence, frame and `track_id`, so the view and the export can be compared
  directly. On a frame without keypoints it shows the reason.
- *Skeletons* toggles the overlay. *Point confidence ≥* sets the drawing threshold (it starts at the node's
  `min_score`).
- Downloads: this track's CSV, and the zip of all tracks.
- *Send to annotation* → *With keypoints* opens the tracks in the keypoint editor to correct points and Track IDs; see
  [keypoints in videos](keypoint-estimation.md#videos). The corrected tracks export in the same format.

## Evaluation

`evaluate_pose(poses, keypoints.json)` matches, on each frame, the tracks that have keypoints to the
ground-truth objects:
- matching is on the IoU of `det_box` with the ground-truth box (Hungarian, IoU ≥ 0.5);
- **coverage** is matched instances / ground-truth instances;
- **PCK@thr** is computed over matched instances: a point is correct within `thr × max(w, h)` of the
  ground-truth box; `PCK_visible` counts visible points only;
- it also lists the track IDs each object received.

IDF1 / IDSW come from the MOT output (TrackEval) when the pipeline has a ground truth.

CPU reference run:
- Data: `scripts/make_synthetic_pose.py`, seeds 100–111 for training and 200–202 for validation. The video is
  seed 0: 90 frames, 9 s at 10 fps, 320×192.
- Models:
  - YOLOX-tiny `yolox_tiny_pose_synthetic`: 12 epochs, 4 min 53 s, val AP50 0.899;
  - ResNet-18 keypoints: 20 epochs, val PCK@0.1 0.995 on ground-truth boxes.
- Hardware: 4-core Xeon 2.1 GHz, no GPU.

| Tracker | IDF1 | IDSW | HOTA | MOTA | coverage | PCK@0.1 (matched) | PCK@0.05 | mean error | FPS end to end |
|---|---|---|---|---|---|---|---|---|---|
| ByteTrack | 0.775 | 4 | 0.677 | 0.842 | 0.898 (193 / 215) | 0.989 | 0.960 | 0.88 px | 15–20 |
| SORT | 0.581 | 6 | 0.542 | 0.805 | 0.828 (178 / 215) | 0.988 | — | 0.87 px | 19 |

Synthetic numbers only: they check that the pieces fit together, not how a model does on real video.

For people, use the `yolox_s` detector with `classes: [0]` and the
[`simplepose_r18_coco` keypoints](keypoint-estimation.md#human-keypoints-with-official-weights). Front, side and occlusion
cases on real footage and the CPU time per stage are in
[`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md); there is no accuracy number for tracks or
keypoints on that footage, because it has no such ground truth.

## Tests

| File | Covers |
|---|---|
| `tests/test_pose_tracking.py` | template and checks. Per frame: index, time, blank frames, exact coordinates from known boxes, track ↔ crop mapping with skipped and off-image boxes, lost frames left empty, ID kept / new after occlusion and gaps, meta file, series, CSV and evaluation. Also: batched crops equal one by one, every video restarting IDs, the overlay colours and threshold, and the API (frames, series, CSV, zip) |
| `tests/test_pose_association.py` | `bytetrack_pose`: keeps IDs where the boxes cannot, equals ByteTrack without usable points; the One Euro filter; the whole `track-keypoints-pose` pipeline with original points kept; checks |
| `web/src/lib/tracking.test.ts` | `drawPoses` (colour, scale, threshold, lost tracks), `trackAt` |

## Related

- [tracking.md](tracking.md), [keypoint-estimation.md](keypoint-estimation.md), [pipelines.md](pipelines.md),
  [server-and-gui.md](server-and-gui.md)
