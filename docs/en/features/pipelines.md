# Inference pipelines

Typed node graphs saved as YAML (input → model → tracker → visualization → outputs). They are validated
before they run, process one frame at a time, and write a run record with timings and provenance.

## Purpose and scope

- Pipelines are how video inference and [tracking](tracking.md) run, from the CLI (`cvlib pipeline`,
  `cvlib track`), from the [scheduler](scheduler.md) (`pipeline` jobs) and from the GUI pipeline editor.
- A detection cache keeps per-frame detections so trackers can be compared and tuned without running the
  model again.
- Status: exactly one input node per pipeline; nodes run in topological order on one device, one frame at a
  time. **Not implemented**: batching across frames. To compare several detectors and trackers on one video,
  use `cvlib track compare`.

## Source

| File | Role |
|---|---|
| [`cvlib/pipeline/spec.py`](../../../cvlib/pipeline/spec.py) | `PipelineSpec` (YAML), `validate`, `Issue`, `topo_order`, `check_pipeline_file` |
| [`cvlib/pipeline/types.py`](../../../cvlib/pipeline/types.py) | Port types and values: `Frame`, `DetectionResult`, `TrackResult`, `compatible` |
| [`cvlib/pipeline/nodes.py`](../../../cvlib/pipeline/nodes.py) | `Node` base class, `RecipeNode` (nodes that run a trained model: recipe, weights, provenance) and the built-in nodes; one node per registered tracker |
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop`, `classification_model`, `image_output` |
| [`cvlib/pipeline/seg_nodes.py`](../../../cvlib/pipeline/seg_nodes.py) | `segmentation_model`, `mask_output` |
| [`cvlib/pipeline/runner.py`](../../../cvlib/pipeline/runner.py) | `run_pipeline`: streams frames, writes outputs and `result.json` |
| [`cvlib/pipeline/results.py`](../../../cvlib/pipeline/results.py) | `PipelineRun`: what a finished run left (sequences, tracks, keypoints, actions, errors) |
| [`cvlib/pipeline/cache.py`](../../../cvlib/pipeline/cache.py) | `DetectionCache` under `$CVLIB_HOME/cache/detections` |
| [`cvlib/pipeline/templates.py`](../../../cvlib/pipeline/templates.py) | `TEMPLATES`, `template(name, **fill)` |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | REST routes, tracking result views |
| [`web/src/pages/PipelineEditor.tsx`](../../../web/src/pages/PipelineEditor.tsx), [`Tracking.tsx`](../../../web/src/pages/Tracking.tsx), [`web/src/lib/pipeline.ts`](../../../web/src/lib/pipeline.ts) | Editor and result viewer |

## File format

```yaml
version: 1
name: track-video
nodes:
  video:    {type: video_input, params: {path: input.mp4}}
  detector: {type: detection_model, params: {recipe: yolox_s_coco, weights: yolox_s},
             inputs: {image: video.frame}}
  tracker:  {type: bytetrack, inputs: {detections: detector.detections}}
  mot:      {type: mot_output, inputs: {tracks: tracker.tracks}}
```

Inputs reference `<node>.<port>`. `position` (editor layout) is optional. `--set` overrides use paths such as
`nodes.tracker.params.track_thresh=0.6`.

## Nodes

| Type | Category | Inputs → outputs |
|---|---|---|
| `video_input`, `image_input` | input | → `frame` (VideoFrame) / `image` (Image) |
| `detection_model`, `instance_seg_model` | model | `image` → `detections` (Detections / InstanceMasks) |
| `classification_model` | model | `image` or `crops` (one of them) → `classifications` |
| `segmentation_model` | model | `image` → `mask` (class ids at the original size) |
| `keypoint_model` | model | `image`, `crops` → `keypoints` (per detection or per track, original pixels) |
| `mask_output` | output | `mask`, `image`? → `masks/*.png`, `overlay/*.jpg`, `classes.json` |
| `crop` | transform | `image`, `detections` or `tracks` → `crops` (each linked to its detection, or to its track when fed by a tracker: only tracks matched on the frame) |
| `sort`, `bytetrack` | tracker | `detections` → `tracks` |
| `bytetrack_pose` | tracker | `keypoints` (of detections) → `tracks`, `keypoints` (of the tracks) |
| `keypoint_smoothing` | transform | `keypoints` (of tracks) → `keypoints`, with the original points kept |
| `visualization` | visualization | `image`, `detections`?, `tracks`?, `classifications`?, `keypoints`? → `rendered` |
| `video_output` | output | `frames` → `tracked.mp4` |
| `json_output` | output | `detections`?, `tracks`?, `classifications`?, `keypoints`? → JSON lines |
| `image_output` | output | `frames` → one image per input image (still-image pipelines) |
| `mot_output` | output | `tracks` → MOTChallenge `.txt` per sequence |
| `pose_input` | input | → `poses` (one item per track of a finished pose run) |
| `action_model` | model | `poses` → `actions` (windows and time segments of the track) |
| `clip_action_model` | model | `poses` → `actions`, from the video's pixels around each track ([video classification](video-classification.md)) |
| `interaction_model` | model | `poses` → `actions` of pairs of tracks ([two-person interaction](interaction.md)) |
| `action_output` | output | `actions` → `actions.jsonl`, `.csv`, `.meta.json` |

`?` marks optional inputs. `cvlib pipeline nodes` prints every type with its ports and parameters. A model node
takes `recipe` and `weights`, or `job` (a finished training job's recipe and `best.pt`). Crop and
classification nodes, the `classify-images` and `detect-classify` templates and the box ↔ class JSON are
described in [Image classification](classification.md); the segmentation nodes and the `segment-images`
template in [Semantic segmentation](semantic-segmentation.md); the keypoint node and the `detect-keypoints`
template in [Keypoint estimation](keypoint-estimation.md); keypoints per track and the `track-keypoints` templates in
[Video pose tracking](video-pose-tracking.md); the `recognize-actions` template and its three nodes in
[Skeleton action recognition](action-recognition.md).

A node class sets `unit`: `frame` (default) or `track`. A `pose_input` streams tracks, so the run counts and reports
tracks (`tracks` in `result.json`) and no video is decoded; `frames` stays the number of video frames.

A node may define `finish(result, outputs)`: the runner calls it after the last frame, before it writes
`result.json`, so an output can write a sidecar file with the run's provenance (`json_output` writes
`<file>.meta.json` this way when it holds keypoints).

## Validation

`validate(spec, deep=True)` returns every problem as an `Issue(level, message, node, field)`: unknown types,
bad node ids, missing or incompatible inputs, cycles, invalid parameters, and (when `deep`) missing files,
unreadable checkpoints and model task mismatches. Errors block a run; warnings are reported. The GUI shows them
on the nodes; `cvlib pipeline validate --shallow` skips file and model checks.

## Running and outputs

```mermaid
flowchart LR
  V[validate] --> S["for each sequence: frames in topo order"] --> P[".partial/"] -->|success| O["outputs/"] --> R[result.json]
  S -. "cache hit" .-> C[(detection cache)]
```

- Outputs are written to `<out>/.partial` and renamed to `<out>/outputs` only when the run succeeds; a rerun
  first removes leftovers of an earlier attempt.
- `result.json` holds the pipeline and its SHA-256, the sequences, timings per node and per group (`input`,
  `detector`, `tracker`, `visualization`, `output`, with `frames_run` and `frames_cached` for the detector),
  warnings and provenance (environment, weights identity, model signature, tracker parameters).
- Videos only. Cache key: video content hash, weights identity, `model_signature`, confidence floor, classes,
  mask output, frame selection (`start`, `end`, `stride`) and the cvlib version. `--no-cache` (or the model node's
  `use_cache: false`) disables it. Known limitation: the key does not include the device.

## Usage

Verified on CPU with a 60-frame synthetic video (`cvlib track synth`) and the official `yolox_s` weights:

```bash
cvlib pipeline template                       # lists every template (track-video, track-keypoints, …)
cvlib pipeline template track-video -o track.yaml --video synth-000.mp4 --recipe yolox_s_coco --weights yolox_s
# without --recipe, --weights and --job a template's detector is YOLOX-S with its published weights; a keypoint model
# is SimplePose-R18 likewise, and then only people are detected
cvlib pipeline validate track.yaml
cvlib pipeline run track.yaml --out runs/track
# outputs/: tracked.mp4, tracks.jsonl, mot/synth-000.txt, tracks/<node>/…; result.json; preview.jpg
```

API: `GET /api/pipeline/nodes`, `GET /api/pipeline/templates`, `POST /api/pipeline/validate`,
`GET|PUT|DELETE /api/pipelines/{name}` (saved under `$CVLIB_HOME/pipelines`), `POST /api/pipeline/run`,
and `GET /api/jobs/{id}/tracking…` (tracks, ground truth, errors, frames, poses) plus
`POST /api/jobs/{id}/tracking/to-annotation`.

## Tests

[`tests/test_pipeline.py`](../../../tests/test_pipeline.py), [`tests/test_pipeline_robustness.py`](../../../tests/test_pipeline_robustness.py),
[`tests/test_server_pipeline.py`](../../../tests/test_server_pipeline.py), [`tests/test_pipeline_classify.py`](../../../tests/test_pipeline_classify.py), [`tests/test_pipeline_semseg.py`](../../../tests/test_pipeline_semseg.py); web: `web/src/lib/pipeline.test.ts`,
`tracking.test.ts`.

## Extending

A new node: subclass `Node`, set `type`, `category`, `timing`, `inputs`, `outputs` and a `Params` schema,
implement `process` (and `check`, `start_sequence`, `end_sequence`, `close`, `provenance` as needed), then
decorate it with `@register`. New port types go in `types.py` with a `compatible` rule. The editor builds its
palette and forms from `GET /api/pipeline/nodes`.

## Related

[Tracking](tracking.md) · [Inference](inference-export-weights.md) · [Scheduler](scheduler.md) ·
[Server and GUI](server-and-gui.md)
