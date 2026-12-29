# Keypoint estimation

2D keypoint estimation, top-down. An instance is a box plus a fixed, ordered set of named points (a skeleton).
The model crops each instance at its box and predicts one heatmap per point. Points are mapped back to the
original image exactly, through the crop's inverse transform.

Keypoints use the same model graph, recipe, trainer, scheduler, annotation tool and pipelines as the other tasks.
On top of these they add:
- skeletons that every stage checks;
- per-point visibility and per-point review of predictions;
- a PCK / OKS report with a per-image error viewer;
- a detect → crop → keypoints pipeline.

## Purpose and scope

- **Skeletons.** Define one skeleton per project, starting from a template (human COCO-17, a simple 5-point
  one) or from scratch. A skeleton has names in a fixed order, display edges, left / right flip pairs and
  optional OKS sigmas.
- **Annotation.** In the GUI, label several instances per image. For each instance:
  - draw its box;
  - place and drag its points;
  - mark each point visible, occluded or unlabelled.
- **Exchange.** Import and export COCO keypoints. The point count, order and skeleton are checked on import.
- **Training.** Train a light CPU baseline (ResNet-18 + heatmap head). Horizontal flip swaps the left / right
  points.
- **Evaluation.** Evaluate PCK with an explicit normaliser and thresholds, overall and per keypoint, on
  ground-truth or detected boxes. OKS AP is reported only when the skeleton sets sigmas.
- **Pre-labelling.** Fill the boxes you drew with *pending* points, then accept, reject or correct them point by
  point. A rerun keeps everything you reviewed.
- **Pipeline.** The `detect-keypoints` template takes a detector and a keypoint model with separate weights. It
  writes skeleton overlays and JSON, with every detection kept and its points in original pixels.
- **Videos.** Label or correct keypoints per frame and Track ID, starting from the result of a pose-tracking run
  ([below](#videos)).
- **Status.** One skeleton (one category) per project. **Not implemented:**
  - bottom-up (multi-person, box-free) models;
  - several categories with different skeletons in one project.

  Positions in space from 2-D points: [3-D human pose](pose-3d.md).

## Source

| File | Role |
|---|---|
| [`cvlib/data/keypoints.py`](../../../cvlib/data/keypoints.py) | `Skeleton` and templates, `compare_skeletons`, crop geometry (`crop_region`, `crop_matrix`, `invert_affine`, `warp_crop`), heatmap targets and decoding, `KeypointDataset`, `KptTransform`, PCK / OKS metrics |
| [`cvlib/modules/keypoint.py`](../../../cvlib/modules/keypoint.py) | `KeypointHead`: FPN to stride 4 (optional extra upsampling), one heatmap per keypoint; `DeconvKeypointHead`: the SimpleBaseline head (three deconvolutions on C5) of the official human weights |
| [`cvlib/detectors/keypoint.py`](../../../cvlib/detectors/keypoint.py) | `KeypointCriterion` (MSE weighted per point), `KeypointPostprocess` |
| [`cvlib/engine/keypoint.py`](../../../cvlib/engine/keypoint.py) | `KeypointTrainer`, `evaluate_keypoints`, `keypoint_report` (`keypoints.json`), `match_detections` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `KeypointPredictor`: boxes in, points in original pixels out; skeleton and crop settings from the checkpoint |
| [`cvlib/annotate/keypoints.py`](../../../cvlib/annotate/keypoints.py) | `Keypoints`, `KeypointStore`: instance validation, readiness, COCO keypoints export / import, snapshots, per-point pending review |
| [`cvlib/annotate/posevideo.py`](../../../cvlib/annotate/posevideo.py) | `PoseVideoStore`: keypoints of tracked objects in videos, pose tracks in and out |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel_keypoints` |
| [`cvlib/pipeline/kpt_nodes.py`](../../../cvlib/pipeline/kpt_nodes.py), [`types.py`](../../../cvlib/pipeline/types.py) | Node `keypoint_model`, value `KeypointResult` |
| [`configs/models/resnet18_kpt.yaml`](../../../configs/models/resnet18_kpt.yaml) | Baseline graph |
| [`simplepose_r18.yaml`](../../../configs/models/simplepose_r18.yaml), [`simplepose_r50.yaml`](../../../configs/models/simplepose_r50.yaml), recipes [`simplepose_r18_coco.yaml`](../../../configs/recipes/simplepose_r18_coco.yaml), [`simplepose_r50_coco.yaml`](../../../configs/recipes/simplepose_r50_coco.yaml) | Human keypoints (COCO-17) with official weights |
| [`configs/recipes/resnet18_kpt.yaml`](../../../configs/recipes/resnet18_kpt.yaml), [`resnet18_kpt_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_kpt_synthetic_smoke.yaml) | ImageNet-initialised recipe (256×192) and the CPU smoke recipe (64×64) |
| [`scripts/make_synthetic_kpt.py`](../../../scripts/make_synthetic_kpt.py) | Reproducible dataset (kite5 skeleton): 1–3 instances per image, asymmetric left / right colours, occluders, points outside the image, non-square images |
| [`web/src/pages/KeypointAnnotate.tsx`](../../../web/src/pages/KeypointAnnotate.tsx), [`web/src/lib/keypoints.ts`](../../../web/src/lib/keypoints.ts) | Keypoint editor; per-point editing and review rules |
| [`web/src/components/KeypointVideo.tsx`](../../../web/src/components/KeypointVideo.tsx) | Frame bar and track panel of the video editor |
| [`web/src/components/SkeletonEditor.tsx`](../../../web/src/components/SkeletonEditor.tsx) | Skeleton editor (templates, order, edges, flip pairs, sigmas) |
| [`web/src/components/KeypointReport.tsx`](../../../web/src/components/KeypointReport.tsx), [`KeypointOverlay.tsx`](../../../web/src/components/KeypointOverlay.tsx) | Experiment report and error viewer; skeleton overlay for inference |

## Skeleton and label format

A skeleton is stored in two places: on the project (the single label's `skeleton`) and as the COCO category of
every snapshot and export. The keypoint **order is the label format**: point `#k` is the `k`-th `[x, y, v]` of
every instance.

```json
{"id": 1, "name": "kite", "keypoints": ["top", "left", "right", "bottom", "centre"],
 "skeleton": [[1, 2], [1, 3], [2, 4], [3, 4], [1, 5], [5, 4]],
 "flip_pairs": [[2, 3]], "sigmas": null}
```

- `skeleton` (edges) and `flip_pairs` are 1-based in files, as COCO does. In memory and in the project they are
  0-based.
- `flip_pairs` is cvlib's addition. Without it, the flip pairs are found by name (`left_*` / `right_*`, `l_` /
  `r_`, `*_left` / `*_right`).
- `sigmas` are the OKS constants per keypoint, in skeleton order. They are optional. Without them no OKS AP is
  reported; nothing guesses them. One exception: a category without the key `sigmas` whose names are exactly
  COCO's 17 in COCO's order gets COCO's published values, because COCO's own files do not carry them.

**Coordinates.** All boxes and points are in continuous pixel coordinates of the original image:
- `(0, 0)` is the top-left corner of the top-left pixel, so the centre of pixel `(i, j)` is `(i + 0.5, j + 0.5)`;
- a box `[x, y, w, h]` covers `x ≤ X < x + w`.

Points may lie outside the image (they keep their coordinates).

**Visibility** (COCO `v`):

| v | Meaning | Training and metrics |
|---|---|---|
| 0 | not labelled (no coordinates, stored as `0, 0, 0`) | ignored |
| 1 | labelled, occluded: the position is known or estimated | used like `2` by default; with `keypoints.use_occluded: false` ignored everywhere (loss, PCK, OKS) |
| 2 | labelled, visible | used |

The report also gives `PCK_visible` (visible points only).

**Annotation instances.** In the annotation database an instance is `shape_type: "keypoints"` with the box as
its geometry and these attributes:
- `keypoints`: a flat list `[x, y, v] × K`;
- `kp_state`: one state per point;
- `kp_conf`: the model's confidence per point (`null` for points a person placed).

The point states:

| `kp_state` | Meaning | Counts for training | Pre-labelling rerun |
|---|---|---|---|
| `""` | confirmed (drawn, imported or accepted) | yes | kept |
| `"manual"` | a prediction a person moved or changed | yes | kept |
| `"pending"` | a prediction to review | no | replaced |
| `"rejected"` | a rejected prediction (no coordinates) | no | left empty |

Confidence never changes visibility: a predicted point is `v = 2` with its confidence stored apart.

**Skeleton edits.** Before a project has instances, any edit is allowed. Afterwards these are allowed:
- renaming points in place;
- appending points (stored instances get `v = 0` for them);
- changing edges, flip pairs and sigmas.

Moving or removing a point would scramble the stored labels. The server refuses it and names the change, for
example `'left' would move from #1 to #2`.

**Compatibility.** `compare_skeletons` checks a dataset, recipe, checkpoint or pre-labelling model against
the expected skeleton. These are errors that stop the run:
- a different number of points;
- a missing name (`lacks 'centre'`);
- another order (`another order (left is #1 vs #2)`);
- different flip pairs.

Different edges are only a warning. The same check runs:
- when training starts;
- when a checkpoint is loaded for `eval`, `predict` or pre-labelling;
- in the pipeline check.

## Baseline model

`resnet18_kpt` is a ResNet-18 backbone plus `KeypointHead`. The head:
- runs an FPN over C3–C5;
- outputs a stride-4 map with one channel per keypoint;
- can add extra 2× upsampling (`upsample`).

The loss is the per-point MSE against Gaussian heatmaps, weighted by the point's visibility weight and multiplied
by `loss_weight` (1000).

| Recipe | Input (W×H) | Init | Epochs | Use |
|---|---|---|---|---|
| `resnet18_kpt` | 192×256 | ImageNet (`resnet18_imagenet_tv`) | 140 | real data (human poses) |
| `resnet18_kpt_synthetic_smoke` | 64×64 | scratch | 10 | CPU smoke test on the synthetic kites |

In the Model Editor the graph declares `task: keypoint`. `num_keypoints` is set from the dataset's skeleton,
and a graph whose head is neither a `KeypointHead` nor a `DeconvKeypointHead` is refused for this task.

## Human keypoints with official weights

`simplepose_r18_coco` and `simplepose_r50_coco` are SimpleBaseline networks (Xiao et al., 2018) trained on COCO
keypoints by GluonCV. They work without any training: `--weights simplepose_r18_coco` downloads and converts the file.

| | `simplepose_r18_coco` | `simplepose_r50_coco` |
|---|---|---|
| Published file | `simple_pose_resnet18_v1b-f63d42ac.zip` | `simple_pose_resnet50_v1b-e2c7b1ad.zip` |
| Converted tensors (none missing, none left over) | 117 | 282 |
| OKS AP / images, boxes from the ground truth, no flip test | 0.637 / 300 | 0.680 / 180 |

The AP values come from random subsets of COCO val2017 images with people (seed 0; images that were not used to
measure the shift below). They check the conversion; they are not benchmark numbers. AP50 is about 0.90 for both.

- **Publisher and licence.** GluonCV model zoo (Apache-2.0). URL and SHA-256 are in
  [`cvlib/weights/download.py`](../../../cvlib/weights/download.py).
- **Input.** 192×256 (W×H) RGB crop of the person box enlarged by 1.25, scaled to [0, 1], ImageNet mean and
  standard deviation.
- **Output.** 17 heatmaps at stride 4 → points in original pixels. The score is the heatmap's peak.
- **Skeleton.** COCO-17 in COCO's order, named in the recipe: nose, eyes, ears, shoulders, elbows, wrists, hips,
  knees, ankles, always left before right. *Left* is the person's own left, which is on the right of the image when
  the person faces the camera. On COCO (ResNet-18), 5211 left / right pairs came out on the correct side and 288
  swapped.
- **Shift.** GluonCV places a heatmap cell on another point of its grid than cvlib. With cvlib's rule the decoded
  points sat 2.75 input pixels too far right and down (median error), the same for both models and both axes.
  `postprocess.shift: -2.75` (input pixels) moves them back. It raised AP on images not used for measuring it from
  0.552 to 0.637 (ResNet-18) and from 0.589 to 0.680 (ResNet-50). Training targets are moved the other way, so
  fine-tuning keeps the convention, and the checkpoint stores the value in `keypoint_config`.

```bash
cvlib predict configs/recipes/simplepose_r18_coco.yaml photo.jpg --weights simplepose_r18_coco \
    --det-recipe configs/recipes/yolox_s_coco.yaml --det-weights yolox_s --kpt-conf 0.2
cvlib eval configs/recipes/simplepose_r18_coco.yaml --weights simplepose_r18_coco   # needs COCO val2017
```

The published AP is 68.4 (ResNet-18) and 72.2 (ResNet-50). It is measured with detected boxes and a flip test:
`--protocol coco`, see [Evaluation and benchmarks](evaluation-and-benchmarks.md#keypoint-protocol-of-the-papers).

In a pipeline, choose the recipe and the weights in the *Keypoint model* node. YOLOX finds 80 classes, so set the
detector's `classes` to `[0]` (person); the check warns about it.

## Crops, augmentation and decoding

- **Crop.** The instance box is enlarged by `keypoints.padding` (1.25) around its centre and widened or heightened
  to the input's aspect ratio (never squashed). One affine matrix `M` maps image → input. It includes the
  training rotation, scale, shift and horizontal flip (`x → W − x`). Parts outside the image (boxes at or past
  the border, padding) are filled with the mean colour.
- **Flip.** A horizontal flip also swaps the coordinates and targets of every flip pair, so `left_*` stays on
  the image's left after flipping.
- **Targets.** Heatmap cell `u` has its centre at `(u + 0.5) · stride` in input pixels. Each labelled point gets a
  Gaussian of `keypoints.sigma` cells. Points that fall outside the crop get weight 0.
- **Decoding.** The decoder takes the argmax, moves a quarter cell towards the higher neighbour, adds
  `postprocess.shift` (input pixels, default 0) and maps the point through `M⁻¹` to the original image. The confidence is the peak value clipped to [0, 1].
- **Settings travel with the model.** The checkpoint holds `skeleton` and `keypoint_config` (input size,
  padding, sigma, `use_occluded`, heatmap stride, `shift`). Predictors, pre-labelling and pipelines use those, never a
  guess.

Augmentation keys (`augment.pipeline: keypoint`):

| Key | Meaning |
|---|---|
| `scale` | `[min, max]` random scale of the crop region |
| `rot` | maximum rotation in degrees |
| `rot_prob` | probability of rotating |
| `shift` | maximum shift of the centre, as a fraction of the region size |
| `hflip` | probability of a horizontal flip (with left / right swap) |
| `hsv` | colour jitter (`true` / `false`) |

## Training, metrics and best.pt

`cvlib train <recipe>` (or Train on it in the GUI) uses `KeypointTrainer`. It has the same loop as the
classifier (AMP, EMA, accumulation, resume, DDP), with crop targets in place of labels.

**Metrics** (in `keypoints.json` and `metrics.jsonl`):

| Metric | Definition |
|---|---|
| `PCK` / `PCK@t` | share of counted points whose error ≤ `t × max(w, h)` of the **ground-truth** box; `t = eval.pck_thr` (default 0.1), also 0.05 and 0.2 |
| `PCK_visible` | PCK over `v = 2` points only |
| `mean_error_px`, `NME` | mean pixel error; mean error divided by the normaliser |
| `OKS_AP`, `OKS_AP50`, `OKS_AP75` | COCO OKS AP (pycocotools) with the skeleton's sigmas and the ground-truth box area; **only when sigmas are set** |
| `val_loss` | validation heatmap loss |

- **Counted points.** Points with `v = 2`, plus `v = 1` when `use_occluded` is true. `v = 0` points are never
  counted.
- **Per-keypoint values.** The report gives PCK and mean error per keypoint, with the number of points counted.
- **Misses.** When boxes come from a detector, a ground truth with no matched detection counts all its points
  as wrong.
- **`best.pt`.** The epoch with the highest PCK at `eval.pck_thr`; ties go to the lower `val_loss`.
- **Box source.** `box_source` in the report is `"gt"` (the keypoint model alone) or `"detections"`. For the
  latter, `cvlib eval --det-boxes results.json --iou 0.5` matches each ground truth to the highest-scoring unused
  detection with IoU ≥ 0.5, and records the file, IoU and match count under `detections`.
- **OKS provenance.** The report's `oks` block stores the sigmas *with* their keypoint order.
- **Hand-checked tests.** The metric tests check hand-computed answers: PCK with occluded points counted and
  ignored, misses, an exact OKS value and OKS AP on hand-made cases.

The experiment page shows:
- the metric tiles;
- the rule in words (threshold, normaliser, counted points, box source, how misses count, the best.pt rule, OKS
  or why not);
- PCK and error per keypoint;
- the validation images, worst first.

Opening an image draws the ground truth (hollow, dashed when occluded) and the prediction (filled), with a line
from each ground-truth point to its prediction: red beyond the tolerance, white within it. A table gives each
point's error, confidence and whether it was counted.

## Annotation

**Create a project.** Choose *Keypoint estimation* in New project, name the category (one per project) and
build the skeleton in the skeleton editor:
- start from a template;
- list names one per line, in order;
- add edges and flip pairs by name or number (*Find by name* fills the left / right pairs);
- add optional sigmas.

From the CLI: `cvlib annotate new kites --task keypoint --labels kite --skeleton kite5` (or a skeleton JSON file).

**The editor.**
- *Box* mode (B): drag to draw an instance box; drag the box or its corners to fix it.
- *Points* mode (P): each click places the highlighted point and moves on to the next free one.
  - Points can be dragged.
  - The side panel lists every point with its visibility (*vis* / *occ* / —), its state and its confidence.
  - Keys: V toggles visible / occluded, Delete removes a point, ↑/↓ change the active point, Tab moves to the
    next instance.
- Pending points are drawn dashed with their confidence.
  - ✓ or A accepts a point; ✗ or X rejects it.
  - Moving or toggling a pending point makes it `manual`.
  - Accept all / Reject all act on the whole image.
- Edits autosave. The image is marked *in progress* on its first instance and *done* with Enter.

**Readiness** (dataset page, also shown before scheduling). It lists:
- how many instances go into a snapshot;
- every instance left out, by reason, with an example to open: without a box, box only (no confirmed point),
  only pending points, wrong point count, a removed category;
- images not marked done, and videos (their labelled frames are used);
- pending points still waiting;
- points per keypoint (visible / occluded / unlabelled), with keypoints never labelled named.

**Snapshots and import / export.**
- A snapshot writes COCO keypoints (`train.json`, `val.json`) with the skeleton category. Only confirmed points
  go in (`manual` included).
- Export (COCO) writes `<category>_keypoints.json` (COCO's naming, e.g. `person_keypoints.json`).
- Import (COCO keypoints) refuses a file whose category does not match the project's skeleton, with the exact
  difference. Imported points are confirmed, and the images are marked done.
- YOLO, VOC and MOT formats are refused for keypoint projects.
- A dataset with videos exports a zip: the COCO file and its frames, named `<video name>/<frame>.jpg`; the annotations
  carry `track_id`. The import finds the frames again. In a snapshot all frames of one video are on the same side.

**Pre-labelling.** Pre-label → a trained keypoint job.
- The model's skeleton must match the project's.
- For each instance box already drawn, the model predicts points. These become `pending` (`v = 2`, confidence in
  `kp_conf`).
- Points under the confidence threshold stay unlabelled.
- Only points that are free (unlabelled and not rejected) or still pending are written. Confirmed, manual and
  rejected points are kept, so a rerun never undoes a review.
- Modes: `unlabeled` (unfinished images without a confirmed point) and `all` (also those with some). Error analysis is not available.
- In a video, every frame that has an instance box is filled.

### Videos

A video holds one instance per object and frame, with a Track ID. Nothing is interpolated: a frame without an instance is
not labelled.

1. On the page of a pose-tracking run choose *Send to annotation* → *With keypoints*, and a keypoint project with the same
   skeleton (or a new one). Every frame's points become predictions to review. CLI:
   `cvlib annotate import <dataset> poses.jsonl --format pose [--conf 0.2]`; API: `POST /api/annotate/datasets/{id}/poses`
   with `{"job_id": 7, "node": null, "sequences": null, "conf": 0.2}`.
2. The editor works as on an image, frame by frame (`/annotate/<item>?frame=120`). The bar under the video marks the
   labelled frames. `,` `.` step one frame and keep the selected track and point, `N` jumps to the next frame to review,
   `C` copies the tracks a frame lacks from the last labelled frame (as predictions to check).
3. *Tracks* changes a Track ID on this frame, from here on, or in the whole video. A track that has the new number there
   gets the old one, so one step repairs an ID switch, and joins two tracks that never share a frame.
4. Sending the tracks again, for example after a run with another model, matches new and present instances on each frame
   by box IoU (0.5 or more). Confirmed, corrected and rejected points, boxes you changed, Track IDs and deletions stay;
   predictions nobody touched follow the new run. A video marked done is left alone.
5. Export as *Pose tracks* (`cvlib annotate export <dataset> out.zip --format pose [--all] [--pending]`): a zip with
   `poses.jsonl` and `poses.meta.json` in the format of a pose-tracking run
   ([fields](video-pose-tracking.md#output-posesjsonl)). Confirmed points have score 1, pending ones (with `--pending`) the
   model's score, unlabelled ones 0. `cvlib pipeline template recognize-actions --poses poses.jsonl …` reads it.

## Inference and pipelines

- **CLI.** `cvlib predict <recipe> --weights best.pt image.jpg` estimates points:
  - in `--boxes` (a COCO file, a results list or `{file: [[x, y, w, h], ...]}`);
  - or in boxes found by a detector (`--det-recipe`, `--det-weights`).

  `--kpt-conf` hides low-confidence points in the drawing. Videos are refused: use a `track-keypoints` pipeline.
- **GUI Inference page.** It takes optional instance boxes as JSON. Without boxes the whole image is one
  instance, and the result says so. It shows the skeleton overlay and every point in original pixels with its
  confidence.
- **Pipeline template `detect-keypoints`:**

  ```text
  images → detector → crop → keypoints → visualization → image output
                                       └→ JSON output (keypoints.jsonl)
  ```

  The detector and the keypoint model each take their own recipe and weights, or a training job.

  `keypoint_model` estimates points in each detection's **unclipped** box, so boxes partly outside the image map
  back correctly. The JSON writes one record per frame with `width`, `height`, `skeleton` (names),
  `skeleton_edges` and `keypoints`: **every** detection, in detector order, with:
  - `index`, `det_box` (`[x1, y1, x2, y2]`), `det_label`, `det_name`, `det_score`;
  - `box` (`[x, y, w, h]` used for the crop);
  - `keypoints` (`[{name, x, y, score}]`, original pixels);
  - `score` (mean point confidence);
  - or `skip_reason` for a detection without a valid crop.

  A frame with no detection writes an empty list. The run's provenance records both models, the skeleton and
  the crop settings. The Pipeline results page lists the detections per image with their points, and links
  each row to its box on the overlay.

  From the CLI:

  ```bash
  cvlib pipeline template detect-keypoints --images DIR --recipe DET.yaml --weights det.pt \
      --keypoint-recipe KPT.yaml --keypoint-weights kpt.pt -o kites.yaml
  ```

## Usage

```bash
python scripts/make_synthetic_kpt.py $CVLIB_HOME/datasets/synthetic_kpt
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml --set schedule.epochs=15
cvlib eval configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt
cvlib eval configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt --det-boxes dets.json
cvlib predict configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt img.png --boxes boxes.json
```

On the synthetic set (120 training images), 15 CPU epochs take about 30 s and reach PCK@0.1 ≈ 0.92.

## Tests

| File | Covers |
|---|---|
| `tests/test_keypoint.py` | skeleton validation and differences; crop / inverse round trip (non-square, outside the image, padded); flip with left / right swap; heatmap encode / decode; visibility rules; hand-computed PCK, OKS and OKS AP; detection matching; training, eval and predict on the synthetic set |
| `tests/test_simplepose.py` | official human weights: MXNet reader (damaged files refused), converted network equal to a reference network, shift undone between targets and decoding, plain COCO categories, the pipeline check |
| `tests/test_keypoint_annotate.py` | keypoint projects, skeleton edits, COCO keypoints import / export, readiness, snapshots, pre-labelling reruns keeping reviewed points |
| `tests/test_pipeline_keypoint.py` | `keypoint_model` node: several boxes, skipped and outside boxes, frames without detections, JSON records |
| `tests/test_keypoint_api.py` | server end to end: project, labels, snapshot, training job, report, sample image |
| `web/src/lib/keypoints.test.ts`, `web/src/components/KeypointReport.test.tsx` | editing and review rules, skeleton checks; report, viewer, pipeline JSON |

## Related

- [video-pose-tracking.md](video-pose-tracking.md) (keypoints per track in video), [annotation.md](annotation.md),
  [pipelines.md](pipelines.md), [model-graph.md](model-graph.md),
  [server-and-gui.md](server-and-gui.md)
- [../design/decisions.md](../design/decisions.md): why top-down, the coordinate convention, and PCK's normaliser
