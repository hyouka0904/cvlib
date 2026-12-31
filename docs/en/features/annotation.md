# Annotation

The annotation tool: projects, datasets of images and videos, box and polygon labels, video tracks with
keyframes, import and export, model pre-labelling, error analysis and snapshots for training.

## Purpose and scope

- Label your own data without leaving cvlib, and train on it directly: a snapshot freezes the finished items
  into COCO files that a recipe can use.
- The same store serves the GUI (`/api/annotate/...`) and the CLI (`cvlib annotate`, `cvlib prelabel`).
- Media files stay where they are; the database stores paths. Uploads, thumbnails, extracted frames and
  snapshots go under `$CVLIB_HOME/annotate`; those of another database file (`--db lab.db`) under `lab.db.files` beside it, as the
  item numbers of two databases are the same. A database that was used before this rule keeps the shared folder.
- Projects have a task: `detect` (boxes and polygons, the default) or `classify` (one class per image; the
  classes are the project's image tags). Classification projects are described in
  [Image classification](classification.md). A third task, `semantic_seg`, stores one class-id mask per image
  (plus a pending mask of model predictions) and has its own mask editor; see
  [Semantic segmentation](semantic-segmentation.md). A fourth task, `keypoint`, has one skeleton per project
  and stores each instance as a box with its points (`shape_type: "keypoints"`, per-point visibility, review
  state and confidence), edited in the keypoint editor; see [Keypoint estimation](keypoint-estimation.md).
  A fifth task, `action`, has no media items: it stores time segments of the tracks of finished pose jobs, labelled on
  the tracking page; see [Skeleton action recognition](action-recognition.md).
- Five more tasks belong to [task kits](task-kits.md); see [the table below](#rotated-boxes-texts-anomalies-segments-and-video-objects):
  `rotated`, `ocr`, `anomaly`, `panoptic` and `vos`.
- `video` is `classify` for whole videos: the items are videos, each with one class or with labelled segments; see
  [Video classification](video-classification.md#your-own-videos).
- Not implemented: an editor tool for `polyline` shapes, which the database accepts.

## Source

| File | Role |
|---|---|
| [`cvlib/annotate/db.py`](../../../cvlib/annotate/db.py) | Tables `ann_projects`, `ann_datasets`, `ann_items`, `ann_annotations`, `ann_snapshots` (same database as the scheduler) |
| [`cvlib/annotate/store.py`](../../../cvlib/annotate/store.py) | `AnnotationStore`: every operation the GUI and CLI share; `LABEL_TASKS`: the class of each task |
| [`cvlib/annotate/formats.py`](../../../cvlib/annotate/formats.py) | `import_annotations`, `export`; COCO, YOLO, VOC, MOT, class masks, DOTA, ICDAR, MVTec AD, DAVIS |
| [`cvlib/annotate/shapes.py`](../../../cvlib/annotate/shapes.py) | Corners of rotated boxes; a mask as box, polygon or rotated box |
| [`cvlib/annotate/label_task.py`](../../../cvlib/annotate/label_task.py) | `LabelTask`: what a project of one task means; it is the project of boxes and polygons, and `Rotated` the one of rotated boxes |
| [`classes.py`](../../../cvlib/annotate/classes.py), [`semseg.py`](../../../cvlib/annotate/semseg.py), [`keypoints.py`](../../../cvlib/annotate/keypoints.py), [`actions.py`](../../../cvlib/annotate/actions.py), [`texts.py`](../../../cvlib/annotate/texts.py), [`anomaly.py`](../../../cvlib/annotate/anomaly.py), [`panoptic.py`](../../../cvlib/annotate/panoptic.py), [`videomask.py`](../../../cvlib/annotate/videomask.py) | The other tasks: each file has the class of its task with readiness, snapshot, training settings and formats, and where labels are pixels also their storage |
| [`cvlib/annotate/queue.py`](../../../cvlib/annotate/queue.py) | `queue_training`, `queue_prelabel`: the checks before a job of a dataset is queued, for the GUI and the CLI |
| [`cvlib/projects.py`](../../../cvlib/projects.py) | Formats, fitting models and first recipes of each task |
| [`cvlib/annotate/prelabel_kits.py`](../../../cvlib/annotate/prelabel_kits.py) | Pre-labelling of these projects |
| [`cvlib/annotate/folders.py`](../../../cvlib/annotate/folders.py) | One folder per class, in and out |
| [`cvlib/annotate/snapshot.py`](../../../cvlib/annotate/snapshot.py) | `SplitPlan`, `divide`, `write_snapshot`: who lands in training, validation and test, and the files of a snapshot, shared by every task |
| [`cvlib/annotate/holdout.py`](../../../cvlib/annotate/holdout.py) | Scoring a finished training on the test part of its snapshot |
| [`cvlib/annotate/people.py`](../../../cvlib/annotate/people.py), [`agreement.py`](../../../cvlib/annotate/agreement.py) | Who labels what, second opinions, and how well two people agree |
| [`cvlib/annotate/settle.py`](../../../cvlib/annotate/settle.py), [`versions.py`](../../../cvlib/annotate/versions.py) | One version out of two people's labels; saves over labels that changed meanwhile |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel` (modes `unlabeled`, `all`, `analyze`), `class_mapping`, `match` |
| [`cvlib/annotate/rounds.py`](../../../cvlib/annotate/rounds.py) | `Round`: a model goes through a data set and leaves alone what people change meanwhile |
| [`cvlib/annotate/video.py`](../../../cvlib/annotate/video.py) | Keyframe track model, `FrameReader`, `link_tracks` |
| [`cvlib/server/annotate_api.py`](../../../cvlib/server/annotate_api.py) | REST routes |
| [`web/src/pages/Annotate.tsx`](../../../web/src/pages/Annotate.tsx), [`web/src/lib/video.ts`](../../../web/src/lib/video.ts), [`web/src/lib/annotate.ts`](../../../web/src/lib/annotate.ts) | Editor and track operations |
| [`web/src/components/MaskStage.tsx`](../../../web/src/components/MaskStage.tsx), [`MaskAnnotate.tsx`](../../../web/src/pages/MaskAnnotate.tsx), [`VideoMaskAnnotate.tsx`](../../../web/src/pages/VideoMaskAnnotate.tsx) | Region selection shared by the pixel editors; classes and segments of images; objects of videos |

## Data model

```mermaid
erDiagram
  PROJECT ||--o{ DATASET : has
  PROJECT ||--o{ LABEL : "labels (JSON)"
  DATASET ||--o{ ITEM : has
  DATASET ||--o{ SNAPSHOT : freezes
  ITEM ||--o{ ANNOTATION : has
```

- Item status: `unlabeled` → `in_progress` → `done` → `reviewed`. `done` with no shapes is a negative sample.
  Only `done` and `reviewed` items are exported and frozen by default.
- Annotation status: `pending` (a model prediction waiting for review) or `accepted`. Only accepted
  annotations count as labels. Source: `manual`, `model`, `sam`, `interpolated` or `import`.
- An image with more than 300 shapes shows the names of those with room for one (24 px on the screen) and of the selected one; zoom in for
  the others ([D54](../design/decisions.md#d54-the-annotation-canvas-stays-svg-in-react)).

## Smart tool

`S` in the box editor (projects with boxes, rotated boxes, texts and anomalies), on images and video frames. A click on an
object, or a box dragged around it, asks Segment Anything and makes a normal, editable shape with the source `sam`: a box,
polygon or rotated box, depending on the project. Shift+click adds a part, right-click or Alt+click leaves one out; both
replace the outline of the same shape, one undo step each. The weights (ViT-B, 375 MB) are fetched at the first click, or
given with `cvlib serve --sam-weights`. The pixel editors use the same model as a [selection](semantic-segmentation.md).

## Rotated boxes, texts, anomalies, segments and video objects

| Task | What is labelled | Tools | A snapshot holds | Formats |
|---|---|---|---|---|
| `rotated` | Boxes `[cx, cy, w, h, degrees clockwise]` | rotated box, smart | COCO files with `obb` | COCO, DOTA, YOLO-OBB |
| `ocr` | A box or four-point polygon around a line or word, and its `text` | rotated box, polygon, box, smart | the cut-out texts with `train.txt`, `val.txt` | ICDAR, COCO |
| `anomaly` | Normal, or defective with or without outlined areas | normal (`N`), polygon, box, smart | the MVTec AD folders | MVTec AD, COCO |
| `panoptic` | A segment per object (thing) and per area class (stuff) | polygon, brush, smart | COCO panoptic files | COCO panoptic |
| `vos` | Numbered objects on frames of a video | polygon, brush, smart, propagation | the DAVIS folders | DAVIS |

- **Rotated boxes**: drag an upright box, then turn it with the round handle (Shift: steps of 15 degrees) or `[` `]` (1)
  and `{` `}` (15). Dragging a side or corner keeps the opposite one in place.
- **Texts**: the text field is focused after drawing; Enter goes on with the next box that has no text. The thick side of a
  box is the top of its text. Boxes without a text are left out of a snapshot. A model reads boxes that have no text;
  refusing its text keeps the box.
- **Anomalies**: the project's labels are kinds of defects. "Normal" and defects exclude each other: marking one removes
  the other. A snapshot needs two normal images and a defective one. Defects without an area count for the image score only.
- **Panoptic**: a pixel holds the number of one segment (at most 254 per image). With a thing class every polygon or smart
  selection is a new object; brush strokes go on with the same one until `N`. To add to an object, choose it in the
  list or right-click it. A stuff class has one segment per image.
- **Video objects**: what is drawn on a frame is *confirmed*. *Propagate* carries the masks of a confirmed frame forward,
  backward or both ways as a job, with the published STCN weights or a model trained here. Its frames are *propagated*
  until they are confirmed one by one (Enter goes to the next one), all together, or discarded. After a correction,
  propagate again from that frame: propagated frames are redone and confirmed ones never overwritten. Only confirmed
  frames are exported and trained on; a video needs three.

The dataset page counts what a snapshot will use and lists what is left out and why (`stats()["readiness"]`).

## Video tracks

A video stores only keyframes: annotations with a `track_id` and the `frame` they were set on.

- Between two keyframes the box moves linearly; after the last keyframe it stays until the end.
- A keyframe with `attributes["_outside"] = true` ends the track at that frame; a later keyframe brings it
  back.
- Annotations without a `track_id` exist on their own frame only.
- The same rules are implemented in Python (`video.py`: `tracks`, `shapes_at`, `annotated_frames`) and in
  TypeScript (`web/src/lib/video.ts`), which adds the editing operations: split, merge, swap, re-label,
  delete a range, review a pending track.

## Import and export

| Format | Import | Export |
|---|---|---|
| COCO JSON | boxes; outlines made of polygons with `--polygons` (on in the GUI), an object in several parts as one polygon | one JSON (a zip with frames for videos) |
| YOLO txt | class names from `classes.txt` or `data.yaml`; boxes; segmentation lines (`class x1 y1 x2 y2 ...`) as polygons | boxes |
| Pascal VOC XML | yes | yes |
| MOTChallenge | into video tracks (API and GUI; the CLI imports COCO / YOLO / VOC / masks) | `mot.zip`: `<video>/gt/gt.txt` and `seqinfo.ini` per video |

Classification projects exchange one folder per class (`folders`) or COCO-style classification files (see
[Image classification](classification.md)); video classification projects too, but they export only the file. Semantic
segmentation projects use the `masks` format
(`classes.json` + `masks/<image name>.png` at the original size) and import the outlines of COCO files (see
[Semantic segmentation](semantic-segmentation.md)). Keypoint projects use only COCO keypoints, checked against
the project's skeleton (see [Keypoint estimation](keypoint-estimation.md)). The formats of the task-kit projects are in
[their table](#rotated-boxes-texts-anomalies-segments-and-video-objects). Imports match files to existing items by file name (an uploaded image keeps its name; only a second one of the same
name gets a prefix); `mode` replaces
or appends. A malformed file raises
`ValueError` (HTTP 422).

An archive may hold the pictures too, as downloads of dataset sites do (Roboflow, MVTec AD): those the dataset does not have are
copied into it and counted as `added`. This holds for every format of a project of still images except `masks` and MOT; a
dataset with videos gets none. MVTec AD pictures are compared by content, as every folder starts with `000.png`, others by name.

## Pre-labelling and error analysis

`prelabel(store, dataset_id, recipe, weights, conf=0.3, mode="unlabeled", iou_thr=0.5, video_step=5, stretch=0)`:

- `unlabeled` / `all`: predictions on unfinished items become pending annotations. Instance segmentation
  models give polygons on images; videos always get boxes, sampled every `video_step` frames and linked into
  pending tracks with `link_tracks`, which uses [ByteTrack](tracking.md): boxes from `conf` on start a track, weaker ones
  (from 0.1) continue it, an object missed for up to a second stays one track, and a box seen on a single sample is dropped.
  A larger `video_step` is faster but loses objects that are only seen briefly ([D45](../design/decisions.md)).
- `analyze`: runs on finished items and marks false positives (pending boxes flagged `fp`) and missed objects
  (accepted boxes flagged `fn`); for videos it compares on sampled frames and every keyframe.
- In the GUI, a published model is preselected until a model was trained on this dataset, and its official weights follow the
  chosen recipe, as in *Train on it*. `POST …/prelabel` of a detector without weights is refused, and so are weights of which no tensor fits the
  model; earlier predictions then stay as they were.
- Finishing an image (*Done, next*, Enter) that still has pending predictions asks whether to accept or to remove them:
  a snapshot leaves pending predictions out, so the image would teach a model that nothing is there. `pending_done` of
  `GET …/datasets/{id}` counts finished items in that state (without the `fp` boxes of an analysis), and *Train on it*
  warns about them.
- The GUI starts with *Model I trained* where only such a model knows the classes: image and video classification, semantic segmentation,
  rotated boxes, panoptic segmentation and anomalies.
- Model classes map to project labels by name, else by position when the counts match.
- Classification projects (`prelabel_classify`): one pending class per image with its confidence; images with
  an accepted class are kept; `analyze` is refused. Classes map by id and name, then by name. The same holds for videos
  in video classification projects, with a trained video classifier; with `stretch` seconds it judges a video piece by piece and
  suggests [segments](video-classification.md#segments-of-a-long-video).
- Semantic segmentation projects (`prelabel_segment`): an original-size pending mask on unlabelled pixels only;
  pixels under `conf` stay unlabelled and confirmed pixels never change; `analyze` is refused.
- Keypoint projects (`prelabel_keypoints`): pending points inside the instance boxes already drawn; only free
  or still-pending points are written, so confirmed, corrected and rejected points survive reruns; `analyze` is
  refused.
- Rotated box, text, anomaly, panoptic and video object projects (`prelabel_kit`) need a model of their task; `analyze` is
  refused. Accepted labels, confirmed frames and texts somebody typed are never changed. `vos` takes `item`, `frame` and
  `direction` to start from one frame; otherwise the masks of every video are carried on from its confirmed frames.
- An item that someone edits or finishes while the model runs on it is left alone and counted as `changed`.
- From the GUI it runs as a `prelabel` job in the [scheduler](scheduler.md); the job can use a finished
  training job's `best.pt`.

## What to label next

After a pre-labelling, *Least sure* on the dataset page puts the items first whose waiting predictions the model doubts most, and
the annotation page goes on in the same order (`order=unsure` of `GET …/datasets/{id}/items` and `GET …/items/{id}`). Correcting
these teaches the next training more than confirming what the model already knows. `doubt` of an item, 0 to 1, is the mean over its
waiting predictions of `1 - confidence`; for a class with rivals `1 - (first - second)`; for semantic segmentation the mean over the
pixels nobody labelled. It only knows what the model said: an object it did not see at all raises no doubt, and an image without any
prediction is not in the list (*Unlabeled* shows those). Masks carried through a video have no confidence.

*Explore data* on the page of a data set finds copies, odd pictures and the pictures without labels that add most to those that have some;
nothing is changed ([data exploration](data-exploration.md)).

## Several people

A person is a **name, not an account**: it is typed under *People* on the dataset page, kept in the browser and sent with every save
(`X-Annotator`, percent-encoded UTF-8). Whoever has the server's key can open everything under every name; there are no roles.

When two people have the same item open, the second save is not written: the page says who changed the labels and asks whether to load
theirs or keep yours; the editor takes no input until theirs is on the screen. An item comes with a `version`, a save sends it back as `X-Base`, and `409` (`X-Changed-By`) means that the labels
are others by now. A video whose frames are saved one by one has a version for each frame. A save without `X-Base` is not checked.

- An item has `labeled_by`, the last person who saved it before it was finished, `reviewed_by`, who set it to *reviewed*, and
  `assignee`. A correction of a finished item does not change `labeled_by`; an item set back to *unlabeled* forgets both. Imports,
  pre-labelling and *Accept all* for a whole dataset sign nothing.
- **Assign…** gives items to people; several names get equal runs of neighbouring files. The list above the images then shows the
  items of one person, and the annotation page stays among them (`who=NAME`; `-` = assigned to nobody).
- **Agreement…** makes a second dataset in the same project with a random share of the files and **without labels**, for somebody else.
  Snapshots of the first dataset do not change. The files finished in both are then compared:

| Labels | Measured |
|---|---|
| Classes (images, whole videos, anomaly state) | same answers, Cohen's kappa |
| Shapes (boxes, polygons, rotated boxes, texts, keypoint instances, video segments and objects) | shapes paired one to one at IoU 0.5 or more: F1 of pairs with one class, mean IoU; also same texts, and keypoints within a tenth of the object's size |
| Pixels (semantic, panoptic) | of the pixels both labelled: same class, kappa, mIoU; instances are not compared |

Tracks are compared on keyframes and every tenth frame; of keypoints and objects in videos only frames that both labelled. The report
lists what was mixed up and the files that differ most, with a link to either version. Neither is taken as the truth.

**Decide whose labels count…** in the report shows both versions of each file that differs side by side. Two shapes of one class that
overlap by less than 0.7 are to be decided too, although they count as the same object. Masks differ wherever one side painted more. Shapes of images and segments of
videos are decided one by one (`1`, `2`, `0` for neither, `Enter` to save); classes, masks, defects and videos with tracks or object masks
are taken whole from one side (a slider goes through the labelled frames of a video), and what fits neither is corrected by hand. The decision is written into the **first** dataset and the
item becomes *reviewed*. What its annotator had answered is kept: the agreement stays as measured, and *Take the decision back* restores it.

In **action projects** the unit is a video of a pose-tracking job. *Add* takes videos in before they are labelled, so that they can be
assigned, and *Finished* says that nothing is missing in one; only videos finished on both sides are compared, track by track. A video
is left out when the pose job ran again between the two. Snapshots use the segments of unfinished videos too.

```bash
cvlib annotate assign 1 Ann Bo --free          # share the items that nobody has; without names: who has what
cvlib annotate second 1 --share 0.1 --to Bo    # a tenth of the files, unlabelled, as a new dataset
cvlib annotate agree 1 2                       # --iou 0.7, --json
cvlib annotate settle 1 2                      # files that differ and are not decided
cvlib annotate settle 1 2 --take second --name cam3 --by Cy   # their labels count for these files
```

| Call | |
|---|---|
| `GET /api/annotate/datasets/{id}/jobs?limit=6` | the newest jobs that pre-label the dataset or train on a snapshot of it |
| `GET /api/annotate/datasets/{id}/people` | per name: `assigned`, `finished`, `labeled`, `reviewed`; the name `""` counts free items |
| `POST /api/annotate/datasets/{id}/assign` | `names`, and `q`, `status`, `ids`, `only_free`; `[""]` takes items back |
| `POST /api/annotate/datasets/{id}/second` | `share`, `assignee`, `name`, `status`, `seed`; returns the new dataset |
| `GET /api/annotate/datasets/{id}/agreement?other=2&iou=0.5` | `classes`, `shapes`, `pixels` (null where not used), `pairs`, `files`, `waiting` |
| `GET /api/annotate/items/{id}/differences?other=ITEM` | both answers and `rows`: which shapes are the same object, and whether they differ |
| `POST`, `DELETE /api/annotate/items/{id}/settle` | `other` and `take`: `"first"`, `"second"` or `{"first": [ids], "second": [ids]}`; take it back |
| the same under `/api/annotate/actions/sources/{id}/` | for the videos of action projects |

## Training, validation and test

Validation chooses `best.pt`, so its score is a little too good. A snapshot can hold out a third part that no training reads
(`test_fraction`, the slider *Held out for the test*); it goes into `test.json`. When the training is done, *Score it on the
test part* on its page queues the evaluation. Who lands where is decided in this order (`divide`):

1. **Fixed parts.** *Split → Change…* on the dataset page fixes every item whose name contains a text for training, validation or
   test. A folder or archive that already comes divided (`train/`, `val/`, `test/`, also `images/train2017`) is taken over when it
   has a training part and another one. If it has no validation part, only the test is fixed and the training images give one.
2. **The last snapshot with the same shares, seed and grouping.** Its items stay where they were, new ones fill up what is
   missing. Models trained before and after new data came in are so measured on a set that only grows. Other shares divide anew.
3. **Chance**, by `seed`. Classes give their share each in classification projects.

What belongs to one **group** is never cut: frames of one video, items given the same group name by hand, and with `group_by` the
files of one folder (`folder`) or names that differ only in the number at the end (`name`: `cam1_001.jpg`, `cam1_002.jpg`). A
part fixed for one member counts for its whole group, unless another member is fixed elsewhere. Groups of unequal size meet the
shares only roughly; `counts` has the real numbers.

Two tasks differ. Anomaly projects have no third part: their validation part is the test, with all defective images. Action
projects are divided by [recording](action-recognition.md#snapshots-and-the-split); they know the test share, but neither fixed
parts nor step 2.

```bash
cvlib annotate split 1 test --name cam3        # items with cam3 in their name are for the test; "auto" frees them
cvlib annotate split 1 --group-by name         # what is fixed, and the groups this would make
cvlib annotate train 1 yolox_s_voc --val 0.2 --test 0.1 --group-by name
cvlib annotate test 12                         # score job 12 on the test part
```

| Call | |
|---|---|
| `GET /api/annotate/datasets/{id}/split?group_by=name` | `train`, `val`, `test`, `auto` (items), `groups`, `largest` |
| `POST /api/annotate/datasets/{id}/split` | `split` and / or `group` for the items of `q`, `status` or `ids` |
| `POST /api/jobs/{id}/test` | the evaluation job; 422 without a test part or a finished model |

## Snapshots and training

`AnnotationStore.snapshot(dataset_id, val_fraction=0.2, seed=0, frame_step=5, test_fraction=0.0, group_by="", also=())` writes `train.json` and
`val.json` with absolute image paths. Frames of one video stay in the same split, and at least one image
always stays in training. With a single finished file (one video) nothing can be held out: `val.json` repeats the training
data, and the training dialog and `cvlib annotate train` say so. A snapshot never writes into the folder of an earlier one. Classification snapshots
take finished still images with exactly one accepted class, split per class, and record what they left out.
Semantic segmentation snapshots write a mask per image and take finished images with labelled pixels (and, with
`include_partial`, unfinished ones, trained only on their labelled pixels). Keypoint snapshots write COCO
keypoints with the skeleton category and take finished images' instances that have a box and a confirmed
point. Action snapshots copy the labelled tracks and split them by source video
([details](action-recognition.md#snapshots-and-the-split)). `snapshot_overrides` gives the
`--set` entries that point a recipe at the snapshot. **Several datasets** of one project go into one snapshot with `also=[ids]`
(`--also 2 3`, the list in the training dialog, `also` in the API; `counts.datasets` names them). A file that several of them have is
used once: from the first one, in the order given, that has it finished. What one of them held out in its last snapshot of the same
settings stays held out. The snapshot belongs to the dataset it was asked for; `POST /api/annotate/snapshots/{id}/train` queues that
training job. `cvlib annotate train` prints the start weights and warns about a batch larger than the training images; in the
GUI the dialog also sets the batch size.

## Usage

Verified with the synthetic dataset from [Training](data-and-training.md#example):

```bash
cvlib annotate practice                 # a small labelled dataset to try things with
cvlib annotate train 1 yolox_synthetic_smoke   # snapshot of dataset 1 and a training on it
cvlib annotate new demo --labels square circle triangle
cvlib annotate add-images 1 path/to/images
cvlib annotate import 1 path/to/val.json --format coco
cvlib annotate snapshot 1 --val 0.25        # prints the --set overrides for cvlib train
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --mode unlabeled
cvlib annotate new parts --task anomaly --labels scratch dent
cvlib annotate new street --task panoptic --labels car person --stuff sky road
cvlib prelabel configs/recipes/stcn_davis.yaml --dataset 4 --weights stcn --item 12 --frame 0 --direction forward
```

## Tests

[`tests/test_annotate.py`](../../../tests/test_annotate.py), [`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py),
[`tests/test_annotate_polygon.py`](../../../tests/test_annotate_polygon.py), [`tests/test_annotate_video.py`](../../../tests/test_annotate_video.py),
[`tests/test_tracking_annotation.py`](../../../tests/test_tracking_annotation.py),
[`tests/test_annotate_kits.py`](../../../tests/test_annotate_kits.py) and [`tests/test_annotate_kits_api.py`](../../../tests/test_annotate_kits_api.py)
(each task-kit project from files to corrected predictions), [`tests/test_annotate_split.py`](../../../tests/test_annotate_split.py),
[`tests/test_annotate_segments.py`](../../../tests/test_annotate_segments.py),
[`tests/test_annotate_people.py`](../../../tests/test_annotate_people.py), [`tests/test_annotate_settle.py`](../../../tests/test_annotate_settle.py),
[`tests/test_annotate_versions.py`](../../../tests/test_annotate_versions.py), [`tests/test_annotate_across.py`](../../../tests/test_annotate_across.py); web: `web/e2e/labels.spec.ts` (every editor in a browser), `web/e2e/together.spec.ts` (several people, splits),
`web/src/components/Shapes.test.tsx` (what is drawn again), `web/src/lib/shapes.test.ts`, `video.test.ts`, `videoTracks.test.ts`, `videoTracks.property.test.ts`.

## Extending

- A new format: add it to `FORMATS`. Boxes and polygons: a reader in `READERS` and a branch in `export_shapes` (`formats.py`). A format of one
  task: `export` and `reader` of its class. Add a round-trip test.
- A new shape tool: list it in `shapes` of the tasks that may use it; add drawing in `Annotate.tsx`, conversion in
  `AnnotationStore.coco`, and export support.
- A new task: a class that derives from `LabelTask` and overrides what differs from boxes, an entry in `LABEL_TASKS` and one in
  [`cvlib/projects.py`](../../../cvlib/projects.py) ([D63](../design/decisions.md#d63-one-class-says-what-a-labelling-task-means)).

## Related

[Training](data-and-training.md) · [Tracking](tracking.md) (tracks from results) · [Server and GUI](server-and-gui.md) ·
[PLAN.md](../PLAN.md)
