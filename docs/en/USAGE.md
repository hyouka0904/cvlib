# Using cvlib

The full reference behind the [README](../../README.md): every command, the GUI, the
annotation shortcuts and the ONNX outputs.

- [Data and weights](#data-and-weights)
- [Models and graphs](#models-and-graphs)
- [Training and evaluation](#training-and-evaluation)
- [Experiment queue](#experiment-queue)
- [Desktop app](#desktop-app)
- [Web GUI](#web-gui)
- [Annotation](#annotation)
- [Component editor](#component-editor)
- [Instance segmentation](#instance-segmentation)
- [Image classification](#image-classification)
- [Semantic segmentation](#semantic-segmentation)
- [Keypoint estimation](#keypoint-estimation)
- [Multi-object tracking and pipelines](#multi-object-tracking-and-pipelines)
- [Video pose tracking](#video-pose-tracking)
- [Skeleton action recognition](#skeleton-action-recognition)
- [ONNX export](#onnx-export)

## Data and weights

Datasets, weights, runs and the database live outside the repository, under
`$CVLIB_HOME` (default `~/.cvlib`). Recipes refer to it as `${CVLIB_HOME}`.

```bash
cvlib weights list                    # registered weight sources and whether they are cached
cvlib weights fetch yolox_s           # download and check the SHA-256 (also happens on first use)
cvlib weights merge RUN/best.pt out.pt # a checkpoint trained with LoRA as ordinary weights
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic   # tiny dataset for CPU smoke runs
python scripts/voc_to_coco.py ~/data/VOCdevkit ~/.cvlib/datasets/voc        # Pascal VOC 07+12 to COCO json
python scripts/make_coco_subset.py instances_val2017.json val_500.json --num 500   # a smaller COCO split
```

## First steps

The first page of the app and `/guide` in the terminal show four steps: dataset, model, training, comparison. The same with
commands, on a small made-up dataset of shapes (minutes on a CPU):

```bash
cvlib annotate practice                          # 60 labelled pictures and 6 to label yourself
cvlib annotate train 1 yolox_synthetic_smoke     # freeze dataset 1 and queue a training on it
cvlib daemon start                               # runs the queue
cvlib compare 1 yolox_s_coco                     # when it is done: next to a published model
```

Label with others: `annotate assign`, `annotate second`, `annotate agree` and `annotate settle` share the work, compare two people and make one version of it
([several people](features/annotation.md#several-people)).

`annotate train` works with every dataset and recipe that fit together. Update cvlib or add packages:
[Installing cvlib](guides/install.md).

## Models and graphs

A model is a YAML graph of registered components. Each node names its
component, its arguments and its inputs (`in`); cvlib checks the wiring, infers
channels and strides, then builds an `nn.Module`. Nodes can appear in any order.
The GUI's Components page lists every component with its ports and arguments.

```bash
cvlib graph configs/models/yolox.yaml --scale s --summary   # per-node shapes and parameters
```

| Family | Variants | Recipes | Official weights |
| --- | --- | --- | --- |
| YOLOX | nano, tiny, s, m, l, x | `yolox_*_coco`, `yolox_s_voc` | load with every tensor matched |
| RTMDet | tiny, s, m, l, x | `rtmdet_*_coco` | converter written for MMDetection's layout; real files not fetched yet |
| FCOS | ResNet-50 FPN | `fcos_r50_fpn_coco` | converts torchvision's weights; outputs match torchvision numerically |
| RT-DETR | R18 / R34 / R50 / R50-M / R101 (vd) | `rtdetr_*_coco`, `*_voc` | load with every tensor matched |
| D-FINE | N, S, M, L, X | `dfine_*_coco` | load with every tensor matched |
| Mask R-CNN (instance seg.) | ResNet-50 FPN | `mask_rcnn_r50_fpn_coco` | GluonCV's weights load with every tensor matched |
| YOLOX-Seg (instance seg.) | nano … x | `yolox_s_seg_coco`, `yolox_seg_synthetic_smoke` | none (cvlib baseline; see [Instance segmentation](#instance-segmentation)) |

Every family also has a `*_synthetic_smoke` recipe that trains on the synthetic
dataset in seconds on a CPU.

## Training and evaluation

```bash
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
cvlib train configs/recipes/yolox_s_coco.yaml --set train.batch=32 optim.lr=0.01   # override any key
cvlib train ... --resume runs/x/last.pt
cvlib train ... --weights runs/x/best.pt        # start from these weights in place of the recipe's `pretrained`

# Linux, several GPUs
torchrun --standalone --nproc_per_node=2 -m cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s

cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s            # COCO metrics
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --errors   # + where the AP50 goes
cvlib eval ... --save benchmarks/results/local/yolox_s.json               # a record for `cvlib report`

cvlib bench configs/recipes/yolox_s_coco.yaml --save benchmarks/results/local   # params, GFLOPs, latency
cvlib report benchmarks/results --output benchmarks/TABLE.md

cvlib predict configs/recipes/yolox_s_coco.yaml image.jpg --weights yolox_s --output out.jpg
cvlib predict configs/recipes/yolox_s_coco.yaml images/ --weights yolox_s --output drawn/   # one JSON line and one drawn image per file
cvlib predict configs/recipes/yolox_s_coco.yaml clip.mp4 --weights yolox_s --output out.mp4 --save dets.json
```

A training run writes `last.pt`, `best.pt`, `metrics.jsonl`, `run_info.json`
(environment, recipe hash, seed) and, after the final evaluation, `errors.json`.

**Error breakdown.** Every false positive at AP50 gets one type: *wrong class*
(IoU ≥ 0.5 with another class's box), *duplicate*, *localisation* (right class,
0.1 ≤ IoU < 0.5), *class + location*, or *background* (IoU < 0.1 with every
box); boxes nothing found are *missed*. For each type cvlib reports how much
AP50 would rise if only that type were fixed. The idea comes from TIDE
(Bolya et al., ECCV 2020); the implementation is cvlib's own.

## Terminal interface

```bash
cvlib                   # GPUs, queue, curves and commands in the terminal, also over SSH and in tmux
```

It starts a background service for the queue, so training goes on after you leave (`q`) or lose the connection. `?` lists
the keys, `/` opens the command line (`Tab` completes): `/new`, `/train yolox_s_coco`, `/eval 12`, `/compare 12 13`.
All of it: [terminal interface](features/terminal-interface.md).

## Your own modules

```bash
cvlib modules add attention.py          # a file or a folder with nn.Module classes
cvlib modules                           # the classes and their arguments; `cvlib modules rm attention` forgets them
cvlib modules check attention.ChannelGate --in 256/16
```

They are then components of the model editor (*My modules*) and of graph files (`type: attention.ChannelGate`). Every
training keeps a copy of the code. Tutorial and rules: [own modules](features/own-modules.md).

Losses, metrics and whole training loops of your own work the same way
([own losses and training loops](features/own-training.md)):

```bash
cvlib modules add my_losses.py          # functions: loss(output, targets) -> a number
cvlib try recipe.yaml --set "losses=[criterion, {type: my_losses.focal, weight: 0.5}]"   # one batch, nothing is kept
cvlib modules recipe my_scene.Scene     # a recipe for a class with training_step(batch)
cvlib queue add my_scene.yaml --try     # queued only if one batch goes through
```

## Experiment queue

Jobs (train, eval, bench, predict, export, prelabel) wait in a database and start
by priority on free GPUs. Jobs are separate processes: they survive a scheduler
restart, and interrupted training resumes from its last checkpoint.

Commands that take a recipe accept its path or its name (`yolox_s_voc`, as `/train` in the terminal interface does); a recipe that does not exist is refused
before anything is queued.

```bash
cvlib queue add configs/recipes/yolox_s_voc.yaml --gpus 1
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue sweep configs/recipes/yolox_s_voc.yaml --grid optim.lr=0.005,0.01 train.batch=16,32
cvlib daemon start      # run the queue in the background; also: status / stop
cvlib queue run         # or in this terminal: Ctrl+C stops the scheduler and leaves running jobs alone
cvlib queue ls          # also: show / log / pause / resume / cancel <id>, priority <id> <n>
```

- One program runs the queue at a time: the background service, `cvlib serve` or `cvlib queue run`.
- A GPU on which other people's programs hold more than 1000 MB gets no job (`--others-mb`, `--ignore-others`).
  `--reserve 0` keeps GPU 0 free.

## Seeds and ablations

```bash
cvlib study parts configs/recipes/yolox_s_voc.yaml       # what can be taken out
cvlib study add configs/recipes/yolox_s_voc.yaml --seeds 3 --without aug:mosaic_prob train.ema --vary optim.lr=0.005,0.02
cvlib study show 1                                       # mean ± std, difference to the baseline, verdict
cvlib study table 1 ablation.tex                         # or .md, .csv
```

`--stop` ends clearly worse trainings early. Study files, the tests used and their limits: [experiment design](features/experiment-design.md).

## Before training

```bash
cvlib preview configs/recipes/yolox_s_voc.yaml            # the augmented pictures and labels, as preview.png
cvlib analyze explore configs/recipes/yolox_s_voc.yaml    # copies in training and validation data, odd pictures
cvlib analyze explore photos/ --pool unlabelled/ --suggest 50 --features dinov2   # what to label next
cvlib analyze profile configs/recipes/yolox_s_voc.yaml    # where the time and the memory go
```

What each one can and cannot find: [data exploration](features/data-exploration.md).

## Fine-tune a large model

```bash
cvlib train configs/recipes/dinov2_vits14_cls.yaml        # DINOv2 backbone, LoRA
cvlib train configs/recipes/resnet18_cls.yaml --set 'distill={teacher: {recipe: runs/big/recipe.yaml, path: runs/big/best.pt}}'
```

Backbones, LoRA and distillation: [fine-tuning](features/fine-tuning.md).

## Analyse models

```bash
cvlib analyze compare 12 15                    # two finished jobs sample by sample
cvlib analyze robust 12 15 --queue             # noise, blur, weather, compression in five strengths
cvlib analyze features 12 --node res5          # a map of the samples
cvlib analyze pictures 12 15 --out figure2 && cvlib analyze figure figure2 figure2.pdf --label 1=Ours
cvlib analyze explain 12 cat.jpg               # heat map: where the model responds
```

What each one can and cannot tell: [model analysis](features/model-analysis.md).

## Desktop app

```bash
cvlib app                  # choose this computer or another machine
cvlib app me@lab-machine   # connect to a machine at once; needs cvlib there with the `server` extra
```

The window shows the web GUI below, with the system's file window, notifications when jobs end, and `ssh` for other
machines: [Desktop app](features/desktop-app.md).

## Web GUI

```bash
cvlib serve             # prints the address with your key: http://127.0.0.1:8765/?token=…
```

- The server runs the scheduler too, unless the background service does. `--reserve 0` keeps GPU 0 free for GUI inference.
- Open the printed address. Its key keeps other users of the machine out; do not share it. From another machine use an SSH
  tunnel. Programs send `Authorization: Bearer <key>`; `--no-token` turns the check off
  ([details](features/server-and-gui.md#access)).
- `cvlib serve --no-gui` serves the API only; frontend development: [Development setup](guides/setup.md#web-gui).
- A guided tour starts on the first visit (desktop only). *Skip tour* or Esc ends it for good; arrow keys step through it, and Settings → *Start the tour* or the command palette runs it again.
- Ctrl+K opens the command palette on every page.

## Annotation

Projects hold labels (with attributes) and tags; datasets hold images and
videos, uploaded or referenced in place from a folder the server can read.

```bash
cvlib annotate new traffic --labels car person bike     # project 1 with dataset 1
cvlib annotate add-images 1 /data/traffic/images        # images and videos, referenced in place
cvlib annotate import 1 labels.zip --format yolo        # coco / yolo / voc; --polygons keeps COCO polygons; images in the zip are added
cvlib annotate import 2 photos/ --format folders       # classification: one folder per class (zebra/0001.jpg)
cvlib annotate import 3 clips/ --format folders        # videos of a project made with --task video (run/0001.mp4)
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --conf 0.4
cvlib prelabel ... --mode analyze                       # mark false positives and missed boxes
cvlib annotate snapshot 1 --val 0.2 --test 0.1          # freeze finished items into train / val / test
cvlib annotate train 1 yolox_s_voc --also 2 3            # train on datasets 1, 2 and 3 of a project together
cvlib annotate test 12                                  # score training job 12 on the test part
cvlib annotate export 1 out.json --format coco
cvlib annotate export 1 out.zip --format coco --frame-step 5   # videos: frames go into the zip
cvlib annotate export 1 mot.zip --format mot                    # video tracks as MOTChallenge ground truth
```

- **Status.** unlabeled → in progress → done → reviewed. *Done* with no boxes means background.
- **Pre-labels** are pending until accepted. On videos the model runs every
  `--video-step` frames and its boxes are linked into pending tracks.
- **Error analysis** (`--mode analyze`) flags missed boxes (`fn`) and adds
  unexplained detections as pending `fp` boxes; on videos it checks every
  keyframe and every `--video-step`-th frame.
- **Videos** are annotated with tracks: draw a box, move it on a later frame to
  add a keyframe, and the frames between are interpolated. Exports and
  snapshots take the keyframes plus every Nth frame a track covers.
- **Polygons** train detectors through their box; COCO export also writes the
  polygon as segmentation.
- **Least sure** on the dataset page puts the predictions first that the model doubts most: the ones worth correcting.
- **Snapshots** keep the frames of one video in one split. They can hold out a test part, keep recordings together and take
  over a split the files came with ([details](features/annotation.md#training-validation-and-test)).
- **More project types**: rotated boxes, texts, anomalies, panoptic segments and object masks in videos, each with its
  own tools, formats, training and pre-labelling: see [Annotation](features/annotation.md#rotated-boxes-texts-anomalies-segments-and-video-objects).

### Shortcuts

| Keys | Action |
| --- | --- |
| drag · drag a box · drag a handle | draw · move · resize |
| B / G / S | box / polygon / smart tool (click an object: Segment Anything) |
| R · [ ] · { } | rotated box tool · turn by 1° · by 15° (rotated box and text projects) |
| N · Enter | image is normal (anomaly projects) · type the selected box's text (text projects) |
| click, click the first point or Enter | place polygon points, close the polygon |
| drag a vertex · drag a midpoint · Alt+click a vertex | move / add / remove a polygon point |
| Shift+drag | start a new shape on top of another |
| 1–9 · Del · Tab | set the label · delete · next shape |
| A · Shift A · X · Shift X | accept · accept all · reject · reject all predictions |
| H · F · wheel · Space or middle drag | hide predictions · fit · zoom · pan |
| ← → · Enter · Shift Enter | previous / next item · done · reviewed |
| Ctrl Z · Ctrl Shift Z · Ctrl S | undo · redo · save |
| , . (Shift ×10) | previous / next frame |
| [ ] · Home End | previous / next keyframe · first / last frame |
| P or Space · O · E | play / pause · end the selected track here · next frame with an error |

## Component editor

Models → *Open in editor*, or `/editor?graph=<id>`.

- Drag components from the palette and wire an output (bottom) to an input (top).
  Arguments are edited in a form built from each component's schema.
- Channels, strides, parameter counts and wiring errors update as you type; the YAML view stays in sync.
- Shift+drag selects a box of nodes. Ctrl+C / X / V / D copy, cut, paste and
  duplicate, also into another graph; Ctrl+A selects all.
- Comments in the YAML are kept when you save.
- *Save* writes `$CVLIB_HOME/configs/models/<name>.yaml`. *Train* derives a
  recipe from an existing one (same data, schedule and augmentation, new model)
  and opens the queue dialog with it.

## Instance segmentation

Images only. The graph declares `task: instance_seg`; the template is
`configs/models/yolox_seg.yaml` (YOLOX-Seg).

**Baseline.** YOLOX's backbone, neck and SimOTA assignment, plus YOLACT-style masks
(Bolya et al., 2019, written from the paper): a `MaskProto` node turns the stride-8
level into 32 prototype masks at stride 4, `YOLOXSegHead` predicts one coefficient
per prototype for every anchor, and a detection's mask is the sigmoid of their
product, cropped to its box. Single-stage, no RoI ops. There is no paper number to
match; it is a baseline, not a reproduction.

**From the GUI.**

1. *Data & labels*: draw polygons (`G`) in the annotation editor, or import COCO
   (*Keep polygon segmentations as polygons* is on). Mark images done. A snapshot with boxes only is refused for these models.
2. *Models*: filter *Instance segmentation*, open `yolox_seg`, *Open in editor*.
3. Edit, *Save*, then *Train*: only base recipes for the same task are offered
   (`yolox_seg_synthetic_smoke`, `yolox_s_seg_coco`).
4. *Data & labels → dataset → Train on it*: pick the derived recipe. It goes into
   the normal queue.
5. *Experiments → run*: *Mask AP (segm)* and *Box AP (bbox)* charts.
6. *Dataset → Pre-label* with the finished training job: predictions become
   pending polygons.
7. In the annotation editor, accept (`A`), reject (`X`) or drag vertices to fix them.

**Command line.**

```bash
cvlib train configs/recipes/yolox_seg_synthetic_smoke.yaml --work-dir runs/seg
cvlib eval configs/recipes/yolox_seg_synthetic_smoke.yaml --weights runs/seg/best.pt
cvlib predict configs/recipes/yolox_seg_synthetic_smoke.yaml img.jpg --weights runs/seg/best.pt --output out.jpg
```

**Data rules.**

- Each instance's class and polygon (or RLE) give its mask. Polygons are
  rasterised with pycocotools, the same rasteriser COCO evaluation uses.
- Training uses the `seg` augment pipeline: HSV, horizontal flip, resize and a
  random affine (`affine_prob`, `degrees`, `translate`, `scale`, `shear`). Each
  one moves the image, boxes and polygons together. Instances that leave the image
  or get smaller than `min_box_size` are removed from boxes, classes and masks
  together. Mosaic, mixup and `train.multi_scale` are refused for masks.
- **Box-only instances** (a box, no polygon) keep their box and class losses.
  They are never given their rectangle as a mask: they are left out of the mask
  loss. For Mask AP they become ignored crowd regions; Box AP counts them
  normally. Queueing a run warns with counts and example images. If the training
  set has no polygons at all, the run is refused.

**Checks before queueing.** The scheduler, the jobs API, *Train on it* and the
editor's *Train* refuse, with a readable message:

- a seg graph with a detection criterion, postprocess or augment pipeline (and the reverse);
- a graph whose output head does not match its task.

**Metrics.** Box metrics keep their names (`AP`, `AP50`, …); mask metrics are
`mask_AP`, `mask_AP50`, …. `best.pt` is chosen by `mask_AP`.

**Outputs and pre-labelling.** Masks are pasted back onto the original image (any
resize mode). `cvlib predict` and the inference API add a `polygon` (flat
`[x1, y1, …]`, original pixels) per detection. A mask becomes one polygon:

- only its largest connected part is kept;
- holes are filled;
- the outline is simplified (Douglas–Peucker, 1 px) and may differ from the mask by about a pixel;
- an empty mask gives no polygon and is counted (`empty_masks` in the pre-label log).

Videos are pre-labelled with boxes.

## Image classification

One class per image (single-label, multi-class). The baseline is ResNet-18 (`resnet18_cls`), initialised from
torchvision ImageNet weights by `configs/recipes/resnet18_cls.yaml`; the smoke recipe trains from scratch on a
synthetic colour set in seconds on CPU.

```bash
python scripts/make_synthetic_cls.py $CVLIB_HOME/datasets/synthetic_cls --scenes 160   # red / green / blue
cvlib train configs/recipes/resnet18_cls_synthetic_smoke.yaml
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt               # top-1, macro F1, confusion
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt     # one JSON line per image
cvlib annotate new animals --labels cat dog bird --task classify              # classes = image tags
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt
```

- **Data.** A COCO-style file whose annotations only carry `category_id`, or one folder per class. Images
  with no class or several classes are skipped and counted.
- **Class map.** The classes (id and name, in category-id order) are stored in the checkpoint and the run's
  recipe. Evaluating, resuming, pre-labelling or using a classifier in a pipeline with a different class list
  stops with the first index that differs.
- **best.pt** is the epoch with the highest validation top-1 (ties: lower validation loss).
- **GUI.** Data → *New project* → *Image classification*. In the annotation tool 1–9 picks the class,
  A / X accept or reject the model's suggestion, Enter finishes the image. Before training, the Dataset page
  shows how many images are ready and why the others are left out (unlabeled, only a pending prediction,
  several classes, not finished, video). The Experiment page shows top-1, macro F1, the confusion matrix
  (click a cell to see its images), per-class counts and the misclassified images.
- **Pipelines.** Templates `classify-images` (images → classifier) and `detect-classify` (images → detector →
  crop → classifier). Each detection is listed with its class in `objects.jsonl` and on the result page.
- **Not in this section:** several classes per image ([multi-label](features/multi-label.md)), and videos
  ([video classification](features/video-classification.md)): a class per file, or per segment marked on the timeline.

## Semantic segmentation

One class per pixel; unlabelled pixels are ignored. The baseline is ResNet-18 with an FPN decoder
(`resnet18_seg`); the smoke recipe trains from scratch on a synthetic shapes set in about a minute on CPU.

```bash
python scripts/make_synthetic_seg.py $CVLIB_HOME/datasets/synthetic_seg   # background / square / disc, ids 1, 2, 5
cvlib train configs/recipes/resnet18_seg_synthetic_smoke.yaml
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --save       # mIoU, pixel acc, per-class IoU
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --output seg_out/   # masks/, overlay/, classes.json
cvlib annotate new streets --task semantic_seg --labels background road car
cvlib annotate import 1 masks.zip --format masks
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt --conf 0.5
cvlib annotate export 1 out.zip --format masks
```

- **Masks.** An 8-bit PNG the size of the image; the value is the class id (1–254), `0` = not labelled
  (ignored in training and metrics), `255` is reserved (VOC's 255 imports as 0). Paint `background` as a class:
  unlabelled is not background. The class map (id, name, colour) is stored in the snapshot, the checkpoint,
  the run's recipe, the report and the pipeline's `classes.json`.
- **Metrics.** mIoU over the classes present in the ground truth or the predictions (a class absent from both
  is left out; one that is only predicted scores 0), pixel accuracy and per-class IoU, on the original image
  size. **best.pt** follows mIoU.
- **GUI.** Data → *New project* → *Semantic segmentation* (`background` is prefilled). The mask editor selects pixels with a polygon (P), a brush (B, `[` `]` change its size) or a click on an object
  (G, Segment Anything; its weights are downloaded on first use). The selection is filled with a class (F), erased back to
  unlabelled (E), or its predictions are accepted (A) or rejected (X). Overlap rule (replace / keep), opacity, zoom and undo
  are on the page. The Dataset page shows valid / all-ignore / partial / invalid images before training (*include partial*
  trains unfinished images on their labelled pixels only). The Experiment page shows val loss, mIoU, pixel accuracy, per-class
  IoU and every validation image's ground truth, prediction and error pixels.
- **Pre-labelling** writes predictions only to unlabelled pixels; pixels under the confidence stay unlabelled
  and a rerun keeps everything you confirmed.
- **Pipelines.** Template `segment-images` (images → segmenter → mask output): class masks, colour overlays and
  `classes.json` at the original size.
- **Related:** [panoptic segmentation](features/panoptic-segmentation.md) and
  [objects in videos](features/video-object-segmentation.md) are tasks of their own.

## Keypoint estimation

Top-down 2D keypoints: each instance is a box plus the points of the project's skeleton, in a fixed order. The
baseline is ResNet-18 with a heatmap head (`resnet18_kpt`). The smoke recipe trains from scratch on a synthetic
kite set (5 points, left / right told apart by colour) in about 30 s on CPU. For people, `simplepose_r18_coco` and
`simplepose_r50_coco` come with official COCO-17 weights and need no training
([details](features/keypoint-estimation.md#human-keypoints-with-official-weights)).

```bash
python scripts/make_synthetic_kpt.py $CVLIB_HOME/datasets/synthetic_kpt   # 120 train / 30 val kites
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml --set schedule.epochs=15
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --save                    # PCK on ground-truth boxes
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --det-boxes dets.json     # PCK on detector boxes
cvlib predict runs/<run>/recipe.yaml img.png --weights runs/<run>/best.pt --boxes boxes.json
cvlib predict runs/<run>/recipe.yaml img.png --weights runs/<run>/best.pt --det-recipe det.yaml --det-weights det.pt
cvlib annotate new kites --task keypoint --labels kite --skeleton kite5   # or coco_person, or a JSON file
cvlib annotate import 1 person_keypoints.json --format coco
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt --conf 0.2
```

- **Skeleton.** Keypoint names in order, display edges, left / right flip pairs (swapped by horizontal flip
  augmentation) and optional OKS sigmas. The order is the label format. It is stored in the snapshot,
  checkpoint, report and pipeline output, and each of them is checked. A mismatch names the difference (a
  missing point, another order, other flip pairs).
- **Labels.** Points are image pixels; `(0, 0)` is the top-left corner. Visibility follows COCO:
  - `2`: visible;
  - `1`: occluded with a known position (trained and evaluated unless `keypoints.use_occluded: false`);
  - `0`: not labelled (ignored).
- **Metrics.** PCK@0.1 (also 0.05 and 0.2): a point is correct within 0.1 × the longer side of the ground-truth
  box. Reported overall, per keypoint and for visible points only, with mean pixel error and NME. OKS AP is
  reported only when the skeleton has sigmas. **best.pt** follows PCK.
- **GUI.**
  - Data → *New project* → *Keypoint estimation*: pick a template or write the skeleton.
  - The keypoint editor draws a box per instance (B), places the points in order with clicks (P) and drags
    them; V toggles visible / occluded, Delete removes a point.
  - The Dataset page lists the instances a snapshot uses and those left out, by reason.
  - The Experiment page shows PCK per keypoint and, per image, ground truth, prediction and error lines.
- **Pre-labelling** fills the boxes you drew with pending points (dashed, with confidence). Accept (A), reject
  (X) or drag each one. A rerun keeps every point you confirmed, corrected or rejected.
- **Pipelines.** Template `detect-keypoints` (images → detector → crop → keypoints → overlay + JSON) takes the
  detector and the keypoint model separately. Train both from a keypoint project: a keypoint recipe, and a
  detection recipe on the same boxes. Every detection keeps its index, box, class, score and skeleton, with its
  points in original pixels.
- **Correcting a video:** on the page of a pose-tracking run, *Send to annotation* → *With keypoints* opens every frame's
  points for review, by Track ID. Corrections stay when a new run is sent again; export as *Pose tracks* gives a
  `poses.jsonl` for action recognition ([details](features/keypoint-estimation.md#videos)).
- **Video:** template `track-keypoints` follows each object with a tracker and estimates its keypoints on every
  frame it is detected; see [Video pose tracking](#video-pose-tracking).
- **Not supported yet:** bottom-up models, several skeletons in one project. Positions in space:
  [3-D human pose](features/pose-3d.md).

## Multi-object tracking and pipelines

Tracking is an inference step, not a training task. Any trained detector
(YOLOX, RTMDet, FCOS, RT-DETR, D-FINE) or YOLOX-Seg feeds a tracker, and the
tracker never depends on which model it is fed by.

**Trackers.**

| Tracker | Paper | Notes |
| --- | --- | --- |
| `bytetrack` (default) | Zhang et al., ECCV 2022 | two associations: high-score boxes first, then low-score boxes (down to `track_low_thresh`, 0.1) for tracks left over |
| `sort` | Bewley et al., ICIP 2016 | one IoU association; drops boxes under `det_thresh` |

Both written from the papers (the official SORT code is GPL and was not used).
Both have a Kalman filter, Hungarian assignment on IoU, Tracked → Lost → Removed
states, an ID counter per video (reset at every sequence), and track ages
scaled by the video's FPS. Classes are never matched with each other
(`class_aware: true`). For instance segmentation, tracks are matched on the
boxes and each track keeps the mask of its detection.

> [!IMPORTANT]
> ByteTrack needs the low-score boxes. Keep the model's `conf` at or below
> `track_low_thresh` (the default `conf` for tracking is 0.05). The pipeline check
> warns when a model filters out scores the tracker would use.

**Command line.**

```bash
# synthetic videos with ground truth (and a detection dataset to train on)
cvlib track synth ~/.cvlib/datasets/synthetic_mot --seeds 0 1 2 --frames 240 \
  --detection-dataset ~/.cvlib/datasets/synthetic_mot/det
cvlib train configs/recipes/yolox_tiny_mot_synthetic.yaml --work-dir runs/det

# track one video; --gt adds metrics and the error list
cvlib track run video.mp4 --recipe configs/recipes/yolox_tiny_mot_synthetic.yaml \
  --weights runs/det/best.pt --tracker bytetrack --param track_thresh=0.6 \
  --gt video/gt/gt.txt --out runs/track --save-pipeline track.yaml

# every model x tracker on one video, detections computed once per model
cvlib track compare video.mp4 --model recipe.yaml=best.pt --tracker sort bytetrack \
  --gt video/gt/gt.txt --out runs/compare

# evaluate MOTChallenge files (one file, or folders of <sequence>.txt)
cvlib track eval gt/gt.txt pred.txt --save eval.json
```

`--job <id>` uses a finished training job's recipe and `best.pt`. A run writes
`outputs/video/<seq>.mp4`, `outputs/mot/<seq>.txt` (MOTChallenge),
`outputs/json/<seq>.json`, `tracks/<node>/<seq>.jsonl` and `result.json`
(metrics, errors, timings, warnings, provenance).

**Metrics.** HOTA, DetA, AssA, MOTA, MOTP, IDF1, IDSW, FP (`CLR_FP`), FN
(`CLR_FN`), Frag, MT/PT/ML and FPS, at IoU 0.5 for CLEAR / Identity. They are
checked number for number against TrackEval (commit 12c8791) by
`scripts/check_trackeval.py`; TrackEval itself is not a dependency.
Timings are split into detector, tracker, visualization and end to end.

**Errors.** `result.json` lists each ID switch, lost track, fragmentation,
false positive, false negative and badly placed box (IoU < 0.7) with its frames,
ground-truth and track IDs. A run of frames counts once. Frag here only follows
a lost track; TrackEval's Frag also counts a match that resumes after the object
was absent from the ground truth, so it can be higher.

**Detection cache.** Detections are cached per video under
`$CVLIB_HOME/cache/detections`, keyed by the video's content (SHA-256), the
weights' content, the model signature (graph, classes, input size, resize,
postprocess), `conf`, the class filter, masks and the frame range. Changing any
of them recomputes; changing only the tracker reuses the detections. A cancelled
run leaves no partial entry. `--no-cache`
skips the cache.

**Pipelines.** A pipeline is a YAML graph of typed nodes:

| Category | Nodes |
| --- | --- |
| input | `video_input` (a video, or a folder of videos; start / end / stride), `image_input` |
| model | `detection_model`, `instance_seg_model`: template + weights, your graph, or a training job |
| tracker | `bytetrack`, `sort` |
| visualization | `visualization` (boxes, masks, IDs, trails) |
| output | `video_output`, `json_output`, `mot_output` (optional `ground_truth` for evaluation) |

Port types: `Image`, `VideoFrame`, `Detections`, `InstanceMasks`, `Tracks`,
`RenderedFrame`. A `VideoFrame` port accepts an `Image` input and `InstanceMasks`
feed a `Detections` input; anything else is refused with the node's name.

```bash
cvlib pipeline template                       # list templates
cvlib pipeline template track-video > p.yaml  # start from one
cvlib pipeline validate p.yaml
cvlib pipeline run p.yaml --set nodes.tracker.type=sort nodes.tracker.params.max_age=30
cvlib queue add p.yaml --kind pipeline        # or queue it
```

Frames stream through the graph one at a time, so memory does not grow with
the video. Outputs are written to `.partial/` and moved into `outputs/` only when
the run completes. A pipeline cannot resume half way: a job restarted after a
crash or a cancel runs again from frame 0, and its log says so.

**From the GUI.**

1. *Pipelines*: start from a template, open a saved pipeline, or import YAML.
2. The editor shares the component editor's canvas. Drag nodes from the palette
   and connect ports of matching colours. The inspector edits the selected
   node: pick a recipe, weights or a finished training job, a video, and ground truth.
   The status bar validates as you type; *Check* also loads the weights and opens the video.
3. *Save* (duplicate, export YAML and delete are on the *Pipelines* page),
   then *Run*: overrides, priority and a sweep grid such as
   `nodes.tracker.type=[sort,bytetrack]`. The job goes into the normal queue.
4. *Experiments → job → View tracking results*: the video with IDs, trails,
   lost tracks and ground truth; the track table; metrics and timings; the error
   list, which jumps to the frame and shows the frames around it.
5. *Send to annotation*: the tracks become pending keyframe tracks of the video
   in a new or existing project. Manual and accepted tracks are kept; an earlier
   pending tracker result is replaced; IDs are moved past the ones in use.
6. In the annotation editor, per track: change the ID (an ID in use merges),
   merge, split at the current frame, delete a frame range, swap IDs from this
   frame (fixes an ID switch), accept or reject. A merge that would put two boxes
   on one frame is refused and names the frames. Undo and redo cover every edit;
   edits save automatically.
7. *Dataset → Export → MOT* writes a MOTChallenge tracking dataset.

**Adding a tracker.** Subclass `cvlib.tracking.base.Tracker`, give it a
pydantic `Params`, implement `update(detections, frame)` and `reset(frame_rate)`,
and register it with `@TRACKERS.register("name")`. It becomes a pipeline node,
a `--tracker` choice and a palette entry with its parameter form, with no other
change. Other node types subclass `cvlib.pipeline.nodes.Node` (ports, `Params`,
`check`, `process`) and use `@register`.

## Video pose tracking

Keypoints per track over a video: detector → tracker → crop of each track matched on the frame → keypoint model.
The output is one JSON line per frame with every track's ID, boxes and keypoints (original pixels, per-point
confidence), so each ID's keypoints can be read as a time series.

```bash
python scripts/make_synthetic_pose.py $CVLIB_HOME/datasets/synthetic_pose     # evaluation video + training frames
cvlib train configs/recipes/yolox_tiny_pose_synthetic.yaml --set schedule.epochs=12
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml \
    --set data.train.ann_file=$CVLIB_HOME/datasets/synthetic_pose/train.json data.val.ann_file=$CVLIB_HOME/datasets/synthetic_pose/val.json
cvlib pipeline template track-keypoints -o poses.yaml --video $CVLIB_HOME/datasets/synthetic_pose/videos/pose-000.mp4 \
    --recipe runs/<det>/recipe.yaml --weights runs/<det>/best.pt \
    --keypoint-recipe runs/<kpt>/recipe.yaml --keypoint-weights runs/<kpt>/best.pt \
    --ground-truth $CVLIB_HOME/datasets/synthetic_pose/videos/pose-000/gt/gt.txt
cvlib pipeline run poses.yaml --out runs/poses
# outputs/: tracked.mp4 (skeletons with track IDs), poses.jsonl, poses.meta.json, mot/pose-000.txt
```

- **GUI.** Pipelines → *Track objects and their keypoints in a video* → upload the video, pick both models →
  Check → Save → Run. The result page draws skeletons in track colours. Click a track to see its keypoints on
  the current frame, as written in `poses.jsonl`. Download one track as CSV, or every track as a zip.
- **Missing frames stay missing.** A lost track (no detection matched) is listed with `keypoints: null` and
  `skip_reason: no_detection`. Nothing is interpolated.
- **Python:** `cvlib.pipeline.pose.read_pose_series` gives `{sequence: {track_id: series}}`; `series_array`
  gives a NaN-padded `[T, K, 3]` array.

Details, conventions and ID rules: [features/video-pose-tracking.md](features/video-pose-tracking.md).

## Skeleton action recognition

Classifies what each track of a pose-tracking run does, over time. Only the keypoints are used; every track is judged
on its own.

```bash
python scripts/make_synthetic_action.py $CVLIB_HOME/datasets/synthetic_action     # synthetic tracks, split by video
cvlib train configs/recipes/pose_tcn_action_synthetic_smoke.yaml --work-dir runs/action
cvlib eval configs/recipes/pose_tcn_action_synthetic_smoke.yaml --weights runs/action/best.pt
cvlib pipeline template recognize-actions -o actions.yaml --poses runs/poses/outputs/poses.jsonl \
    --action-recipe runs/action/recipe.yaml --action-weights runs/action/best.pt    # or --pose-job <id>
cvlib pipeline run actions.yaml --out runs/actions
# outputs/: actions.jsonl (segments and windows per track), actions.csv (one row per segment), actions.meta.json
```

- **GUI.**
  - Data → *New project* → *Action recognition*, then open a video of a finished pose job from the dataset page.
  - Select a track, set the start and end frame (both included) and the class, and add the segment.
  - *Train on it* splits by source video and queues the training. The experiment page links every misclassified
    window to its video, track and frames.
  - On the tracking page of another video, *Recognise actions* runs the trained model. Select a track to see its action
    and time range on the current frame; download CSV or JSON Lines.
- **Unknown.** Too little data or a score below the threshold gives an unknown segment with the reason.
- **Copies of a video** that were re-encoded or cut need the same *Group* text on the dataset page, so that they stay on
  one side of the split.
- **Related:** actions from pixels ([video classification](features/video-classification.md)), two people together
  ([interaction](features/interaction.md)). Actions on a live picture are not supported.

Preprocessing, rules and file formats: [features/action-recognition.md](features/action-recognition.md).

## Other tasks

Multi-label classification, image retrieval, anomaly detection, depth, optical flow, video classification, two-person
interaction, rotated boxes, panoptic segmentation, segmentation with depth, text recognition, video object segmentation and
3-D pose all train, evaluate and predict with the same commands and pages:

```bash
cvlib train configs/recipes/midas_small_nyu.yaml --work-dir runs/depth
cvlib eval configs/recipes/midas_small_nyu.yaml --weights runs/depth/best.pt --save runs/depth/eval/result.json
cvlib predict configs/recipes/crnn_english.yaml sign.jpg --weights crnn_english_g2 --output read.jpg
```

Data layouts, weights and metrics of each: [features/task-kits.md](features/task-kits.md#tasks).

## Live streams

GUI → *Live*, or `cvlib stream 0 configs/recipes/dfine_s_coco.yaml --weights dfine_s`, runs a model on a camera, an RTSP /
HTTP stream or a playing video. Details: [features/live-stream.md](features/live-stream.md).

## Models from outside cvlib

Score a prediction file or an ONNX file with cvlib's evaluation, to compare it with your own models:

```bash
cvlib external run results.json --task detect --ann val.json --images val/ --name their-model
```

In the GUI: *Compare* → *Evaluate an external model*. Formats and settings:
[features/external-models.md](features/external-models.md).

## 3-D scenes

```bash
cvlib scene practice                                   # a small made-up scene
cvlib scene import path/to/colmap/output --name yard   # or a transforms.json
cvlib scene estimate photos/ --name yard --queue       # find the cameras with COLMAP
cvlib scene check yard
cvlib scene ls                                         # all scenes; also: show / rm <name>
cvlib scene snapshot yard
cvlib modules add examples/scenes/nerf.py              # an own model on the practice scene
cvlib train examples/scenes/nerf.yaml --device cpu
cvlib external run renders/ --task novel_view --scene yard
cvlib external run mesh.ply --task shape --shape reference.ply
```

Formats, metrics and the viewer: [3-D scenes](features/scenes.md).

## Compare models

Mark experiments in the GUI and press *Compare selected*, or type `/compare 12 13 yolox_s_coco --export report.md` in the
terminal interface. The report ranks scores only on the same data and lists what else differs:
[features/comparison-report.md](features/comparison-report.md).

## ONNX export

```bash
uv pip install -e ".[export]"
cvlib export configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd -o rtdetr_r18vd.onnx --check
```

Every task can be exported except video object segmentation and own experiments. The file takes BGR images (0–255), or what its task needs (pairs, clips, words, key points),
and holds its preprocessing, class names and thresholds as metadata. `--check` compares ONNX Runtime with PyTorch;
`--dynamic batch` or `--dynamic size` leaves dimensions free. In the GUI, queue a job of kind *Export* and download
`model.onnx` from its page.

`cvlib/export/runtime.py` runs such a file with NumPy, OpenCV and ONNX Runtime only. Outputs per task and what to do with
them: [features/inference-export-weights.md](features/inference-export-weights.md#onnx-export).
