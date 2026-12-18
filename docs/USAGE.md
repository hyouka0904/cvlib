# Using cvlib

The full reference behind the [README](../README.md): every command, the GUI, the
annotation shortcuts and the ONNX outputs.

- [Data and weights](#data-and-weights)
- [Models and graphs](#models-and-graphs)
- [Training and evaluation](#training-and-evaluation)
- [Experiment queue](#experiment-queue)
- [Web GUI](#web-gui)
- [Annotation](#annotation)
- [Component editor](#component-editor)
- [Instance segmentation](#instance-segmentation)
- [ONNX export](#onnx-export)

## Data and weights

Datasets, weights, runs and the database live outside the repository, under
`$CVLIB_HOME` (default `~/.cvlib`). Recipes refer to it as `${CVLIB_HOME}`.

```bash
cvlib weights list                    # registered weight sources and whether they are cached
cvlib weights fetch yolox_s           # download and check the SHA-256 (also happens on first use)
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic   # tiny dataset for CPU smoke runs
python scripts/voc_to_coco.py ~/data/VOCdevkit ~/.cvlib/datasets/voc        # Pascal VOC 07+12 to COCO json
python scripts/make_coco_subset.py instances_val2017.json val_500.json --num 500   # a smaller COCO split
```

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
| YOLOX-Seg (instance seg.) | nano … x | `yolox_s_seg_coco`, `yolox_seg_synthetic_smoke` | none (cvlib baseline; see [Instance segmentation](#instance-segmentation)) |

Every family also has a `*_synthetic_smoke` recipe that trains on the synthetic
dataset in seconds on a CPU.

## Training and evaluation

```bash
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
cvlib train configs/recipes/yolox_s_coco.yaml --set train.batch=32 optim.lr=0.01   # override any key
cvlib train ... --resume runs/x/last.pt

# Linux, several GPUs
torchrun --standalone --nproc_per_node=2 -m cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s

cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s            # COCO metrics
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --errors   # + where the AP50 goes
cvlib eval ... --save benchmarks/results/local/yolox_s.json               # a record for `cvlib report`

cvlib bench configs/recipes/yolox_s_coco.yaml --save benchmarks/results/local   # params, GFLOPs, latency
cvlib report benchmarks/results --output benchmarks/TABLE.md

cvlib predict configs/recipes/yolox_s_coco.yaml image.jpg --weights yolox_s --output out.jpg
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

## Experiment queue

Jobs (train, eval, bench, predict, export, prelabel) wait in a database and start
by priority on free GPUs. Jobs are separate processes: they survive a scheduler
restart, and interrupted training resumes from its last checkpoint.

```bash
cvlib queue add configs/recipes/yolox_s_voc.yaml --gpus 1
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue sweep configs/recipes/yolox_s_voc.yaml --grid optim.lr=0.005,0.01 train.batch=16,32
cvlib queue run         # Ctrl+C stops the scheduler and leaves running jobs alone
cvlib queue ls          # also: show / log / pause / resume / cancel <id>
```

## Web GUI

```bash
uv pip install -e ".[server]"
cd web && npm ci && npm run build && cd ..
cvlib serve             # http://127.0.0.1:8765, API docs at /docs
```

- The server runs the scheduler too. `--reserve 0` keeps GPU 0 free for GUI inference.
- There is no login yet: keep the default `127.0.0.1`, or reach a remote machine over an SSH tunnel.
- Frontend development: `npm run dev` in `web/` next to `cvlib serve` (Vite proxies `/api`).
- A guided tour starts on the first visit (desktop only). *Skip tour* or Esc ends it for good; arrow keys step through it, and Settings → *Start the tour* or the command palette runs it again.
- Ctrl+K opens the command palette on every page.

## Annotation

Projects hold labels (with attributes) and tags; datasets hold images and
videos, uploaded or referenced in place from a folder the server can read.

```bash
cvlib annotate new traffic --labels car person bike     # project 1 with dataset 1
cvlib annotate add-images 1 /data/traffic/images        # images and videos, referenced in place
cvlib annotate import 1 labels.zip --format yolo        # coco / yolo / voc; --polygons keeps COCO polygons
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --conf 0.4
cvlib prelabel ... --mode analyze                       # mark false positives and missed boxes
cvlib annotate snapshot 1 --val 0.2                     # freeze finished items into train / val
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
- **Snapshots** keep the frames of one video in one split.

### Shortcuts

| Keys | Action |
| --- | --- |
| drag · drag a box · drag a handle | draw · move · resize |
| B / G | box / polygon tool |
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
| P · O · E | play / pause · end the selected track here · next frame with an error |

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
   with *Keep polygon segmentations as polygons*. Mark images done.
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
- a graph whose output head does not match its task;
- ONNX export of a seg model.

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

## ONNX export

```bash
uv pip install -e ".[export]"
cvlib export configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd -o rtdetr_r18vd.onnx --check
```

The graph takes `images` (float32 `[B, 3, H, W]`, BGR, 0–255) and normalises
them itself. `--check` compares onnxruntime with PyTorch.

| Family | Outputs |
| --- | --- |
| YOLOX | raw `predictions` (cxcywh, objectness, class probabilities); NMS left to the runtime |
| RT-DETR, D-FINE | `labels`, `boxes` (xyxy pixels), `scores`; no NMS needed |
| FCOS, RTMDet | `boxes` (xyxy pixels) and per-class `scores` for every point, before thresholding and NMS |
| YOLOX-Seg | not supported yet (refused) |
