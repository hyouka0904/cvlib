# Semantic segmentation

Per-pixel classification: every pixel of an image gets one class or is ignored. Like detection and
classification, it uses the same model graph, recipe, trainer, scheduler, annotation tool and pipelines. On
top of these it adds class-id masks, a fixed id mapping that every stage checks, a mask editor, an mIoU
report with error pixels, and pipeline nodes that write masks and overlays.

## Purpose and scope

- Label pixels in a semantic segmentation project: polygon, brush and smart selection (Segment Anything), erase, model predictions to accept or
  reject.
- Import and export masks at the original resolution together with their class map.
- Train, evaluate, predict and pre-label with a segmenter from the CLI or the GUI.
- Run a segmenter in a pipeline that writes class masks, colour overlays and the class map.
- Still images only, one class per pixel. Tasks of their own are [panoptic segmentation](panoptic-segmentation.md) (single
  objects and areas) and [video object segmentation](video-object-segmentation.md).

## Source

| File | Role |
|---|---|
| [`cvlib/modules/segment.py`](../../../cvlib/modules/segment.py) | `SegHead`: light FPN decoder, logits resized to the input size |
| [`cvlib/detectors/segmenter.py`](../../../cvlib/detectors/segmenter.py) | `SegScores`, `SegmentationCriterion` (cross-entropy over labelled pixels), `SegmentationPostprocess` |
| [`cvlib/data/segmentation.py`](../../../cvlib/data/segmentation.py) | Mask encoding, class map (`seg_class_map`, `id_lut`, `index_to_id`), `scan_masks`, `SegmentationDataset`, joint resize, transforms |
| [`cvlib/engine/segment.py`](../../../cvlib/engine/segment.py) | `SegmentationTrainer`, `evaluate_segmenter`, confusion-matrix metrics, `segmentation.json`, `render_sample` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `SegmentationPredictor` (original-size probabilities, raw-id masks) |
| [`cvlib/annotate/semseg.py`](../../../cvlib/annotate/semseg.py) | `ClassMasks`, `SegmentationStore`: label / pending masks, readiness, snapshots, mask export and import |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel_segment` |
| [`cvlib/pipeline/seg_nodes.py`](../../../cvlib/pipeline/seg_nodes.py) | Nodes `segmentation_model` and `mask_output` |
| [`configs/models/resnet18_seg.yaml`](../../../configs/models/resnet18_seg.yaml) | Baseline graph |
| [`configs/recipes/resnet18_seg.yaml`](../../../configs/recipes/resnet18_seg.yaml), [`resnet18_seg_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_seg_synthetic_smoke.yaml) | ImageNet-initialised recipe and the CPU smoke recipe (96 px) |
| [`scripts/make_synthetic_seg.py`](../../../scripts/make_synthetic_seg.py) | Reproducible dataset: non-square images, background / square / disc (ids 1, 2, 5), unlabelled strips, blank masks |
| [`cvlib/assist/sam.py`](../../../cvlib/assist/sam.py) | `Sam`: the network of Segment Anything; `SamAssistant` in [`assistant.py`](../../../cvlib/assist/assistant.py) loads it with the first click in the editor |
| [`web/src/pages/MaskAnnotate.tsx`](../../../web/src/pages/MaskAnnotate.tsx), [`web/src/lib/semseg.ts`](../../../web/src/lib/semseg.ts) | Mask editor; polygon rasterisation, fill rules, accept / reject, mask transport |
| [`web/src/components/SegmentationReport.tsx`](../../../web/src/components/SegmentationReport.tsx), [`MaskResults.tsx`](../../../web/src/components/MaskResults.tsx) | Experiment report and sample viewer; pipeline mask results |

## Masks and the id mapping

A label mask is a single-channel 8-bit PNG the size of its image. The value of a pixel is its class's raw id.

| Layer | Values |
|---|---|
| Mask value (files, annotation store, export) | `1`…`254` = class id; `0` = not labelled (ignored); `255` reserved |
| Model output index | `0`…`C-1` = position of the class in the class map (ascending id) |
| Inside the model and loss | `IGNORE_INDEX = 255` for ignored, padded or invalid pixels |
| Palette | each class's `color` (`#rrggbb` or `#rgb`; anything else gets a fallback colour); ignored pixels are transparent or black |

"Background" is an ordinary class that the annotator paints. An unlabelled pixel is not background; it is
left out of the loss and the metrics. A VOC-style `255` ("void", object borders) is read like `0`: import
turns it into `0`, and training and the mask scan ignore it. Any other value that is not a class of the project
counts as *invalid*: it is ignored and reported.

A mask may be 8-bit grey, a palette PNG (mode `P`, as VOC ships: the palette index is the class id), grey with
alpha (the grey channel is read) or 16-bit grey with values up to 255. Colour PNGs (RGB/RGBA) are refused: they
are previews, not class ids.

The class map `[{id, name, color}]` is written in five places:

- the dataset file of a snapshot
- the checkpoint
- the run's `recipe.yaml`
- `segmentation.json`
- the pipeline's `classes.json`

`check_class_map` compares two maps wherever they meet. This happens at resume, `cvlib eval`, the pipeline
node and pre-label; a mismatch names the first index that differs.

## Baseline model

`resnet18_seg` uses the ResNet-18 nodes of `resnet18_cls` (`stem`, `res2`–`res5`, torchvision layout, so
`resnet18_imagenet_tv` weights load). Its `head` is a `SegHead`, which:

1. projects `res2`…`res5` to `width` channels,
2. merges them top-down at stride 4,
3. predicts per-pixel logits and resizes them bilinearly to the input size.

The recipe sets `num_classes` from the data. The graph opens in the Model Editor with the task
`semantic_seg`; `SegHead` is in the palette under *head*. A saved graph derives a new recipe from a
segmentation base recipe.

## Paper models: FCN and DeepLabV3

| Recipe and weights | Network | Published mIoU |
|---|---|---|
| `deeplabv3_r50_ade20k` | DeepLabV3 (Chen et al., 2017), ResNet-50 | 42.5 on ADE20K val |
| `deeplabv3_r101_voc` | DeepLabV3, ResNet-101 | 86.2 on the VOC 2012 test server |
| `fcn_r101_voc` | FCN (Long et al., 2015), ResNet-101 | 83.6 on the VOC 2012 test server |

The weights are GluonCV's (Apache-2.0) and load completely. All three use a ResNet of output stride 8: `res4` and `res5`
have stride 1 and `dilation` 2 and 4. `DeepLabV3Head` and `FCNSegHead` take an optional second input (`res4`); it feeds
an auxiliary head whose loss is added in training with `criterion.aux_weight`. A number on VOC's validation set is not
the published measurement, so the [leaderboard](evaluation-and-benchmarks.md#leaderboard) never marks it as verified.

`eval.scales` and `eval.flip` average the class probabilities over several input scales and mirrored images, as these
numbers were measured; without them evaluation is one pass. cvlib averages whole images where GluonCV slides a window.

```bash
python scripts/seg_dataset.py ade20k ADEChallengeData2016 "$CVLIB_HOME/datasets/ade20k"
python scripts/seg_dataset.py voc VOCdevkit/VOC2012 "$CVLIB_HOME/datasets/voc-seg"
cvlib eval configs/recipes/deeplabv3_r50_ade20k.yaml --weights deeplabv3_r50_ade20k --limit 20
```

## Data, resize and loss

A dataset is either a snapshot file or a folder:

- **Snapshot file:** `{"task": "semantic_seg", "ignore_value": 0, "categories": [...], "images": [{..., "mask_file"}]}`.
- **Folder** (what the export writes): `images/`, `masks/<stem>.png` and `classes.json`.

Image and mask are always resized together:

- The image uses bilinear interpolation; the mask uses nearest, so no new ids appear.
- `letterbox` (the default) pads the image with the pad colour and the mask with `IGNORE_INDEX`.
- `stretch` is also accepted; `center_crop` and `keep_ratio` are refused.

Training uses random scale, flips and optional HSV jitter (`augment.pipeline: semseg`). The criterion is
cross-entropy with `ignore_index=255`; a batch with no labelled pixel gives a zero loss that still keeps the
graph connected.

## Training, metrics and best.pt

`cvlib train` dispatches to `SegmentationTrainer` when the graph's task is `semantic_seg`. Validation runs
on the original image size: probabilities lose the letterbox padding and are resized back. Ignored pixels
count in no metric.

| Metric | Definition |
|---|---|
| `pixel_acc` | correct labelled pixels / labelled pixels |
| `mean_acc` | mean pixel recall over classes present in the ground truth |
| `mIoU` | mean IoU = TP / (TP + FP + FN) from the confusion matrix accumulated over the validation set |
| `val_loss` | cross-entropy over labelled pixels at the network input size |

A class that is absent from the ground truth **and** never predicted has no IoU (0/0) and is left out of the
mean. A class that is absent but predicted somewhere has IoU 0 and lowers the mean. `per_class[i].present`
says which classes counted, and the Experiment page explains the rule next to the table. `best.pt` is the
epoch with the highest mIoU; ties go to the lower validation loss.

The work directory adds two things:

- `segmentation.json`: metrics, per-class IoU and accuracy, confusion, mask scans of both splits and one
  entry per validation image.
- `seg_preds/<image_id>.png`: the predicted masks, up to `train.seg_samples` images (default 200).

The job view lists the report files that exist (`artifacts`), and the Experiment page requests only those.
It shows:

- val loss, mIoU, pixel accuracy and per-class IoU;
- validation samples sorted by mIoU, each opening image, ground truth, prediction and error pixels, rendered
  by `GET /api/jobs/{id}/segmentation/samples/{index}/{kind}`.

## Annotation

A project with task `semantic_seg` uses its labels as classes (ids 1…254, each with a colour). Each image has
up to two masks under `<files_dir>/masks/`:

- `<item_id>.png`: confirmed labels, `0` where nothing is labelled yet.
- `<item_id>.pending.png`: model predictions, only on unlabelled pixels.

Saving labels clears the pending pixels they cover. Accepting copies pending pixels into unlabelled ones,
and rejecting deletes them. Accepting drops pending pixels of a class deleted since pre-labelling.

A deleted class's id is never given to a new class while any mask still holds it, so its old pixels stay
*invalid* instead of turning into the new class.

**Mask editor.** Pick a class (1–9), a way to select pixels and what to do with them. A closed polygon and a smart selection
first show the pixels they would change, with a count; the brush acts when the pointer is released. Every action is one undo
step.

| Selection | How |
|---|---|
| Polygon (P) | click the corners; close it with the first point, a double click or Enter |
| Brush (B) | drag; diameter 1–200 image pixels (slider, `[` and `]`) |
| Smart (G) | click an object or drag a box around it; more clicks add parts, right-click or Alt+click leaves a part out |

| Tool or setting | Effect |
|---|---|
| Fill (F) | paints the selection with the chosen class |
| Erase (E) | sets the selection back to unlabelled (ignore) |
| Accept (A) / Reject (X) | accepts or rejects the predictions inside the selection |
| Overlap rule | *replace* paints over other classes; *keep* fills only unlabelled pixels |
| Opacity, zoom, prediction toggle (H) | change the view only |
| Undo / redo | 30 steps |
| Saving | autosave after 1.5 s, or Ctrl+S |
| Quick actions | accept all / reject all, fill unlabelled with a class, clear |

**Smart selection** uses Segment Anything ([`cvlib/assist/sam.py`](../../../cvlib/assist/sam.py), ViT-B). `POST
/api/annotate/items/{id}/assist` with `{"points": [[x, y, 1 | 0], …], "box": [x1, y1, x2, y2] | null}` (image pixels) returns
a 0/1 mask in the format below and `X-Score`, the model's own estimate of its IoU (not clipped, so it can be slightly above 1); nothing is stored. *Apply* labels the
pixels, *Keep as prediction* puts them in the pending layer for a later review. The image is encoded once (about 6 s on a
4-core CPU), later clicks take a fraction of a second; the last eight images stay in memory. The official weights (375 MB) are
downloaded on first use; `cvlib serve --sam-weights <file>` takes a local file, `--sam sam_vit_l | sam_vit_h` a larger model.
The network gives the same numbers as Meta's package for the same weights.

The mask travels zlib-compressed at full resolution (`GET/PUT /api/annotate/items/{id}/mask?layer=label|pending`).

**Readiness.** The dataset page counts images in these states:

| State | Meaning |
|---|---|
| Valid | finished, with labelled pixels |
| All-ignore | finished, nothing labelled; left out of training |
| Partial | not finished, with labelled pixels; trained only on its labelled pixels when the snapshot uses *include partial* |
| Unlabelled | nothing labelled yet |
| Pending | has predictions waiting for review |
| Invalid | holds values that are not project classes |

It also shows the pixels per class and warns about classes with no pixels.

**Pre-labelling.** `prelabel_segment` writes a pending mask at the original size. Rules:

- Confirmed pixels never change: predictions go only to unlabelled pixels, and a rerun replaces the earlier
  pending mask.
- Pixels whose top probability is below `conf` stay unlabelled.
- `mode` is `unlabeled` or `all` (all includes images in progress). Finished images are never touched.
- Unreadable images and images whose file no longer has the size recorded when it was added are skipped and
  counted (`unreadable`, `size_changed`) instead of stopping the run.

**Import and export.** `coco` (import only) paints the outlines of a COCO file (polygons or RLE): every object its class, small
objects over large ones, and everything else `background`, a class that is added when it is missing. A file with boxes only is
refused. The other format is `masks`: a ZIP with `classes.json` (classes, `ignore_value`, encoding,
image list), `masks/<image name>.png` and colour previews under `color/`. Import checks:

- every PNG must be a class-id mask (see above) the size of its image, or it is refused;
- `255` reads as `0`;
- class ids in `classes.json` must be `1`…`254`;
- classes are matched by name, so imported ids are remapped to project ids;
- values missing from `classes.json` are refused;
- every mask is checked before anything is written, so a refused import changes nothing.

## Inference and pipelines

`cvlib predict <recipe> <image or folder> --weights best.pt --output out/` writes:

- `out/masks/*.png` (raw ids, original size; images that share a name stem, such as `a.jpg` and `a.png`, get
  `a.png` and `a-2.png`)
- `out/overlay/*` (colour previews)
- `out/classes.json`

With `--save`, it also writes a JSON summary. The GUI's Inference page shows the colour overlay and the
pixel share of each class.

| Node | Inputs → outputs | Notes |
|---|---|---|
| `segmentation_model` (model) | `image` → `mask` | `recipe` + `weights` or `job`; `conf` (pixels below stay 0); checks the recipe task and the checkpoint's class map |
| `mask_output` (output) | `mask`, `image` → files | `masks/<stem>.png`, `overlay/<stem>.jpg`, optional colour masks, `masks/classes.json` (`ignore_value: 0`); `alpha` |

The template `segment-images` (images → segmenter → mask output) opens in the Pipeline Editor. The run's
results page shows each image's overlay, colour and id views, plus the class map.

## Usage

```bash
python scripts/make_synthetic_seg.py $CVLIB_HOME/datasets/synthetic_seg
cvlib train configs/recipes/resnet18_seg_synthetic_smoke.yaml
cvlib eval configs/recipes/resnet18_seg_synthetic_smoke.yaml --weights runs/<run>/best.pt --save
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --output seg_out/
cvlib annotate new shapes --task semantic_seg --labels background square disc
cvlib annotate import 1 instances.json --format coco   # outlines become class masks
cvlib annotate import 1 masks.zip --format masks   # and: cvlib annotate export 1 out.zip --format masks
cvlib pipeline template segment-images -o seg.yaml --images images/ --recipe runs/<run>/recipe.yaml \
  --weights runs/<run>/best.pt
cvlib pipeline run seg.yaml
```

## Tests

- [`tests/test_semantic_seg.py`](../../../tests/test_semantic_seg.py): hand-computed IoU / mIoU, id mapping,
  ignore, resize and padding, all-ignore batches, CLI.
- [`tests/test_semseg_annotate.py`](../../../tests/test_semseg_annotate.py): store, readiness, snapshot,
  import/export round trip, pre-label reruns.
- [`tests/test_semseg_api.py`](../../../tests/test_semseg_api.py): the whole server flow.
- [`tests/test_pipeline_semseg.py`](../../../tests/test_pipeline_semseg.py).
- Web: `web/src/lib/semseg.test.ts`, `web/src/components/SegmentationReport.test.tsx`,
  `web/src/pages/MaskAnnotate.test.tsx`.

## Related

[Model graph and tasks](model-graph.md) · [Data and training](data-and-training.md) ·
[Annotation](annotation.md) · [Pipelines](pipelines.md) · [Image classification](classification.md) ·
[Decisions D14–D15](../design/decisions.md)
