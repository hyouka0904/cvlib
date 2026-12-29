# Image classification

Single-label, multi-class image classification: one class per image. It shares the model graph, recipe,
trainer infrastructure, scheduler, annotation tool and pipelines with detection, and adds a classifier head,
a class map that every stage checks, a classification report and pipeline nodes that classify whole images or
detection crops.

## Purpose and scope

- Train, evaluate, predict and pre-label with a classifier from the CLI or the GUI.
- Label whole images in a classification project (classes are the project's image tags).
- Classify each detection of a detector in a pipeline (detect → crop → classify), with every class linked
  back to its box in original image coordinates.
- Still images with one class each. Images with several classes: [Multi-label classification](multi-label.md).

## Source

| File | Role |
|---|---|
| [`cvlib/modules/classify.py`](../../../cvlib/modules/classify.py) | `GlobalPool` (avg / max / avgmax) and `ClassifierHead` graph components |
| [`cvlib/detectors/classifier.py`](../../../cvlib/detectors/classifier.py) | `ClassScores`, `ClassificationCriterion` (cross-entropy, label smoothing), `ClassificationPostprocess` |
| [`cvlib/data/classification.py`](../../../cvlib/data/classification.py) | Class map (`class_map`, `check_class_map`, `ClassMapError`), `ClassificationDataset`, transforms, loader |
| [`cvlib/engine/classify.py`](../../../cvlib/engine/classify.py) | `ClassificationTrainer`, `classification_report`, `evaluate_classifier`, `confusion_matrix` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `ClassifierPredictor`, `resolve_classes` |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | The `classify` task and its compatibility checks |
| [`cvlib/annotate/classes.py`](../../../cvlib/annotate/classes.py), [`prelabel.py`](../../../cvlib/annotate/prelabel.py) | Classification projects, readiness counts, snapshots, `prelabel_classify` |
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop_detections`, nodes `crop`, `classification_model`, `image_output` |
| [`cvlib/viz.py`](../../../cvlib/viz.py) | `draw_classification`, `draw_box_classifications` |
| [`configs/models/resnet18_cls.yaml`](../../../configs/models/resnet18_cls.yaml) | Baseline graph (torchvision ResNet-18 layout) |
| [`configs/recipes/resnet18_cls.yaml`](../../../configs/recipes/resnet18_cls.yaml), [`resnet18_cls_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_cls_synthetic_smoke.yaml) | ImageNet-initialised recipe (224 px) and CPU smoke recipe (64 px) |
| [`scripts/make_synthetic_cls.py`](../../../scripts/make_synthetic_cls.py) | Reproducible colour dataset (red / green / blue) and detection scenes |
| [`web/src/components/ClassificationReport.tsx`](../../../web/src/components/ClassificationReport.tsx), [`ImageResults.tsx`](../../../web/src/components/ImageResults.tsx) | Experiment report; still-image pipeline results |

## Baseline model

`resnet18_cls` is a graph: `stem` and `res2`–`res5` (basic blocks, torchvision layout), `pool`
(`GlobalPool`) and `head` (`ClassifierHead`). The node ids match cvlib's ResNet backbones, so the
`resnet18_imagenet_tv` source loads torchvision ImageNet weights through the `torchvision_resnet_cls`
converter (outputs match torchvision exactly). The recipe sets `num_classes` from the data, so the 1000-way
`fc` is skipped as a shape mismatch when fine-tuning. Any backbone feature map can feed `ClassifierHead`
(it pools itself when given a feature map); the graph editor offers both components under *head* and *neck*.

`resnet34_cls`, `resnet50_cls` and `resnet101_cls` are the larger ResNets with the same node ids.

## ImageNet classifiers with published accuracy

`resnet18_imagenet`, `resnet34_imagenet`, `resnet50_imagenet` and `resnet101_imagenet` are whole 1000-class classifiers
with the weights of *ResNet strikes back* (Wightman et al., 2021, procedure A1; Apache-2.0): 71.5, 76.4, 80.4 and 81.5 %
top-1 at 224 px. They work without training, and their backbones (`resnet50_a1_in1k_backbone`, ...) start other models.

```bash
cvlib predict configs/recipes/resnet50_imagenet.yaml photo.jpg --weights resnet50_a1_in1k
cvlib eval configs/recipes/resnet50_imagenet.yaml --weights resnet50_a1_in1k   # needs ImageNet val
```

The validation set is a folder with one sub-folder per WordNet id (`$CVLIB_HOME/datasets/imagenet/val/n01440764/...`). The
published numbers depend on the resize, so the recipes set `input.crop_ratio: 0.95` and `input.interpolation: bicubic`
(Pillow's antialiased resize; also `bilinear`, and `linear`, the default, OpenCV's).

## Class map

The class map is the list `[{id, name}]` of the dataset's categories sorted by category id. Output index `k`
of the network is entry `k`. The same list is stored in:

- the checkpoint (`classes`, next to the weights),
- the run's `recipe.yaml` (`classes`, `class_names`, `num_classes`) and `run_info.json`,
- the classification report (`classes`).

`check_class_map(expected, found, where)` compares two maps and raises `ClassMapError` naming the first index
that differs (and noting when only the order differs). It runs when training resumes, when `cvlib eval`
scores a checkpoint on a dataset (exit code 2), when a pipeline node loads a classifier, and when pre-label
maps model classes to project tags (by id and name, then by name; unknown classes are listed).

## Data

`ClassificationDataset` reads either a COCO-style file whose annotations carry only `category_id` (as written
by classification snapshots, `"task": "classify"`) or a folder with one sub-folder per class. Images with no
label or more than one label are skipped and counted in `skipped` (`unlabeled`, `multiple`); a detection file
is refused. Training uses a random resized crop, flips and optional HSV jitter (`augment.pipeline: classify`);
validation and inference resize with `input.resize`: `center_crop` (the default; `input.crop_ratio` 0.875 and `input.interpolation: linear` unless set), `stretch`
or `letterbox`. `keep_ratio` is refused for classifiers (no fixed input size), and `center_crop` is refused for
detection and segmentation models (it cuts off boxes).

## Training, evaluation and best.pt

`cvlib train` dispatches to `ClassificationTrainer` when the recipe's graph has the `classify` task. Each
validation writes `top1`, `macro_f1`, `val_loss` (and `top5` with more than five classes) to
`metrics.jsonl`, and `classification.json` with the full report:

| Field | Content |
|---|---|
| `metrics` | `top1`, `macro_f1`, `val_loss`, optional `top5` |
| `per_class` | support, predicted, precision, recall, F1 per class |
| `confusion` | `confusion[true][pred]` counts |
| `predictions` | per image: `true`, `pred`, `score`, `true_score`, `top`, `file`, `image_id` |
| `epoch`, `best_epoch`, `val_counts`, `train_counts` | when written by the trainer |

`best.pt` is the epoch with the highest top-1; ties go to the lower validation loss. `cvlib eval` prints the
same report (`--save` also writes `classification.json`); `cvlib predict` classifies one file or a folder.

## Annotation and pre-labelling

A project created with task `classify` (`cvlib annotate new --task classify`, or the GUI's new-project
dialog) uses its image tags as classes; only tag annotations are accepted. An image counts as labelled when
it is finished (done or reviewed) and has exactly one accepted class. The readiness card and the training
dialog show how many images are labelled and how many are left out because they are unlabelled, only have a
pending prediction, have several classes, are not finished, or are videos. Snapshots split per class.

`prelabel` with a classifier writes one pending tag per image with its confidence and top classes. Images that
already have an accepted class are never touched; earlier model predictions are replaced. In the annotation
tool, 1–9 picks a class, A accepts the suggestion, X rejects it and Enter finishes the image (only with
exactly one class). The `analyze` mode is detection-only and is refused. Tags of a class removed from the
project count as no class everywhere.

**One folder per class** (format `folders`): `zebra/0001.jpg` has the class `zebra`, and so has `train/zebra/0001.jpg`. Images the
dataset does not hold yet are added; those it holds already, compared by content and whatever their name, only get the class.
Images in no folder are left out and counted. In the GUI: *Import labels* with a ZIP, or *Add images* from a folder of the computer
with *The sub-folders are the classes*; there, and in the CLI, the files stay where they are:

```bash
cvlib annotate new animals --task classify --labels zebra giraffe
cvlib annotate import 1 path/to/folders --format folders     # or a ZIP, whose images are copied
cvlib annotate export 1 classes.zip --format folders         # finished images with exactly one class
```

Export and import also use the classification file layout above (`"task": "classify"`, one `category_id` per
annotation, no boxes); export with `format=coco` gives a file `ClassificationDataset` reads directly. Import
matches images by file name and classes by name (adding missing classes); pending predictions stay pending. YOLO,
VOC and MOT are refused for classification projects, and a file with boxes is refused on import.

## Pipelines

| Node | Inputs → outputs | Notes |
|---|---|---|
| `crop` (transform) | `image`, `detections` → `crops` | `padding`, `min_size`, `max_crops`; boxes clipped to the image |
| `classification_model` (model) | `image` or `crops` (exactly one) → `classifications` | `recipe` + `weights` or `job`; `top_k`, `batch` |
| `image_output` (output) | `frames` → one image file per input image | named after the source image |

Crops keep their detection index, so each class maps back to its box in original pixels. A box is skipped
with a reason (`invalid`, `outside`, `empty`, `small`, `limit`); frames without detections give an empty
result. `json_output` writes `classification` for whole-image classification or `objects` for crops: each
detection with `box`, `det_label`/`det_name`/`det_score` and either `cls_label`/`cls_name`/`cls_score`/
`cls_top`/`crop_box` or `skip_reason`. Templates: `classify-images` (images → classifier → overlay / JSON) and
`detect-classify` (images → detector → crop → classifier → overlay / JSON), with the detector and classifier
weights chosen separately. The result page lists each image with its overlay and a table linking every box
(numbered as on the overlay) to its class.

## Usage

```bash
python scripts/make_synthetic_cls.py $CVLIB_HOME/datasets/synthetic_cls --scenes 160
cvlib train configs/recipes/resnet18_cls_synthetic_smoke.yaml
cvlib eval configs/recipes/resnet18_cls_synthetic_smoke.yaml --weights runs/<run>/best.pt
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --save classes.json
cvlib pipeline template detect-classify -o dc.yaml --images scenes/val --recipe det.yaml --weights det.pt \
  --classifier-recipe runs/<run>/recipe.yaml --classifier-weights runs/<run>/best.pt
cvlib pipeline run dc.yaml
```

## Tests

[`tests/test_classification.py`](../../../tests/test_classification.py) (converter, metrics with known answers,
dataset, CLI, class-map mismatch, GUI inference), [`tests/test_classification_annotate.py`](../../../tests/test_classification_annotate.py),
[`tests/test_pipeline_classify.py`](../../../tests/test_pipeline_classify.py), the classification flow in
[`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py); web: `web/src/lib/classify.test.ts`.

## Related

[Model graph and tasks](model-graph.md) · [Data and training](data-and-training.md) ·
[Annotation](annotation.md) · [Pipelines](pipelines.md) · [Decisions D12–D13](../design/decisions.md)
