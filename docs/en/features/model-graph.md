# Model graphs, components and recipes

How cvlib describes a model: registered **components** wired into a **graph** (YAML), plus a **recipe**
(YAML) that adds everything outside the structure. Every other feature (training, the component editor,
inference, pipelines) builds models through this layer.

## Purpose and scope

- A model structure is data, not code: a list of named nodes, each a registered component with
  validated arguments. The component editor in the GUI edits the same YAML.
- Validation is static. Each component declares how its output shape follows from its input shapes, so
  a graph is checked (wiring, argument types, channel and stride compatibility, task fit) before any
  tensor is allocated, and every error names its node.
- Parameters live under `nodes.<node_id>.*`, so official checkpoints map by renaming prefixes
  (see [Inference, export and weights](inference-export-weights.md)).
- Out of scope: losses, label assignment and postprocessing are not graph nodes. The recipe names them
  (see [Detectors](detectors.md)).

## Source

| File | Role |
|---|---|
| [`cvlib/core/registry.py`](../../../cvlib/core/registry.py) | `Registry` and the global registries: `MODULES`, `CRITERIA`, `POSTPROCESS`, `TRANSFORMS`, `DATASETS`, `TRACKERS`, `PIPELINE_NODES` |
| [`cvlib/core/schema.py`](../../../cvlib/core/schema.py) | `Args` (pydantic base for component arguments) and `width_field` / `depth_field` for scaled values |
| [`cvlib/core/config.py`](../../../cvlib/core/config.py) | `load_recipe`, `parse_overrides`, `set_by_path` |
| [`cvlib/graph/spec.py`](../../../cvlib/graph/spec.py) | `GraphSpec`, `NodeSpec`, `Scale`, `load_graph_spec` |
| [`cvlib/graph/shapes.py`](../../../cvlib/graph/shapes.py) | `Shape`: channels + stride (a `Fraction`) + kind |
| [`cvlib/graph/validate.py`](../../../cvlib/graph/validate.py) | `resolve` → `ResolvedGraph`; `GraphError` with `Issue(node, message)` |
| [`cvlib/graph/model.py`](../../../cvlib/graph/model.py) | `GraphModel`, `build_graph_model` |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | `TASKS`, `check_graph`, `check_compatibility`, `check_recipe` |
| [`cvlib/modules/`](../../../cvlib/modules/) | the components; importing `cvlib.modules` registers them all |
| [`cvlib/api.py`](../../../cvlib/api.py) | `graph_spec_from_recipe`, `detector_from_recipe`, `load_pretrained` |
| [`configs/models/`](../../../configs/models/), [`configs/recipes/`](../../../configs/recipes/) | built-in graphs and recipes |

## From files to a model

```mermaid
flowchart LR
  R[recipe YAML] -->|load_recipe| RC[recipe dict]
  RC -->|model, scale, num_classes, graph_overrides| GS[GraphSpec]
  G[graph YAML] -->|load_graph_spec| GS
  GS -->|resolve| RG[ResolvedGraph<br/>validated args, shapes, order]
  RG -->|GraphModel| M[nn.Module]
  RC -->|criterion, postprocess, input| D[Detector]
  M --> D
```

`graph_spec_from_recipe` loads `recipe["model"]`, applies the `scale` preset, sets `num_classes` on the head
(`head_node`, else the graph's first output) and merges `graph_overrides` (`{node_id: {arg: value}}`).

## Graph files

```yaml
name: yolox
task: detect                      # a key of cvlib.tasks.TASKS
scale: {depth: 0.33, width: 0.50} # default multipliers
scales: {tiny: {depth: 0.33, width: 0.375}, s: {depth: 0.33, width: 0.50}}
inputs: [{id: image, channels: 3}]
nodes:
  - {id: stem, type: Focus, in: [image], args: {out_ch: 64, k: 3}, group: backbone}
  - {id: head, type: YOLOXHead, in: [C3_p3, C3_n3, C3_n4], args: {num_classes: 80}, group: head}
outputs: [head]
layout: {}                        # editor positions only; no effect on the model
```

- Nodes refer to their inputs by id, never by position, so inserting a node does not rewire the others.
- Arguments declared with `width_field` / `depth_field` are written for width = depth = 1.0 and multiplied
  by the active scale during resolution.
- `group` is used by the editor and by the trainer (`optim.group_lr_mult`, `train.freeze_nodes` take node
  ids; group multipliers apply per group).

## Components

A component is an `nn.Module` registered in `MODULES`:

```python
@MODULES.register("Conv", category="layer")
class Conv(nn.Module):
    Args = ConvArgs        # an Args subclass; unknown keys are rejected
    ports_in = 1           # or "*" for one or more inputs
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConvArgs) -> list[Shape]:
        check_kernel(args.k, args.s)  # an even kernel at stride 1 would shrink the map
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvArgs): ...
```

- `Shape` holds channels and stride relative to the input image, so validation does not depend on the
  input resolution. Heads return shapes with another `kind` (e.g. `head_output`, `proto`); `GlobalPool` returns a `vector`.
- A class with `uses_targets = True` (the DETR decoders, for denoising queries) also receives `targets`
  and `image_size` in `forward`.
- Components come from [`cvlib/modules/`](../../../cvlib/modules/): `layers.py` (Conv, Focus, CSPLayer, SPP,
  Upsample, Concat, and Pick for one output of a component with several), `resnet.py`, `yolox.py`, `yolox_seg.py`, `rtdetr.py`, `dfine.py`, `fcos.py`, `rtmdet.py`,
  `temporal.py` (`SkeletonEmbed`, `TemporalConv` for keypoint sequences).

- Classes of the user's own files are components too: [Own modules](own-modules.md).

## Tasks

`TASKS` in [`cvlib/tasks.py`](../../../cvlib/tasks.py) is the single place that says what a task needs:

| Task | IoU types | Primary metric (`best.pt`) | Reserved components |
|---|---|---|---|
| `detect` | `bbox` | `AP` | any criterion / postprocess / head not claimed by another task |
| `instance_seg` | `bbox`, `segm` | `mask_AP` | `YOLOXSegCriterion` or `MaskRCNNCriterion`, `YOLOXSegPostprocess` or `MaskRCNNPostprocess`, augment pipeline `seg`, head `YOLOXSegHead` or `MaskRCNNHead` |
| `classify` | none (image-level) | `top1` | `ClassificationCriterion`, `ClassificationPostprocess`, augment pipeline `classify`, head `ClassifierHead` ([details](classification.md)) |
| `semantic_seg` | none (pixel-level) | `mIoU` | `SegmentationCriterion`, `SegmentationPostprocess`, augment pipeline `semseg`, head `SegHead` ([details](semantic-segmentation.md)) |
| `keypoint` | none (top-down, per instance) | `PCK` | `KeypointCriterion`, `KeypointPostprocess`, augment pipeline `keypoint`, head `KeypointHead` or `DeconvKeypointHead` (`num_keypoints` from the skeleton); no multi-scale training ([details](keypoint-estimation.md)) |
| `action` | none (windows of tracks) | `macro_f1` | augment pipeline `action`, input layer `SkeletonEmbed`; shares `ClassificationCriterion`, `ClassificationPostprocess` and `ClassifierHead` with `classify`; needs a `sequence` section ([details](action-recognition.md)) |

The newer tasks are in `TASKS` too, each with its kit ([Task kits](task-kits.md#tasks)).

- `check_graph(spec)` checks the graph's output node against its task.
- `check_compatibility(task, recipe)` checks criterion, postprocess and augmentation.
- `check_head(spec, recipe)` refuses a criterion or postprocess made for another head of the same task (for example
  `MaskRCNNCriterion` with a `YOLOXSegHead`), when a recipe is derived in the GUI and when a job is queued.
- `check_recipe(recipe, kind)` adds data checks (for example polygon coverage for instance segmentation, or a
  detection dataset given to a classifier and the reverse) and is what the scheduler runs before it queues a
  job.

## Recipes

A recipe holds data, augmentation, criterion, postprocess, optimizer, schedule and training settings
(example: [`configs/recipes/yolox_synthetic_smoke.yaml`](../../../configs/recipes/yolox_synthetic_smoke.yaml)).

- `load_recipe(path, overrides)` applies `key.path=value` overrides (values parsed as YAML), resolves the
  path keys `model`, `ann_file`, `img_dir`, `path` against the recipe's folder, expands `${VAR}`
  (`${CVLIB_HOME}` defaults to `~/.cvlib`) and stores `_recipe_path`.
- The same override syntax is used by the CLI (`--set`), the scheduler, sweeps and the GUI.
- An entry of a list is addressed by its position or name: `losses.focal.weight=0`
  ([own losses](own-training.md)). Values below `args` are never taken for paths.

## Example

```python
import torch

import cvlib.modules  # noqa: F401  (registers the components)
from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve

spec = load_graph_spec("configs/models/yolox.yaml").with_scale("tiny")
print(resolve(spec).node("head").in_shapes)        # channels and strides of the three head inputs
model = build_graph_model(spec)                     # GraphModel; parameters under nodes.<id>.*

try:
    resolve(spec.override_args({"head": {"hidden": "x"}}))
except GraphError as e:
    print(e.issues[0])                              # [head] argument 'hidden': Input should be a valid integer ...

recipe = load_recipe("configs/recipes/yolox_synthetic_smoke.yaml", ["train.batch=4"])
detector = detector_from_recipe(recipe).eval()
print(detector.predict(torch.zeros(1, 3, 256, 256))[0].boxes.shape)
```

From the command line: `cvlib graph configs/models/yolox.yaml --scale s --summary`.

## Errors

- `GraphError(issues)` from `resolve`: every problem found, each with the node id where there is one
  (duplicate id, unknown component type, unknown input or output id, cycle, wrong number of inputs, bad
  argument, shapes the component's `infer_shape` rejects).
- A task mismatch is not a `GraphError`: `check_graph` returns it as `(node id, message)` pairs, which the
  editor (`POST /api/graph/validate`) and `check_recipe` report.
- `KeyError` from `GraphSpec.with_scale` (unknown preset) and `override_args` (unknown node id).
- `load_graph_spec` raises `ValueError` for a file that is no graph (no YAML, no `nodes`, a wrong key).
- `load_recipe` raises `ValueError` for a file that is no recipe and for an override without `=`, and `KeyError` when a path
  crosses a value that is not a mapping. A recipe without a `model` section is a `ValueError` where the model is needed.

## Tests

[`tests/test_graph.py`](../../../tests/test_graph.py), [`tests/test_recipes.py`](../../../tests/test_recipes.py)
(every built-in recipe resolves), [`tests/test_editor_api.py`](../../../tests/test_editor_api.py) (editor
endpoints), and the per-model tests listed in [Detectors](detectors.md).

## Extending

- **New component:** add an `Args` subclass and a module class with `ports_in`, `ports_out` and
  `infer_shape`, register it in `MODULES` in a file under `cvlib/modules/`, and import that file from
  `cvlib/modules/__init__.py`. It then appears in the editor's palette (`GET /api/components`).
- **New task:** add a `Task` to `TASKS` and claim its criteria, postprocesses, augment pipelines and heads.

## Related

[Detectors](detectors.md) · [Training](data-and-training.md) · [Server and GUI](server-and-gui.md) (component
editor) · [Architecture](../architecture.md)
