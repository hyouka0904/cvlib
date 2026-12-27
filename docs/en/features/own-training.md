# Own training

Your own losses and metrics in the built-in tasks, and whole experiments that are no built-in task: your dataset, training
step, optimizers and evaluation, with cvlib's queue, checkpoints, curves, reports and comparisons.

## Purpose and scope

| You want | You write | In the recipe |
|---|---|---|
| another loss for a built-in task | a function or class | `losses:` |
| another number in every evaluation | a function or class | `metrics:` |
| something that is no built-in task | a class with a `training_step` | `experiment:` |

- The code stands in your own files, added like [own modules](own-modules.md): `cvlib modules add my_file.py`. The same rules hold
  for the copy that each run keeps, for code from elsewhere, and for servers that other machines can reach.
- One batch can be tried before a training waits in the queue ([below](#try-one-batch)).
- Limits: an experiment trains on one GPU, and cannot be exported or measured for speed. A run cut into steps is saved at its
  evaluations, not in between.

## Tutorial: an own loss

`my_losses.py`:

```python
import torch.nn.functional as F


def focal(logits, labels, gamma=2.0):
    ce = F.cross_entropy(logits, labels, reduction="none")
    return ((1 - (-ce).exp()) ** gamma * ce).mean()
```

```bash
cvlib modules add my_losses.py
```

```yaml
# in the recipe of a classifier
losses:
  - criterion                                          # the recipe's own loss stays
  - {type: my_losses.focal, weight: 0.5, args: {gamma: 3}}
```

Without `criterion` in the list your loss takes its place. Every term has a curve of its own (its value times its weight; together
they are `loss`). In the graphical interface: *New experiment* → *Losses* → *Add a loss of my own*. On the command line:

```bash
cvlib train recipe.yaml --set "losses=[criterion, {type: my_losses.focal, weight: 0.5}]"
cvlib train recipe.yaml --set losses.focal.weight=0      # one entry of the recipe's list, by its name; 0 switches it off
```

[`examples/own_training/losses.py`](../../../examples/own_training/losses.py) has one for classification, segmentation and detection.

## Losses and metrics

### Entries

| Key | Meaning |
|---|---|
| `type` | `<file>.<name>` (`<folder>.<file>.<name>`), or `criterion` in `losses` |
| `args` | arguments of the function, or of the class's constructor |
| `weight` | losses: a number, default 1 |
| `better` | metrics, required: `higher` or `lower` |
| `name` | name of the curve; default: the function's |
| `node` | id of a node of the model graph: the function gets its output instead of the model's |

### What the function gets

The first argument is the output of the model. The others are filled by their names:

| Name | Value |
|---|---|
| a target of the task (table below) | the batch as one tensor `[B, …]`; a list where the images differ in shape or number |
| `targets` | all targets: a list with a dictionary per image |
| any other name without a default | the target, if the task has only one, else `targets` |
| `images` | the batch as the model gets it, before normalisation |
| `image_size`, `epoch`, `step`, `progress` (0 to 1), `model` | as they say |
| `predictions` | metrics of tasks with boxes: the final detections |

| Task | Output of the model | Targets |
|---|---|---|
| Classification | `[B, classes]` | `labels` |
| Semantic segmentation | `[B, classes, H, W]` | `mask`, 255: no label |
| Detection | the raw output of the head (`preds` for YOLOX) | `boxes`, `labels` |
| Others | what the head gives | the trial prints the names and shapes |

- A loss returns one number, or a dictionary: with a key `loss` that is minimised and the rest is only logged, otherwise the sum is.
- Own losses run in 32-bit precision. A class that is an `nn.Module` may have parameters; they are trained and saved.
- A metric returns a number for the batch, or one per image; the average over the images is reported. Not finite numbers are left
  out. A metric over the whole set is a class:

```python
class Calibration:
    def __init__(self, bins=10): ...
    def update(self, logits, labels): ...   # every batch, arguments as above
    def compute(self): return error         # a number or a dictionary
```

Own metrics appear in the curves, in the report and in the result files. The best checkpoint is still chosen by the task's metric.

Three evaluations differ:

- **Video classification** runs several clips of each video. A metric is called once per video with one row for all clips: the
  logarithm of their mean probabilities (`softmax` gives the mean again). `images` holds the clips.
- **Video object segmentation** follows whole videos through parts of the model, and semantic segmentation with `eval.flip` or
  `eval.scales` averages several runs: a recipe with own metrics is refused there. Own losses work.
- **Anomaly detection** with PatchCore is not trained by a loss: only metrics.

## Tutorial: an own experiment

```python
import torch
from cvlib.experiment import Experiment


class Regression(Experiment):
    metrics = {"mse": "lower"}                    # which way is better; the first one chooses best.pt

    def __init__(self, width=64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))

    def dataset(self, split, data):               # "train" or "val"; data: what the recipe says for it
        x = torch.linspace(-3, 3, 200 if split == "train" else 50)[:, None]
        return torch.utils.data.TensorDataset(x, x.sin())

    def training_step(self, batch):
        x, y = batch
        return ((self.net(x) - y) ** 2).mean()

    def validation_step(self, batch):
        x, y = batch
        return {"mse": ((self.net(x) - y) ** 2).mean()}
```

```bash
cvlib modules add regression.py
cvlib modules recipe regression.Regression    # writes user/recipes/Regression.yaml
cvlib try <that file>
cvlib queue add <that file>
```

*My modules* (Components page) has a button *Make a recipe* for it. From there on it is an experiment like any other: pause, resume,
curves, report, comparison.

[`examples/own_training/curves.py`](../../../examples/own_training/curves.py) has two: a network that learns a picture, and a picture
made of blobs whose number changes, with two optimizers. [`examples/scenes/nerf.py`](../../../examples/scenes/nerf.py) learns a scene from
photos ([3-D scenes](scenes.md#own-models)).

## Experiments

### The class

Derive from `cvlib.experiment.Experiment`, or from `nn.Module` alone. Only `training_step` is needed.

| Method | Meaning |
|---|---|
| `dataset(split, data)` | a PyTorch dataset, an iterable one, or a `DataLoader`; `None`: no data |
| `collate(items)` | a batch from items; default: PyTorch's |
| `setup()` | before a training, on its device; not before an evaluation, so layers belong in `__init__` |
| `optimizers()` | an optimizer or `{name: optimizer}`; default: the recipe's `optim` |
| `training_step(batch)` | the loss, as above. `None` leaves the step out |
| `training_step(batch, optimizer)` | with several optimizers: called for each in every step, with its name. Only its parameters get gradients |
| `after_step(optimizers)` | after every step, without gradients |
| `validation_step(batch)` | metrics of a batch, averaged over the samples |
| `evaluate(loader)` | instead: metrics over the whole set, with pictures, tables and files |
| `predict(image)` | for `cvlib predict` and the inference page: RGB bytes in, a dictionary out |

`self.run` has `recipe`, `device`, `seed`, `epoch`, `step`, `steps`, `progress`, `work_dir`. Batches are on the device already.

`evaluate` may return, beside its metrics:

```python
{"psnr": 31.2,
 "images": [{"name": "view 1", "image": picture, "score": 31.0, "note": "..."}],   # RGB, [H, W, 3] or [3, H, W]
 "tables": [{"title": "Views", "columns": ["view", "psnr"], "rows": [["1", 31.0]]}],
 "files": {"scene.ply": data}}                                                      # bytes, a path, or a function(path)
```

### The recipe

```yaml
experiment: regression.Regression
args: {width: 128}                # of __init__; text in them is never taken for a path
data:
  train: {root: ../data/a}        # given to dataset(); paths under root, path, img_dir, ann_file, list, ... are relative to the recipe
  val: {root: ../data/b}
  num_workers: 4                  # default 0
train: {batch: 32, seed: 0}       # accumulate, amp (default off), clip_grad, ema, save_interval, log_interval
schedule: {epochs: 20}            # with type (cosine, ...) it scales the learning rates, without it they stay
optim: {type: AdamW, lr: 0.001}   # when the class has no optimizers(); no weight_decay unless you write one
```

`train: {steps: 30000, eval_steps: 1000}` counts in steps instead of epochs: the training is cut into pieces, each followed by a
checkpoint and an evaluation.

### Parameters that come and go

```python
from cvlib.experiment import resize_parameter

def after_step(self, optimizers):
    if self.run.step % 100 == 0:
        keep = torch.arange(len(self.points), device=self.points.device)[self.opacity[:, 0] > 0.01]
        new = self.points[keep[:10]] + 0.01
        source = torch.cat([keep, torch.full((len(new),), -1, device=keep.device)])   # the old row of each new one, -1: none
        resize_parameter(optimizers, self.points, torch.cat([self.points[keep], new]), source)
```

The optimizer's memory moves along. Checkpoints hold parameters with the size they have; loading adapts the first dimension.

### Scores of the samples

With one number per sample cvlib can say whether two models differ by more than the choice of test samples
([experiment design](experiment-design.md#the-table)). `validation_step` may return a tensor with one value per sample instead of a mean:

```python
def validation_step(self, batch):
    x, y = batch
    return {"mse": ((self.net(x) - y) ** 2).mean(1)}      # [B]
```

`evaluate` may add `"scores"`: a dictionary from the name of a sample to its value of the first metric, or a list in the order of the
validation set.

### Analysing an experiment

The [model analysis](model-analysis.md) works for an experiment too:

- The [preview, the exploration of the data and the profile](data-exploration.md) need nothing either; exploring needs a picture
  in each sample. [LoRA](fine-tuning.md#lora) works with a `lora` section, a [teacher](fine-tuning.md#distillation) in your code.
- Heat maps and feature maps need nothing. They use the networks that `predict` and `evaluate` call.
- Comparison pictures: `images` of `evaluate` may also have `"input"` and `"truth"`, pictures like `"image"`.
- Robustness: pass every picture that goes *into* the model through `as_input`, and keep the target as it is:

```python
from cvlib.imageio import as_input

def __getitem__(self, i):
    clean = read(self.files[i])                          # bytes, [H, W, 3]
    given = as_input(clean, self.files[i].name)          # disturbed while a robustness analysis runs, else unchanged
```

### Resuming

A paused or failed run goes on from its last checkpoint and gives the same numbers as an uninterrupted one: weights, optimizers and
random numbers are in the checkpoint, and every epoch draws its batches from its own seed. Whatever else decides the course of the
training must be a parameter, a buffer (`register_buffer`) or in `get_extra_state`. Checkpoints hold tensors, numbers, text, lists
and dictionaries only.

## Try one batch

```bash
cvlib try recipe.yaml [--set …] [--device cuda] [--json]
cvlib queue add recipe.yaml --try        # queued only if it goes through
```

`/try` in the terminal interface and *Try one batch* in the training dialog do the same. The dialog does it by itself when your own
code takes part, and can queue a failing training anyway.

- An experiment on [scenes](scenes.md) is evaluated on test photos scaled down to 96 pixels (`shrink`).
- Works for every recipe. It runs on the CPU with 2 images (an own experiment: the recipe's batch), random weights and in a temporary
  folder.
- Stops at: an error (with the line in your file and the shapes it was called with), a loss that is not one finite number, a loss
  without a gradient, gradients that are not finite.
- Mentions: parts of the model that get no gradient, a term whose gradient is zero.
- For an experiment it also evaluates (one batch of a large validation set) and writes and reads a checkpoint.

## Comparing

- An own metric belongs to its code. The [comparison report](comparison-report.md) ranks two scores of the same name together only when
  the function and everything of yours that it calls are the same; comments and other parts of the file do not matter. Of an experiment, `args` that `evaluate` reads
  as `self.<name>` count too.
- The data of an experiment count as the same when they are the same annotation file, or the same `dataset` code with the same
  `data.val` and the same values of the `args` it reads. Other differing `args`, and losses, are listed.

## Source

| File | Role |
|---|---|
| [`cvlib/detectors/losses.py`](../../../cvlib/detectors/losses.py) | the `losses` section; the weighted sum in the criterion's place |
| [`cvlib/engine/own_metrics.py`](../../../cvlib/engine/own_metrics.py) | the `metrics` section; watches an evaluation |
| [`cvlib/custom/binding.py`](../../../cvlib/custom/binding.py) | arguments by name |
| [`cvlib/custom/identity.py`](../../../cvlib/custom/identity.py) | hash of the code behind a number |
| [`cvlib/custom/listing.py`](../../../cvlib/custom/listing.py) | functions and experiments of a file, for the interfaces |
| [`cvlib/experiment.py`](../../../cvlib/experiment.py) | `Experiment`, `resize_parameter` |
| [`cvlib/kits/own.py`](../../../cvlib/kits/own.py) | trainer, evaluation and prediction of an experiment |
| [`cvlib/engine/trial.py`](../../../cvlib/engine/trial.py) | one batch through a training |
| [`web/src/components/OwnTerms.tsx`](../../../web/src/components/OwnTerms.tsx), [`TrialResult.tsx`](../../../web/src/components/TrialResult.tsx) | the training dialog |

| API | |
|---|---|
| `GET /api/modules` | each source also has `functions` (`{name, line, args, doc, collects, likely}`) and `experiments` (`{name, line, args, doc, metrics, data, optimizers}`) |
| `POST /api/modules/recipes` `{experiment, name, overwrite?, scene?}` | writes a recipe for an experiment; one on [scenes](scenes.md) names `scene`, by default the one added last |
| `POST /api/try` `{recipe, overrides}` | `{ok, steps, problems, notes, losses, metrics}`; a process of its own, ended after 5 minutes |

## Tests

[`tests/test_own_training.py`](../../../tests/test_own_training.py): the examples in three built-in tasks and as experiments, wrong code
of many kinds, resuming against an uninterrupted run, changing numbers of parameters, the queue, the comparison.
[`web/src/components/OwnTerms.test.tsx`](../../../web/src/components/OwnTerms.test.tsx): the dialog.

## Related

[Experiment design](experiment-design.md) · [Own modules](own-modules.md) · [Data and training](data-and-training.md) · [Comparison report](comparison-report.md) ·
[Decision D40](../design/decisions.md)
