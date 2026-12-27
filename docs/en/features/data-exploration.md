# Before training: preview, data exploration and speed

Three looks at a training before it costs a night: what goes into the model, what is in the data, and where the time goes.

## Purpose and scope

| Tool | Question | Works for |
|---|---|---|
| Preview | Which pictures and labels does the model really get? | every built-in task and [own experiments](own-training.md) |
| Explore | Is a validation picture in the training data? What is odd? What should be labelled next? | recipes that read pictures, folders, data sets of the annotation pages, own experiments whose samples hold a picture |
| Profile | What does a training step spend its time and memory on? | everything that trains in steps; not PatchCore, which is fitted in one go |

## Usage

```bash
cvlib preview configs/recipes/yolox_s_voc.yaml --count 16 --output sheet.png
cvlib analyze explore configs/recipes/yolox_s_voc.yaml                 # training against validation data
cvlib analyze explore photos/ --pool unlabelled/ --suggest 50 --features dinov2
cvlib analyze explore dataset:3 --like cat.jpg                         # a data set of the annotation pages
cvlib analyze profile configs/recipes/yolox_s_voc.yaml --steps 50 --queue
```

In the graphical interface: the row *Before training* in the dialog for a new experiment, and *Explore data* on the page of a data set. In the
terminal interface: `/preview RECIPE` and `/analyze explore|profile …`. Explore and profile become jobs of the kind `analyze`.

## Preview

The trainer of the recipe is built and its own loader gives the first batches, so the pictures show augmentation, size and labels exactly as in
the training; there is no second version of that code. Nothing is trained or saved. Samples without a picture (skeletons, own data) are
described in words. Remarks point at what looks wrong, for example a sample without any label.

## Explore

| Part | How | Limits |
|---|---|---|
| Duplicates | always from the pixels: pictures shrunk to 32 x 32 whose correlation is at least `--same` (0.98) | finds copies saved again, resized or brighter, and neighbouring frames of a video; not mirrored or strongly cropped ones |
| In both splits | duplicates across training and validation data | — |
| Same picture, other label | duplicates whose labels differ | needs labels |
| Unlike the others | far from even its nearest neighbours, by the features | with `pixels` only colours and coarse shapes count: a picture of noise is not found, with `dinov2` it is |
| Showing nothing | pictures of one colour | — |
| Worth labelling next | the unlabelled picture farthest from everything labelled or chosen before (k-center greedy, Sener and Savarese, 2018) | covers the data; does not know what a model gets wrong, and likes odd pictures. Copies and empty pictures are left out |

- `--features`: `pixels` (default, no download), `dinov2` (88 MB, once), or a trained model: a job number, the folder of a training, or
  `recipe.yaml=weights.pt`; `--node` chooses the part.
- At most 20,000 pictures; with more, or with `--limit`, they are taken spread evenly. A duplicate of a picture that was left out is not found.
- **It only makes lists**: nothing is deleted, moved or changed.

## Profile

The training runs for some steps as it is, with the recipe's batch, workers and precision, and a clock around each stage:
reading files, preparing samples, moving to the device, forward, loss, backward, optimizer, saving, and the rest.

- **An ordinary training has no clock in it** and is as fast as before.
- With several workers, the time the training *waits* for data counts, divided into reading and preparing by a measurement in one process.
  That also says how many workers would be enough, and which functions take longest.
- Saving is spread over the steps between two checkpoints of the recipe. The evaluation is not measured.
- Memory: weights, gradients, state of the optimizer, one batch, and what each part of the model keeps for the gradients. This is added up from
  the tensors; the peak of a GPU is given only when it runs on one.
- On a CPU the model takes a far larger share than on a GPU. Measure where you will train. The measurement of a GPU has not been tried on a real one.

## Files

| File in the job's folder | Content |
|---|---|
| `explore.json`, `sheetNN.jpg` | items, neighbours, groups, `leaked`, `outliers`, `blank`, `suggested`, notes; small pictures |
| `duplicates.csv`, `suggested.txt` | the same as lists for other programs |
| `profile.json` | stages, data, memory, parts |

| API | |
|---|---|
| `POST /api/preview` `{recipe, overrides, count}` | tiles as base64 PNG with a text each, shapes and remarks; 422 with the reason |
| `POST /api/analysis` `{analysis: "explore", jobs?, models?, options}` | `options` holds `recipe` and `set`, or `folders`, or `dataset`; and `pool`, `features`, `like`, `suggest` …; a job or model gives the features |
| `POST /api/analysis` `{analysis: "profile", options: {recipe, set, steps}}` | |
| `GET /api/analysis/{job}` | description and result |

## Source

| File | Role |
|---|---|
| [`cvlib/engine/preview.py`](../../../cvlib/engine/preview.py) | preview |
| [`cvlib/analysis/explore.py`](../../../cvlib/analysis/explore.py) | exploration |
| [`cvlib/analysis/profile.py`](../../../cvlib/analysis/profile.py) | the clock and the memory |
| [`PreviewResult.tsx`](../../../web/src/components/PreviewResult.tsx), [`ExploreDialog.tsx`](../../../web/src/components/ExploreDialog.tsx), [`DataViews.tsx`](../../../web/src/components/DataViews.tsx) | the pages |

Tests: [`tests/test_preview.py`](../../../tests/test_preview.py), [`tests/test_explore.py`](../../../tests/test_explore.py),
[`tests/test_profile.py`](../../../tests/test_profile.py), [`DataViews.test.tsx`](../../../web/src/components/DataViews.test.tsx). Why it is
built like this: [D44](../design/decisions.md).
