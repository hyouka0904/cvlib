# Model analysis

How models behave, beyond one score: which samples got better, how much noise they stand, what they see as alike, where they look, and
figures for a paper. Works for the built-in tasks and for [your own experiments](own-training.md).

## Purpose and scope

| Tool | Question | Needs |
|---|---|---|
| Sample by sample | Which samples did the change help, which did it harm? | two finished runs on the same data |
| Robustness | How much of the score is left when the pictures get worse? | a trained model |
| Feature map | Which samples does the model see as alike? | a trained model, 3 samples or more |
| Heat map | Where in the picture does a part of the model respond? | a trained model and a picture |
| Pictures and figures | How do the results look next to each other? | one to six models of one task |

What does not work says why instead of drawing something empty:

- Models that read poses (skeleton actions, 2-D to 3-D lifting) have no picture to disturb and no heat map; models that read a video have no heat map.
- Video object segmentation gives no features for each sample.
- The user's own data set can be disturbed only if it passes its pictures through [`as_input`](own-training.md#analysing-an-experiment).

## Usage

A *model* below is the number of a finished training or evaluation, the folder of a training, or `recipe.yaml=weights.pt`.

```bash
cvlib analyze compare 12 15 --save changes.csv           # sample by sample
cvlib analyze robust 12 15 --queue                       # as a job; without --queue it runs here
cvlib analyze robust 12 --corruptions fog jpeg --strengths 1 3 5 --limit 500
cvlib analyze features 12 15 --node res5
cvlib analyze pictures 12 15 --count 6 --out analysis/figure2
cvlib analyze figure analysis/figure2 figure2.pdf --label 0=Baseline 1=Ours --crop 0.2 0.2 0.5 0.5
cvlib analyze explain 12 cat.jpg --class cat --output heat.png
cvlib analyze explain 12 cat.jpg --list                  # every part of the model, and what works there
cvlib analyze corruptions cat.jpg --output sheet.png     # what the disturbances look like
```

In the graphical interface: *Analyse…* on the page of a finished training or evaluation, or on the comparison page for several. The
comparison page lists the samples, the page of the job shows the result, and *What the model responds to* is on the inference page. In the
terminal interface: `/analyze …` with the same words; the long ones always become jobs.

An analysis is a job of the kind `analyze` with priority 10, like an evaluation. It can be paused; robustness goes on where it stopped.

## Sample by sample

The scores come from `scores.json`, which every evaluation writes. The list starts with the largest change; a positive change is an
improvement, for errors too. Two runs on different samples or with different measures are refused. For detection the score of one image is
the AP of that image alone: it finds images to look at, and its mean is not the AP of the data set.

## Robustness

13 disturbances with 5 strengths each: `gaussian_noise`, `shot_noise`, `impulse_noise`; `defocus_blur`, `motion_blur`; `fog`, `rain`,
`snow`, `darkness`, `brightness`; `contrast`, `jpeg`, `low_resolution`. They are cvlib's own versions, sized relative to the picture, so
**the numbers cannot be compared with those of ImageNet-C or COCO-C**. The labels stay as they are, because nothing moves.

- The same seed gives every model the same disturbed pictures.
- *Kept* is the average over the strengths divided by the clean score; for an error it is the clean error divided by the average.
- A run is one evaluation per model, disturbance and strength (66 for one model with everything). Take fewer strengths or `--limit` for a first look.

One of your own is a function in a [loaded file](own-modules.md) with these arguments; it is then in the list as `<file>.<function>`:

```python
def dead_lines(image, strength):          # RGB or BGR bytes, [H, W, 3]; strength 1 to 5; a third argument gets a random generator
    image[::12 - 2 * strength] = 0
    return image                          # of the same size: the labels must still fit
```

## Feature map

Takes the output of one part of the model for every sample (at most 2000, spread evenly), averages it over the places of the picture, and
draws it in two directions with PCA and t-SNE. Both are exact and give the same map every time.

- **A map is an approximation.** In t-SNE only being near means something: distances between groups, their size and their density do not.
- *Same class among the nearest neighbours* is measured with all the values, not on the map; use this number to compare models.
- Default part: the one before the output. Any node of the graph can be given, own modules too.
- The page colours up to three classes at a time, since more cannot be told apart by everyone; the others are grey.

## Heat map

| Method | Shows | Needs |
|---|---|---|
| Grad-CAM | features weighted by how much they raise the answer (Selvaraju et al., 2017) | a part that keeps the places of the picture |
| activation | the strength of the features, whatever the answer | the same |
| attention | where attention takes from, averaged over heads and queries, or from the class token | an attention layer over places |

The model gets the picture exactly as in a prediction. Without a node, Grad-CAM takes the last part with places that the answer depends on
(in a ViT that answers from its class token, the blocks before the last); for a detector with several levels, the level that the surest detection comes from. The answer is the predicted class, the surest detection, or
the class that was asked for.

**A heat map is a hint, not a proof.** It shows a correlation at one place in the network, not the reason for the answer, and a map that looks
right can belong to a wrong answer. It is as coarse as the part it comes from (the size of the grid is written beside it). A model that has
hardly been trained often gives an empty map.

## Pictures and figures

Without `--samples`, half of the samples are those where the last model gains most over the first and half where it loses most; with one model
its worst. **That is a choice of extremes: say so in the paper, or name the samples yourself.** An own experiment can only show samples for
which its `evaluate` returns pictures; if it gives no scores for the samples, the first pictures are taken.

A figure (PNG, SVG or PDF) has a row for each sample and columns for input, ground truth and models. Every cell of a row shows the same
part of the picture at the same scale, with one crop for all rows or one for each. A remark tells when a picture has another
shape and could not be cropped. Headings stay text in SVG and PDF; in a PDF, characters outside Latin-1 are drawn as pictures.

## Files

| File in the job's folder | Content |
|---|---|
| `robustness.json` | clean score, one value for each disturbance and strength, mean and kept share |
| `features.json`, `sheetNN.jpg` | coordinates, labels, scores, `neighbours`; small pictures of the samples |
| `pictures.json`, `pictures/*.png` | the panels, from which figures are made again and again |

| API | |
|---|---|
| `GET /api/analysis/options` | disturbances, strengths and limits |
| `POST /api/analysis` `{analysis, jobs, models?, options?, gpus?, priority?}` | queues `robust`, `features` or `pictures`; 422 with the reason |
| `GET /api/analysis/{job}` | `{spec, data}`: the description and what there is so far |
| `POST /api/analysis/{job}/figure` `{format, options}` | the file; remarks in the header `X-Cvlib-Notes` |
| `GET /api/compare/samples?a=&b=&limit=`, `/api/compare/samples.csv?a=&b=` | two jobs sample by sample |
| `POST /api/explain/parts`, `POST /api/explain` (forms with `file`, `recipe`, `weights`, …) | the parts of a model; a heat map |

## Source

| File | Role |
|---|---|
| [`cvlib/analysis/corruptions.py`](../../../cvlib/analysis/corruptions.py), [`robust.py`](../../../cvlib/analysis/robust.py) | disturbances; the evaluations with them |
| [`cvlib/analysis/samples.py`](../../../cvlib/analysis/samples.py) | sample by sample; which samples to draw |
| [`cvlib/analysis/features.py`](../../../cvlib/analysis/features.py) | features, PCA, t-SNE, neighbours |
| [`cvlib/analysis/explain.py`](../../../cvlib/analysis/explain.py) | heat maps |
| [`cvlib/analysis/pictures.py`](../../../cvlib/analysis/pictures.py), [`figure.py`](../../../cvlib/analysis/figure.py) | panels; the layout and its three formats |
| [`cvlib/analysis/jobs.py`](../../../cvlib/analysis/jobs.py), [`evaluating.py`](../../../cvlib/analysis/evaluating.py) | descriptions and jobs; one evaluation of a model |
| [`cvlib/engine/probe.py`](../../../cvlib/engine/probe.py) | how an analysis listens to an evaluation |
| [`cvlib/cli/analyze.py`](../../../cvlib/cli/analyze.py), [`cvlib/server/analysis_api.py`](../../../cvlib/server/analysis_api.py) | command line, HTTP |
| [`AnalysisViews.tsx`](../../../web/src/components/AnalysisViews.tsx), [`AnalyzeDialog.tsx`](../../../web/src/components/AnalyzeDialog.tsx), [`HeatCard.tsx`](../../../web/src/components/HeatCard.tsx), [`SampleChanges.tsx`](../../../web/src/components/SampleChanges.tsx) | the pages |

Tests: [`tests/test_analysis.py`](../../../tests/test_analysis.py), [`tests/test_analysis_api.py`](../../../tests/test_analysis_api.py). Why it is built like
this: [D42](../design/decisions.md).

## Extending

A new task needs `Sample.panels` in its [kit](task-kits.md) (input, ground truth, result) for the pictures and reads its pictures through
`cvlib.imageio.as_input` for the robustness. Scores for each sample come from its evaluation. A new disturbance goes into `CORRUPTIONS`.
