# Experiment design

Several random seeds, ablations, early stopping, significance, and the table for a paper. Works for every recipe: the built-in
tasks and [your own experiments](own-training.md).

## Purpose and scope

One training is one draw. A study trains a recipe and variants of it with several seeds and says what the difference is, how
sure that is, and what each variant lacks.

- A *study* is one recipe (the baseline), a number of seeds and any number of variants. Every variant is trained with every seed.
- It is checked before anything is queued: a part that cannot be taken out is named, with the reason.
- Limits: at most 500 trainings per study. A variant from another recipe must be of the same task. Exporting (`cvlib export`) and
  evaluating the single trainings works as for any other training.

## Usage

```bash
cvlib study parts yolox_s_coco                 # what can be taken out of it
cvlib study add yolox_s_coco --seeds 3 --without node:C3_p4 aug:mixup_prob --vary optim.lr=0.005,0.02 --stop
cvlib study ls
cvlib study show 1                             # the table; also while it runs
cvlib study table 1 ablation.tex               # or .md, .csv
```

`check` instead of `add` queues nothing and says what would be trained; its exit code is 1 when something is wrong. `--try` sends one
batch through every variant first.

In the graphical interface: *New experiment* → *Seeds and ablation*. The studies stand above the list of experiments; the page of
a study has the table, the values of every seed, the trainings and the export. In the terminal interface: `/study …` with the same words.

### Study files

```yaml
recipe: yolox_s_coco            # name or path
name: neck ablation             # optional
seeds: 3                        # or a list: [0, 1, 2]
baseline: full model            # name of the first row; default: baseline
set: [schedule.epochs=50]       # for all of them
variants:
  no C3_p4: {without: node:C3_p4}
  no mixup: {without: aug:mixup_prob}
  my activation: {nodes: {act: {type: my_file.ReLU, args: {slope: 0.1}}}}
  lr 0.02: {set: [optim.lr=0.02]}
  RTMDet: {recipe: rtmdet_s_coco}
stop: true                      # or {after: 0.3, margin: 0.1, others: 3}
```

```bash
cvlib study add ablation.yaml
```

| `without` | Effect |
|---|---|
| `node:<id>` | The node goes; those after it get its input. `node:<id>=<input>` says which one when it has several. Nodes that only led to it go too |
| `loss:<name>` | The entry of the recipe's [`losses`](own-training.md#losses-and-metrics) gets weight 0; its curve stays |
| `aug:<key>` | `augment.<key>` is switched off: 0, `false`, or a range that changes nothing |
| `<key>` | Any other number or switch of the recipe that has an "off", such as `train.ema` or `optim.weight_decay` |

- After a node is removed the graph is checked like any other: strides, channels, unknown inputs. If the rest does not fit, put a
  simple component in its place with `nodes`. A note says when a removal changes the resolution of what follows, because then the
  variant differs in more than the removed part.
- Everything else (weights, data) stays as in the recipe. Pretrained weights of a removed node are not loaded.
- `train.seed` belongs to the study and cannot be set in a variant.

## The table

| Column | Meaning |
|---|---|
| parts | ✓ / ✗ for what a variant has or lacks, or the value it has |
| metrics | mean ± standard deviation (n − 1) over the finished seeds, taken from the best checkpoint of each training. Best and second best are marked, unless all are equal |
| counted | finished trainings / all. Failed, running and early-stopped ones are never averaged; a note names them |
| over the seeds | difference of the means to the baseline with its 95 % interval |
| over the test samples | difference of the scores of the same samples |

Two different questions:

- **Over the seeds**: would the change help again in new trainings? Welch's t-test, which allows a different spread in both groups. From
  3 finished seeds per variant on; below that the table says *too few seeds to tell*.
- **Over the test samples**: do these trained models differ, or was it the choice of test images? A paired t-test on the scores of
  each sample, averaged over the seeds. From 20 samples on. It says nothing about new trainings.

A verdict is at the 5 % level after Holm's correction for the number of variants. The intervals themselves are not corrected. *no clear
difference* does not mean *equal*: the interval says how large a difference can still be.

### Scores of the samples

Each training and evaluation writes `scores.json` beside its report: one number per image, window or video.

- Accuracy, PSNR, depth and flow errors are averages over samples; there the number is the metric itself.
- mAP, mIoU and AUROC are not. Detection uses the AP of the image, segmentation the mIoU of the image, and so on; the column
  is named after it. Images without a labelled object have no AP and are left out.
- Own experiments: return one value per sample from `validation_step`, or `scores` from `evaluate`
  ([own training](own-training.md#scores-of-the-samples)). Without them there is only the comparison over the seeds.

### Files

| File | Content |
|---|---|
| `.tex` | `booktabs` table with caption; needs `\usepackage{booktabs,amssymb}`; names are escaped. Names in Chinese need XeLaTeX or LuaLaTeX |
| `.md` | the same as a Markdown table, with the notes |
| `.csv` | plain numbers, not rounded: mean, standard deviation, interval, differences, p-values, job numbers |

Every sweep of the [scheduler](scheduler.md#sweeps) can be read the same way: its combinations are the variants, and values of
`train.seed` count as seeds. It has no baseline, so nothing is tested.

## Early stopping

Off unless asked for. At each evaluation, from the share `after` (30 %) of its training on, the best value of a training so far is
compared with the median of the best values that the others of the study had reached *at the same share* of theirs. It ends when it is
worse by more than `margin` (10 % of that median) and at least `others` (3) have come as far.

- The baseline always runs to its end.
- The reason is kept with the job, and its row says *ended early, not judged*: a mean of the lucky seeds would be too good.
- *Resume* lets such a training go on; it is not stopped again.
- The queue runs seed by seed (all variants with the first seed, then the second), so there is something to compare with early on.
- A method that starts slowly and wins late can be stopped wrongly. Raise `after`, or leave the rule off for the final table.

## Source

| File | Role |
|---|---|
| [`cvlib/study.py`](../../../cvlib/study.py) | the study file, the plan with its checks, taking parts out, queueing |
| [`cvlib/study_report.py`](../../../cvlib/study_report.py) | the table and its files |
| [`cvlib/stats.py`](../../../cvlib/stats.py) | intervals, tests, Holm's correction |
| [`cvlib/engine/scores.py`](../../../cvlib/engine/scores.py) | `scores.json` |
| [`cvlib/scheduler/stopping.py`](../../../cvlib/scheduler/stopping.py) | the rule of early stopping |
| [`cvlib/cli/study.py`](../../../cvlib/cli/study.py) | `cvlib study`, `/study` |
| [`StudyForm.tsx`](../../../web/src/components/StudyForm.tsx), [`Study.tsx`](../../../web/src/pages/Study.tsx) | form and page |

The changed graphs are kept in `$CVLIB_HOME/studies/<name>-<id>/`, one file per variant.

| API | |
|---|---|
| `GET /api/studies` | studies and sweeps, newest first, with the number of jobs per status |
| `GET /api/studies/parts?recipe=…&set=…` | `{nodes, losses, augment, settings}`: what can go (`without`), or why not (`problem`) |
| `POST /api/studies/check` `{study, try_first?}` | the plan: variants with parameters, errors and warnings |
| `POST /api/studies` `{study, gpus?, priority?, try_first?}` | queues it: `{id, jobs}`; 422 when something is wrong |
| `GET /api/studies/{id}?lang=` | the table |
| `GET /api/studies/{id}/export?format=tex\|md\|csv&metrics=…` | the file |
| `POST /api/studies/{id}/cancel` | cancels what has not finished |

`study` has the keys of a study file.

## Tests

[`tests/test_study.py`](../../../tests/test_study.py): intervals and verdicts against simulated data with known answers, plans and what is refused,
the rule of early stopping, the tables (the LaTeX is compiled where `pdflatex` is installed), command line and API.
[`Study.test.tsx`](../../../web/src/pages/Study.test.tsx) and `web/e2e/training.spec.ts`: form, page and a real study in the browser.

## Related

[Scheduler](scheduler.md) · [Own training](own-training.md) · [Comparison report](comparison-report.md) ·
[Decision D41](../design/decisions.md)
