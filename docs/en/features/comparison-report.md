# Comparison report

Puts experiments, external models and published models side by side, and says what makes them hard to compare.

## Purpose and scope

- Accuracy, size, speed and error types of any jobs of the queue, plus published models from `benchmarks/paper.yaml`.
- Scores are ranked only between models with the same metric on the same data. A score on your own data is never ranked
  against a paper's number.
- Every other difference (input size, training, speed measurement) is listed. The report does not judge which one matters.
- The terminal, the GUI and the exported files take rows, rounding and wording from one function.

## Quick start

- GUI / desktop app: *Experiments* → mark rows → *Compare selected*. *Add a published model* adds a paper's number;
  *Export Markdown* and *Export CSV* save the report.
- Terminal interface: mark jobs with `Space` and press `c`, or

```text
/compare 12 13 yolox_s_coco
/compare 12 13 yolox_s_coco --export report.md
```

- One-line command:

```bash
cvlib compare 12 13 yolox_s_coco                      # as Markdown, in the terminal
cvlib compare 12 13 yolox_s_coco --export report.csv --lang zh-TW
```

- Python:

```python
from cvlib.compare import Results
from cvlib.fairness import report, write
from cvlib.scheduler import Scheduler

rep = report(Results(Scheduler()), [12, 13], ["yolox_s_coco"])
write(rep, "report.csv")
```

## How it works

| File | Role |
|---|---|
| [`cvlib/compare.py`](../../../cvlib/compare.py) | `Results`: what each job measured; `data_id`: identity of evaluation data; `clean_record` |
| [`cvlib/fairness.py`](../../../cvlib/fairness.py) | `report`, the checks, Markdown and CSV |
| [`CompareReport.tsx`](../../../web/src/components/CompareReport.tsx) | the card on the *Compare* page |

### Groups

Models get the same letter when their metric (for an [own metric](own-training.md#comparing): with the same code) and their data are the same; ★ marks the best of a letter.
A model that was scored on its own training data (the same file content) is marked and never gets the ★: that score is too high.

| Data | Counts as the same when |
|---|---|
| Annotation file (JSON) | the content is the same (SHA-256; above 200 MB name and size), wherever the file is |
| List of files (text) | content and folder are the same |
| Folder (classes, masks, videos) | it is the same folder with the same list or split; later changes inside it are not noticed |
| [Scene](scenes.md) | it is the same snapshot (cameras, split and photos) |
| Surfaces | the reference files have the same content |
| Part of the images (`--limit`) | the number of images is the same too |
| Paper's data | the run covered it completely with the paper's protocol, as for the leaderboard |

A paper's score on COCO and a score on your own data are never in one group. For a training on a dataset, the page therefore
offers to train the published model on the same files, for as many epochs, from its official weights; the other settings
stay the recipe's.

No letter, so no ranking: the data is not on this machine any more, or the annotation file changed after the run.

### Checks

| Check | Level when different | Source |
|---|---|---|
| Metric, and how it was measured (SSIM variant, LPIPS network; points, threshold, unit and alignment of surfaces) | not comparable | the task, the record |
| Evaluation data | not comparable | see above |
| Input size | different | the record, else the recipe |
| Training | different | `recipe.yaml` and `run_info.json` in the folder of the run or of the evaluated checkpoint: epochs, batch size, optimizer, augmentation, start weights, LoRA, teacher, training data. External models: what the user declared |
| Speed measurement | not comparable | device, precision, runtime and input size of the measurement; missing with fewer than two latencies |

What is not known is shown as unknown and is never taken as equal.

## Interface

- `report(results, ids, papers=None, lang="en") -> dict`: `rows`, `checks` (`key`, `title`, `level` = `ok` / `note` / `bad`,
  `text`, `groups`), `lang`, `created`, `version`. `KeyError` for an unknown job or model. `lang`: `en` or `zh-TW`.
- `markdown(rep)`, `csv_text(rep)`, `write(rep, path)` (CSV when the name ends in `.csv`, else Markdown).
- `GET /api/compare?jobs=12,13&papers=yolox_s_coco&lang=en`: the same dictionary; at most 50 models.
- `GET /api/compare/export?…&format=md|csv`: the file.

`value` and `paper` are raw metric values (0.405); `score` and `paper_score` are the shown text (`40.5`). The CSV holds the
raw values, the conditions, the error types and the warnings in one line per model.

## Limits

- Error types exist for detection and instance segmentation jobs only.
- Published models have no error types, and their training is known only as "as published".
- Speed comes from a finished speed measurement with the same recipe and settings.

## Tests

`tests/test_fairness.py`, `web/src/components/CompareReport.test.tsx`.

## Related

[Evaluation and benchmarks](evaluation-and-benchmarks.md) · [External models](external-models.md) ·
[Terminal interface](terminal-interface.md) · decision [D37](../design/decisions.md)
