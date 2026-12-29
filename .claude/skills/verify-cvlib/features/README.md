# cvlib verification map

The maintained source for verifying what a user can do with cvlib. Read this page before driving, then the file of the feature.

## Baseline preconditions

- `C=.claude/skills/verify-cvlib/scripts/control.py`, run from the repository root; `RUN` is a new name.
- `$C up $RUN` ended with `ok` on every line (some files say `$C up $RUN --models`).
- A fresh run has no project, no job and no own module. It has synthetic files, addressed as `datasets/synthetic_action/…`:
  - pictures of kites, 320 × 192: `pose/images/train_000_004.png`, `train_000_008.png`, …;
  - a video of the same kind: `videos/action-000.mp4`, with ground truth in `videos/action-000/gt/gt.txt`;
  - moving shapes with masks in `datasets/synthetic_vos`, for the recipe `stcn_synthetic_smoke`.
- Never drive an instance that this run did not start.

## Driving conventions

- Every recipe starts from the baseline unless its preconditions say otherwise. Numbers in addresses (`/data/1`, job `1`) are those of a
  fresh run; otherwise take them from the address that the step before printed.
- Commands are literal. Keep quotes, names and flags.
- `$C browser $RUN` is written as `B`, and `$C cli $RUN --` as `CLI`. Options of the step itself go before a `--`: `CLI --has TEXT -- queue ls` is
  `$C cli $RUN --has TEXT -- queue ls`.
- `{home}` in any argument is the data folder of the run.
- In a feature file every line of a ```` ```bash ```` block is one step that `$C replay` can run: `B`, `CLI` or `$C tui $RUN`, no other shell. Give a step
  that reads something its expected value (`--is`, `--has`), so that a replay notices a change.

## Proof and skip reporting

- Proof of a change in stored data: the user's action, then a second view that only reads (`api`, `cli` or a reload).
- Proof on the screen: a `snapshot` and a `screenshot`. Proof on the command line: the entry in `steps.jsonl`.
- Name the feature ID and the entry point with every artifact.
- An entry point that could not be reached is reported with the command and the reason, not as verified through another one.

## Feature entry contract

An H1 title and one paragraph on what the user sees, then exactly four H2 sections: `Sub-features` (IDs), `How to get to it (user POV)`,
`Driving it with control.py` (starts with `Preconditions:`) and `Gotchas`. No implementation details.

## Features

- [Label pictures](annotate.md): make a project, add files, draw boxes, undo, finish; also from the command line.
- [Label more than boxes](labels.md): outlines, turned boxes, texts, normal or defective, classes, pixels, segments, skeleton points.
- [Label videos](video-labels.md): tracks, classes of a video and of its parts, object masks carried on by a model.
- [Label with the smart tool](smart.md): shapes and pixels from a click, with Segment Anything.
- [Let a model label first](prelabel.md): suggestions, least certain first, accept, export and import. Needs `--models`.
- [Work with several people](together.md): conflicts, sharing out, agreement, settling, a fixed test part.
- [Train through the queue](train.md): practice data, training from a dataset or a recipe, the report; GUI, CLI, terminal.
- [Use modules, losses and trainings of one's own](own-code.md): blocks in the editor, a loss, a training loop, one batch tried first.
- [Plan experiments and look before training](studies.md): seeds and ablation, input, speed, data.
- [Compare results](compare.md): own runs and published models side by side, what makes them hard to compare, export.
- [Track objects and poses](tracking.md): check and run a pipeline, a template, read the result frame by frame; also from the command line. Needs `--models`.
- [Recognise and label actions](actions.md): classes of tracks over time, labelling them, correcting a point. Needs `--models`.
- [Watch a camera or a video live](live.md): a file as a stream, and pictures from the command line.
- [3-D scenes](scenes.md): cameras, test photos, export, scoring rendered pictures.
- [Terminal interface](terminal.md): the queue without a browser.

`$C replay FEATURE …` runs all steps of these files in fresh runs, `$C replay all` the whole map. The workflow `verify-map.yml` does so on Linux and
Windows when the map changes.

Not driven, with the reason: a camera or a network stream (`live.md`), COLMAP (`scenes.md`): the machine has none. The window of the desktop app itself is
opened by `tests/test_app_window.py`; it shows the pages driven here.
