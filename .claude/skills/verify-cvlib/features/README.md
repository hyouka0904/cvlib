# cvlib verification map

The maintained source for verifying what a user can do with cvlib. Read this page before driving, then the file of the feature.

## Baseline preconditions

- `C=.claude/skills/verify-cvlib/scripts/control.py`, run from the repository root; `RUN` is a new name.
- `$C up $RUN` ended with `ok` on every line ([tracking](tracking.md): `$C up $RUN --models`).
- A fresh run has no project, no job and no own module. It has synthetic files, addressed as `datasets/synthetic_action/…`:
  - pictures of kites, 320 × 192: `pose/images/train_000_004.png`, `train_000_008.png`, …;
  - videos of the same kind: `videos/action-000.mp4`, with ground truth in `videos/action-000/gt/gt.txt`.
- Never drive an instance that this run did not start.

## Driving conventions

- Every recipe starts from the baseline unless its preconditions say otherwise. Numbers in addresses (`/data/1`, job `1`) are those of a
  fresh run; otherwise take them from the address that the step before printed.
- Commands are literal. Keep quotes, names and flags.
- `$C browser $RUN` is written as `B` and `$C cli $RUN --` as `CLI`: `B() { $C browser $RUN "$@"; }; CLI() { $C cli $RUN -- "$@"; }`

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
- [Train through the queue](train.md): practice data, training from a dataset or a recipe, the report; GUI, CLI, terminal.
- [Compare results](compare.md): own runs and published models side by side, what makes them hard to compare, export.
- [Track objects and poses](tracking.md): check and run a pipeline, read the result frame by frame.
- [Terminal interface](terminal.md): the queue without a browser.

Not mapped yet, with flows to start from in `web/e2e`: masks, keypoints, rotated boxes, texts and the other label types (`labels.spec.ts`), several
people (`together.spec.ts`), own modules, live streams and actions (`flows.spec.ts`), own training, studies and data exploration
(`training.spec.ts`), 3-D scenes (`scenes.spec.ts`).
