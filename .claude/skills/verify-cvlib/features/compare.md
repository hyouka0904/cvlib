# Compare results

A user puts finished runs and published models next to each other. The page names the best score, says what makes them hard to compare, and
exports the table.

## Sub-features

- `compare-own` compares marked experiments.
- `compare-paper` adds a published model.
- `compare-fair` says what differs, and that other data or metrics cannot be ranked.
- `compare-export` saves the table as Markdown.
- `compare-cli` prints the same table.

## How to get to it (user POV)

- GUI: `Experiments` → mark runs → `Compare selected (N)`; a finished experiment → `Compare with published models or other experiments →`;
  `Compare` in the menu.
- `cvlib compare JOB JOB` in a terminal; `/compare JOB JOB` in the terminal interface.

## Driving it with control.py

Preconditions: two finished jobs of one recipe, jobs 1 and 2. In a fresh run:

```bash
CLI queue add configs/recipes/pose_tcn_action_synthetic_smoke.yaml --name "verify 1" --set schedule.epochs=2
CLI queue add configs/recipes/pose_tcn_action_synthetic_smoke.yaml --name "verify 2" --set schedule.epochs=2
B job 1
B job 2
```

- **Own runs.** The address is `/compare?jobs=1,2`; the block says `Same` for metric and evaluation data.
  ```bash
  B open /experiments
  B check --role checkbox --name "#1"
  B check --role checkbox --name "#2"
  B click --role button --name "Compare selected (2)"
  B wait-url '/compare'
  B wait --role region --name "Can they be compared?" --has "Same"
  ```
- **A published model.** The block now says `different metrics: these scores cannot be compared`.
  ```bash
  B select --label "Add a published model" --option resnet50_imagenet
  B wait --role region --name "Can they be compared?" --has "different metrics"
  B screenshot compare/page
  ```
- **Export.** The file has one row per run and one for the model.
  ```bash
  B download --role link --name "Export Markdown" --to compare/comparison.md
  ```
- **Command line.** The rows of the runs equal those of the file.
  ```bash
  CLI compare 1 2
  ```
- **Proof.** `compare/page.png`, `compare/comparison.md` and the output in `steps.jsonl`.

## Gotchas

- The names of the checkboxes start with the number of the job; `#1` also fits `#10`. Use `--nth` in a run with many jobs.
- The menu of published models shows titles; `--option` also takes the recipe's name.
- `Input size: unknown` is right for this recipe: it has no pictures.
- The scores come from made-up data. The proof is that page, file and command agree.
