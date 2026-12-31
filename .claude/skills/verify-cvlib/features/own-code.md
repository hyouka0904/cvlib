# Use modules, losses and trainings of one's own

A user adds a Python file. Its `nn.Module` classes appear as blocks in the model editor, its losses in the training dialog and its experiments as
recipes. One batch can be tried before anything is queued.

## Sub-features

- `own-module` puts a block of one's own into a model and shows its output shape.
- `own-loss` adds a loss to a training and checks its arguments with one batch.
- `own-training` queues a training loop of one's own and shows its numbers and pictures.
- `own-cli` tries, checks and queues the same from the command line.

## How to get to it (user POV)

- GUI: `Models` → `Open in editor` (`/editor`) → `My modules`; `My components` (`/components`); `Experiments` →
  `New experiment` → `+ Add a loss of my own` or `+ Add a metric of my own`.
- `cvlib modules ls|add|check|recipe|rm`, `cvlib try RECIPE` and `cvlib queue add RECIPE --try` in a terminal.

## Driving it with control.py

Preconditions: a fresh run. The example files are in `examples/` of the repository; paths are relative to its root.

- **A block in the editor.** `DownBlock` with 32 channels, followed by `ChannelGate`, which shows `32×/2`.
  ```bash
  B open /editor
  B click --role button --name "Add a Python file or folder" --in '[aria-label="My modules"]'
  B fill --css '[aria-label="My modules"] input' --value examples/own_modules/blocks.py
  B click --css '[aria-label="My modules"] button' --name Add --exact --role button
  B click --role button --name DownBlock
  B wait --css .react-flow__node --text DownBlock
  B fill --label out_channels --value 32
  B press Enter
  B click --role button --name ChannelGate
  B wait --text "32×/2"
  B screenshot own/editor
  B click --role button --name "Remove blocks"
  B wait --text "Add a .py file with your nn.Module classes."
  ```
- **Losses and a training loop.** Both files are listed with what they contain.
  ```bash
  B open /components
  B click --role button --name "Add a Python file or folder"
  B fill --role textbox --name "Python file or folder" --value examples/own_training/losses.py
  B click --role button --name Add --exact
  B wait --role button --name "Remove losses" --timeout 60
  B click --role button --name "Add a Python file or folder"
  B fill --role textbox --name "Python file or folder" --value examples/own_training/curves.py
  B click --role button --name Add --exact
  B wait --role button --name "Remove curves" --timeout 60
  ```
- **Try a loss.** A wrong argument is named before anything is queued; the right one goes through.
  ```bash
  B open '/experiments?new=builtin%2Frecipes%2Fpose_tcn_action_synthetic_smoke.yaml'
  B click --role button --name "+ Add a loss of my own"
  B select --label "Function 2" --option losses.focal
  B fill --label "Arguments 2" --value "gamme: 2"
  B click --role button --name "Try one batch"
  B wait --testid trial --has "no argument 'gamme'" --timeout 90
  B fill --label "Arguments 2" --value "gamma: 2"
  B click --role button --name "Try one batch"
  B wait --testid trial --has "One batch went through" --timeout 90
  B screenshot own/trial
  B press Escape
  ```
- **A training loop of one's own.** The job page shows its PSNR and its pictures.
  ```bash
  B open /components
  B click --role button --name "Make a recipe" --in 'li:has-text("Blobs")'
  B fill --label "Name of the recipe" --value verify-blobs
  B click --role button --name Make --exact
  B wait --css '#nj-recipe'
  B fill --css '#nj-ov' --value "train.steps=60\ntrain.eval_steps=30"
  B click --css '[role=dialog] button[type=submit]'
  B wait-url '/experiments/\d+' --timeout 90
  B job 1
  B open /experiments/1
  B wait --testid report-psnr
  B wait --role link --name blobs.csv
  B screenshot own/report
  ```
- **Command line.** A wrong setting is refused before it is queued.
  ```bash
  CLI --has losses.focal -- modules ls
  CLI --has DownBlock -- modules add examples/own_modules/blocks.py
  CLI --has "output 0" -- modules check blocks.DownBlock --in 3/1 --set out_channels=32
  CLI --has "one batch went through" -- try examples/own_training/blobs.yaml
  CLI --fails --has colour -- queue add examples/own_training/blobs.yaml --set args.colour=1 --try
  B api /api/jobs --get jobs.*.id --is '[1]'
  ```
- **Proof.** `own/*.png`; the refused job is not in the list of jobs.

## Gotchas

- The overrides in the dialog go one per line; on one line the dialog answers `This will not train.`
- The server runs the code of an added file. Only add files you know.
- With own code or changed losses, metrics or arguments `Queue` in the dialog tries one batch first, so the page changes after some seconds.
- The page reads an edited file again when its window gets the focus, or with `Read the files again`. A queued job keeps the code it was queued with.
