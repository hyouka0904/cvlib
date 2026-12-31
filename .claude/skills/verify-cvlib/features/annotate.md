# Label pictures

A user makes a project with class names, adds pictures, draws a box around each object, and finishes the picture. Every change is saved by
itself and is there again after a reload.

## Sub-features

- `label-project` makes a project with its classes and opens it.
- `label-add` adds files, or a folder of the server, and lists them.
- `label-draw` stores a drawn box in pixels of the picture.
- `label-undo` takes the last change back, in the stored data too.
- `label-done` finishes a picture and goes to the next one.
- `label-cli` makes a project and adds a folder from the command line.

## How to get to it (user POV)

- GUI: `Data & labels` in the menu (`/data`) → `New project`; a project's dataset → a picture in the list `Images`, or
  `Annotate` for the first unfinished one.
- `cvlib annotate new`, `cvlib annotate add-images` and `cvlib annotate ls` in a terminal.

## Driving it with control.py

Preconditions: a fresh run.

- **Make a project.** The project page opens.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify boxes"
  B fill --css '#pj-labels' --value "kite, other"
  B click --role button --name Create --exact
  B wait-url '/data/\d+'
  ```
- **Add two pictures.** The status reads `Added 2 files.`
  ```bash
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B click --role button --name Close
  ```
- **Draw a box** from (40, 30) to (130, 100). The stored `geometry` is `[40, 30, 90, 70]` (x, y, width, height), `label_id` 1, within 1.5 pixels.
  ```bash
  B click --css '[aria-label="Images"] button' --nth 0
  B wait-url 'annotate/\d+'
  B drag 40 30 130 100
  B wait --role heading --name "1 object"
  B api /api/annotate/items/1 --get annotations.*.label_id --is '[1]'
  B api /api/annotate/items/1 --get annotations.0.geometry --is '[40,30,90,70]' --within 1.5
  ```
- **Reload.** The box is on the picture again, with the same numbers.
  ```bash
  B open /annotate/1
  B wait --css '[role=application] rect'
  B api /api/annotate/items/1 --get annotations.0.geometry --is '[40,30,90,70]' --within 1.5
  B screenshot annotate/box
  ```
- **Finish.** `Enter` opens the next picture; the first one has `"status":"done"`.
  ```bash
  B press Enter
  B wait-url 'annotate/2'
  B api /api/annotate/items/1 --get item.status --is '"done"'
  ```
- **Undo**, on the second picture: `n_ann` goes from 1 to 0.
  ```bash
  B drag 20 20 80 80
  B wait --role heading --name "1 object"
  B press Control+z
  B wait --role heading --name "0 objects"
  B api /api/annotate/items/2 --get item.n_ann --is 0
  ```
- **Go on later.** `Annotate` passes over the finished picture.
  ```bash
  B open /data/1
  B click --role button --name Annotate --exact
  B wait-url 'annotate/2'
  ```
- **A folder of the server.** Its pictures are listed without an upload.
  ```bash
  B open /data/1
  B click --role button --name "Add images or videos" --nth 0
  B fill --label "Folder path" --value '{home}/datasets/synthetic_action/pose/images'
  B click --role button --name "Add folder"
  B wait --role status --has Added
  ```
- **Command line.** `annotate ls` lists both projects with their numbers of items. `new` prints the number of the dataset.
  ```bash
  CLI annotate new "cli boxes" --labels kite
  CLI annotate add-images 2 '{home}/datasets/synthetic_action/pose/images'
  CLI --has "cli boxes" -- annotate ls
  ```
- **Proof.** `annotate/box.png` shows the box; `steps.jsonl` has the stored geometry before and after the reload.

## Gotchas

- `drag` counts in pixels of the picture and waits until the view stands still. Mouse positions of the window depend on the zoom.
- Saving takes a moment after the mouse is released: wait for the heading (`1 object`) before asking the API.
- After `Enter` the page shows the next picture. Take the screenshot of the box first.
- An empty picture that is finished counts as background; that is intended.
- `add-images` wants a folder and does not copy it. Paths are relative to the repository root; `{home}` is the run's data folder.
