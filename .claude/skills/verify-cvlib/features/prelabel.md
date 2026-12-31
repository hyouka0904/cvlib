# Let a model label first

A user lets a model suggest labels, looks at the least certain pictures first, accepts or rejects, and takes the labels out as a file or brings a file
in.

## Sub-features

- `prelabel-run` queues a model on the pictures without labels; its boxes stay suggestions.
- `prelabel-review` sorts by doubt and accepts the suggestions of a picture.
- `prelabel-errors` lets a model look for mistakes in finished pictures.
- `labels-export` writes finished labels as COCO, YOLO, VOC or MOT.
- `labels-import` reads such a file into a project.
- `prelabel-cli` does the same from the command line.

## How to get to it (user POV)

- GUI: a dataset → `Pre-label`, filters `Least sure` and `Errors`, `Export`, `Import labels`.
- `cvlib queue add RECIPE --kind prelabel -- --dataset N`, `cvlib prelabel RECIPE --dataset N` (without the queue),
  `cvlib annotate export` and `cvlib annotate import` in a terminal.

## Driving it with control.py

Preconditions: `$C up $RUN --models`, for a detector that knows the kites.

- **Suggestions.** The job ends with `done`, and every picture has something to review.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify suggestions"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /data/1
  B click --role button --name "Pre-label"
  B select --css '#pl-recipe' --option yolox_tiny_pose_synthetic
  B fill --css '#pl-weights' --value '{home}/models/det/best.pt'
  B click --css '[role=dialog] button[type=submit]'
  B wait --role dialog --has "#1"
  B job 1
  ```
- **Review.** `Least sure` lists both pictures with their doubt. Accepting turns the suggestions into labels.
  ```bash
  B open /data/1
  B click --role radio --name "Least sure"
  B wait --text "% unsure"
  B screenshot prelabel/unsure
  B open /annotate/1
  B wait --role heading --name objects
  B screenshot prelabel/suggested
  B click --role button --name "predictions"
  B api /api/annotate/items/1 --get item.n_pending --is 0
  B press Enter
  B wait-url 'annotate/2'
  B api /api/annotate/items/1 --get item.status --is '"done"'
  ```
- **Out and in.** The file holds the finished picture only; imported into a new project it gives the same boxes.
  ```bash
  B open /data/1
  B click --role button --name Export --exact
  B download --role link --name Download --to prelabel/labels.json
  CLI annotate export 1 '{home}/labels.json'
  CLI annotate new "verify import" --labels kite
  CLI annotate add-images 2 '{home}/datasets/synthetic_action/pose/images'
  B open /data/2
  B click --role button --name "Import labels" --exact
  B upload --css '#im-file' --file '{home}/labels.json'
  B click --css '[role=dialog] button[type=submit]'
  B wait --role dialog --has "into 1 images"
  ```
- **Command line.** A job of the same kind, for the second picture.
  ```bash
  CLI queue add yolox_tiny_pose_synthetic --kind prelabel --name "verify cli" -- --dataset 1 --weights '{home}/models/det/best.pt'
  B job 2
  ```
- **Error analysis.** The model runs on the finished picture. Only boxes it is 95 % sure of count, so that some labels have no partner.
  ```bash
  B open /data/1
  B click --role button --name "Pre-label"
  B select --css '#pl-recipe' --option yolox_tiny_pose_synthetic
  B fill --css '#pl-weights' --value '{home}/models/det/best.pt'
  B fill --css '#pl-conf' --value 0.95
  B select --css '#pl-mode' --option analyze
  B click --css '[role=dialog] button[type=submit]'
  B wait --role dialog --has "#3"
  B job 3
  B open /data/1
  B click --role radio --name Errors
  B wait --css '[aria-label="Images"] button'
  B screenshot prelabel/errors
  ```
- **Proof.** `prelabel/suggested.png` shows dashed boxes on the kites.

## Gotchas

- Pre-labelling runs on pictures without any label; `Run on` can also take those in progress, where your own boxes stay.
- Suggestions do not count for training or export until somebody accepts them.
