# Label with the smart tool

One click on an object, or a box around it, gives its shape: Segment Anything (SAM) runs on the server. More clicks correct the shape.

## Sub-features

- `smart-box` makes a box or an outline of an object.
- `smart-correct` adds a part with `Shift`, leaves one out with the right button (or `Alt`), takes the last click back with `Backspace`.
- `smart-mask` fills the pixels of an object in a segmentation project, or keeps them as a prediction.

## How to get to it (user POV)

- GUI: a picture of a `Detection / segmentation` project → `Smart` (`S`), with `What a click makes` beside it. Projects with
  turned boxes, texts and defects have `Smart` too, without that choice.
- GUI: a picture of a segmentation or video mask project → `Selection` → `Smart` (`G`).

## Driving it with control.py

Preconditions: a fresh run on a machine that can fetch the official weights from `dl.fbaipublicfiles.com` (375 MB). They are kept in the data
folder of cvlib, and every run has a new one: each run downloads them again. On a CPU the first click on a picture takes some ten seconds.

- **Box around an object.** The kite at the top right gives a box of about 30 × 52 pixels, marked as made by SAM.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify smart"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/1
  B press s
  B drag 235 5 270 62
  B api /api/annotate/items/1 --get annotations.*.source --is '["sam"]' --timeout 900
  B api /api/annotate/items/1 --get annotations.0.geometry
  ```
- **Outline, then corrections.** A click with `Shift` and one with the right button change the same shape instead of adding one. Each leaves a mark.
  ```bash
  B select --label "What a click makes" --option Polygon
  B click-at 88 150
  B api /api/annotate/items/1 --get annotations.*.shape_type --is '["bbox","polygon"]' --timeout 120
  B click-at 81 160 --hold Shift
  B wait --testid smart-click --nth 1
  B wait --text "Finding the object" --gone --timeout 120
  B click-at 60 120 --button right
  B wait --testid smart-click --nth 2
  B wait --text "Finding the object" --gone --timeout 120
  B wait --role heading --name "2 objects"
  B screenshot smart/outline
  ```
- **Pixels.** The page says how many pixels will change; `Enter` fills them, and some 1 % of the picture has a class.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify smart pixels"
  B check --role radio --name "Semantic segmentation"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png
  B wait --role status --has "Added 1 file"
  B open /annotate/3
  B click --role radio --name Smart
  B drag 235 5 270 62
  B wait --text "become kite" --timeout 300
  B press Enter
  B wait --css '[data-testid=mask-preview]' --gone
  B wait --testid mask-unlabelled --has 99
  B screenshot smart/pixels
  B press Enter
  B api /api/annotate/items/3 --get item.status --is '"done"'
  ```
- **Proof.** Look at `smart/outline.png` and `smart/pixels.png`: the shape follows the kite. The numbers alone do not show that.

## Gotchas

- A click on the background gives a shape as large as the picture. That is SAM's answer, not an error.
- A failed download is shown on the page and the next click tries again. Without access to the weights report the feature as not verified; do not
  make up an answer. `web/e2e/labels.spec.ts` checks the clicks with made-up answers.
