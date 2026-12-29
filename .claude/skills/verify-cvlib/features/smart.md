# Label with the smart tool

One click on an object, or a box around it, gives its shape: Segment Anything (SAM) runs on the server. More clicks correct the shape.

## Sub-features

- `smart-box` makes a box or an outline of an object.
- `smart-correct` adds a part with `Shift`, leaves one out with the right button.
- `smart-mask` fills the pixels of an object in a segmentation project.

## How to get to it (user POV)

- GUI: a picture of a `Detection / segmentation` project → `Smart` (`S`), with `What a click makes` beside it.
- GUI: a picture of a segmentation or video mask project → `Selection` → `Smart` (`G`).

## Driving it with control.py

Preconditions: a fresh run on a machine that can fetch the official weights from `dl.fbaipublicfiles.com` once (375 MB, then kept in the cache of
cvlib). On a CPU the first click on a picture takes some ten seconds.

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
- **Outline, then a correction.** The second click with `Shift` changes the same shape instead of adding one.
  ```bash
  B select --label "What a click makes" --option Polygon
  B click-at 88 150
  B api /api/annotate/items/1 --get annotations.*.shape_type --is '["bbox","polygon"]' --timeout 120
  B click-at 81 160 --hold Shift
  B wait --role heading --name "2 objects"
  B screenshot smart/outline
  ```
- **Pixels.** The page says how many pixels will change; `Enter` fills them.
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
  B wait --role button --name Undo
  B screenshot smart/pixels
  B press Enter
  B api /api/annotate/items/3 --get item.status --is '"done"'
  ```
- **Proof.** Look at `smart/outline.png` and `smart/pixels.png`: the shape follows the kite. The numbers alone do not show that.

## Gotchas

- A click on the background gives a shape as large as the picture. That is SAM's answer, not an error.
- A failed download is shown on the page and the next click tries again. Without access to the weights report the feature as not verified; do not
  make up an answer. `web/e2e/labels.spec.ts` checks the clicks with made-up answers.
