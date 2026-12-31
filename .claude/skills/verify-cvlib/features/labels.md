# Label more than boxes

The type chosen for a project decides what its editor draws: outlines, turned boxes, texts, classes of whole files, coloured pixels, segments or
the points of a skeleton. Every type saves by itself and finishes a picture with `Enter`,
once nothing is open or selected in it.

## Sub-features

- `label-polygon` outlines an object with corners (instance segmentation).
- `label-rotated` draws a box, turns it with its handle or the keys, and takes the turn back.
- `label-texts` boxes a word and types its text.
- `label-anomaly` marks a picture as normal, or outlines the defect.
- `label-class` gives a picture its one class.
- `label-semantic` paints classes of pixels.
- `label-panoptic` gives each object its own segment, and an area one segment per class.
- `label-points` places the points of a skeleton, visible or occluded.

## How to get to it (user POV)

- GUI: `Data & labels` (`/data`) → `New project` → a type → a picture. Videos: [label videos](video-labels.md).
- `cvlib annotate new NAME --task TYPE --labels …` makes the same projects from a terminal; `keypoint` also needs `--skeleton`, areas `--stuff`.

## Driving it with control.py

Preconditions: a fresh run. The steps depend on each other through the numbers of the pictures (two per project) and
the tool, which the browser remembers.

- **Outline.** The stored shape is a `polygon` with the three corners.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify polygon"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/1
  B press g
  B click-at 40 40 120 40 40 120
  B press Enter
  B api /api/annotate/items/1 --get annotations.*.geometry --is '[[40,40,120,40,40,120]]'
  ```
- **Turned box.** The stored geometry is centre, size and angle. The handle turns it, two undos bring 0° back.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify rotated"
  B check --role radio --name "Rotated box detection"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/3
  B press r
  B drag 60 60 140 100
  B api /api/annotate/items/3 --get annotations.0.geometry --is '[100,80,80,40,0]'
  B drag-by --testid turn-handle 60 0
  B api /api/annotate/items/3 --get annotations.0.geometry --is '[100,80,80,40,35]' --within 2
  B screenshot labels/rotated
  B press ]
  B api /api/annotate/items/3 --get annotations.0.geometry --is '[100,80,80,40,36]'
  B press Control+z Control+z
  B api /api/annotate/items/3 --get annotations.0.geometry --is '[100,80,80,40,0]'
  ```
- **Texts.** After a box the field has the focus; one undo takes one text back.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify texts"
  B check --role radio --name "Text recognition"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/5
  B drag 20 20 100 45
  B fill --label Text --exact --value "AB 12"
  B drag 20 70 100 95
  B fill --label Text --exact --value second
  B press Enter
  B api /api/annotate/items/5 --get annotations.*.attributes.text --is '["AB 12","second"]'
  B press Control+z
  B api /api/annotate/items/5 --get annotations.*.attributes.text --is '["AB 12",""]'
  B press Control+Shift+z Enter
  B api /api/annotate/items/5 --get item.status --is '"done"'
  ```
- **Normal or defective.** `n` says normal; an outlined area says defective; `n` again removes the area.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify anomaly"
  B check --role radio --name "Anomaly detection"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/7
  B wait --testid anomaly-state --has "Not decided"
  B press n
  B wait --testid anomaly-state --has Normal
  B click-at 40 40 90 40 65 90
  B press Enter
  B wait --testid anomaly-state --has "Defective: 1 area outlined"
  B api /api/annotate/items/7 --get annotations.*.shape_type --is '["polygon"]'
  B press n
  B api /api/annotate/items/7 --get annotations.*.shape_type --is '["tag"]'
  ```
- **One class per picture.** The number key picks it, `Enter` goes on.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify classes"
  B check --role radio --name "Image classification"
  B fill --css '#pj-labels' --value "cat, dog"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/9
  B press 2 Enter
  B wait-url 'annotate/10'
  B api /api/annotate/items/9 --get annotations.*.label_id --is '[2]'
  ```
- **Pixels.** The triangle takes 1 % of the picture; the rest is filled with the other class.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify pixels"
  B check --role radio --name "Semantic segmentation"
  B fill --css '#pj-labels' --value "kite, sky"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/11
  B press 1
  B click-at 20 20 60 20 20 60
  B press Enter Enter
  B wait --text "99%"
  B click --role radio --name "2 sky"
  B click --role button --name "Fill unlabelled with sky"
  B wait --role radio --name "2 sky 99%"
  B screenshot labels/pixels
  B press Enter
  B wait-url 'annotate/12'
  B api /api/annotate/items/11 --get item.status --is '"done"'
  B open /annotate/11
  B wait --role radio --name "1 kite 1.3%"
  ```
- **Segments.** Two objects of a class are two segments, and removing one leaves the other.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify panoptic"
  B check --role radio --name "Panoptic segmentation"
  B fill --css '#pj-labels' --value kite
  B fill --css '#pj-stuff' --value sky
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/13
  B press 1
  B click-at 20 20 60 20 20 60
  B press Enter Enter
  B click-at 120 20 160 20 120 60
  B press Enter Enter
  B press 2
  B click-at 90 90 130 90 90 130
  B press Enter Enter
  B api /api/annotate/items/13 --get annotations.*.label_id --is '[1,1,2]'
  B click --role button --name "Remove segment 2"
  B api /api/annotate/items/13 --get annotations.*.label_id --is '[1,2]'
  ```
- **Points of a skeleton.** Box, then five clicks in the order of the list. `v` makes the last one occluded (1; visible is 2).
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify points"
  B check --role radio --name "Keypoint estimation"
  B fill --css '#pj-labels' --value kite
  B click --role button --name "Simple (5 points)"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png
  B wait --role status --has "Added 2 files"
  B open /annotate/15
  B drag 60 40 180 160
  B press p
  B click-at 80 60 160 60 160 140 80 140 120 100
  B press v
  B screenshot labels/points
  B press Control+s
  B api /api/annotate/items/15 --get annotations.0.attributes.keypoints --is '[80,60,2,160,60,2,160,140,2,80,140,2,120,100,1]'
  ```
- **Command line.** A project for points names its skeleton; without one it is refused.
  ```bash
  CLI --fails --has skeleton -- annotate new "cli points" --task keypoint --labels kite
  CLI annotate new "cli points" --task keypoint --labels kite --skeleton kite5
  CLI --has "cli points" -- annotate ls
  ```
- **Proof.** The screenshots in `labels/`, and the stored shapes in `steps.jsonl`.

## Gotchas

- Clicks and drags count in pixels of the picture (320 × 192 here).
- In the pixel and segment editors the first `Enter` closes the polygon, the second applies it, and one more with nothing selected finishes the
  picture.
- The class field of a project is `#pj-labels`; panoptic projects also have `#pj-stuff` for areas, texts and video masks have no classes.
- `Enter` on a selected word goes to its text. A picture with one class is finished only once it has it.
- The points of keypoints are saved on `Ctrl+S`, when leaving the picture and shortly after an edit.
- Unlabelled pixels are no background: they are left out of training.
