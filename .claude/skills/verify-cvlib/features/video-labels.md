# Label videos

A user follows an object through a video with boxes on a few frames, gives a video or parts of it a class, or paints the masks of objects frame by
frame.

## Sub-features

- `video-track` draws a box on two frames; the frames between follow. A track can be split.
- `video-class` gives a whole video its class, or stretches of it their own.
- `video-masks` paints objects on frames and confirms them.
- `video-propagate` lets a model carry the masks of a frame on through the video.

## How to get to it (user POV)

- GUI: `Data & labels` → `New project` with the type `Detection / segmentation`, `Video classification` or `Video object masks` → a video.

## Driving it with control.py

Preconditions: a fresh run.

- **Track.** Keyframes on frame 0 and 4; frame 2 shows a box halfway.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify track"
  B fill --css '#pj-labels' --value kite
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/videos/action-000.mp4
  B wait --role status --has "Added 1 file"
  B open /annotate/1
  B drag 40 30 130 100
  B wait --testid track-list --has 1–1
  B press . . . .
  B drag 85 65 105 75
  B wait --testid track-list --has 1–5
  B api /api/annotate/items/1 --get annotations.*.frame --is '[0,4]'
  B api /api/annotate/items/1 --get annotations.*.track_id --is '[1,1]'
  B press , ,
  B wait --role complementary --has "50, 35, 90, 70"
  B screenshot video/track
  B click --role button --name "Split here"
  B wait --testid track-list --has "#2"
  ```
- **Classes.** The whole video is `run`. Marking frames 1 to 7 as `jump` takes that class away: only the stretch is stored, also after a reload.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify clips"
  B check --role radio --name "Video classification"
  B fill --css '#pj-labels' --value "run, jump"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/videos/action-000.mp4
  B wait --role status --has "Added 1 file"
  B open /annotate/2
  B wait --testid cuts-lane
  B press 1
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[1]'
  B press i
  B wait --testid cut-mark
  B press . . . . . .
  B press 2
  B wait --testid cuts-lane --has "jump"
  B open /annotate/2
  B wait --role button --name "jump 1–7"
  B api /api/annotate/items/2 --get annotations.*.geometry --is '[[0,6]]'
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[2]'
  ```
- **Masks.** Two objects on frame 1, no object on frame 2; both frames count as confirmed, and the video can be finished.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify masks"
  B check --role radio --name "Video object masks"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/videos/action-000.mp4
  B wait --role status --has "Added 1 file"
  B open /annotate/3
  B click-at 20 20 60 20 20 60
  B press Enter Enter
  B wait --testid frame-state --has confirmed
  B press n
  B click-at 100 20 140 20 100 60
  B press Enter Enter
  B api /api/annotate/items/3/mask-frames --get frames --is '[{"frame":0,"state":"confirmed","objects":[1,2]}]'
  B screenshot video/masks
  B press .
  B wait --testid frame-state --has "no mask"
  B press c
  B wait --testid n-confirmed --has "2 confirmed"
  ```
- **Carry on with a model.** A mask model is trained for seconds first. From frame 1 it fills the unconfirmed frames; frame 2 stays confirmed.
  ```bash
  CLI queue add stcn_synthetic_smoke --name "verify masks model"
  B job 1
  B open /annotate/3
  B wait --testid frame-state --has confirmed
  B select --css '[data-testid=propagate] select' --option "verify masks model"
  B click --role button --name "Propagate from frame 1"
  B job 2
  B open /annotate/3
  B wait --testid n-propagated --has propagated
  B api /api/annotate/items/3/mask-frames --get frames.1.state --is '"confirmed"'
  B api /api/annotate/items/3/mask-frames --get frames.2.state --is '"propagated"'
  B screenshot video/propagated
  B click --role button --name "Confirm all propagated"
  B wait --testid n-propagated --has "0 propagated"
  B click --role button --name "Video done, next"
  B api /api/annotate/items/3 --get item.status --is '"done"'
  ```
- **Proof.** `video/track.png`, `video/masks.png` and the stored frames in `steps.jsonl`.

## Gotchas

- Frames count from 1 on the page and from 0 in the stored data.
- `.` and `,` step through the video; a mask is saved on the frame it was drawn on, shortly after the edit and when the user
  leaves the frame.
- `Propagate` starts with `STCN, published weights`, which are downloaded. The steps choose the model trained here instead; it has seen a few
  seconds of made-up shapes, so its masks are poor. The step shows that they arrive and can be confirmed.
