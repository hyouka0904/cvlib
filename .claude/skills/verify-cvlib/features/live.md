# Watch a camera or a video live

A user points a model at a camera, a network stream or a video file and sees the results on the running picture, or tries a model on one picture.

## Sub-features

- `live-file` plays an uploaded video through a model.
- `live-stop` stops and removes a stream.
- `live-cli` runs the same on the command line and saves the video.
- `live-image` tries a model on a picture.

## How to get to it (user POV)

- GUI: `Live` (`/live`); `Inference` (`/inference`).
- `cvlib stream SOURCE RECIPE` and `cvlib predict RECIPE IMAGE` in a terminal.

## Driving it with control.py

Preconditions: a fresh run. The model is untrained: this shows that pictures run through it, not that it finds anything.

- **Play a file.** The picture appears and the list has the stream.
  ```bash
  B open /live
  B click --role radio --name "Video file"
  B upload --testid live-upload --file datasets/synthetic_action/videos/action-000.mp4
  B check --label "Start over when it ends"
  B select --css '#live-recipe' --option yolox_synthetic_smoke
  B click --role button --name Start --exact
  B wait --testid live-picture --timeout 90
  B wait --testid live-list --has action-000
  B screenshot live/picture
  ```
- **Stop and remove.**
  ```bash
  B click --role button --name Stop --exact
  B wait --testid live-list --has stopped
  B click --role button --name Remove
  B wait --text "No streams yet"
  ```
- **Command line.** The stream ends with the file; `predict` writes a picture.
  ```bash
  CLI stream '{home}/datasets/synthetic_action/videos/action-000.mp4' yolox_synthetic_smoke --device cpu --save '{home}/live.mp4'
  CLI predict yolox_synthetic_smoke '{home}/datasets/synthetic_action/pose/images/train_000_004.png' --device cpu --output '{home}/predicted.png'
  ```
- **Proof.** `live/picture.png` shows the video with frames per second and delay.

## Gotchas

- A physical camera and an RTSP stream cannot be verified here: there is no camera in the run. Report `Camera` and `Address` as not driven. What a
  stream does when its source goes away is covered by `tests/test_stream.py`.
- The numbers beside the picture are the speed of this CPU.
