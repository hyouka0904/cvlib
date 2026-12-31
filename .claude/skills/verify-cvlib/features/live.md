# Watch a camera or a video live

A user points a model at a camera, a network stream or a video file and sees the results on the running picture, or tries a model on one picture.

## Sub-features

- `live-file` plays an uploaded video through a model.
- `live-stop` stops and removes a stream.
- `live-cli` runs the same on the command line and saves the video.
- `live-image` tries a model on a picture, on the page or for a whole folder in a terminal.
- `live-video` runs a model over a video once, as a job.
- `live-folder` runs a model over a folder as a job, whose page shows the pictures.

## How to get to it (user POV)

- GUI: `Live` (`/live`); `Inference` (`/inference`), also from a finished training and from the overview.
- `cvlib stream SOURCE RECIPE` and `cvlib predict RECIPE SOURCE` in a terminal; the source of a detector is a picture, a folder or a video.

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
- **A picture, then a video.** The picture is answered on the page with the time it took; the video becomes job 1.
  ```bash
  B open /inference
  B select --css '#inf-recipe' --option yolox_synthetic_smoke
  B upload --css 'form input[accept="image/*"]' --file datasets/synthetic_action/pose/images/train_000_004.png
  B wait --text "ms on cpu" --timeout 90
  B screenshot live/inference
  B click --role radio --name Video --exact
  B upload --css 'form input[accept="video/*"]' --file datasets/synthetic_action/videos/action-000.mp4
  B wait-url '/experiments/1' --timeout 60
  B job 1
  B wait --text "Detections (JSON)"
  ```
- **Command line.** The stream ends with the file: `--output` keeps the video, `--save` the results. `predict` writes a picture, and for a folder a
  line and a picture per file.
  ```bash
  CLI stream '{home}/datasets/synthetic_action/videos/action-000.mp4' yolox_synthetic_smoke --device cpu --output '{home}/live.mp4' --save '{home}/live.jsonl'
  CLI predict yolox_synthetic_smoke '{home}/datasets/synthetic_action/pose/images/train_000_004.png' --device cpu --output '{home}/predicted.png'
  CLI --has '"file"' -- predict yolox_synthetic_smoke '{home}/datasets/synthetic_vos/images/val00' --device cpu --output '{home}/drawn'
  ```
- **A folder as a job.** The page of job 2 shows every picture; a click opens it.
  ```bash
  CLI queue add yolox_synthetic_smoke --kind predict -- '{home}/datasets/synthetic_vos/images/val00'
  B job 2
  B open /experiments/2
  B wait --css 'main li img' --nth 9
  B screenshot live/folder
  ```
- **Proof.** `live/picture.png` shows the video with frames per second and delay.

## Gotchas

- A physical camera and an RTSP stream cannot be verified here: there is no camera in the run. Report `Camera` and `Address` as not driven. What a
  stream does when its source goes away is covered by `tests/test_stream.py`.
- The numbers below the picture are the speed of this CPU.
