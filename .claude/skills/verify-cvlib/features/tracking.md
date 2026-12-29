# Track objects and poses

A user runs a pipeline over a video. The result page plays the video with boxes, IDs and skeletons, lists the tracks, and with ground truth
the metrics and errors.

## Sub-features

- `track-check` checks a pipeline before it runs.
- `track-run` queues it and opens the result page.
- `track-view` steps through frames and shows the points of a track.
- `track-errors` lists the errors against the ground truth.

## How to get to it (user POV)

- GUI: `Pipelines` (`/pipelines`) → a saved pipeline → `Check`, `Run`; the result later from `Experiments`.
- Not driven here: `cvlib pipeline run FILE`, `cvlib track run`, and a new pipeline from a template.

## Driving it with control.py

Preconditions: `$C up $RUN --models`. That run has the pipeline `e2e-poses` (video `action-000`, detector, tracker, keypoints, ground truth).

- **Check.** The status reads `checked: ready to run`.
  ```bash
  B open /pipelines/edit/e2e-poses
  B click --role button --name Check --exact
  B wait --testid pipeline-status --has "ready to run" --timeout 60
  ```
- **Run.** The result page of the new job opens; the job ends with `done`.
  ```bash
  B click --role button --name Run --exact
  B click --css '[role=dialog] button[type=submit]'
  B wait-url '/tracking/\d+'
  B job 1
  ```
- **Look at a track.** The page jumps to its first frame and lists five points: top, left, right, bottom, centre.
  ```bash
  B open /tracking/1
  B click --css '[data-testid^="track-"]:not([data-testid="track-canvas"])' --nth 0
  B wait --testid pose-table --has top
  B text --testid pose-track
  B text --testid frame-number
  B screenshot tracking/poses
  ```
- **Second view.** In the line of the file with that `frame`, the entry with that `track_id` has the same coordinates, rounded to two digits.
  ```bash
  B api /api/jobs/1/files/outputs/poses.jsonl
  ```
- **Step.** The frame number grows by one.
  ```bash
  B click --role button --name "Next frame"
  B text --testid frame-number
  ```
- **Errors and metrics.** The page has buttons such as `ID switch 2` and a table with HOTA, MOTA and IDF1.
  ```bash
  B snapshot tracking/page
  ```
- **From a template.** Video, detector and weights are filled in on the page; the check finds nothing missing and the pipeline is saved.
  ```bash
  CLI pipeline template track-video --video '{home}/datasets/synthetic_action/videos/action-000.mp4' --recipe yolox_tiny_pose_synthetic --weights '{home}/models/det/best.pt' -o '{home}/boxes.yaml'
  B open /pipelines
  B click --role link --name "Track objects in a video"
  B wait-url 'template=track-video'
  B wait --testid pipeline-status --has error
  B open /pipelines
  B upload --css 'input[type=file]' --file '{home}/boxes.yaml'
  B wait-url '/pipelines/edit/'
  B click --role button --name Check --exact
  B wait --testid pipeline-status --has "ready to run" --timeout 60
  ```
- **Command line.** The same video through a detector and a tracker, and the same file as a pipeline; both print what they wrote.
  ```bash
  CLI --has HOTA -- track run '{home}/datasets/synthetic_action/videos/action-000.mp4' --recipe yolox_tiny_pose_synthetic --weights '{home}/models/det/best.pt' --gt '{home}/datasets/synthetic_action/videos/action-000/gt/gt.txt' --out '{home}/track' --device cpu
  CLI pipeline validate '{home}/boxes.yaml'
  CLI pipeline run '{home}/boxes.yaml' --out '{home}/run' --device cpu
  ```
- **Proof.** `tracking/poses.png` (box and skeleton lie on the kite) and `tracking/page.aria.txt`.

## Gotchas

- Without `--models` the pipeline does not exist.
- The canvas also has a `track-…` test id: exclude it as above.
- Frame 0 has no track yet; tracks begin some frames later.
- The models have seen the frames of this video. ID switches and errors are expected and say nothing about quality.
