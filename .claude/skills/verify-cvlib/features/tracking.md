# Track objects and poses

A user runs a pipeline over a video. The result page plays the video with boxes, IDs and skeletons, lists the tracks, and with ground truth
the metrics and errors.

## Sub-features

- `track-check` checks a pipeline before it runs.
- `track-run` queues it and opens the result page.
- `track-view` steps through frames and shows the points of a track.
- `track-errors` lists the errors against the ground truth.
- `track-send` puts the tracks into a labelling project, as boxes to review.
- `track-cli` runs a tracker or a pipeline without the server.

## How to get to it (user POV)

- GUI: `Pipelines` (`/pipelines`) → a saved pipeline, a template or `Import` → `Check`, `Run`; the result later from `Recent runs` there or from
  `Experiments`; on the result `Send to annotation`.
- `cvlib track run VIDEO`, `cvlib pipeline template|validate|run` in a terminal.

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
- **Tracks as labels.** Without the points the tracks become boxes on keyframes that wait for a review.
  ```bash
  B open /tracking/1
  B click --role button --name "Send to annotation"
  B uncheck --role checkbox --name "With keypoints"
  B fill --css '#sd-name' --value "verify tracks"
  B click --role button --name Send --exact
  B wait --css '[role=dialog] [role=status]' --has "waiting for review"
  B click --role link --name "Open in the annotation editor"
  B wait --testid track-list --has kite
  B api /api/annotate/items/1 --get annotations.0.source --is '"tracker"'
  B screenshot tracking/sent
  ```
- **From a template.** Opened on the page, a template says what is still missing. Filled in on the command line and imported as a file, it is ready.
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
