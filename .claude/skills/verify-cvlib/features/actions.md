# Recognise and label actions

A user has tracked poses in a video. An action model names what each tracked object does over time; the user can label such stretches, correct
single points of a pose, and use both as training data.

## Sub-features

- `action-recognise` classifies the tracks of a finished run and lists the stretches.
- `action-label` labels a stretch of a track by hand, deletes one, and finishes the video.
- `action-points` corrects a point of a tracked object in the annotation editor.

## How to get to it (user POV)

- GUI: a finished run (`/tracking/N`) → `Recognise actions`, card `Action labels`, `Send to annotation`.
- GUI: `Data & labels` → a project `Action recognition` → `Add` beside a finished run.

## Driving it with control.py

Preconditions: `$C up $RUN --models`, for the pipeline `e2e-poses`.

- **A run with poses, and an action model.**
  ```bash
  CLI queue add '{home}/pipelines/e2e-poses.yaml' --kind pipeline
  CLI queue add pose_tcn_action_synthetic_smoke --name "verify action model"
  B job 1
  B job 2
  ```
- **Recognise.** For a chosen track the table lists its stretches with class and frames; the file has those of all tracks.
  ```bash
  B open /tracking/1
  B click --testid act-recognise
  B wait --css '#act-model' --has "verify action model"
  B click --testid act-queue
  B wait --role dialog --has "#3"
  B job 3
  B open /tracking/1
  B click --css '[data-testid^="track-"]:not([data-testid="track-canvas"])' --nth 0
  B wait --css '[data-testid=action-segments] tbody tr'
  B download --testid act-jsonl --to actions/segments.jsonl
  B screenshot actions/segments
  ```
- **Label by hand.** Frames 4 to 12 of the first track are `wave`, frames 14 to 20 `jump`. After `jump` is deleted the dataset counts one segment and
  one finished video.
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify actions"
  B check --role radio --name "Action recognition"
  B fill --css '#pj-labels' --value "wave, jump"
  B click --role button --name Create --exact
  B click --css '[data-testid=act-pose-jobs] button' --nth 0
  B click --css '[data-testid=act-sources] tbody tr a' --nth 0
  B wait-url '/tracking/1'
  B click --css '[data-testid^="track-"]:not([data-testid="track-canvas"])' --nth 0
  B fill --testid act-start --value 4
  B fill --testid act-end --value 12
  B click --role radio --name wave
  B click --testid act-save
  B wait --testid label-list --has wave
  B fill --testid act-start --value 14
  B fill --testid act-end --value 20
  B click --role radio --name jump
  B click --testid act-save
  B wait --testid label-list --has jump
  B api /api/annotate/datasets/1/actions --get classes.*.segments --is '[1,1]'
  B click --role button --name "frames 14–20"
  B click --testid act-finished
  B click --testid act-open-dataset
  B wait --testid act-classes-table --has wave
  B api /api/annotate/datasets/1/actions --get classes.*.segments --is '[1,0]'
  B api /api/annotate/datasets/1/actions --get sources.*.finished --is '[true]'
  ```
- **Correct a point.** The dragged point is marked as corrected by hand.
  ```bash
  B open /tracking/1
  B click --role button --name "Send to annotation"
  B click --role button --name Send --exact
  B click --role link --name "Open in the annotation editor"
  B wait --testid kpt-canvas
  B click --role button --name "to review ▶"
  B drag-by --css '[data-testid=kpt-point-0-0] circle' --nth 0 24 16
  B press Control+s
  B wait --testid kpt-save --has Saved
  B wait --css '[data-testid=kpt-point-0-0][data-state=manual] circle'
  B screenshot actions/corrected
  ```
- **Proof.** `actions/segments.jsonl` has the stretches that `actions/segments.png` shows.

## Gotchas

- The models were trained for seconds: which action they name says nothing.
- The table stays away until a track is chosen in the list.
- `Recognise actions` offers every finished action training. If it was trained on other points than those of the run, the job fails and says so.
- Stretches count for training before the video is finished, too. A training needs labels from at least two videos; this run has one.
