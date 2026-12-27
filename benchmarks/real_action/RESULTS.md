# Action recognition on real footage

`walking` / `standing` on real videos of people, from the video file to the recognised segments. One small round:
it shows how the pipeline behaves on people, not how well the method can do. How to repeat it, the split and the
rules: [docs/en/guides/real-action-check.md](../../docs/en/guides/real-action-check.md). Synthetic results are kept apart in
[action-recognition.md](../../docs/en/features/action-recognition.md#measured).

## Setup

| | |
|---|---|
| Detector | `yolox_s` (official COCO weights), person only |
| Tracker | ByteTrack, default settings |
| Keypoints | `simplepose_r18_coco` (official weights), COCO-17 |
| Action model | recipe `pose_tcn_action` unchanged: windows of 16 samples at 10 per second, stride 4, 40 epochs, batch 32, AdamW 0.002 |
| Recognition | threshold 0.6, minimum duration 0.3 s (defaults). Chosen before any test video was recognised; validation gave no reason to change them. After a first recognition run on the test videos, and before any score was computed, one defect was fixed (segments that lay between two processed frames); model and settings stayed the same |
| Labels | entered in the GUI (46 segments), snapshot and training queued from the dataset page |
| Machine | 4 cores of an Intel Xeon 2.1 GHz, no GPU |

| Split | Videos | Groups | `walking` / `standing` segments | Windows | Left out |
|---|---|---|---|---|---|
| training | 5 | 2 (`intel-office`, `intel-store`) | 26 / 11 | 84 / 230 | 18 `cut_off`, 14 `transition`, 7 `occluded`, 5 `other_movement` |
| validation | 1 | 1 (`intel-warehouse`) | 7 / 2 | 63 / 40 | 6 `cut_off`, 4 `transition` |
| test | 2 | 1 (`meva-2018-03-11`, two cameras) | 17 / 11 | — | 4 `transition`, 4 `occluded`, 2 `other_movement` |

Validation windows at the best epoch (36 of 40): 103 of 103 right. One recording of nine segments is too small a set to
read more into it, as the test shows.

## Test: end to end

From [`report.json`](report.json). Unit: one labelled person on one processed frame inside a labelled segment, 2123 in
all. Person-frames without a track stay in every denominator.

| | Count | Share of 2123 |
|---|---|---|
| correct | 1684 | 0.793 (accuracy) |
| wrong | 291 | 0.137 |
| unknown | 68 | 0.032 |
| no track | 80 | 0.038 |

- **Macro F1 0.820.** Known coverage 0.930 (1975 of 2123). Accuracy where an action was given 0.853 (1684 of 1975).
- **Segments** (most frequent outcome of their frames): 25 of 28 correct, 2 wrong, 0 unknown, 1 without a track.

| Truth \ answer | `walking` | `standing` | unknown | no track | Total |
|---|---|---|---|---|---|
| `walking` | 671 | 85 | 19 | 1 | 776 |
| `standing` | 206 | 1013 | 49 | 79 | 1347 |

| Class | Person-frames | Segments | Precision | Recall | F1 |
|---|---|---|---|---|---|
| `walking` | 776 | 17 | 0.765 | 0.865 | 0.812 |
| `standing` | 1347 | 11 | 0.923 | 0.752 | 0.829 |

The frames of one segment are not independent: 150 of the 291 wrong frames are a single person. With 28 segments of
12 people, eight of them labelled in both cameras, the numbers would move a lot with other footage.

## Failures looked at

| Test segment | Outcome | Cause |
|---|---|---|
| G299 `black-shirt`, 151–600, standing | 150 frames `walking` | **Classification.** One track, every frame detected, skeleton on the body. The person faces the camera with the feet together. All 11 training segments of `standing` show the person from behind, while 14 of the 26 `walking` ones face the camera, so the view probably stands in for the action (see below) |
| G330 `suit`, 0–110, walking | 37 frames `standing` | **Classification.** One track, skeleton right. The person walks away from the camera. The person hardly moves across the picture (at most 0.06 of the body size in 1.5 s, others in this video 0.3 and more), and only 4 of 84 training windows of `walking` are like that; the ankles do move (0.04 to 0.06, training `standing` at most 0.014 in 95 % of the windows). Taking the sideways motion out of the training windows turned 21 of the 84 into `standing`; giving this person 0.6 of it turned 3 of 7 windows into `walking`. So the model partly recognises "moves across the picture". A known limit of this small check model; it is not tuned further. The second camera sees the same walk from the front and gets it right |
| G330 `bag`, 210–600, standing | 78 no track, 43 `walking`, 10 unknown | **Detection, then classification.** From about frame 330 the detector gives no separate box, because another person stands partly in front; track 16 is lost and never comes back. Before that the person faces the camera, as in the first row |
| G330 `hood`, 965–1395, walking | 84 correct, 48 `standing`, 12 unknown | **Classification.** The errors fall mostly where the person, walking away from the camera, lifts both hands to the hood (about frames 1200–1300); no training segment was checked for such a pose |
| G330 `hat`, 60–330, standing | 44 correct, 13 `walking`, 33 unknown, 1 no track | **Missed boxes and unstable boxes.** The person stands between chairs; 11 frames have no detection and the box jumps, which moves the skeleton. 24 unknown frames are below the threshold, 9 have no keypoints |

**View and action.** The view was computed from the skeletons: median of (left minus right shoulder x) / torso length,
front above 0.25, back below −0.25.

| Segments | front | side | back |
|---|---|---|---|
| training `walking` / `standing` | 14 / 0 | 0 / 0 | 12 / 11 |
| test `standing`: correct of all | 0 of 2 | — | 9 of 9 |
| test `walking`: correct of all | 4 of 4 | 3 of 3 | 9 of 10 |

No failure was caused by windows with too little data or by weak keypoints: at least 98.5 % of the points inside the
labelled segments were above the confidence limit. ID changes: every segment lies on one track, except `red-pullover` in G330 (two IDs near the crossing with `hood` at frame 1395).

What to try next, on new training footage and a new test recording: `standing` seen from the front first of all, then
people beside furniture and people who move their arms while they walk. The present test videos have now been looked at and must not be used to tune.

## Tracks and skeletons looked at

| Case | Where | Seen |
|---|---|---|
| front | `face-demographics-walking`, `…-and-pause` | skeleton on the body; the person's right side on the left of the picture, as it should be |
| back and side | `people-detection`, `worker-zone-detection` | skeleton on the body, sides right also when a person turns from the back to the side |
| short occlusion | `store-aisle-detection`, frames 1038–1068 | the person in green is hidden by another one: track 2 is lost, its keypoints are `null` for ten processed frames, and the same person comes back as track 4 (an ID change) |

IDF1 and PCK are not given: these videos have no complete identities and no keypoint truth. The accuracy of the
keypoint weights on COCO is in
[keypoint-estimation.md](../../docs/en/features/keypoint-estimation.md#human-keypoints-with-official-weights).

## Speed on the CPU

One job with four threads and nothing else running, detection cache off. Milliseconds per processed frame:

| Video | Frames | Detector | Keypoints | Tracker | Crops | Reading | Drawing | Writing | End to end |
|---|---|---|---|---|---|---|---|---|---|
| 1920×1080, crowd (`meva-gym-G330`) | 80 | 145 | 228 | 1.2 | 0.1 | 3.7 | 5.5 | 15.4 | 2.5 fps |
| 768×432, few people (`people-detection`) | 40 | 178 | 39 | 0.4 | 0.04 | 1.2 | 0.7 | 2.7 | 4.5 fps |

The detector works at 640 pixels whatever the video, so its time hardly depends on the resolution; keypoints cost time per
person. The job that recognises actions on finished tracks took 0.6 s for `meva-gym-G330` (41 tracks) and 0.2 s for
`meva-gym-G299` (27 tracks). Training took 12 s for 40 epochs, start of the process included. No GPU was available: GPU
training and inference are not measured.

## Credits

- Intel IoT DevKit sample videos, © Intel Corporation, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  commit `57978890822836f2b4743852f04f62fc511757e4`.
- MEVA dataset, Kitware Inc. and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the first 1500 frames of
  two recordings.

No frame of the footage is part of this repository.
