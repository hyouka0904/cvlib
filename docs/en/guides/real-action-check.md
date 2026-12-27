# Checking action recognition on real footage

How to repeat the check of skeleton action recognition on real videos of people: public footage → person detection →
tracking → human keypoints → labelled segments → training → recognition on videos of a separate recording → scores and a
look at the page. The results are in [`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md); how the parts work is in
[action-recognition.md](../features/action-recognition.md) and
[keypoint-estimation.md](../features/keypoint-estimation.md#human-keypoints-with-official-weights).

| File | Content |
|---|---|
| [`benchmarks/real_action/videos.yaml`](../../../benchmarks/real_action/videos.yaml) | every video: URL, SHA-256, licence, split, group, frame step |
| [`benchmarks/real_action/dev_labels.json`](../../../benchmarks/real_action/dev_labels.json) | training and validation segments per track, and the stretches left out with the reason |
| [`benchmarks/real_action/test_truth.json`](../../../benchmarks/real_action/test_truth.json) | people of the test videos: boxes at key frames and their segments |
| [`scripts/real_action.py`](../../../scripts/real_action.py) | `fetch`, `track`, `score` |

## Footage and split

| Group | Videos | Split | Source and licence |
|---|---|---|---|
| `intel-office` | `face-demographics-walking`, `face-demographics-walking-and-pause`, `people-detection`, `one-by-one-person-detection` | training / validation | [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0 |
| `intel-store` | `store-aisle-detection` | training / validation | same |
| `intel-warehouse` | `worker-zone-detection` | training / validation | same |
| `meva-2018-03-11` | `meva-gym-G330`, `meva-gym-G299` | test only | [MEVA](https://mevadata.org) (Kitware / IARPA), CC BY 4.0 |

The videos are downloaded, never committed. Nobody published who is in the Intel videos, so the grouping rests on what
can be checked by looking:

- the four office videos share one place and people (the same faces and clothes appear in several of them), so they are
  one group;
- the shop and the warehouse are other places with other people as far as clothes, build and faces show. That these are
  different persons cannot be proven;
- the two test videos show the same minute of the same gym from two cameras, so they are one group. MEVA was recorded
  by another organisation with its own actors, in another place and year. Neither video was used for training, for
  choosing the model or for the threshold.

## Labelling rules

Two classes. A stretch that fits neither is left out **with a reason**. That is not the model's *unknown*: a stretch left
out is never scored, an *unknown* answer inside a labelled segment is.

| Label | Rule |
|---|---|
| `walking` | steps with displacement; the legs are in the picture at least to the knees |
| `standing` | both feet stay in place for the whole segment; arms may move, the upper body may lean. At most the first 15 s per segment |
| left out: `transition` | starting, stopping, turning on the spot, shifting steps |
| left out: `cut_off` | the legs are outside the picture, so nobody can tell from the visible body |
| left out: `occluded` | another person or an object hides most of the body or the legs |
| left out: `other_movement` | bending, squatting, kneeling, carrying |

The test truth was made from the videos alone, before recognition ran on them. It covers people at least about 110 pixels
high whose ankles are visible; the heavily overlapping group and the people sitting in the background are not labelled.
Boxes are given at key frames and are linear in between. The truth names people, not track IDs, so a person the
detector misses still counts.

## Steps

You need the GUI built once ([setup](setup.md)). No GPU is needed; on 4 CPU cores tracking takes most of the time.

```bash
python scripts/real_action.py fetch ~/real-videos
```

```bash
cvlib serve --port 8000 --max-cpu-jobs 2
```

```bash
python scripts/real_action.py track ~/real-videos --server http://127.0.0.1:8000 -o jobs.json
```

`track` queues one `track-keypoints` job per video: YOLOX-S (person only), ByteTrack, `simplepose_r18_coco`, about ten
frames per second. The weights are downloaded on first use. With several CPU jobs at once, set `OMP_NUM_THREADS` to the
cores divided by the jobs before starting the server; otherwise the jobs slow each other down.

Then in the GUI:

1. **Data → New project**: *Action recognition*, classes `walking, standing`.
2. Open each training video from the dataset page and enter the segments of `dev_labels.json` (track, first frame, last
   frame, class). The entries with `excluded` are not entered. Track IDs hold for the settings of `track`; look at the
   video before saving, in particular after changing a model.
3. On the dataset page give every video its *group* from `videos.yaml`.
4. **Train on it**: recipe `pose_tcn_action`, validation share 0.35. Whole groups go to one side.
5. When the training is done, open a test video's job, **Recognise actions**, choose the training, queue it.
6. Pick a track, compare the segments with the video and download the CSV and JSON Lines files.

Score the test videos (`--poses` and `--actions` in the same order):

```bash
python scripts/real_action.py score --truth benchmarks/real_action/test_truth.json \
    --poses RUN_G330/outputs/poses.jsonl RUN_G299/outputs/poses.jsonl \
    --actions ACT_G330/outputs/actions.jsonl ACT_G299/outputs/actions.jsonl -o report.json
```

## Reading the scores

The unit is one labelled person on one processed frame inside a labelled segment. On each frame people and tracks are
matched one to one by box overlap (IoU ≥ 0.3). Every unit has one outcome:

| Outcome | Meaning |
|---|---|
| `correct`, `wrong` | the person's track has an action, the same or another one |
| `unknown` | there is a track, but the recognition gave no action (`low_score`, `not_enough_data`, `no_data`, `too_short`) |
| `no_track` | no track lies on the person: not detected, lost, or its box went to someone else |

| Number | Denominator |
|---|---|
| accuracy | all labelled person-frames, `unknown` and `no_track` included |
| accuracy when known | person-frames with an answer |
| known coverage | all labelled person-frames |
| recall of a class | all labelled person-frames of that class, `unknown` and `no_track` included |
| precision of a class | labelled person-frames answered with that class |
| macro F1 | mean of the per-class F1 from the two rows above |
| segment outcomes | all labelled segments; a segment has the most frequent outcome of its frames, a tie goes to the worse one |

IDF1 and PCK are not reported: there are no complete identities and no keypoint truth for these videos.
