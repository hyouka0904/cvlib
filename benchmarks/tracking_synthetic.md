# SORT vs ByteTrack on the synthetic MOT set (CPU)

> [!IMPORTANT]
> **Synthetic data, not an official benchmark.** These numbers check that the tracking pipeline works
> end to end with real trained weights. They say nothing about MOT17 / MOT20 / DanceTrack, which have not
> been run (their downloads are not reachable from the development machine).

## Setup

- **Data**: `cvlib track synth`, seeds 0–2. Three 240-frame videos, 320×240 at 25 fps, with squares, circles
  and triangles that cross, occlude each other and pass behind a bar. Ground truth is exact.
- **Detector**: `configs/recipes/yolox_tiny_mot_synthetic.yaml`, YOLOX-Tiny trained 30 epochs on CPU on
  frames of other seeds (train 100–109, val 110–111). Val box AP50 0.975.
- **Trackers**: default parameters of each (`cvlib track compare ... --tracker sort bytetrack`), model
  `conf` 0.05, classes never matched with each other.
- **Machine**: 4 vCPU Intel Xeon @ 2.10 GHz, PyTorch 2.15 CPU, Linux. No GPU.
- **Metrics**: cvlib's implementation, checked number for number against TrackEval (commit 12c8791) on these
  exact outputs: `scripts/check_trackeval.py --files ...`, 25 metrics on 9 per-class sequences + combined,
  all equal.

## Accuracy (three videos combined, 720 frames)

| Tracker | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | IDSW | FP | FN | Frag | MT | ML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SORT | 68.6 | 81.6 | 57.8 | 86.8 | 92.3 | 68.7 | 40 | 8 | 380 | 40 | 31 | 0 |
| **ByteTrack** | **79.4** | 81.4 | **77.5** | **89.9** | 90.5 | **89.4** | **20** | 41 | **267** | 38 | **35** | 0 |

Per video (HOTA / MOTA / IDF1 / IDSW):

| Video | SORT | ByteTrack |
| --- | --- | --- |
| synth-000 | 68.3 / 86.2 / 68.6 / 15 | 80.3 / 89.9 / 91.2 / 6 |
| synth-001 | 68.9 / 86.7 / 68.8 / 14 | 78.5 / 89.6 / 87.8 / 7 |
| synth-002 | 68.7 / 87.5 / 68.8 / 11 | 79.4 / 90.2 / 89.3 / 7 |

Detection quality is the same for both (DetA ≈ 81.5): the gap is association. ByteTrack keeps tracks alive
through occlusions with low-score boxes and a 30-frame buffer, so it has half the ID switches and 30 % fewer
misses. It also has more false positives, from the low-score boxes it keeps. SORT, with `max_age` 1, drops a
track at the first missed frame and starts a new ID when the object comes back.

## Speed (ms per frame, batch 1, CPU)

| Stage | SORT | ByteTrack |
| --- | --- | --- |
| Detector (YOLOX-Tiny, 320 input) | 28–42 | same detections (cached) |
| Tracker | 0.55–1.15 | 0.47–0.60 |
| Visualization (boxes, IDs, trails) | — | 0.28 |
| Outputs (video, MOT, JSON) | 0.1 | 0.6 with the video |
| End to end, detector included | 23–34 fps | about the same |

The detector dominates. The range is three runs on a shared machine. With cached detections,
a tracker-only run of a 240-frame video takes under a second (327 fps end to end with visualization
and video output).

## Reproduce

```bash
export CVLIB_HOME=~/.cvlib-mot
cvlib track synth $CVLIB_HOME/datasets/synthetic_mot --seeds 0 1 2 --frames 240 \
  --detection-dataset $CVLIB_HOME/datasets/synthetic_mot/det   # train seeds 100-109, val 110-111
cvlib train configs/recipes/yolox_tiny_mot_synthetic.yaml --work-dir $CVLIB_HOME/runs/det
for i in 000 001 002; do
  cvlib track compare $CVLIB_HOME/datasets/synthetic_mot/synth-$i.mp4 \
    --model configs/recipes/yolox_tiny_mot_synthetic.yaml=$CVLIB_HOME/runs/det/best.pt \
    --tracker sort bytetrack --gt $CVLIB_HOME/datasets/synthetic_mot/synth-$i/gt/gt.txt \
    --out $CVLIB_HOME/compare/synth-$i --classes square circle triangle
done
```

Training is seeded (seed 0) but CPU threading can change the last digits.
