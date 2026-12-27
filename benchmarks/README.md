# Benchmarks

Result records (JSON) live in `results/`; the tables below are generated with

```bash
cvlib report benchmarks/results --output benchmarks/TABLE.md
```

Records come from `cvlib eval ... --save` (accuracy, with provenance: git
commit, recipe hash, hardware and library versions) and `cvlib bench ... --save`
(parameters, GFLOPs, batch-1 latency with the postprocess and NMS included).
Speed is reported per device and precision and never mixed across hardware.

## Status

- **Model size** (`results/size/`): measured for every shipped COCO recipe.
  GFLOPs count convolutions, matrix products and attention at the recipe's
  input size (multiply-add = 2 FLOPs), the convention used by the papers.
- **Accuracy**: pending a GPU machine. The commands, the acceptance bar
  (|AP − official| ≤ 0.3) and what is prepared are in
  [`docs/en/guides/gpu-verification.md`](../docs/en/guides/gpu-verification.md).
- **Speed**: pending a GPU machine (PyTorch FP16, batch 1, 640, 100 warm-up
  and 1000 timed iterations).

- **Tracking** ([`tracking_synthetic.md`](tracking_synthetic.md)): SORT vs ByteTrack with trained
  YOLOX-Tiny weights on the synthetic MOT set, CPU. Synthetic only; MOT17 / MOT20 not run yet.

- **Action recognition on real footage** ([`real_action/RESULTS.md`](real_action/RESULTS.md)): walking /
  standing on public videos, end to end, CPU.

## Official numbers to reproduce

The published COCO val2017 AP of every model, with its source, is in
[`paper.yaml`](paper.yaml); the GUI leaderboard reads the same file. Where an
official repository lists a slightly different number than its paper (RT-DETR-R18:
46.4 in `rtdetr_pytorch`, 46.5 in the paper), compare the converted checkpoint
with the repository's number.
