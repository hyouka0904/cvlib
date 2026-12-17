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
- **Accuracy**: pending. Weight verification on COCO val2017 needs the COCO
  images; the acceptance bar is |AP − official| ≤ 0.3.
- **Speed**: pending a GPU machine (PyTorch FP16, batch 1, 640, 100 warm-up
  and 1000 timed iterations).

## Official numbers to reproduce (COCO val2017, AP)

| Model | Official AP | Official params / GFLOPs |
|---|---|---|
| YOLOX-Nano (416) | 25.8 | 0.91M / 1.08 |
| YOLOX-Tiny (416) | 32.8 | 5.06M / 6.45 |
| YOLOX-S | 40.5 | 9.0M / 26.8 |
| YOLOX-M | 46.9 | 25.3M / 73.8 |
| YOLOX-L | 49.7 | 54.2M / 155.6 |
| YOLOX-X | 51.1 | 99.1M / 281.9 |
| RT-DETR-R18 | 46.4 | 20M / 60 |
| RT-DETR-R34 | 48.9 | 31M / 92 |
| RT-DETR-R50-M | 51.3 | 36M / 100 |
| RT-DETR-R50 | 53.1 | 42M / 136 |
| RT-DETR-R101 | 54.3 | 76M / 259 |

Official AP values are from the YOLOX and RT-DETR (PyTorch) repositories.
