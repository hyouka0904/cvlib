## Accuracy and size

| Model | Dataset | AP | AP50 | AP75 | APs | APm | APl | Input | Params (M) | GFLOPs | Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rtdetr_r101vd | - | - | - | - | - | - | - | 640 | 76.56 | 260.57 | 60688f1c |
| rtdetr_r18vd | - | - | - | - | - | - | - | 640 | 20.18 | 61.49 | 60688f1c |
| rtdetr_r34vd | - | - | - | - | - | - | - | 640 | 31.44 | 93.59 | 60688f1c |
| rtdetr_r50vd | - | - | - | - | - | - | - | 640 | 42.89 | 137.78 | 60688f1c |
| rtdetr_r50vd_m | - | - | - | - | - | - | - | 640 | 36.59 | 100.60 | 60688f1c |
| yolox_l | - | - | - | - | - | - | - | 640 | 54.21 | 155.29 | 60688f1c |
| yolox_m | - | - | - | - | - | - | - | 640 | 25.33 | 73.53 | 60688f1c |
| yolox_nano | - | - | - | - | - | - | - | 416 | 0.91 | 1.05 | 60688f1c |
| yolox_s | - | - | - | - | - | - | - | 640 | 8.97 | 26.69 | 60688f1c |
| yolox_tiny | - | - | - | - | - | - | - | 416 | 5.06 | 6.41 | 60688f1c |
| yolox_x | - | - | - | - | - | - | - | 640 | 99.07 | 281.41 | 60688f1c |

Latency covers the network and the postprocess (NMS included), batch 1.
