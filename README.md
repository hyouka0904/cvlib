<div align="center">

# cvlib

**Reproduce object-detection papers, compare them on one benchmark, track objects in videos, and label your own data, all in one place.**

[![CI](https://github.com/hyouka0904/cvlib/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hyouka0904/cvlib/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)

English · [繁體中文](README.zh-TW.md)

<img src="docs/images/overview.webp" alt="cvlib overview page: quick inference, benchmark leaderboard and experiment queue" width="900">

</div>

> [!NOTE]
> Early development. The models load the official checkpoints, but cvlib has
> **not** verified their COCO accuracy yet, so the leaderboard shows the
> published numbers marked *pending*.

## Why cvlib

Detection toolboxes train models, labelling tools label data, and the two only
meet through exported files. cvlib keeps the whole loop in one program:

**design a model → train → compare with the paper → label data → pre-label with your model → see its errors → train again**

- **Plain PyTorch.** No compiled extensions, no custom CUDA ops. Runs on Linux and Windows.
- **Models as graphs.** Architectures are YAML graphs you can edit in a flow-chart editor.
- **Traceable numbers.** Every result records its git commit, recipe hash and hardware; published and verified AP are kept apart.
- **One install.** One command or a Windows installer; no Docker, no database server.

## Features

<table>
<tr>
<td width="50%" valign="top">

**Component editor**<br>
Drag components, wire them up and watch channels, strides and parameter counts
update as you type. Save the graph and train it with an existing recipe.

<img src="docs/images/editor.webp" alt="Component editor showing the YOLOX graph">

</td>
<td width="50%" valign="top">

**Annotation**<br>
Boxes, polygons, rotated boxes, masks, keypoints, texts and defects on images; tracks and object masks on
videos. Click an object to outline it (Segment Anything), pre-label with your own model, accept or reject,
export to COCO / YOLO / VOC / MOT and more.

<img src="docs/images/annotate.webp" alt="Annotation editor with a polygon and a box">

</td>
</tr>
<tr>
<td colspan="2" valign="top">

**Where the AP goes**<br>
After every training run cvlib splits the AP50 that was lost into wrong class,
localisation, duplicates, background and missed objects, in the spirit of TIDE.
On a dataset, the same analysis marks false positives and missed boxes on images and video frames.

<img src="docs/images/errors.webp" alt="Error breakdown: AP50 gained by fixing each error type">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Pipelines**<br>
Wire a video, a trained detector or segmenter, a tracker, visualization and outputs
into a graph with typed ports. Save it as YAML, run it from the command line or queue it.

<img src="docs/images/pipeline.webp" alt="Pipeline editor: video, detector, ByteTrack, visualization and outputs">

</td>
<td width="50%" valign="top">

**Multi-object tracking**<br>
SORT and ByteTrack on any detector. HOTA, MOTA, IDF1 and the rest, equal to TrackEval;
every ID switch and lost track listed and one click from its frame. Send the tracks to
the annotation editor, fix them and export a MOTChallenge dataset.

<img src="docs/images/tracking.webp" alt="Tracking results: video with IDs and trails, track table and error list">

</td>
</tr>
</table>

| | |
| --- | --- |
| **Training** | effective-batch planning with gradient accumulation, AMP, EMA, warmup + cosine / multi-step / flat-cosine, mosaic / mixup and DETR-style augmentation, resume, DDP on Linux |
| **Tracking** | SORT, ByteTrack (default); detections cached per video so trackers are compared without re-running the model; detector, tracker and visualization timed separately |
| **Terminal interface** | `cvlib` over SSH: GPUs, queue, curves and commands in colour; training goes on after the connection ends |
| **Desktop app** | `cvlib app` opens the GUI in its own window, for this computer or a lab machine over SSH ([guide](docs/en/features/desktop-app.md)) |
| **Your own training** | own losses and metrics in the built-in tasks; whole experiments with your data, training step, optimizers and evaluation; one batch is tried before it is queued ([guide](docs/en/features/own-training.md)) |
| **Your own modules** | plain `nn.Module` classes from your files as components of the model editor; every run keeps a copy of the code ([guide](docs/en/features/own-modules.md)) |
| **Experiment queue** | jobs start by priority on free GPUs, survive restarts and resume; pause, cancel, sweeps (e.g. SORT vs ByteTrack); live curves and logs |
| **Experiment design** | several random seeds, ablations that take out nodes, losses or augmentation, early stopping, confidence intervals and tests; tables as LaTeX, Markdown and CSV ([guide](docs/en/features/experiment-design.md)) |
| **Model analysis** | which samples got better or worse, robustness against noise, blur, weather and compression, feature maps, Grad-CAM and attention, comparison figures as PNG, SVG and PDF ([guide](docs/en/features/model-analysis.md)) |
| **Fine-tuning** | ViT backbones with DINO and DINOv2 weights for any head; LoRA and distillation for built-in and own models ([guide](docs/en/features/fine-tuning.md)) |
| **Before training** | preview of the augmented input with its labels; duplicates across training and validation data, odd pictures, what to label next; where a training step spends its time and memory ([guide](docs/en/features/data-exploration.md)) |
| **3-D scenes** | photos with cameras from COLMAP or `transforms.json`, or estimated by COLMAP; camera check, fixed test views; point clouds, meshes and Gaussian splats side by side; PSNR, SSIM, LPIPS, Chamfer, F-score ([guide](docs/en/features/scenes.md)) |
| **External models** | score a prediction file or an ONNX file from elsewhere with the same evaluation, next to your own models ([guide](docs/en/features/external-models.md)) |
| **Comparison report** | accuracy, speed, size and error types side by side; differences in data, input, training and hardware are pointed out; Markdown and CSV ([guide](docs/en/features/comparison-report.md)) |
| **Benchmarks** | COCO evaluation, error breakdown, parameters, GFLOPs and latency, Markdown tables from saved records |
| **Deployment** | ONNX export checked against onnxruntime |
| **GUI** | English and Traditional Chinese, dark and light themes, command palette (Ctrl+K), guided tour, phone view for monitoring |

## Models

| Family | Variants | Published COCO AP | Official weights |
| --- | --- | --- | --- |
| [YOLOX](https://arxiv.org/abs/2107.08430) | nano · tiny · s · m · l · x | 25.8 – 51.1 | ✅ every tensor matched |
| [RTMDet](https://arxiv.org/abs/2212.07784) | tiny · s · m · l · x | 41.1 – 52.8 | ⏳ names follow MMDetection; not fetched yet |
| [FCOS](https://arxiv.org/abs/1904.01355) | R50-FPN | 39.2 | ⏳ matches torchvision numerically; not fetched yet |
| [RT-DETR](https://arxiv.org/abs/2304.08069) | R18 · R34 · R50-M · R50 · R101 | 46.5 – 54.3 | ✅ every tensor matched |
| [D-FINE](https://arxiv.org/abs/2410.13842) | N · S · M · L · X | 42.8 – 55.8 | ✅ every tensor matched |

Per-model numbers and their sources: [`benchmarks/paper.yaml`](benchmarks/paper.yaml).

**Instance segmentation (images).** YOLOX-Seg (`yolox_seg`): YOLOX plus YOLACT-style
prototype masks. It is a cvlib baseline with no official weights, and it reports Mask AP
and Box AP separately. The whole loop runs from the GUI: polygons → template →
editor → queue → Mask AP → pre-label → fix. See
[Instance segmentation](docs/en/USAGE.md#instance-segmentation).

**Image classification.** ResNet-18 (`resnet18_cls`, torchvision ImageNet weights) for single-label
classes: label whole images in a classification project, train from the Dataset page, read top-1 / macro F1 /
the confusion matrix with the misclassified images, pre-label and fix. Pipelines classify whole images or
each detector box (detect → crop → classify). See [Image classification](docs/en/USAGE.md#image-classification).

**Semantic segmentation.** ResNet-18 with an FPN decoder (`resnet18_seg`) for per-pixel classes: paint
class masks with polygons in the mask editor (unlabelled pixels are ignored), train, read mIoU / pixel accuracy /
per-class IoU with each image's error pixels, pre-label and fix only the pixels you want. Masks import and
export at the original resolution with their class map; the `segment-images` pipeline writes class masks and
colour overlays. See [Semantic segmentation](docs/en/USAGE.md#semantic-segmentation).

**Keypoint estimation.** Top-down 2D keypoints with ResNet-18 and a heatmap head (`resnet18_kpt`). Human keypoints
(COCO-17) work out of the box with official weights (`simplepose_r18_coco`, `simplepose_r50_coco`). Build a
skeleton from a template or your own (names in order, edges, left / right pairs), then label boxes and points
with per-point visibility. Train, then read PCK per keypoint and each image's ground truth, prediction and error
lines. Pre-label, then accept, reject or drag the predicted points one by one. The `detect-keypoints` pipeline
runs a detector and a keypoint model and writes skeleton overlays and JSON in original pixels. See
[Keypoint estimation](docs/en/USAGE.md#keypoint-estimation).

**Video pose tracking.** The `track-keypoints` pipeline tracks each object (ByteTrack or SORT) and estimates its
keypoints on every frame it is detected. It writes a skeleton video with track IDs and one JSON line per frame,
which can be read back as one keypoint series per ID (CSV, JSON or NumPy). Lost frames stay empty and are never
filled in. See [Video pose tracking](docs/en/USAGE.md#video-pose-tracking).

**Skeleton action recognition.** Label time segments of tracks on the tracking page, train a light temporal CNN on a
CPU with a split by source video, and open each misclassified window in its video. The `recognize-actions` pipeline
then gives every track of another pose-tracking run its actions with time ranges and scores, on the video and as CSV
or JSON Lines. Checked on synthetic videos and in one small round on real footage
([results](benchmarks/real_action/RESULTS.md)). See
[Skeleton action recognition](docs/en/USAGE.md#skeleton-action-recognition).

**More tasks.** One published model each, trained, evaluated and run from the same pages: multi-label classification,
image retrieval, anomaly detection, monocular depth, optical flow, video classification, two-person interaction,
rotated boxes, panoptic segmentation, segmentation with depth, text recognition, video object segmentation and 3-D
pose. They run on small data; no published accuracy has been reproduced yet. See
[Task kits](docs/en/features/task-kits.md#tasks).

**Live streams.** Run a model on a camera, an RTSP stream or a playing video and watch the result in the browser. See
[Live streams](docs/en/features/live-stream.md).

**Tracking.** Measured on synthetic videos with trained YOLOX-Tiny weights (CPU, not an official benchmark):
ByteTrack HOTA 79.4 / IDF1 89.4, SORT 68.6 / 68.7. See
[`benchmarks/tracking_synthetic.md`](benchmarks/tracking_synthetic.md) and
[Multi-object tracking](docs/en/USAGE.md#multi-object-tracking-and-pipelines).

## Install

Linux, also over SSH; no Python, Node.js or administrator rights needed:

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh
```

Windows: `cvlib-setup.exe` from the [releases](https://github.com/hyouka0904/cvlib/releases), or in PowerShell:

```powershell
irm https://github.com/hyouka0904/cvlib/releases/latest/download/install.ps1 | iex
```

This works from the first release on; until then use a [working copy](docs/en/guides/setup.md). Options, updates, adding
packages, removal: [Installing cvlib](docs/en/guides/install.md).

## Quick start

Open the terminal interface, also over SSH. Training goes on after you leave it (`q`); `?` shows the keys:

```bash
cvlib
```

Open the desktop app for this computer or another one over SSH. Its first page leads from data to a first comparison, with a
small dataset to practise on (`/guide` does so in the terminal):

```bash
cvlib app
```

Or use a browser and open the address this prints:

```bash
cvlib serve
```

Detect objects with the official YOLOX-S weights (downloaded on first use):

```bash
cvlib predict configs/recipes/yolox_s_coco.yaml image.jpg --weights yolox_s --output out.jpg
```

Train on a tiny synthetic dataset on a CPU, in about a minute:

```bash
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
```

Track a video with a trained detector and evaluate it against MOTChallenge ground truth:

```bash
cvlib track run video.mp4 --recipe recipe.yaml --weights best.pt --tracker bytetrack --gt gt/gt.txt
```

Evaluation, benchmarks, the queue, annotation, tracking, pipelines, export and keyboard shortcuts
are covered in **[docs/en/USAGE.md](docs/en/USAGE.md)**.

> [!NOTE]
> `cvlib serve` prints an address with your key, so that other users of the machine stay out. To reach a remote machine use
> the desktop app or an SSH tunnel.

## Documentation

| | |
| --- | --- |
| [docs/en/USAGE.md](docs/en/USAGE.md) | every command, the GUI, annotation shortcuts, ONNX outputs |
| [docs/en/COMPARISON.md](docs/en/COMPARISON.md) | cvlib next to mmdetection, detectron2, CVAT, Label Studio and others |
| [docs/en/PLAN.md](docs/en/PLAN.md) | design and roadmap |
| [benchmarks/](benchmarks/README.md) | benchmark rules and result tables |

## Developer Documentation

Architecture, one document per module, setup and testing guides, and design decisions start at
**[docs/en/DEVELOPMENT.md](docs/en/DEVELOPMENT.md)**. Rules for changes (documentation and definition of done) are in
[AGENTS.md](AGENTS.md).

## License

[Apache License 2.0](LICENSE); third-party notices are in [NOTICE](NOTICE).
Official checkpoints keep their own licenses.
