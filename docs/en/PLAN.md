# cvlib design and roadmap

> This document only records what the code does not show: positioning, decisions and their reasons, rules for benchmarks and licences, and
> what is still to be done. How to use cvlib is in [USAGE.md](USAGE.md); the present state and handover are in [HANDOFF.md](../../HANDOFF.md).

## Positioning

cvlib implements the models of computer-vision papers in pure PyTorch, compares them with the published numbers under one set of rules, and connects "build a model from components → queue the training → compare with benchmarks → annotate → pre-label → analyse errors → train again" in one web GUI.

The core package `cvlib` does not depend on the GUI, and everything can be done from the command line; the GUI calls the same API.

**Purpose**: users go through their whole research in one visual interface. None of the four steps may be missing:

1. **Make a dataset**: import own images or videos, label them, split them into training and validation data.
2. **Choose a model**: from the built-in components and models, or connect a model of one's own.
3. **Queue the training**: put several experiments into a queue that runs them by priority on free GPUs, with pause, cancel and resume, and live curves and logs.
4. **Measure the result**: compare with published models on the same benchmark.

Whether a feature is worth making is decided by whether it makes one of these steps better. Computer vision has too many tasks to build all of them in: cvlib gives priority to **tools that most tasks need**, and users bring the task itself.

## Settled decisions

| Item | Decision | Reason |
|---|---|---|
| Tasks | object detection first, then one after the other | head, loss, labels and metrics differ per task; doing all at once would lose focus |
| Foundation | pure PyTorch with an own framework; no packages that must be compiled, such as mmcv | the component registry and the graph must be under our control to carry the graph editor, and it must install on Windows |
| Licence | Apache-2.0 | permissive; official implementations under Apache / MIT / BSD may be consulted |
| Model format | a YAML graph of named nodes (structure) + a recipe (data, augmentation, loss, optimiser, schedule) | inserting or removing a node does not disturb the connections; losses, assigners and post-processing do not suit a graph |
| Platforms | Linux and Windows; one GPU on Windows, DDP over several GPUs on Linux only | Windows has no NCCL |
| Hardware | not tied to any; a recipe names the effective total batch, and batch per GPU and gradient accumulation follow from the GPU | the same recipe gives comparable results on a small GPU and on several |
| Users | no accounts; a name can be given while labelling to share out work, check agreement and decide whose labels count. Tables have an `owner_id` and the API has an authentication hook that always passes, so accounts can be added | one key shared by the lab is enough, see decision D49 |
| GUI | FastAPI + React, packed into the Python package (users need no Node.js), one process with `cvlib serve` | remote use in a browser; a light installation |
| Interface | English (default) + Traditional Chinese; dark by default; phones only show the progress of experiments | open-source projects are mainly in English |
| Python | developed on 3.12, supports 3.10–3.13, with uv | |

## Scope

**Available:** object detection (horizontal and rotated boxes), instance / semantic / panoptic segmentation, single-label and multi-label classification, image retrieval, anomaly detection, monocular depth, optical flow, 2D keypoints (top-down), 3D human pose, text recognition, video classification, action recognition from skeletons and RGB, two-person interaction, video object segmentation, multi-task training of segmentation and depth, multi-object tracking, general pipelines and live streams.

Users can bring their own modules, losses, metrics and whole training procedures.
One recipe can be queued with several random seeds and ablation variants, giving paper tables with confidence intervals.
Trained models can be compared sample by sample, tested for robustness, looked into with feature maps and heat maps, and turned into comparison figures for a paper.
The photos and cameras that 3D reconstruction needs can be imported or estimated, checked and given a fixed split; results can be shown side by side in a 3D viewer and scored with image and shape metrics.

**Not supported and not in the present plan:** bottom-up keypoints of several people, several skeletons in one project, semantic segmentation of videos, multi-label pixels.

One can start from ViT backbones of DINO and DINOv2, fine-tune with LoRA or distil a small model from a large one; before a training one can preview its input, check the data for duplicates and outliers, pick images worth labelling and find what slows the training down.

**Not scheduled yet:** built-in 3D reconstruction and generative models.

**Not done (at least for now):** models of our own design, editing two-stage detectors by component (Mask R-CNN is a single component for benchmark comparison), training over several machines, real accounts.

## Rules for reproduction and benchmarks

### Verification in layers
1. **Weights**: official COCO weights are converted to cvlib and evaluated on COCO val2017; within 0.3 AP of the official number. This proves architecture, pre- and post-processing and evaluation right; every model must pass it.
2. **Training on a small dataset**: VOC 07+12 with one setting for all, to check losses, assigners, augmentation and trainer, and to give a fair ranking.
3. **Full reproduction**: training on COCO train2017 from scratch with the paper's settings, once several GPUs are available.

Smoke tests use generated datasets or the COCO subset cut by `scripts/make_coco_subset.py`, and depend on no third-party download.

### Metrics
- **Accuracy**: COCO mAP@[.5:.95], AP50, AP75, APs/m/l; instance segmentation also reports mask AP, and box AP and mask AP are always marked separately.
- **Speed**: batch 1, input 640, 1000 runs measured after 100 warm-up runs; **NMS and other post-processing count** (otherwise it would be unfair to DETR models, which need no NMS); PyTorch FP16 and TensorRT FP16 are reported separately.
- **Size**: parameters, and GFLOPs at input 640 (a multiply-add counts as 2 FLOPs, as in the papers).

### Fairness and provenance
- Within one benchmark table all models use the same epochs, input size, augmentation and pre-training; the paper's own settings are recorded in another column.
- Every result records the git commit, the hash of the recipe, the versions of GPU / driver / CUDA / PyTorch and the random seed.
- Speed has a table per kind of hardware and is never compared across hardware; accuracy does not depend on it and may be merged.

## Licence rules

- It is **forbidden** to consult or copy GPL / AGPL code: Ultralytics (AGPL), YOLOv6 / v7 / v9 (GPL), YOLOv10 (AGPL), mmyolo, X-AnyLabeling, YOLO-World. Implementing from the paper is fine.
- No dependency on albumentations (new versions are dual-licensed AGPL and commercial); augmentation is our own code.
- **No code under a non-commercial licence** (the original 3D Gaussian Splatting, for example): not copied, not rewritten, not in the installer, not a dependency. Users may add it themselves and keep to its terms.
- Packages that need compiling or CUDA are optional, and everything else works without them; their licence is checked before they are added.
- Files that consult official Apache / MIT / BSD implementations keep the copyright notice of the authors and state the changes (see `NOTICE`).
- Third-party reference code is untrusted: it is read, or run in an environment of its own, and never imported into cvlib.
- Weights and datasets do **not go into the repo**: third-party weights are downloaded from the official source on first use and checked by SHA-256; weights trained here stay in the run folder; user data lives in `$CVLIB_HOME` (default `~/.cvlib`). No Git LFS.
- Checkpoints are always loaded with `torch.load(..., weights_only=True)`.

## Roadmap

### Development plan (in order)

Design, work items and acceptance criteria of each item are in the [delivery plan](design/delivery-plan.md).

Principles:

- **Built-in models only implement published papers**, with the settings of the paper or the official implementation; no new models are designed and nothing is tuned for a higher score.
- **Without a GPU we only confirm that things run** and claim no accuracy. Everything that needs a GPU is collected in the [GPU verification list](guides/gpu-verification.md).

| Order | Step | Content (state in the delivery plan) | What users can do | Done when | Needs a GPU |
|---|---|---|---|---|---|
| 1. Terminal interface | all | coloured terminal interface and background service | connect by SSH to a machine without a screen and type `cvlib` to queue experiments, watch progress and compare results | "choose a recipe → queue → curves → evaluate → compare" with the keyboard alone; training goes on after SSH disconnects, and its progress is there on return | no |
| 2. Own modules | model | choose a Python file or folder on the computer and turn its `nn.Module` classes into editor components; inputs and outputs are checked, and errors name the component | drag an own backbone, neck or head into the graph and connect it to built-in components without changing cvlib | a module from outside cvlib can be connected, trained, evaluated and resumed; terminal interface, app and queued jobs all know it; every run keeps the code of that time | no |
| 3. Desktop app | all | the existing interface in a desktop window, with system file dialogs and SSH connections | annotate and edit graphs by clicking an icon, without a browser; connect to a lab machine as well | opens on Linux and Windows; system file dialogs choose files; a remote machine can be used over SSH | no |
| 4. Complete the making of datasets | data | see "State of dataset making" below | every task that people can label can start from own images or videos | each added task goes through import, labelling, snapshot, training, pre-labelling and correction in the GUI | no |
| 5. Evaluate external models | measure | first prediction files (COCO JSON for detection, then the other tasks with a leaderboard), then ONNX models; on public datasets and on own ones | models trained elsewhere are scored by the same standard without being rewritten | the same model scores the same whether evaluated in cvlib or from imported results; imported records name their source and are not shown as "verified" | no |
| 6. Comparison report | measure | own models and published models side by side: accuracy, speed, size, error types; states whether data, input size, training settings and hardware are the same; warns that a score on own data cannot be compared with a paper's | see where a model wins and loses, and whether the comparison is fair | two or more models chosen in the GUI give a report that can be exported; differing conditions are pointed out | no |
| 7. Calibrate the benchmarks | measure | reproduce the papers' numbers along the GPU verification list, official detector weights first | what one compares with can be trusted | official weights within 0.3 AP of the official number; other tasks by the conditions of the list | **yes** |
| 8. Installation and guidance | all | installation of the terminal version and the app (released on GitHub, no Node.js; the app manages its own Python environment and can add packages); guidance through "make a dataset → choose a model → queue the training → read the comparison" | a beginner can go through the four steps alone | installs on clean Linux and Windows; the guidance has browser tests | no |
| 9. Own losses and training procedures (M10) | model, queue | own losses, datasets, training steps, optimisers and metrics | study a subject outside the built-in tasks with the same queue, curves and comparison | an example that is no built-in task can be queued, resumed and evaluated | no |
| 10. Experiment design (M11) | queue, measure | several random seeds, ablations, early stopping, significance, LaTeX tables | know whether a difference is real and what each part contributes | three tasks (one brought by the user) go from the queue to a paper table | no |
| 11. Model analysis (M12) | measure | image-by-image comparison, Grad-CAM, feature maps, robustness tests, comparison figures | see where a model is good and where it is not | works for three tasks (one brought by the user) | no |
| 12. 3D foundations (M9) | data, measure | import of multi-view photos and cameras, 3D viewer, image and shape metrics | prepare data for 3D reconstruction from own photos, look at the results and compare them with others by the same metrics | a synthetic scene goes through import, check, viewing and scoring; metrics agree with public implementations | no |
| 13. General backbones and data exploration (M13) | model, data, queue | ViT, DINO, LoRA, distillation, augmentation preview, similar and duplicate images, image selection, training bottlenecks | start from large pre-trained models and see one's data and training clearly | works for three tasks (one brought by the user) | no |

- Item 7 need not wait for the ones before it: it can be done as soon as there is a GPU.
- Item 2 runs the user's own Python code. It is unrestricted when only the user can reach the service; when `--host` opens it to other machines it is off by default and needs an option.
- Finished with the previous plan: leaderboards for several tasks and batch evaluation, ONNX export of each task, labelling with SAM, keypoint editing in videos, automatic acceptance in a browser and on Windows, [task kits](features/task-kits.md), [live streams](features/live-stream.md).

#### Three ways to use it

The same back end (scheduler, database, models), chosen by the occasion:

| Way | Suits | Responsible for |
|---|---|---|
| Terminal interface `cvlib` | lab machines, SSH | queueing, training, evaluation, comparison, import and export |
| Desktop app | a computer with a screen | annotation, graph editing, images and videos, and what the terminal interface does |
| Single commands `cvlib train …` (existing) | scripts, automation | everything stays as it is |

The browser is no longer the main entry; `cvlib serve` stays until the app can replace it completely.

#### State of dataset making

| State | Tasks |
|---|---|
| Can be labelled and trained in the GUI | object detection and multi-object tracking (images, videos), instance segmentation (polygons, SAM), rotated boxes, semantic and panoptic segmentation (polygons, brush, SAM), video object segmentation (one labelled frame, propagated by STCN), text recognition, anomaly detection, single-label classification, 2D keypoints (images, videos), skeleton action recognition and video classification (time segments) |
| Can borrow an existing kind of project, without tools of its own | multi-label classification (boxes or image tags), image retrieval (classification project), two-person interaction (action project, both people with the same class) |
| The truth comes from sensors or motion capture and cannot be labelled by hand; import only | depth, optical flow, 3D pose; the depth part of segmentation with depth |

How it works is in the [annotation document](features/annotation.md). Choosing images worth labelling is in [data exploration](features/data-exploration.md).

### Not scheduled

Accounts, roles and permissions (sharing work and agreement already work with names), more built-in tasks (M9–M13 are tools for studying one's own subject), quantisation and pruning, deployment formats beyond TensorRT.

### State of the phases

| Phase | State | Missing |
|---|---|---|
| P1 core framework | done | verification of the official weights on COCO val2017 (the data can be downloaded; waits for a GPU, see the [GPU verification list](guides/gpu-verification.md)) |
| P2 benchmarks | partly done: 5 detector families, size measurement, provenance | VOC training with one setting, GPU speed tables, TensorRT |
| P3 web GUI | done | |
| P4 annotation tool | done, with video tracks, polygons and error analysis | |
| P5 component editor | done | export as independent PyTorch code |
| P6 more tasks | First version of instance segmentation on images (YOLOX-Seg baseline, whole flow in the GUI, synthetic data only); COCO verification pending. First version of single-label classification (ResNet-18 baseline, class map, whole flow in the GUI, detect → crop → classify pipeline, synthetic data only). First version of semantic segmentation (ResNet-18 + FPN decoder baseline, class-id masks with a fixed mapping, mask editor, mIoU and per-pixel errors, pre-labelling, mask pipeline nodes, synthetic data only). First version of 2D keypoint estimation (top-down ResNet-18 heat-map baseline, own skeletons with compatibility checks, visibility and review per point, PCK / OKS and errors per point, detect → crop → keypoints pipeline, synthetic data only). First version of video pose tracking (detect → ByteTrack / SORT → crop per track → keypoints, JSON Lines per frame with metadata, series per track with CSV / zip export, skeletons and track IDs on the result page, synthetic videos on a CPU only). First version of skeleton action recognition (time segments labelled on the result page, snapshots split by source video, 1D temporal CNN baseline, wrong windows lead back to the video, offline inference on finished pose jobs with action segments per track, synthetic videos on a CPU only) | measurements on public datasets for each task (need a GPU); semantic segmentation of videos, multi-label pixels, bottom-up keypoints |
| P7 tracking and pipelines | first version done: SORT, ByteTrack, metrics that agree with TrackEval item by item, pipeline editor and execution, correction of video tracks, tested on synthetic data | tests on MOT17 / MOT20 / DanceTrack (the data hosts are blocked); trackers with appearance features (DeepSORT, BoT-SORT); mask tracking; resuming half-way |

Target size for annotation: one dataset with 100,000 images and 1,000,000 annotations stays fluid (thumbnail cache, virtual scrolling, cursor pagination, WAL). Not yet tested with real data of that size.

## Risks

| Risk | Measure |
|---|---|
| Reproduced numbers do not match | verify weights first to rule out errors in architecture and evaluation; always evaluate with pycocotools |
| Growing scope (above all the annotation tool) | add one task at a time along the roadmap |
| Using GPL / AGPL code by mistake | only consult Apache / MIT / BSD implementations; a licence check of dependencies in the CI later (not done yet) |
| Unstable training because the batch is too small on a small GPU | gradient accumulation follows from the effective total batch; BN can be frozen; benchmarks record it as it is |
