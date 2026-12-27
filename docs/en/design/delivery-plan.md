# Delivery plan

> State: **M1 done** (the GPU panel is still to be checked on a real machine, see [Terminal interface](../features/terminal-interface.md)), **M2 done** ([Own modules](../features/own-modules.md)), **M3 done** (look and feel still to be checked on the user's computer, see [Desktop app](../features/desktop-app.md)), **M4 done** ([Annotation](../features/annotation.md), decision [D35](decisions.md)), **M5 done** ([External models](../features/external-models.md), decision [D36](decisions.md)), **M6 done** ([Comparison report](../features/comparison-report.md), decision [D37](decisions.md)), **M8 done** ([Installing cvlib](../guides/install.md), decision [D38](decisions.md); try-outs and the Windows signature are for the user to decide); **M10 done** ([Own training](../features/own-training.md), decision [D40](decisions.md)), **M11 done** ([Experiment design](../features/experiment-design.md), decision [D41](decisions.md)), **M12 done** ([Model analysis](../features/model-analysis.md), decision [D42](decisions.md)), **M9 done** ([3-D scenes](../features/scenes.md), decision [D43](decisions.md); fluidity with large files still to be checked on a real machine); **M13 done** ([Fine-tuning](../features/fine-tuning.md), [Data exploration](../features/data-exploration.md), decision [D44](decisions.md); timing and memory on a GPU still to be checked on a real machine); M7 waits for a GPU. Progress is kept in [HANDOFF.md](../../../HANDOFF.md); positioning and the reasons for the order are in [PLAN.md](../PLAN.md).

Every milestone (M) can be delivered on its own. The common definition of done: the feature works, tests and CI (Linux, Windows) pass, the documents agree, and a full round of debugging finds nothing new.

M9–M13 make **tools that most tasks need**; the task itself is brought by the user. So each tool has one more condition: **it works for at least three tasks, one of them brought by the user** (the own procedures of M10). A tool that only suits some tasks (such as the 3D viewer) must state its range.

## Overview

| Milestone | Deliverable | Depends on | Needs a GPU |
|---|---|---|---|
| M1 terminal interface | coloured interface opened by typing `cvlib`, background service | — | no (the GPU panel must be checked on a real machine in the end) |
| M2 own modules | own `nn.Module` classes become components | M1 (where they are managed) | no |
| M3 desktop app | a window of its own, system file dialogs, connection to other machines | M1 (background service and key) | no |
| M4 dataset making | boxes by SAM, rotated boxes, video masks, text, anomalies, panoptic | — (used in the interface of M3) | no |
| M5 external models | import of predictions, ONNX | — | no |
| M6 comparison report | side-by-side report and fairness check | M5 | no |
| M7 calibrated benchmarks | verified paper numbers | a GPU machine; can come in at any time | **yes** |
| M8 installation and guidance | ways to install, guidance for the first use | M1–M3 | no |
| M10 own losses and training procedures | own losses, datasets, training steps and metrics | M2 (own modules) | no |
| M11 experiment design | several seeds, ablations, early stopping, significance, paper tables | M10 | no |
| M12 model analysis | image-by-image comparison, Grad-CAM and feature maps, robustness tests, comparison figures | M10, M6 | no |
| M9 3D foundations | multi-view data, 3D viewer, 3D metrics | M5, M6 (evaluation and comparison report), M10 (metric interface) | no (fluidity with large scenes must be checked on a real machine in the end) |
| M13 general backbones and data exploration | ViT, DINO, LoRA, distillation, augmentation preview, similar images and image selection, training bottlenecks | M10, M12 (features) | no (GPU and memory numbers must be checked on a real machine in the end) |

The table is in the order of development; M9 can come earlier if its subject starts soon.

## M1 Terminal interface

![Design of the terminal interface; all numbers are examples](../../images/terminal-design.webp)

The style follows btop: rounded panels, meters with gradients, braille curves, number keys for panels. Only the look is taken, none of its code.

### Screen

| Panel | Content | Updated |
|---|---|---|
| Title | text art, host name, state of the background service | when the state changes |
| 1 GPU | use, memory, temperature and history of each card, the experiment on it; cards used by others are marked as not assigned | 1 s |
| 2 System | CPU, memory, disk that holds the data | 1 s |
| 3 Queue | number, name, state, progress, main metric | 1 s |
| 4 Experiment | loss and metric curves, epoch, time left, newest log lines and paper number of the chosen experiment | 1 s |
| 5 Command | input line, completions, result | at once |

- Colour themes: dark (default), light, high contrast, monochrome. States also have a word, not only a colour.
- 120 columns or more show all panels; 80–119 columns show one at a time, switched by number keys; without enough lines the title is folded. Below 80×24 it asks for a larger window.
- It steps down with the terminal: true colour → 256 colours → 16 colours → none (`NO_COLOR` is respected); ASCII where Unicode is not supported.
- English and Traditional Chinese, with Chinese characters counted as two cells. Everything works by keyboard; the mouse is an addition.

### Commands

| Command | Effect |
|---|---|
| `/new` | choose task, recipe, dataset, number of GPUs and settings step by step, then queue |
| `/train` `/eval` `/predict` `/export` `/bench` | same arguments as the single commands, queued as a job |
| `/sweep` | queue several settings at once |
| `/queue` `/pause` `/resume` `/cancel` `/priority` | manage the queue |
| `/watch <number>` `/log <number>` | enlarge the curves, read the whole log |
| `/compare [numbers…]` | experiments and paper numbers side by side |
| `/data` | projects and datasets: list, import, export, snapshot |
| `/models` `/weights` | built-in models and official weights |
| `/modules` | own modules (added by M2) |
| `/gpu` `/theme` `/lang` `/help` `/exit` | state, settings, help, leave |

Keys: `/` command, `1`–`5` panels, `↑↓` choose, `Enter` details, `p` pause, `r` resume, `x` cancel (asks first), `+`/`-` priority, `n` new experiment, `c` compare, `t` colours, `?` help, `q` leave. While the input line has the focus, letters are only text.

### Architecture

```mermaid
flowchart LR
  T[terminal interface] --> S[(SQLite queue and metrics)]
  C[single commands] --> S
  D[background service: the only scheduler] --> S
  D --> W[child processes of training and other jobs]
  T --> N[nvidia-smi]
  D --> N
```

- The terminal interface uses `Scheduler` and the database directly and opens no network port; access is governed by file permissions.
- `cvlib` (no arguments, interactive terminal) opens the interface; without an interactive terminal it prints the help. Single commands such as `cvlib train` do not change at all.
- Drawing is planned with Textual (MIT) as the optional extra `tui`; without it the installation command is shown.

### Work items

| Number | Deliverable | Acceptance |
|---|---|---|
| M1.1 background service | `cvlib daemon start / stop / status`; started with the interface; one scheduler lock shared with `serve` and `queue run` | a second one is refused with the reason; work goes on after the terminal closes; a restart after a crash takes the jobs up again |
| M1.2 permissions | `$CVLIB_HOME` is created for its owner only; `cvlib serve` makes a key at its start, and every request without it is refused | another account on the same machine can neither read the data nor call the API |
| M1.3 GPU awareness | reads `nvidia-smi`; GPUs used by other processes are not assigned, with a threshold that can be set | tested with simulated output: waits while used, starts when free; works as before without `nvidia-smi` |
| M1.4 interface frame | title, five panels, layouts, themes, step-down, two languages | snapshot tests at 80×24, 120×40, 200×60; Chinese does not break the layout |
| M1.5 live data | queue, curves, log, time left | no stutter with 1000 jobs and 100,000 metric points, idle CPU below 5 % of a core |
| M1.6 command line | the commands above, completion, history, error messages | every command has a test for success and for errors; an error never closes the interface |
| M1.7 new experiment and comparison | `/new` step by step, `/compare` table | "choose a recipe → queue → curves → evaluate → compare" with the keyboard alone |
| M1.8 verification and documents | automatic test of the whole flow, test of disconnecting, user document | CI passes on Linux and Windows; works in tmux and in a plain SSH terminal |

Not included: annotation and graph editing (in the app), natural-language input.

Known limits: on Windows the background service is not guaranteed to go on after logging out; some machines end all processes of a user when SSH logs out, which the interface detects and explains.

## M2 Own modules

| Number | Deliverable | Acceptance |
|---|---|---|
| M2.1 loading | choose a Python file or folder, list its `nn.Module` classes, take the parameters from the constructor; the path is remembered and can be loaded again | ordinary PyTorch classes need no rewriting; a syntax error or missing package names file and line |
| M2.2 shape check | a trial with small tensors gives output channels and stride; both can also be declared | a wrong shape names the component; the trial does not touch weights being trained |
| M2.3 use | `/modules` in the terminal, "My modules" in the graph editor | can be connected to built-in components and saved |
| M2.4 whole flow | training, evaluation, resuming, inference, export, queue; every run keeps the code of that time | after the original file changed, an old run can still be evaluated with its code |
| M2.5 examples and documents | example modules and a tutorial | the code of the tutorial runs in the tests |

The first version has no own losses; the output of an own head must have the format of the built-in ones. Loading a file means running it, so only files chosen by the user are loaded; it is off by default when the service is open to other machines.

## M3 Desktop app

| Number | Deliverable | Acceptance |
|---|---|---|
| M3.1 window | `cvlib app` opens the existing interface in a desktop window (pywebview, BSD-3-Clause) | opens and closes on Linux and Windows; training goes on after closing |
| M3.2 files | system file dialogs: folders of images and videos, modules, weights | no typing of paths; Chinese paths work |
| M3.3 other machines | connects with the system's `ssh` and existing keys, and takes care of port and key | the machine need not open a port; a lost connection is shown and can be made again; no password is stored |
| M3.4 integration | notification when done, machines used recently | the five automatic flows of the browser version pass on the same interface as used by the app |

What the window really looks and feels like must be checked on the user's computer.

## M4 Dataset making

| Number | Deliverable | Acceptance |
|---|---|---|
| M4.1 | clicks with SAM in the box and polygon editor | one click gives a box or polygon that can be edited |
| M4.2 | tool for rotated boxes | draw, turn, resize, undo; a rotated-box model can be trained right away |
| M4.3 | masks of objects in videos: label the first frame, propagate with the built-in STCN, correct frame by frame | after a correction it can be propagated again from that frame without overwriting confirmed frames |
| M4.4 | text annotation (box and text) | text recognition can be trained; an export can be imported again |
| M4.5 | annotation for anomaly detection (normal, defective, defect regions) | PatchCore can be run and evaluated right away |
| M4.6 | annotation for panoptic segmentation | a pixel belongs to one segment only; PQ can be trained for and evaluated |

Each item goes all the way: import → label → snapshot → train → pre-label → correct.

## M5 External models

| Number | Deliverable | Acceptance |
|---|---|---|
| M5.1 | import of detection and instance segmentation results (COCO JSON) | same score as the same model evaluated in cvlib |
| M5.2 | import of classification, semantic segmentation and keypoint results | the same; the formats have documents and examples |
| M5.3 | run and evaluate ONNX models, with pre-processing and output format to be set | an ONNX file exported by cvlib scores within 0.1 when evaluated again |
| M5.4 | records are marked "imported from outside" | never shown as verified; missing images or other classes are refused with the reason |

## M6 Comparison report

| Number | Deliverable | Acceptance |
|---|---|---|
| M6.1 | accuracy, speed, size and error types side by side | the same numbers in terminal and app |
| M6.2 | fairness check: data, input size, training settings, hardware | any difference is pointed out; a score on own data is never ranked against a paper's |
| M6.3 | export as Markdown and CSV | with conditions and sources |

## M7 Calibrated benchmarks

Items, commands and conditions are all in the [GPU verification list](../guides/gpu-verification.md). The order:

1. Official detector weights on COCO val2017, within 0.3 AP of the official number.
2. Official weights of the other tasks.
3. Speed, mixed precision, several GPUs, the scheduler on real hardware and the GPU panel of M1.
4. Training from scratch.

Steps 1 and 2 need no training. The user must provide a GPU machine and disk space.

## M8 Installation and guidance

| Number | Deliverable | Acceptance |
|---|---|---|
| M8.1 | terminal version: installed with one command, with the interface files already built | clean Linux and Windows need no Node.js |
| M8.2 | app: prepares its Python environment after installation, chooses PyTorch for the graphics card and can add packages | can be updated and removed without touching user data |
| M8.3 | guidance for the first use: dataset → model → queue → comparison | works without reading documents; 3–5 users try it out |

Released on GitHub. Without a signature the Windows installer causes a system warning; whether to buy one is decided before a public release.

## M10 Own losses and training procedures

**State: done.** Use: [Own training](../features/own-training.md). NeRF, Gaussian Splatting and diffusion models all need training steps of their own, and research on 2D tasks often changes the loss.

| Number | Deliverable | Acceptance |
|---|---|---|
| M10.1 own losses | an ordinary Python class or function that takes model output and truth and returns one or more numbers; replaces the built-in loss or is added to it, each with a weight | a running example for classification, semantic segmentation and detection each; every term has its own curve |
| M10.2 trial before queueing | one batch goes forward and backward | wrong shapes, NaN and missing gradients name the term; the training need not fail first |
| M10.3 own training procedures | a class provides dataset, training step and evaluation; cvlib takes care of queue, mixed precision, checkpoints, resuming and curves | an example that is no built-in task can be queued, paused, resumed and evaluated; resuming gives the same result as running through |
| M10.4 more control | own optimisers (several if needed), adding and removing parameters during training, a number of steps instead of epochs | two optimisers taking turns, and a number of parameters that changes, can both be saved and resumed |
| M10.5 own metrics and images | an evaluation returns numbers, images and 3D files, shown on the experiment page and in the comparison report | a metric states whether higher or lower is better; metrics of the same name but other code are not ranked together |
| M10.6 provenance and safety | every run keeps the code of that time; same rules as for own modules | an old run is evaluated with its old code; a service open to other machines loads nothing by default |
| M10.7 examples | a changed loss; a small subject that is no built-in task; training a NeRF on a very small synthetic scene (the practice scene of M9) | "queue → curves → evaluate → look at it" works on a CPU; only that it runs is confirmed, no quality is claimed |

What works without being rewritten for cvlib stays as it is: existing tasks, recipes and own modules.

## M11 Experiment design

**State: done.** Use: [Experiment design](../features/experiment-design.md). The score of one training contains luck. A paper wants to know "is the difference real" and "what does each part contribute".

| Number | Deliverable | Acceptance |
|---|---|---|
| M11.1 several random seeds | queue N seeds of one setting at once; shows mean and standard deviation | the results of a group become one row; when some failed or are not finished, the number used is stated |
| M11.2 ablations | list the parts to remove or replace (nodes of the graph, loss terms, augmentation, any setting) and get the whole group and its table | connections or channels that no longer fit after removing a node are pointed out before queueing; the table says what each row lacks |
| M11.3 early stopping | clearly worse experiments of a group end early and free the GPU | the rule is public (compared at the same progress); stopped experiments are marked and not averaged with finished ones; can be turned off |
| M11.4 significance | confidence intervals over seeds and over test samples; whether the difference of two models can be trusted | agrees with simulated data of known answer; says that nothing can be concluded from too few samples |
| M11.5 paper tables | LaTeX, Markdown, CSV; best and second best marked, mean ± standard deviation | the LaTeX compiles; special characters are escaped |

## M12 Model analysis

**State: done.** Use: [Model analysis](../features/model-analysis.md). A score says which is better, not where.

| Number | Deliverable | Acceptance |
|---|---|---|
| M12.1 image by image | two models on the same data, image by image: better, worse, largest difference first | each task provides the score of an image; different data are refused |
| M12.2 where a model looks | Grad-CAM, attention maps | any node of the graph can be chosen; own modules work too; a model it does not suit says why |
| M12.3 feature map | the features of every image drawn in a plane, coloured by class, with the image on a click | reproducible; marked as an approximation after dimension reduction |
| M12.4 robustness tests | noise, blur, weather, compression and more, with five strengths each, giving curves of the falling score | the same seed gives the same disturbance; users can add their own |
| M12.5 comparison figures | some images and some models give a laid-out figure (PNG, PDF or SVG) | the same crop and scale in every cell; original, truth and each model are labelled |

## M9 3D foundations

**State: done.** Use: [3-D scenes](../features/scenes.md). Preparation for research on 3D reconstruction and 3D generation. The subject (a single object, a whole scene or the human body) is not decided, so only what all three need is made; body models (such as SMPL) and the formats of particular public datasets come once the subject is known.

| Number | Deliverable | Acceptance |
|---|---|---|
| M9.1 multi-view datasets | import of photos with camera parameters: COLMAP results (text and binary), `transforms.json`; frames can be taken from a video | the same cameras imported from both formats project within 0.01 pixels; missing images and unsupported camera models name the file |
| M9.2 camera check | shows camera positions and the sparse point cloud; projects 3D points back into the photos | a wrong axis or resolution made on purpose is noticed |
| M9.3 camera estimation | estimates cameras from photos when COLMAP is installed, as a queued job | progress and log can be seen, it can be cancelled; without COLMAP it says how to get it, and nothing else is affected |
| M9.4 training and test views | a fixed split (by default every 8th image is for testing, or chosen by hand), stored in the snapshot | the same snapshot always splits the same way; test views never enter the training |
| M9.5 3D viewer | turn and zoom point clouds and meshes (PLY, OBJ, GLB) and PLY files of Gaussian Splatting in the app; two results side by side with the same view | synthetic files open in the app on Linux and Windows; files that are too large are sampled and marked instead of freezing |
| M9.6 image metrics | PSNR, SSIM and LPIPS of images from new views | within a stated tolerance of public implementations on the same input (in the tests); LPIPS weights are downloaded on first use |
| M9.7 shape metrics | Chamfer distance, F-score, normal consistency | known shapes give their analytic values; records state unit, number of sampled points, threshold and alignment, and the comparison report points out any difference |
| M9.8 external results | import and score images of new views or meshes made elsewhere | the rules of M5: marked as imported, refused when views are missing, not shown as verified |

Flow: photos or video → cameras → check → split → training (M10) or import of external results → view → score. The terminal interface can import, queue and show scores; the 3D picture is only in the app.

Not done: editing 3D models, drawing labels in 3D, annotation and detection in LiDAR point clouds.

## M13 General backbones and data exploration

**State: done.** See [Fine-tuning](../features/fine-tuning.md) and [Data exploration](../features/data-exploration.md), decision [D44](decisions.md). Timing and memory on a GPU still to be checked on a real machine.

| Number | Deliverable | Acceptance |
|---|---|---|
| M13.1 ViT and DINO backbones | a ViT made of components that loads public DINO weights (where the licence allows it) | same output as the official implementation on the same input; connects to heads for classification, segmentation and detection |
| M13.2 LoRA | fine-tuning that trains few parameters and can be merged into the model | same output before and after merging; for built-in and own modules |
| M13.3 distillation | a large model teaches a small one: outputs or features | the teacher is not updated and not written into the student's checkpoint; works for three tasks |
| M13.4 augmentation preview | see the images and labels that really enter the model before training | the same code as in training |
| M13.5 data exploration | find similar, duplicate and odd images, and duplicates across training and validation data; pick images worth labelling | duplicates put in on purpose are found; it only suggests and never deletes |
| M13.6 training bottlenecks | shows whether time goes into reading, pre-processing, forward, backward or saving, and what uses the memory | a part slowed down on purpose is pointed out; normal training is not slowed |

## Afterwards

With this done, users can bring their own reconstruction code, train it and compare with others by the same metrics. Built-in baselines for reconstruction (Gaussian Splatting or NeRF) and 3D generation are not part of these milestones; they are planned once the subject and a GPU are there.

### Licences

cvlib stays under Apache-2.0; the rules are in [PLAN.md](../PLAN.md#licence-rules) and decision [D39](decisions.md).

| What is used | Licence | How |
|---|---|---|
| three.js | MIT | 3D viewer, packed into the GUI |
| COLMAP | BSD | not included; its output is read, and it is run only if installed |
| LPIPS | BSD | consulted implementation; weights are downloaded separately |
| `gsplat` | Apache-2.0 | optional package for Gaussian Splatting later; needs CUDA |
| original 3DGS and its rasteriser | non-commercial research only | not used, its code not consulted |

## Main risks

| Risk | Measure |
|---|---|
| Terminals show things differently | step-down rules, snapshot tests at fixed sizes, tests in real SSH and tmux |
| The machine ends jobs when the connection is lost | detected and explained; jobs can resume from a checkpoint |
| The key disturbs present use | the address with the key is printed at the start; documents and tests follow |
| Errors in a user's module affect the service | loading and trials run in a separate process |
| App and browser version behave differently | one shared interface, no branches |
| Wrong coordinate systems or units give scores that look right but are not (M9) | one convention inside, converted on import; projection check; metrics record alignment and unit |
| WebGL differs between desktop windows (M9) | limits on size and sampling first; without support it says so, and scoring still works |
| Early stopping ends an experiment that would have caught up (M11) | nothing is stopped in the first part; the rule can be changed and turned off; the reason is written into the experiment |
| A heat map is taken for a proof (M12) | the interface states its limits |
| The freedom of own procedures makes comparisons meaningless (M10) | metrics record the hash of their code; the comparison report points out different conditions |
