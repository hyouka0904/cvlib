# Technical decisions

Important technical choices, with their background, reasons, alternatives and trade-offs. Product-level
decisions (task scope, licence, platforms, single user, GUI stack, languages, Python versions) are in the
[decision table of PLAN.md](../PLAN.md#settled-decisions) and are not repeated here.

Add a new record at the end when a choice is made or changed; keep superseded records and mark them.

## D1. Models are YAML graphs of named nodes

- **Background**: the GUI graph editor must insert, remove and rewire components, and official checkpoints
  must still load.
- **Decision**: a model is a graph YAML of named nodes; shapes are resolved statically before any tensor is
  built; parameters live under `nodes.<node_id>.*`. Loss, assigner and postprocess are in the recipe, not the
  graph. See [Model graphs](../features/model-graph.md).
- **Alternatives**: Python model classes (as in most libraries); index-based layer lists (YOLO-style YAML).
- **Trade-offs**: official checkpoints map by renaming prefixes, and inserting a node does not shift the
  others. Components must declare `infer_shape`, which is extra work per component.

## D2. Reimplement in pure PyTorch, never copy GPL / AGPL code

- **Background**: Apache-2.0 licence, Windows support, no compiled extensions.
- **Decision**: every model is written from the paper and permissively licensed official code (Apache, MIT,
  BSD). Ultralytics, YOLOv6/7/9/10, mmyolo and other GPL / AGPL code is never copied. D-FINE's RepNCSPELAN4 /
  SCDown follow D-FINE's Apache-2.0 code, not YOLOv9's. YOLOX-Seg is written from the YOLOX and YOLACT papers.
  Licence rules: [PLAN.md](../PLAN.md#licence-rules); attributions: [NOTICE](../../../NOTICE).
- **Alternatives**: depend on mmdet / mmcv or Ultralytics.
- **Trade-offs**: slower to add a model, and numerical equivalence must be proven with converters and tests.

## D3. Each family follows one reference implementation

- **Decision**: where papers and codebases disagree, cvlib follows one named reference so official
  checkpoints and numbers transfer:
  - RT-DETR: `rtdetr_pytorch` (v1). Eval input stretched to 640×640, RGB / 255, no mean / std. OpenCV bilinear
    resize differs from the official PIL antialiased resize; check this first if AP is off.
  - FCOS: torchvision, not AdelaiDet. Points at `x * stride` (no half-stride offset), strides
    `input // feature`, P6 from P5, GroupNorm head.
  - RTMDet: MMDetection 3.x. BGR with mean / std, letterbox 640 pad 114 (cvlib truncates the resized size,
    MMDetection rounds: at most 1 px), points without offset, mosaic from random images instead of a cache.
  - ByteTrack: the official repository's association steps, with the differences listed in
    [Tracking](../features/tracking.md#parameters).
- **Trade-offs**: small, documented differences remain, e.g. weight decay. cvlib exempts all norms and biases;
  torchvision FCOS decays every parameter, and the D-FINE code decays backbone biases.

## D4. Effective batch, not per-GPU batch

- **Decision**: recipes give the total batch; per-GPU batch and gradient accumulation are derived from the
  hardware, and the learning rate scales with `effective_batch / base_batch` (default 64). `amp: auto` picks
  bf16, then fp16 on CUDA, and fp32 on CPU. See [Training](../features/data-and-training.md).
- **Alternatives**: per-GPU batch in the recipe, as most libraries do.
- **Trade-offs**: one recipe gives comparable results on a 6 GB card and on several GPUs. BatchNorm still sees
  the per-GPU batch.

## D5. One subprocess per job, coordinated through files and SQLite

- **Decision**: the scheduler starts each job as `python -m cvlib.scheduler.worker … -- cvlib <command>`. The
  worker holds `.job.lock` and writes `.job_exit`. Metrics arrive through `metrics.jsonl`. See
  [Scheduler](../features/scheduler.md).
- **Alternatives**: in-process threads; Celery or Ray; a message broker.
- **Trade-offs**: jobs survive server restarts and crashes (a new scheduler adopts them by the lock), work the
  same from a terminal, and need no extra services. Polling adds up to one tick of latency (2 s in `cvlib serve`, 5 s in `cvlib queue run`).

## D6. Results carry provenance; benchmarks never mix hardware

- **Decision**: every record stores the git commit, recipe hash, hardware and library versions. Speed is
  reported per device and precision. GFLOPs are 2 × MACs everywhere; MMDetection reports MACs, so its numbers
  are half of cvlib's. Synthetic results are kept apart from official ones.
- **Trade-offs**: tables are only as complete as the hardware that has run them.

## D7. Annotation references files in place and keeps model output pending

- **Decision**: media files are not copied. Model predictions are `pending` until accepted. A finished item
  without shapes is a negative sample. Videos store keyframes only (linear interpolation, hold after the last
  keyframe, `_outside` ends a track). Pre-labelling is a queue job so that it gets a GPU. See
  [Annotation](../features/annotation.md).
- **Alternatives**: import copies; dense per-frame boxes for videos; predictions written as labels.
- **Trade-offs**: moving media breaks items; keyframes keep edits small and give the same interpolation in
  Python and TypeScript, which must stay in sync.

## D8. Tasks are declared in one table

- **Decision**: a graph declares `task:`; `cvlib/tasks.py` holds, per task, the IoU types, the primary metric
  and the allowed criteria, postprocesses, pipelines and heads. Queueing checks the recipe against it.
- **Trade-offs**: adding a task is one table entry plus its components; mismatches are caught before a job
  starts, not after an epoch.

## D9. Instance segmentation baseline is YOLOX-Seg

- **Decision**: YOLOX plus YOLACT-style prototypes; no Mask R-CNN (no RoI operators). Mask metrics are
  `mask_*` and box metrics keep their names, so detection runs and checkpoints are unchanged; `best.pt` follows
  `mask_AP`. Box-only instances get no mask loss and are ignored regions in mask evaluation. Masks are
  rasterised with pycocotools at the prototype stride (4). YOLOX detection checkpoints warm-start it (462
  tensors load; the 28 prototype and coefficient tensors start fresh).
- **Trade-offs**: no published COCO number to compare against; cvlib's own result becomes the baseline.
- **Later**: Mask R-CNN was added as a paper baseline, with torchvision's RoIAlign (D23).

## D10. Pipelines are typed graphs with a detection cache

- **Decision**: video inference and tracking run as pipeline YAML with typed ports, validated before running;
  outputs are published only on success (`.partial` → `outputs`); per-frame detections are cached by video
  content, weights identity and model signature. See [Pipelines](../features/pipelines.md).
- **Trade-offs**: trackers can be compared and tuned without re-running the model. A pipeline job restarts from
  the first frame after a crash. The cache key does not include the device.

## D11. Checkpoints load with `weights_only=True`; weights and datasets stay out of the repository

- **Decision**: `torch.load(..., weights_only=True)` everywhere; official weights are fetched from their
  publishers and checked by SHA-256 into `$CVLIB_HOME/weights`.
- **Trade-offs**: checkpoints must hold only tensors and plain containers; torchvision sources are checked by the hash prefix in
  their file names; the CSPNeXt ImageNet backbones have no registered source and are read from
  `$CVLIB_HOME/weights` unchecked.

## D12. Classification uses one class map from data to pipeline

- **Decision**: the class map is the dataset's categories sorted by id, and output index `k` is entry `k`.
  It is written into the checkpoint, `recipe.yaml`, `run_info.json` and the classification report, and
  `check_class_map` compares maps wherever two of them meet (resume, eval, pipeline nodes, pre-label). In a
  classification project the classes are the project's image tags, so labelling, snapshots and pre-label
  reuse the existing tag and snapshot machinery. See [Image classification](../features/classification.md).
- **Alternatives**: infer classes from folder names at load time (breaks when a folder is empty or renamed);
  a separate class table for classification projects (duplicates tags and their colours).
- **Trade-offs**: a mismatch fails early with the first differing index instead of silently permuting
  classes. Renaming a class after training makes the checkpoint incompatible until it is retrained or the
  names match again; pre-label falls back to matching by name.

## D13. Classification `best.pt` follows top-1; still images and single labels first

- **Decision**: `best.pt` is the epoch with the highest validation top-1, ties broken by the lower validation
  loss; macro F1 and the confusion matrix are reported but do not pick the checkpoint. An image is used for
  training only when it is finished and has exactly one accepted class; pending predictions count only after
  acceptance. Pipelines classify still images or detection crops; video, multi-label and joint multitask
  models were deferred (they came as [task kits](../features/task-kits.md), D28).
- **Alternatives**: macro F1 as the selection metric (better for imbalanced sets, noisier on small
  validation sets); training on images with several tags as soft labels.
- **Trade-offs**: top-1 matches the published numbers of the baselines; on imbalanced data the user should
  read macro F1 and the per-class table, which the Experiment page shows next to it.

## D14. Semantic segmentation masks hold raw class ids, 0 is ignore

- **Decision**: a label mask is an 8-bit PNG the size of its image whose values are the classes' raw ids
  (1–254); `0` means not labelled and is ignored in training and every metric; `255` is reserved because the
  model uses it as `IGNORE_INDEX`. "Background" is an ordinary class the annotator paints. The model index is the
  position in the class map (ascending id), and the class map `[{id, name, color}]` travels with the snapshot,
  checkpoint, recipe, report and pipeline output; `check_class_map` compares them. Masks are resized with
  nearest interpolation and padded with the ignore index. The annotation store keeps confirmed labels and model
  predictions in two separate masks, and predictions only ever fill unlabelled pixels. See
  [Semantic segmentation](../features/semantic-segmentation.md).
- **Alternatives**: masks of model indices (break when classes are added or reordered); `0` = background as in
  many datasets (makes "not labelled yet" and "background" indistinguishable, so partial labels would train
  wrong pixels); VOC's `255` = ignore (kept as an import alias only, because 0 is what an empty canvas holds);
  RGB colour masks (ambiguous after a palette change, lossy with JPEG).
- **Trade-offs**: at most 254 classes per project; masks are not human-readable without the colour preview the
  export adds under `color/`. A partially labelled image can be trained on safely, and pre-labelling can be
  rerun any number of times without touching confirmed pixels.

## D15. Segmentation mIoU counts classes present in ground truth or predictions; best.pt follows it

- **Decision**: mIoU is the mean of per-class IoU taken from the confusion matrix accumulated over the whole
  validation set at the original image size. A class absent from the ground truth and never predicted is left
  out (0/0); a class absent but predicted gets IoU 0. `best.pt` is the epoch with the highest mIoU (ties: lower
  validation loss). The report records which classes counted, and the Experiment page states the rule.
- **Alternatives**: mean of per-image mIoU (unstable with small objects); counting absent classes as IoU 1 or 0
  (inflates or deflates the mean on small validation sets); pixel accuracy as the selection metric (dominated by
  background).
- **Trade-offs**: matches the usual benchmark definition (VOC, Cityscapes); on a validation set that lacks a
  class, its mIoU is not comparable to one that has it, which is why the per-class table and `present` flags are
  shown next to it.


## D16. Keypoints are top-down, in continuous pixel coordinates, with the skeleton order as the label format

- **Decision**: every instance is a box plus a fixed, ordered list of `[x, y, v]`; the model crops each box
  (padding 1.25, widened to the input aspect, never squashed) with one affine matrix and predicts heatmaps that
  are decoded and mapped back through the inverse. Coordinates are continuous (`(0, 0)` = top-left corner of the
  image, pixel centres at `+0.5`), and heatmap cell `u` is centred at `(u + 0.5) · stride`, so image → crop →
  heatmap → image is exact. A project has one skeleton (names, edges, flip pairs, optional sigmas); after
  instances exist only renames, appended points and edge / flip / sigma changes are allowed, and every stage
  (dataset, recipe, checkpoint, pre-labelling model, pipeline) is compared with `compare_skeletons`. Occluded
  points (`v = 1`) are used by default (`keypoints.use_occluded`), `v = 0` never. Prediction confidence is
  stored apart from visibility, and each point has a review state so pre-labelling reruns keep reviewed points.
  See [Keypoint estimation](../features/keypoint-estimation.md).
- **Alternatives**: bottom-up models (no boxes, but grouping heads that the component editor cannot express
  well); integer pixel coordinates or the `(W − 1)` flip convention (a half-pixel drift that shows on small
  crops); matching keypoints by name at load time (silently tolerates reordered labels).
- **Trade-offs**: top-down needs boxes at inference, hence the detect → crop → keypoints pipeline; refusing
  reorders means a wrong order must be fixed by re-importing, not by editing the skeleton.

## D17. PCK normalises by the ground-truth box; OKS AP only with explicit sigmas; best.pt follows PCK

- **Decision**: PCK@t counts a point correct when its error is at most `t × max(w, h)` of the ground-truth box
  (default `t = 0.1`, also 0.05 and 0.2), over `v = 2` points plus `v = 1` when occluded points are used; with
  detector boxes, a ground truth without a matched detection counts all its points as wrong. OKS AP is reported
  only when the skeleton sets sigmas, and the report stores them with their keypoint order. `best.pt` is the
  epoch with the highest PCK at the configured threshold (ties: lower validation loss). The report states the
  box source (`gt` or `detections`).
- **Alternatives**: head-size (PCKh) or torso normalisation (need specific keypoints, so they do not fit custom
  skeletons); OKS with default COCO sigmas for any skeleton (meaningless for non-human points); OKS AP as the
  selection metric (needs sigmas).
- **Trade-offs**: box-normalised PCK works for every skeleton but is not comparable with PCKh numbers in papers;
  the per-keypoint table and the per-image viewer are shown next to it.

## D18. Action recognition reads finished pose tracks, one window of one track at a time

- **Decision**: the action model works on the `poses.jsonl` of a finished pose job. A pipeline with a `pose_input`
  streams tracks instead of frames. One function cuts the windows for training and inference, and its settings (the
  recipe's `sequence` section) are stored in the checkpoint. Missing points are masked, never filled in, and the mask is
  an input channel. `best.pt` follows macro F1 over validation windows; the report adds one score per labelled segment.
- **Reasons**: labels, training and inference all refer to the same track IDs and frames; trying another model or
  threshold takes seconds because nothing is tracked again; preprocessing that differs between training and use is the
  usual silent failure of sequence models. Class counts of windows are uneven (long actions give more), so macro F1
  selects the model rather than top-1.
- **Alternatives**: an action node inside `track-keypoints` (runs with the video, but every change of the model repeats
  detection and tracking, and labelling needs the finished tracks anyway); graph convolutions such as ST-GCN (tied to
  one skeleton's graph; the temporal CNN takes any skeleton and trains on a CPU); interpolating gaps (hides missing
  data from the model).
- **Trade-offs**: offline only. A window has one label, so the ends of a segment are only as sharp as the averaged
  windows allow.

## D19. Action snapshots split by recording and copy the tracks

- **Decision**: the unit of the training / validation split is the source video. Videos with the same content hash, the
  same path or the same group text count as one recording. A snapshot stores the labelled tracks themselves. Labels are
  tied to the hash of the pose file they were made on.
- **Reasons**: windows of one track, tracks of one video and repeated runs on one video look alike, and splitting them
  gives validation scores that do not hold on a new video. A pose job can be repeated or deleted; its track IDs are
  only valid for that exact result.
- **Alternatives**: a random split of windows or tracks (leaks); references to the pose file instead of a copy (the same
  training could read other data later); perceptual hashes to find re-encoded copies (false matches would silently move
  videos; the page warns on equal names and the group text is explicit).
- **Trade-offs**: at least two labelled videos are needed, the validation share is only approximate, and a copy with
  another content and another name has to be grouped by hand.

## D20. Human keypoints come from GluonCV's SimpleBaseline weights, with a measured shift

- **Background**: `resnet18_kpt` has no human weights, and training one on COCO needs a GPU. Without a human model
  nothing after the detector can be tried on people.
- **Decision**: a `DeconvKeypointHead` on the existing ResNet backbones loads GluonCV's `simple_pose_resnet18_v1b` and
  `resnet50_v1b`. A small reader takes MXNet's `.params` format. The grid difference is one number in the recipe,
  `postprocess.shift`, that decoding adds and training targets leave out.
- **Reasons**: Apache-2.0 code and weights, COCO-17, plain ResNet plus deconvolutions (no new operators), files on a host
  that can be reached and with a hash in their name. The crop (1.25 padding, 192×256) and the output format already fit.
- **Alternatives**: torchvision's Keypoint R-CNN (host blocked where this was built, and not top-down); MMPose or ViTPose
  weights (host blocked); YOLO-pose models (AGPL); MXNet as a dependency (unmaintained, only needed to read a file).
- **Trade-offs**: older and less accurate than current models. The shift was measured on COCO images rather than taken from
  the publisher's code; it was checked on other images than the ones it was measured on.

## D21. The end-to-end action score is counted in people, not in tracks

- **Background**: scores on tracks leave out everyone the detector missed, so losing a person improves them.
- **Decision**: the truth of a test video names people by box. The unit is one labelled person on one processed frame;
  its outcome is correct, wrong, unknown or no track, and all four stay in the denominators. Stretches nobody can label are
  excluded beforehand with a reason and counted apart from the model's *unknown*.
- **Alternatives**: scoring the labelled tracks as the training report does (hides detection and tracking errors);
  segment IoU metrics as in action detection (one more threshold, hard to read with a few dozen segments).
- **Trade-offs**: somebody has to draw boxes at key frames. Long segments weigh more, so the segment outcomes are given
  next to the frames. With several cameras or frames the units are not independent.

## D22. A paper number is compared only under the paper's own protocol

- **Background**: the leaderboard covers several tasks. The same metric name can mean different measurements: keypoint AP
  with ground-truth boxes or with detected ones, mIoU on a public validation set or on a hidden test server.
- **Decision**: `benchmarks/paper.yaml` states each task's set, size and protocol next to the numbers. A record that differs
  in any of them is a trial, never "verified". Published numbers of a hidden test set are shown with `comparable: false`.
- **Alternatives**: compare whatever has the same metric name (misleading); leave such models out (their weights are useful).
- **Trade-offs**: a new protocol needs an entry in the file and a field in the record.

## D23. Paper baselines use weights that can be redistributed and downloaded without an account

- **Decision**: ResNet from timm's *ResNet strikes back* release and Mask R-CNN, DeepLabV3, FCN and SimpleBaseline from
  GluonCV: Apache-2.0, stable URLs with a hash in the name, published accuracy.
- **Alternatives**: torchvision and OpenMMLab weights (newer; hosts not reachable from every environment, already used for
  FCOS and RTMDet); weights without a licence or for non-commercial use (refused).
- **Trade-offs**: older training recipes than the state of the art. Old formats need readers: MXNet `.params` and PyTorch
  files from before 1.6, both read without executing pickled code.

## D24. An exported model carries its preprocessing, and a runtime without PyTorch is the reference

- **Background**: an ONNX graph alone does not say how to resize an image, what class 3 is or how to read a heatmap.
- **Decision**: only fixed tensor work goes into the graph; NMS, thresholds and geometry stay outside. All settings are JSON
  in the file's metadata. `cvlib/export/runtime.py` implements the outside part with NumPy and OpenCV and is tested against
  the PyTorch predictors.
- **Alternatives**: NMS inside the graph (runtimes differ in support, thresholds become fixed); documentation only (nobody
  notices when it is wrong).
- **Trade-offs**: the decoding exists twice, in PyTorch and in NumPy; the tests keep the two equal.

## D25. Segment Anything ViT-B, written into cvlib, as the labelling assistant

- **Background**: polygons are slow for objects with a complicated outline.
- **Decision**: the original SAM (Apache-2.0), ported with its parameter names so that official checkpoints load unchanged. It
  only suggests: a person applies the mask or keeps it as a prediction.
- **Alternatives**: the `segment-anything` package (unmaintained, one more dependency); smaller variants such as MobileSAM
  (faster on a CPU; can be added as another `VARIANTS` entry and encoder); SAM 2 (video memory is not needed here).
- **Trade-offs**: encoding an image takes seconds on a CPU; the embedding is kept, so only the first click waits.

## D26. Video keypoints are stored per frame, without interpolation

- **Background**: box tracks store keyframes and interpolate between them. Keypoints of a moving body do not move linearly,
  and a pose-tracking run already gives points on every frame.
- **Decision**: one instance per object and frame, saved per frame. A new run is merged by box IoU on each frame and never
  overwrites what a person did; a deleted prediction leaves a marker so that it stays deleted.
- **Alternatives**: keyframes with interpolated points (fewer clicks, but invented positions would reach training data);
  editing `poses.jsonl` in place (no review states, and a rerun would lose the corrections).
- **Trade-offs**: more rows (one per object and frame); starting from nothing, every frame needs its own points (copying
  from the last labelled frame helps).

## D27. Skeleton-assisted association is its own tracker, and smoothing its own node

- **Background**: ByteTrack compares boxes only, so people who overlap can swap IDs. Keypoints per frame also jitter.
- **Decision**: `bytetrack_pose` mixes the IoU with the OKS of the track's last pose (moved with its Kalman box) and falls
  back to the IoU without enough confident points. Smoothing is a separate One Euro node that keeps the estimated points
  as `keypoints_raw`. `track-keypoints` and its results stay as they were.
- **Alternatives**: optical flow to move the pose, as in the paper (a second model per frame); a learned pose embedding
  (needs training data of its own); smoothing inside the keypoint node (it would hide the original points); a filter that
  looks ahead (smoother, but needs the whole video in memory and cannot run live).
- **Trade-offs**: keypoints are estimated before tracking, also for detections that never become a track.

## D28. New tasks are kits on one shared trainer

- **Background**: fourteen more tasks were planned. The older ones each have their own trainer, report format, API routes and
  report page, about a thousand lines per task and layer.
- **Decision**: a new task is one `Kit` class (data, metrics, prediction) with a model graph and a recipe. `KitTrainer`, the
  record, `report.json`, the prediction command and one report page are shared and do not know the task.
- **Alternatives**: a trainer and a page per task as before (richer viewers, but the same loop copied fourteen times); moving
  the older tasks to kits too (a rewrite of working code without a gain for users).
- **Trade-offs**: the shared page shows tables and pictures only, without task-specific viewers; two ways to add a task
  exist side by side.

## D29. Live pictures run inside the server and drop frames

- **Background**: a queued job reads a whole video and writes files; a camera needs an answer now.
- **Decision**: a stream is a pair of threads in the server process. The reader keeps the newest frame only, the model takes
  it when it is free, and the browser gets Motion JPEG in an `<img>`.
- **Alternatives**: a queue of frames (nothing is lost, but the delay grows without end when the model is slower); a job in
  its own process (isolation, but it loads the model again and needs a second channel for pictures); WebRTC (less traffic
  and the browser's own camera, but a large dependency and signalling).
- **Trade-offs**: Motion JPEG needs more bandwidth than H.264; only cameras of the server work; a crash inside a video
  driver would take the server with it, so at most four streams run.

## D30. One scheduler per queue, as a background service

- **Background**: `cvlib serve` and `cvlib queue run` could both hand out GPUs from one database, and the queue stopped with
  the terminal it was started in.
- **Decision**: whoever runs the queue holds a file lock beside the database. `cvlib daemon` is a process without a terminal
  that does only that; the terminal interface starts it, `cvlib serve` takes the queue over when nobody else has it.
- **Alternatives**: systemd user units (not on every lab machine, not on Windows, need set-up); a lease in the database (a
  crash leaves it behind until it expires); the server as the only scheduler (needs a port and the server packages).
- **Trade-offs**: a machine that ends all processes of a user at logout also ends the service; cvlib detects the usual
  setting and says what to do. After a restart of the machine the service starts with the next use, not by itself.

## D31. The server asks for a key

- **Background**: `127.0.0.1` is shared by all users of a lab machine; each of them could read the data and start jobs.
- **Decision**: every request needs a random key that is kept in a file only the owner can read. The printed address carries
  it once; then it is a cookie that pages of other sites cannot use. Programs send it as a bearer token.
- **Alternatives**: accounts and passwords (more to set up, and cvlib is for one user); a Unix socket (browsers cannot open
  one); trusting the address only (the state before).
- **Trade-offs**: the key does not encrypt: over a network use an SSH tunnel. `--no-token` keeps the old behaviour.

## D32. Terminal interface with Textual, on the database

- **Background**: lab machines have no screen and are used over SSH; an interface like btop was wanted.
- **Decision**: Textual (MIT) handles layout, keys and terminals; cvlib draws the panels itself as text. The interface reads
  the scheduler database directly.
- **Alternatives**: curses (no Windows, wide characters and colours by hand); a client of the HTTP API (needs the server, a
  port and the key); code of btop (GPL, C++).
- **Trade-offs**: an optional dependency (`tui`); the interface works only where the database is, so a remote machine is
  used by running it there.

## D33. Own modules: plain classes, a copy per run, a process of their own

- **Background**: researchers have modules as ordinary PyTorch files and want to use them without rewriting; the graph
  needs arguments, channels and strides; running a file is running a program.
- **Decision**: arguments come from the constructor and shapes from a trial run. The type of a node is `<source>.<Class>`.
  Each training keeps a copy of the code, and checkpoints use the copy beside them if this user's cvlib made it.
  Interfaces load own code in a helper process. A server open to other machines refuses it by default.
- **Alternatives**: a decorator or base class (every file has to be changed); code inside the checkpoint (loading weights
  would run code, against the rule that checkpoints are only data); importing in the server (a loop or crash in a
  half-written file would take it down, and a changed file needs a restart).
- **Trade-offs**: a trial run cannot describe modules whose output depends on the content; they declare their shapes. Data
  files that the code reads are not copied. The first look after a start takes some seconds (PyTorch is loaded).

## D34. Desktop app: the system's web view and the user's `ssh`

- **Background**: a browser cannot open the system's file window, and a tab with a port and a key is awkward, above all
  for a lab machine behind SSH. The GUI itself should stay one code base.
- **Decision**: pywebview (BSD-3-Clause) shows the existing GUI in a window: WebView2 on Windows, WebKit on macOS, Qt on
  Linux (PySide6, LGPL, installed as an optional package). For another machine one `ssh` process both starts the server
  there and forwards one port. The server lives as long as that process; jobs belong to the background service.
  Questions of `ssh` reach the window through `SSH_ASKPASS` and answers are not stored.
- **Alternatives**: Electron (ships a browser and Node.js of its own); Tauri (needs Rust to build); PyQt (GPL); GTK on
  Linux (needs system packages); an SSH library such as paramiko (would not use the user's `~/.ssh/config`, agent and
  jump hosts).
- **Trade-offs**: three web engines to support; PySide6 is a large download. Where Linux forbids the engine's sandbox
  (Ubuntu 24.04 outside apt, root) it runs without; the window only shows cvlib's own pages. The system's file window
  shows this computer, so files of another machine are chosen in a dialog of the GUI.

## D35. Labels of task kits: the project's store and two editors, not one tool per task

- **Background**: rotated boxes, texts, anomalies, panoptic segments and video object masks could be trained but not
  labelled. Each needs its own drawing, checks, snapshot and formats.
- **Decision**: they are project tasks of the same store. Shapes are rows as before; segments and object masks are 8-bit
  files beside the image or frame, with a second layer or state for what a model proposed. The box editor offers tools by
  task, the pixel editors share one selection component, and Segment Anything answers with a shape or a mask. A video mask
  is either confirmed by a person or propagated, and a job may only write the second kind.
- **Alternatives**: a separate editor per task (the same shortcuts, saving and undo five times); polygons for masks (holes
  and touching objects are lost); 16-bit masks (254 segments are enough for labelling by hand); tracking edits by time
  instead of a state per frame (does not tell a checked frame from an untouched one).
- **Trade-offs**: an image with more than 254 segments cannot be labelled or imported. A defect's image tag has the number
  of its label plus one, so both lists stay in step.

## D36. External models: a declared description, cvlib's own evaluators, no foreign code

- **Background**: a model has to be compared with others that were trained elsewhere. Their own reports use other image
  sets, thresholds and metric code, so the numbers do not compare.
- **Decision**: a YAML description names the data and either a prediction file or an ONNX file. Both end in the evaluators
  cvlib uses for its own models. Anything that does not fit the data (missing images, unknown classes, another box layout)
  is refused, not skipped. Records carry `external` and are left out of the search for reproduced papers.
- **Alternatives**: importing the other project's Python code (runs unknown code, needs its dependencies); accepting the
  score its authors report (other conditions, cannot be checked); scoring images without a prediction as empty (a file of
  half the images would look like a weak model).
- **Trade-offs**: output layouts outside the known formats need a new decoder, or a prediction file. What the user declares
  about training and size is shown but cannot be verified.

## D37. Comparison report: groups instead of one ranking

- **Background**: a table with a paper's 40.5 on COCO above a user's 71.3 on their own images invites a wrong conclusion,
  and so do two runs with different input sizes or speeds measured on different machines.
- **Decision**: rows are grouped by metric and by the content of the evaluation data; a best score exists only inside a
  group. Every other difference is listed with who has which value. Unknown is shown as unknown. One Python function makes
  rows, rounding and text for the terminal, the GUI and the files.
- **Alternatives**: refusing to show such models together (people then compare by hand, without the warnings); a single
  fairness score (hides which condition differs); building the table in each interface (numbers drift apart).
- **Trade-offs**: folders are recognised by their place, not by content, because hashing a whole image set on each display
  is too slow. The text of the checks is translated on the server, next to the GUI's own locale files.

## D38. Installation: uv and environments side by side instead of a frozen program

- **Background**: users should need neither Python nor Node.js, get the PyTorch build for their card, add packages for their
  own modules, and update without breaking a running training.
- **Decision**: a small script fetches uv and runs a standard-library installer. Each version gets its own environment and
  the command is switched at the end; the wheel holds the built GUI and the recipes. The Windows installer runs the same file.
  Everything comes from GitHub releases with checksums; the name `cvlib` on PyPI belongs to another project.
- **Alternatives**: a frozen program such as PyInstaller (several GB per CUDA build, no added packages, own modules cannot
  import what it left out); conda (a second package manager to install first); Docker (GPU setup and rights, no window);
  updating one environment in place (breaks running jobs, and a failed update leaves nothing that works).
- **Trade-offs**: installing needs the internet and some minutes; two versions need space until old jobs have ended. The
  checksum comes from the same release as the file, so it finds damaged downloads, not a taken-over repository.

## D39. Non-commercial code stays out; compiled packages are optional

- **Background**: research on 3-D reconstruction often builds on code for non-commercial use only, such as the original 3-D
  Gaussian Splatting, and on CUDA packages. cvlib is Apache-2.0 and installs without a compiler.
- **Decision**: cvlib keeps its licence. Non-commercial code is not copied, adapted, bundled or depended on. A package that has
  to be compiled or needs CUDA may be an optional extra if its licence allows commercial use (`gsplat`, Apache-2.0).
- **Alternatives**: a non-commercial licence for cvlib (no longer open source, and every package's terms still apply); only pure
  PyTorch (a splatting renderer without CUDA is too slow for research).
- **Trade-offs**: some reference implementations cannot be used directly. Users who add such a package themselves have to
  follow its terms.

## D40. Own training code is called by cvlib's loop, not the other way round

- **Background**: research changes the loss, the training step, the optimizers, even the number of parameters. It still needs a
  queue, checkpoints, resuming, curves and fair comparisons.
- **Decision**: three levels, each as small as possible. A loss or metric is a plain function whose arguments are filled by name; no
  interface of cvlib appears in it. An experiment is an `nn.Module` with a `training_step`; everything else is optional. cvlib owns
  the loop. A metric carries a hash of the code it comes from, and one batch is tried before a job is queued.
- **Alternatives**: running any training script and reading its log (no resuming, no evaluation of an old checkpoint, nothing known
  about the metric); depending on PyTorch Lightning (its loop and checkpoints beside ours, a large dependency; a class written for it is
  close to an `Experiment`); registering losses with a decorator (the user's file would depend on cvlib).
- **Trade-offs**: a method that needs another loop must fit into `training_step` and `after_step`. Filling arguments by name means
  that a wrong name is only noticed when the function is called; the trial does that. The key is `node`, not `on`: YAML reads `on` as
  "true".

## D41. A study is judged twice, and says when it cannot tell

- **Background**: ablation tables usually show one training per row. The difference between two seeds is often as large as the
  difference that is claimed.
- **Decision**: the scheduler's sweep carries a study: variants by seeds. A difference is tested over the seeds (Welch, from 3 on)
  and, as a separate question, over the test samples (paired, from 20 on), each corrected with Holm's method. Below those numbers no
  verdict is given. Trainings that ended early are never averaged, and their variant gets no verdict and no place. Early stopping is
  off by default and uses one published rule: worse than the median at the same progress.
- **Alternatives**: bootstrap intervals (too narrow with 3 to 5 seeds, and random themselves); one mixed model for seeds and samples
  (hard to explain, needs every per-sample score); Optuna or Ray Tune for stopping (made for finding the best setting, not for a fair
  table; another scheduler beside ours); Hyperband (stops most of the runs a table needs).
- **Trade-offs**: t-tests assume roughly normal means; with 3 seeds only large differences are found. The baseline cannot be stopped and
  costs full time. mAP and mIoU have no value per image, so the sample test uses the closest thing under its own name.

## D42. An analysis is an ordinary evaluation with a listener

- **Background**: robustness, feature maps and comparison pictures need the data, the model and the scores of 20 tasks and of the user's own
  experiments. A second way through each task would measure something slightly different from `cvlib eval`.
- **Decision**: every analysis runs the evaluation of the task unchanged. `cvlib.imageio.as_input` marks where a picture enters a model and is
  the one place that disturbs it; `cvlib.engine.probe` lets an analysis choose samples and take panels or features while the evaluation
  runs. Heat maps record the call of a normal prediction and repeat it with gradients. An own experiment takes part through the same two
  places. A tool that cannot say anything about a model gives the reason. The disturbances, exact t-SNE, Grad-CAM and the PDF writer are
  our own code. Interfaces state the limits beside the result: heat maps prove nothing, maps are approximations.
- **Alternatives**: `imagecorruptions` or ImageNet-C's code (needs scikit-image and wand, made for small pictures or fixed sizes; their numbers
  would be comparable with published ones); scikit-learn for t-SNE and matplotlib for figures (two large dependencies, in every
  installation); `pytorch-grad-cam` (needs a wrapper for each kind of output); drawing in the browser (not on a machine without one).
- **Trade-offs**: robustness costs a full evaluation for each strength. Our disturbances give no number to compare with papers. Exact t-SNE is
  quadratic, so a map takes at most 2000 samples. A user's data set has to call `as_input` itself.

## D43. One camera convention, own readers, and pictures made by the server's rules

- **Background**: research on 3-D reconstruction needs photos with cameras, a look at the result, and scores. Axes, resolutions and variants
  of the metrics differ between programs, and a mistake gives believable but wrong numbers.
- **Decision**: cameras are kept in COLMAP's convention only and converted at import and export; a check compares them with the photos.
  Readers for COLMAP, `transforms.json`, PLY, OBJ and glTF are our own. COLMAP itself is an optional program that runs as a job. Training
  and scoring always use a snapshot, and own models are measured by cvlib, not by themselves. The variant of a metric is part of its
  identity. The server thins large files out and sends plain arrays; the browser draws them with three.js and shaders of our own.
- **Alternatives**: `pycolmap` as a requirement (large, compiled, not on every platform); `trimesh` or Open3D for files (another
  dependency for what a few hundred lines read); the renderer of the Gaussian-splatting paper (its licence forbids commercial use);
  existing splat viewers (sort in a worker with WebAssembly, little control over limits and side-by-side views); drawing on the server
  (slow without a graphics card).
- **Trade-offs**: rare features of the file formats are refused or left out with a note. Splats lose colour that depends on the direction.
  Results are not drawn on machines without WebGL 2; scores still work.

## D44. Tools around a training use the training itself

- **Background**: fine-tuning, previews, data exploration and profiling have to work for more than twenty tasks and for the user's own
  experiments. Each could be written once per task, or as a second version of the training that slowly drifts away from it.
- **Decision**: LoRA acts on weights through `torch.nn.utils.parametrize`, so it fits any layer in any module; whoever reads a checkpoint for
  something else than resuming gets merged weights. Distillation adds terms to the recipe's losses and compares outputs by kind, or any two
  nodes; the teacher is no `nn.Module`, so it cannot get into checkpoints. The preview takes batches from the training's own loader. The profile
  runs the training with a clock put on from outside, so that an ordinary run holds no measuring code. Exploration only makes lists; duplicates
  come from pixels in any case, everything else from features the user chooses. ViT parts are written by us and tested against numbers of the
  official code.
- **Alternatives**: `peft` and `timm` (large dependencies; modules replaced by wrappers, which breaks own code that reads the layer); a LoRA layer
  class (does not fit `nn.MultiheadAttention`); `torch.profiler` (operators instead of stages, large traces); `faiss` or a perceptual hash for
  duplicates (another compiled package; a hash of a few bits confuses plain pictures); DINOv3 (its licence is not an open one).
- **Trade-offs**: the comparison of all pairs limits exploration to 20,000 pictures. Set-based detectors can only be distilled through nodes. On a
  GPU the clock has to wait for the device, so a measured step is slightly slower. Checkpoints with LoRA are slightly larger until merged.

## D45. Pre-labelled video tracks are linked by ByteTrack

- **Background**: boxes of sampled frames were linked by overlap with the previous sample alone. On a real 36 s surveillance clip YOLOX-S
  gave 215 tracks, half of them with one or two boxes: too many to review.
- **Decision**: `link_tracks` runs the existing ByteTrack on the samples, with a looser overlap (0.9 cost, no score fusion) because objects move
  further between samples. The same clip gives 46 tracks. On ten synthetic sequences with known truth, sampled every 5 frames, IDF1 rises
  from 0.33 to 0.81 and ID switches fall from 827 to 3.
- **Alternatives**: running the detector on every frame (five times slower); a gap tolerance in the old linking (no motion model, so crossing
  objects are still mixed up).
- **Trade-offs**: an object seen on one sample only is dropped and has to be drawn by hand; with 10 frames between samples, fast small
  objects are often lost (IDF1 0.23).

## D46. Video classification projects share the code of image classification

- **Background**: a video classifier could only be trained by writing folders into a recipe. Labelling, snapshots and suggestions
  existed for images and for segments of tracked people.
- **Decision**: a project task of its own, `video`, whose items are videos with one class each. Classes are the project's tags as in
  `classify`, and both go through the same functions (`CLASS_TASKS`): readiness, stratified split, class file, pre-labelling. The class
  file says `"task": "video"`, so that neither kind of model takes the other's data.
- **Alternatives**: videos inside `classify` projects (a dataset of both kinds fits no model); labelled time ranges without a track
  (needs a new annotation shape and an editor; an action project covers people).
- **Trade-offs**: long videos had to be cut before they are added (no longer: D48). There is no export of the videos as an archive.

## D47. A split is a plan, fixed parts and the last snapshot

- **Background**: snapshots held out a random validation part, anew each time. The score of the chosen checkpoint was the score of the data
  that had chosen it, a dataset that came divided was shuffled, pictures of one recording landed on both sides, and two models trained
  before and after new images were measured on different images.
- **Decision**: one function, `divide`, for all tasks but actions: parts fixed on the items, then the division of the last snapshot with
  the same plan (kept in its `split.json`), then chance, with whole groups. The test part is a file no training is told about; scoring on
  it is a job of its own, so that it is a decision and not something seen after each epoch.
- **Alternatives**: a permanent part for every item, given when it is added (a changed share would then need its own command); a hash of the
  file name (stable without memory, but it can neither balance classes nor meet a share on few images); cross-validation (several trainings
  for one number; studies with seeds exist).
- **Trade-offs**: with the same plan a bad draw stays; another seed or share draws anew. Large groups make the shares inexact.

## D48. Segments of long videos are tags with a frame range

- **Background**: a video classification project had one class per file, so a long recording had to be cut into clips first.
- **Decision**: a stretch is a tag whose `geometry` is `[first frame, last frame]`; the snapshot lists it with the path of the whole video,
  and the loader reads only its frames. No clip is written. Stretches may not overlap or stand next to a class of the whole video, so
  that every frame has at most one class.
- **Alternatives**: cutting files on the server (loses quality or needs a cut at key frames, doubles the storage, and moving an end means
  cutting again); a table of its own, as action projects have for tracks (review of suggestions, undo, import and export would exist
  twice); overlapping labels (another training: several classes at once).
- **Trade-offs**: training decodes the source video, so its speed depends on the distance between key frames. Seeks are checked once per
  file, against decoding from the start. The suggestions come from a classifier run on pieces, not from a model that learned where
  actions begin: their ends are as coarse as the pieces.

## D49. Annotators are names, and a second opinion is a second dataset

- **Background**: nobody could tell who had labelled an image, two people had no way to share a dataset, and nothing said how reliable the
  labels are, which papers on new datasets have to report.
- **Decision**: a name typed in the browser goes with every save; items keep who shall label, who labelled and who reviewed them. For
  agreement, some files are put without labels into another dataset of the project, and the two datasets are compared by file.
- **Alternatives**: accounts with passwords and roles (much to administer for a laboratory that already shares one key; `owner_id` and
  `current_user` stay as the place for them); several sets of labels in one item (every editor, export and snapshot would have to ask
  whose labels it means); a name for every shape (who drew a box matters less than who answers for the image).
- **Trade-offs**: names prove nothing, and a typing error makes a new person. How the two versions become one: D50. Chance is
  taken off only for classes and pixels, as shapes have no answer that could be guessed.

## D50. Two people's labels are settled into the first dataset, and the originals are kept

- **Background**: the comparison of D49 showed where two people differ, but correcting that was handwork in two windows. It also changed
  the labels that had been compared, so the agreement a paper reports would have grown with every correction.
- **Decision**: a page shows both versions and writes the choice into the first dataset, the one that is trained on. Before the first
  decision, the item keeps a copy of its labels and masks; the comparison reads that copy, and a decision can be taken back.
- **Alternatives**: a third, settled dataset (the originals stay by themselves, but it has to follow every later change of the first one,
  loses its fixed parts and splits, and is easily forgotten when training); a majority vote or a mean of the shapes (needs three people,
  and no one answers for the result).
- **Trade-offs**: settled items take their space twice. Masks, and videos with tracks, can only be taken whole.

## D51. A save says which labels it was made from

- **Background**: two windows with one item overwrote each other without a word, and the only advice was to share out the work.
- **Decision**: the version of an item is a digest of its labels. A page sends the version it had loaded with its save; when it is not the
  current one, the save is refused and the user chooses between the two.
- **Alternatives**: locking an item while somebody has it open (a forgotten window blocks everybody); merging shape by shape (two people
  who move the same box have no right answer); a counter in the table (every job, import and script would have to raise it).
- **One step**: `Watch.save` checks the name and the version, writes and signs, in this order; `AnnotationStore.signed` is the same for changes
  without a version, also from the command line. Nothing is written for a name that is refused.
- **Trade-offs**: saves without a version, from scripts and jobs, are not checked. The other person's name is only known when the same
  server saw the change.

## D52. Server and GUI meet only at the API

- **Background**: the GUI had its own copies of the server's rules (formats of each task, fitting models, first recipes), so a new format
  needed two changes and nothing noticed a forgotten one. Pre-labelling and the analyses imported the server or the command line,
  and checks before a job was queued existed only in the routes: `cvlib annotate train` accepted what the GUI refused.
- **Decision**: the interfaces stand on the core, never the other way round. Rules are written once in the core; the GUI asks for them.
  One file of the GUI knows the address and the errors of the server. A generated list of routes and fields is checked from both sides.
- **Alternatives**: TypeScript types generated from OpenAPI (the routes answer plain dictionaries, so the answers would be `unknown`
  until a response model is written for each of them); two repositories (every feature would need two releases that fit, for one user group);
  CORS, for a GUI on another address (any page a user opens could then try the server; a web server in front needs none of it).
- **Trade-offs**: the types of the answers are still written by hand; the tests notice a changed one (D57). The dataset page waits
  for one small request more. Wording and layout per task stay in the GUI: a new kind of project still needs texts and an editor there.

## D53. PyTorch loads only where it is used

- **Background**: PyTorch and torchvision take 2 to 3 seconds to load, much longer on a network disk. `cvlib queue ls`, `annotate ls`,
  `weights list` and the start of the server loaded them although they compute nothing, because the `__init__` of a package imported
  its largest classes, and because PyTorch was asked for GPUs on machines without one.
- **Decision**: the public names of a package are imported on first use (`cvlib/core/lazy.py`). Modules that work on files and NumPy arrays
  import PyTorch inside the functions that make tensors. PyTorch is asked for GPUs only if `nvidia-smi` knows none *and* the system has
  a device of a GPU driver. `tests/test_quick.py` starts these commands and fails when one loads PyTorch.
- **Result** on a 4-core machine: `queue ls` 2.4 s to 0.5 s, `annotate ls` 2.8 s to 0.6 s, `import cvlib.server` 4.3 s to 0.7 s.
- **Alternatives**: empty `__init__` files (breaks `from cvlib.data import COCODetection`, which own code may use); a process that stays
  loaded for the commands (one more thing that can be old or hang).
- **Trade-offs**: an import error of a class shows when it is used, not with the package. The first request that needs a model still waits
  for PyTorch.

## D54. The annotation canvas stays SVG in React

- **Background**: a mouse move over an image with thousands of shapes drew the whole page again, and zooming changed every outline and name.
  With 5000 boxes one zoom step kept the browser busy for 251 ms. A canvas in WebGL, Flutter or Rust was considered.
- **Decision**: keep SVG and draw less (`web/src/components/Shapes.tsx`). The mouse position has a store of its own; every shape and list
  row is memoised; line widths do not depend on the zoom; names are a layer that leaves out what is off the canvas or, with more
  than 300 shapes, narrower than 24 px on the screen.
- **Result** (time of the browser's main thread per step, 4-core machine without GPU, 5000 boxes): mouse move 63 to 23 ms, zoom 251 to
  35 ms, dragging a box 92 to 27 ms, selecting 183 to 62 ms; a video with 1000 tracks: zoom 73 to 11 ms.
- **Alternatives**: Canvas or WebGL (own hit tests and text, nothing for screen readers and browser tests to find); Flutter or Rust with
  WebAssembly (the whole GUI again, while the time went into work that need not be done).
- **Trade-offs**: names of small shapes appear only after zooming in or selecting. Handlers given to the memoised parts must go through
  `useStable`, else they are drawn every time again. Far more than 5000 shapes would still need a canvas.

## D55. Documentation in two languages, one folder each

- **Background**: most documents existed only in English, three only in Traditional Chinese. Readers of either language missed
  a part.
- **Decision**: `docs/en/` and `docs/zh-TW/` hold the same files under the same names; pictures are shared in `docs/images/`.
  A change to a document is made in both. `tests/test_docs.py` compares files, headings, tables, commands and links, so a
  part that was added on one side only fails. The code points to the English files.
- **Alternatives**: both languages in one file (twice as long, hard to read); a suffix per file (`usage.zh-TW.md`: links and
  lists get mixed up); translation by a service when the site is built (needs a site, and nobody checks the terms).
- **Trade-off**: every change costs a second text. The test compares structure, not meaning: a sentence changed on one side only
  goes unnoticed.

## D56. The mask and keypoint editors draw only what changed

- **Background**: after the boxes (D54) the other two editors were measured. On a 4000×3000 photo every mouse move kept the browser busy
  for 54 ms and every brush stroke for 367 ms: one edit read and coloured all 12 million pixels several times, and the outline
  under the mouse shared a picture with the photo and the masks. With 300 persons, dragging a keypoint drew all of them again.
- **Decision**: an edit is compared with the mask that is on the screen, and only the rectangle in which they differ is coloured again
  (`Layer` in `web/src/components/MaskStage.tsx`); each mask is counted once; an empty layer is hidden. What follows the
  mouse, and the selected person, have a picture of their own above the rest (`will-change: transform`,
  `web/src/components/KeypointShapes.tsx`), so that the browser need not paint what lies below.
- **Result** (main thread per step, 4-core machine without GPU). Mask of 4000×3000: moving 54 to 4 ms, short stroke 367 to 124 ms, polygon
  with fill 599 to 296 ms, undo 313 to 31 ms. 300 persons with 17 points: dragging a point 137 to 18 ms, next point 139 to
  16 ms, next person 103 to 37 ms.
- **Alternatives**: tiles or a worker for the pixels (the masks would have to be split or copied between threads; worth it once much larger
  photos are common); WebGL (see D54).
- **Trade-offs**: masks must never be written into after they were shown; every edit makes a new one, as undo needs anyway. Zooming
  the keypoint canvas still draws every point again (300 persons: about 450 ms), because dots and lines keep their size on the screen.

## D57. The server's answers are held against the GUI's types

- **Background**: the requests of the GUI were checked against the routes (D52), the answers were not. The tracking page never showed the
  numbers of a chosen sequence, because it read a list as if it had names.
- **Decision**: the types in `web/src/lib/` stay the only description of an answer. `web/scripts/answers.mjs` turns the type of each call into
  a list of fields, and the tests of the server and of the browser compare every answer they get with it. No test asks for this itself.
- **Alternatives**: response models in FastAPI (a second description of 136 routes, and a slower server); a check inside the GUI (users
  would see faults that belong to the developer).
- **Trade-offs**: a route that no test asks is not checked, nor is a field that no test fills. A field the GUI does not know is no
  fault. After a change of a type `npm run answers` has to run.

## D58. One ONNX file per model, with the last steps in NumPy

- **Background**: the kits and Mask R-CNN could not leave cvlib: their inputs differ, and the second stage of Mask R-CNN works on as many boxes
  as a picture has.
- **Decision**: a kit names its outputs and its last tensor operations (`onnx_outputs`, `deploy`, `onnx_meta`), and the reference runtime does the
  rest. Mask R-CNN gives `max_det` rows, filled up with score 0, and reads every level of the pyramid for every box.
- **Alternatives**: everything inside the graph (grouping of segments and rotated NMS have no ONNX operation); Mask R-CNN in two files
  (the user would have to join them).
- **Trade-offs**: Mask R-CNN does about four times the work of PyTorch when it reads its boxes. Video object segmentation stays
  out: its memory grows with every frame.

## D59. On Windows a command ends its own process

- **Background**: one pipeline in twelve ended with an access violation (0xC0000005) on Windows, after all its work and after Python's own
  clean-up, while the libraries were unloaded. The scheduler called the finished job failed.
- **Decision**: a command that returned ends its process (`TerminateProcess`) in the first registered, so last run, `atexit` function
  (`cvlib.cli.main.run`). A command that raised ends as usual.
- **Alternatives**: `os._exit` (Windows unloads the libraries then too); a mark in the job's folder that the work is done (a script that calls
  `cvlib` would still see an error); finding the library at fault (not ours, and the next one may do the same).
- **Trade-offs**: files must be closed by the code that writes them, not by the end of the process.

## D60. One editing session for all label editors

- **Background**: the editors for shapes, keypoints, masks and video masks each had their own saving, undo, warning before the tab closes and
  loading of somebody else's labels. The copies differed, and every bug that lost labels had to be found and fixed four times.
- **Decision**: `Editing` (`web/src/lib/editing.ts`) owns the labels from loading to the last save; an editor says how they are sent and
  draws them. It is a plain class, so its rules for saves that fail, overlap or come too late are tested without a page
  (`editing.test.ts`); `useEditing` connects it to React.
- **What became the same everywhere**: labels that could not be saved wait and are tried again also after another item was opened, and are
  shown when one comes back. Before, only the editor for video masks did this. What is left of another item does not keep one on the page.
- **Alternatives**: a hook alone (every rule would need a rendered page to be tested); one editor for all tasks (drawing differs too much).
- **Trade-offs**: an editor must not keep a copy of the labels in a state of its own. The labels are replaced, never changed in place (D56).

## D61. What a job kind means stands in one record

- **Background**: the queue runs eleven kinds of jobs. The scheduler branched on their names in 26 lines, and the list of kinds with a recipe
  stood in five files, so a new kind meant finding them all.
- **Decision**: `cvlib/job_kinds.py` holds one `Kind` each: the check before the job is queued, its command, its priority, whether it has a
  recipe with a model and whether it is a training. The scheduler asks the record and knows no kind by name. The module lies outside the
  package `scheduler` and imports nothing heavy, because every command line reads it (D53).
- **Alternatives**: a class per kind (two functions and three values need no hierarchy); registration by each feature (the command line would have
  to import all features to know the kinds).
- **Trade-offs**: "is a training" is one property for several rules (goes on from a checkpoint, may use several GPUs, keeps a copy of the
  user's modules). A second kind with only some of them would have to split it.
- **Weights**: the check also looks at `--weights`, so that a misspelt name is refused by every interface and not hours later by the job. A
  missing *file* is refused for a training and only a warning for the others: the training that writes it may be waiting in the queue.

## D62. One rule for models that label while people work

- **Background**: pre-labelling takes hours and the editors stay open. Five loops guarded the work of people in three ways: boxes, classes and
  masks looked only at the status of an item, key points and the kits also at its labels. A label somebody corrected meanwhile, without
  finishing the picture, could be drawn over.
- **Decision**: `Round` (`cvlib/annotate/rounds.py`) goes through a data set for every task and for error analysis. An item is saved only when its
  labels are the ones the model started from, by the version that also guards the editors (`versions.py`), and its status still belongs to the
  round. Otherwise it is counted as `changed` and a later round fills it in. The frames of a video of key points are guarded one by one.
- **Alternatives**: merging predictions into the new labels (what boxes did: a box the person just drew gets a second one on top); locking an
  item while the model runs (a crashed job would leave locks).
- **Trade-offs**: an item is checked right before it is saved, not in the same transaction: an edit in those milliseconds still loses. The
  propagation of video object masks keeps its own rule, because it decides per frame of one video.

## D63. One class says what a labelling task means

- **Background**: eleven tasks share one store. What a task allows, counts, freezes, imports and exports was decided in about sixty places in
  `store.py`, `formats.py`, `settle.py` and `versions.py`, each with its own list of task names. A new task had to find all of them.
- **Decision**: `LabelTask` (`cvlib/annotate/label_task.py`) answers these questions. It is the project of boxes and polygons; each other task
  derives from it in the file that describes its labels and overrides what differs. The store looks the class up in `LABEL_TASKS` and names no
  task, which a test checks. The store keeps what every task needs: items, annotations, masks, and its public methods.
- **Alternatives**: a table of functions per question (still one place per question, not per task); one store class per task (a database
  holds projects of every task, and the interfaces work with one store).
- **Trade-offs**: pre-labelling and the comparison of two people still choose by task. They depend on the kind of model or on how two answers
  are compared (classes, shapes, pixels), which several tasks share. `cvlib/projects.py` stays a table without imports for the command line; a
  test compares it with the classes.

## D64. An evaluation is a value, the command line prints it

- **Background**: `cvlib eval` evaluated, printed and wrote its record in one function per task. The analyses need the numbers of many
  evaluations: they built a command line, parsed it, caught what was printed, searched that for `error:` and read the files back.
- **Decision**: `cvlib.evaluation.evaluate(Options)` returns an `Evaluated` and raises `EvaluationError`. It prints nothing: two functions that
  the caller may give hear which weights were loaded and what the user should know, before the long part. One place builds the record of all
  tasks. `cmd_eval` prints the numbers first and then saves, so that a full disk does not cost the result.
- **Alternatives**: one class per task (the tasks share the frame, not the state); moving detection, classification, segmentation and key
  points to kits ([D28](#d28-new-tasks-are-kits-on-one-shared-trainer)).
- **Trade-offs**: the pictures of a segmentation and of the kits are written while the model runs, so the options have to name the folder
  before. The records of box models still name no task, as every existing record.

## D65. Two rules about the folder of a job, not an object for it

- **Background**: which weights of a training to use (`best.pt`, else `last.pt`) was written out in four places, and reading `result.json` of a
  job that may still run in five, with small differences in what counts as damaged.
- **Decision**: `cvlib/run_folder.py` holds these two rules: `checkpoint(folder)`, and `read(folder, name)`, for which a file that is missing or
  half written counts as not there.
- **Alternatives**: a class for the folder with a property for each file. It would rename paths without deciding anything: the readers of the
  log (all of it, its end, from a byte on) and of the reports need different things.
- **Trade-offs**: names such as `job.log` still appear where they are used. The score on the test part takes `best.pt` only and a pipeline
  the checkpoint its user chose, so neither asks `checkpoint`.

## D66. One rule says which model a job is about

- **Background**: "use the model of job 7" was worked out in five places. The terminal interface took the weights a training *started* from
  when it had made none, so `/eval 7` scored the pretrained model under the name of a training that had failed.
- **Decision**: `model_of_job` (`cvlib/job_model.py`) returns recipe, overrides, weights and name, or refuses with a reason. A training is about
  what it made, any other job with a model about the one it was given. The caller may ask for `best` or `last`, as the test part and
  pipelines do.
- **Alternatives**: a property of the job row (it would read files whenever a job is listed); a longer `run_folder` (that module knows folders,
  not jobs: [D65](#d65-two-rules-about-the-folder-of-a-job-not-an-object-for-it)).
- **Trade-offs**: a new job names the recipe file of the old one, because results are grouped by it; a recipe edited since then is read as it is
  now. Only the analyses read the copy in the folder of the training. `/train 7` may still start from the weights job 7 started from, and
  `/bench 7` needs none.

## D67. One loaded model reads a picture, for every task

- **Background**: the loaded model of the GUI was a record with one field per task, and every caller asked which one was set. A detector's way
  from picture to boxes was written three times. One of them kept the threshold of the recipe, so an FCOS model asked for boxes from 0.1 gave
  none below 0.2: pre-labelling of videos never saw the weak boxes that hold a track together.
- **Decision**: `LoadedModel` (`cvlib/engine/inference.py`) answers for one picture, draws live pictures and runs once for the heat maps; a class
  for each kind of model stands behind it. All detectors go through `Predictor`: the confidence a caller asks for replaces the recipe's
  threshold, and weights that leave a part of the model random are refused, as for the other tasks.
- **Alternatives**: only passing the threshold on in the third copy (the next difference would come); one class for evaluation and prediction
  (an evaluation needs batches and raw scores, [D64](#d64-an-evaluation-is-a-value-the-command-line-prints-it)).
- **Trade-offs**: pipelines, evaluations and the command line keep the typed predictors, because they need crops, boxes per picture or pixels.
  The threshold is set on the shared model right before it runs, so a model is asked under its lock. The time shown for a segmentation of objects
  includes tracing the outlines.

## D68. A finished pipeline run is read below the server

- **Background**: the run record of a pipeline and its files were read by nine closures of a router, and once more for the action datasets.
  Tracks could go into a dataset only over HTTP, so none of it could be tested without a server and a real run.
- **Decision**: `PipelineRun` (`cvlib/pipeline/results.py`) answers for a finished run and is the only way to its files; `add_tracks`
  (`cvlib/tracking/annotation.py`) puts the tracks of a video into a dataset. What a run does not have is a `KeyError` and what it cannot answer
  a `ValueError`; the router makes a 404 and a 422 of them.
- **Alternatives**: one function per route below the server (the same record would still be known in nine places); reading everything at once (the
  track files are large).
- **Trade-offs**: tracks that arrive this way are predictions to review. They carry no name and no version, as those of a model, and replace only
  earlier pending results of a tracker.

## D69. `cvlib annotate` answers, the command line prints

- **Background**: `/data` of the terminal interface started a second process and found the number of a queued job in the first line it printed.
  Any line before it, for example a warning, would have hidden the job.
- **Decision**: `run` in `cvlib/cli/annotate.py` returns an `Answer` with the lines, the warnings and the queued job, as `study`, `analyze`, `scene`
  and `modules` return their lines. `/data` calls it, in the queue that is on the screen.
- **Alternatives**: a `--json` option for the second process (two forms of every answer to keep in step).
- **Trade-offs**: `/data train` loads PyTorch into the terminal interface, as `/train` does; the other actions do not
  ([D53](#d53-pytorch-loads-only-where-it-is-used)). An import or export that runs when the interface is closed is finished first. Before, it was
  stopped half way.

## D70. The server knows which jobs belong to a dataset

- **Background**: the dataset page took the newest 100 jobs of the whole queue and looked for the path of a snapshot in the text of their
  arguments. With more than 100 newer jobs, a dataset showed none of its own.
- **Decision**: `dataset_jobs` (`cvlib/annotate/queue.py`), beside the functions that queue these jobs, goes through the whole queue until it has
  enough; the page asks `GET /api/annotate/datasets/{id}/jobs`. A training belongs to a dataset when one of its files lies in the folder
  of a snapshot of it.
- **Alternatives**: a column with the dataset in every job (the arguments already say it, and jobs from before would still need this rule).
- **Trade-offs**: a dataset with few jobs makes the server read every job of the queue (0.3 s for 5000 on 4 cores). A training on a snapshot of several datasets
  belongs to the one the snapshot was made in.

## D71. One rule says which first steps are done

- **Background**: the GUI and `/guide` of the terminal each worked out the four steps. The GUI remembered an opened comparison in the browser, the
  terminal waited for a second finished training, so the same work had a tick in one and none in the other.
- **Decision**: `cvlib/first_steps.py` answers for every interface. A comparison (GUI, terminal, `cvlib compare`, exported files) sets `compared` on
  the finished trainings it shows.
- **Alternatives**: two finished trainings as the rule (a comparison with a published model would not count); a file beside the database (it would
  not follow the jobs, nor work with a database server).
- **Trade-offs**: reading a comparison writes to the database, once per training. Comparisons from before this change are not known: the step
  gets its tick when one is opened again.
