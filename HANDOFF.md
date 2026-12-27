# HANDOFF

## Task goal
cvlib: reproduce computer-vision papers in pure PyTorch, compare them with the published numbers, and run the whole loop (graph editor → queue → benchmark → annotation → pre-label → error analysis → retrain) from one web GUI. Design and rules: `docs/en/PLAN.md`; commands: `docs/en/USAGE.md`.

## Now: milestones of the delivery plan
Working through [docs/en/design/delivery-plan.md](docs/en/design/delivery-plan.md) in the order M1 → M2 → M3 → M4 → M5 → M6 → M8 → M10 → M11 → M12 → M9 → M13 (M7 waits for a GPU).
After each milestone: a round of debugging, repeated until it finds nothing new.

- **M1 done** (terminal interface, background service, key of the server, GPUs of other people): decisions D30–D32,
  [terminal-interface.md](docs/en/features/terminal-interface.md). Left for a real machine: G11 and G11b in the GPU list.
- **M2 done** (own modules): decision D33, [own-modules.md](docs/en/features/own-modules.md).
- **M3 done** (desktop app): decision D34, [desktop-app.md](docs/en/features/desktop-app.md). Left for the user's own computer:
  look and feel, macOS, the Windows notification.
- **M4 done** (dataset making: rotated boxes, texts, anomalies, panoptic segments, video object masks, smart tool): decision
  D35, [annotation.md](docs/en/features/annotation.md). Each type was run through the GUI from files to predictions with the
  smoke recipes, and the smart tool and propagation with the published SAM and STCN weights on a CPU.
- **M5 done** (external models: prediction files, ONNX files): decision D36,
  [external-models.md](docs/en/features/external-models.md). Checked with small synthetic models: the same model scored by
  `cvlib eval`, from its predictions and from its ONNX file gives the same numbers for all five tasks. Found on the way: a
  detection recipe without `num_classes` was exported with a random head of 80 classes.
- **M6 done** (comparison report: groups of the same data, what differs, Markdown and CSV): decision D37,
  [comparison-report.md](docs/en/features/comparison-report.md).
- **First walk with real photos done** (2026-12-25; 90 COCO photos of animals, only in a temporary folder; CPU, 1 epoch, so no
  statement on accuracy): project, import, pre-labelling with YOLOX-S, review, training, comparison, trying the model. Fixed on
  the way: finishing over open predictions lost them silently; weights of another model were accepted; official weights now
  follow the recipe; a paper's model can be trained on the same data from the comparison; own models on the inference page; a
  failed job says why.
- **Second walk done** (2026-12-25; terminal interface with the same photos in a real terminal, videos with two public MEVA
  clips; CPU, 1 epoch): Fixed: typing over a page of the terminal lost the command; new jobs are selected; lack of memory is
  named; start weights are shown; video tracks are linked by ByteTrack (D45); a single video validates on its training
  data, now with a warning; batch size in the training dialog; `Space` plays; link buttons had invisible text; templates come with a detector.
- **Third walk done** (2026-12-25; classification and semantic segmentation in the GUI with the 90 photos; CPU, 1–2 epochs): Fixed: uploaded
  images got a random prefix, so no label file matched them (all tasks); one folder per class in and out; COCO outlines as class
  masks; the pre-labelling and training dialogs start with a model that fits; a missing `background` is pointed out; the class is
  shown right under the image; a failed download says which file goes where; the comparison marks scores on training data; the
  tests wrote masks into the developer's `~/.cvlib`. `resnet18_cls` and `resnet18_seg` were trained from
  `resnet18_a1_in1k_backbone`, as their own start weights lie on download.pytorch.org, which this session cannot reach.
  One browser run did not show recognised actions within 15 s; the panel now also follows the server's job messages, the flow passed 4 times
  since (once with a loaded CPU), the cause is not proven.
- **Fourth walk done** (2026-12-26; keypoints, instance and panoptic segmentation, rotated boxes, texts, anomalies, video objects in the GUI:
  import, editor, 1 epoch on the CPU, report, plus pre-labelling except for keypoints; depth, flow and multi-label only run) with COCO val2017, STOP signs of
  it and a fixed-camera clip. Fixed: pictures inside an archive were ignored (MVTec AD imported nothing); class names in `data.yaml` were ignored, so
  classes could be swapped; outlines were dropped by default and objects in several parts always; published depth, text, flow, video and
  video-object models ran with random numbers on the inference page; a keypoint project started with a detector; misspelt weights are refused at once;
  reports come before the curves. `rotated_fcos_r50_dota` was cancelled (too slow on the CPU), the small recipe was used.
- **Fifth walk done** (2026-12-26; pre-labelling of keypoints, retrieval, video classification, action recognition, two-person interaction, 3-D
  scenes) with COCO, Intel sample videos and COLMAP's South Building, 1 to 3 epochs on the CPU. Fixed: retrieval and ImageNet recipes could
  not train on an own dataset; keypoint pre-labelling skipped every image with a box, which it needs; its result and that of
  semantic segmentation read "nothing found"; skeleton templates had no keypoint model; a recipe made for a 3-D experiment named no scene;
  its trial rendered whole photos (over 90 s, now 6 s); 3-D pose could not read a picture; short action segments are warned of; the
  profile split reading and preparing wrongly when other threads ran (Python 3.12). Checks: every test passed (pytest in two parts: the
  whole suite but one timing test, then `tests/test_profile.py` after its fix), 307 vitest, 19 Playwright. 3-D pose
  was trained on made-up figures only (Human3.6M needs a licence). Training a video classifier on folders
  of videos was not possible in the GUI: done since, see the next entry.
- **Video classification in the GUI done** (2026-12-26): project task `video` (D46), recipe `r2plus1d_r18_video`,
  [video-classification.md](docs/en/features/video-classification.md#your-own-videos). Walked with 12 clips cut from two sample videos (standing,
  walking; 2 epochs on the CPU, so no statement on accuracy): folder with classes, training, suggestions for two more clips,
  correcting one. Checks: the full pytest run had one failure (the wording of a message), fixed and its files repeated;
  308 vitest, 19 Playwright.
- **Four additions to labelling done** (2026-12-26, all that needs no GPU): held-out test part, fixed parts and groups (D47); *Least sure* order;
  segments on the timeline of long videos (D48); names, assignment and agreement of two people (D49). Each was walked through in the GUI. Checks:
  1388 pytest passed and 2 were skipped (after a last small change to the server's answers the 113 labelling tests were run again), 321 vitest,
  19 Playwright, CI green on 6c97fad. Next: real people trying it; merging into `main` waits for the user.
- **Working together done** (2026-12-26): saves over changed labels are noticed (D51); another `--db` has its own files; two people's
  labels are settled side by side into one version (D50); one training on several datasets of a project; assignment, agreement and
  settling for action projects; browser tests in `web/e2e/together.spec.ts`; COMPARISON.md now names Geti and Ultralytics
  Platform. See [several people](docs/en/features/annotation.md#several-people). Checked with random edits against a plain re-count, in the GUI for every task, and with a database made by the version before. Not
  tried with two real people yet.
- **M8 done** (installer, updates, first steps): decision D38, [install.md](docs/en/guides/install.md). `release.yml` installs the
  built files on a clean Ubuntu image and on Windows (into a folder with Chinese characters), trains the practice dataset and
  removes everything again. Left for the user:
  - how to make a release: [install.md](docs/en/guides/install.md#making-a-release); v0.1.0 is prepared but not
    published (the user postponed it on 2026-12-25). `__version__` is 0.1.0 and the trial run passed. The cloud session may not push
    tags, so the user pushes `v0.1.0` from their own computer. Then remove the notes "from the first release on" in both
    READMEs and in install.md;
  - `--torch auto` on a computer with an NVIDIA card, macOS, `cvlib-setup.exe` on a real desktop;
  - 3–5 people trying the first steps; whether to buy a signature for the Windows installer.
- **M10 done** (own losses, metrics and training loops, trying one batch): decision D40,
  [own-training.md](docs/en/features/own-training.md). Every task recipe was trained and evaluated with an own loss and metric; an own
  experiment that was paused and resumed ends with the same weights as one that ran through. The NeRF
  example came with M9.
- **M11 done** (seeds, ablations, early stopping, significance, tables): decision D41,
  [experiment-design.md](docs/en/features/experiment-design.md). Real studies on a CPU: classification, detection, video object
  segmentation and an own experiment (there early stopping ended 2 of 9 trainings). Every node that is offered for removal was removed from
  every smoke recipe and trained one batch.
- **M12 done** (sample by sample, robustness, feature maps, heat maps, figures): decision D42,
  [model-analysis.md](docs/en/features/model-analysis.md). Every tool was run over all 24 smoke models and an own experiment; each works or says why not.
- **M9 done** (3-D scenes: import, COLMAP jobs, check, snapshots, viewer, metrics of new views and surfaces, `SceneExperiment` with the
  NeRF example of M10): decision D43, [scenes.md](docs/en/features/scenes.md). Tried with the real COLMAP 3.9.1 through the GUI, and with
  2000 rounds of damaged files and requests. Left for a real machine: speed of large files in the desktop window, LPIPS with the
  published weights (their host is blocked here; the code was compared with the `lpips` package on made-up weights).
- **M13 done** (ViT with DINO weights, LoRA, distillation, input preview, data exploration, profile): decision D44,
  [fine-tuning.md](docs/en/features/fine-tuning.md), [data-exploration.md](docs/en/features/data-exploration.md). All 7 published weights
  load and give the numbers of the official code (difference 0 for DINOv2, at most 1e-4 for DINO). Explore and profile ran on all smoke
  recipes and own experiments; planted copies are found, no false ones. Left for a GPU: G28 in the GPU list, and any accuracy.
- All milestones that need no GPU are done. M7 waits for the user's GPU. M1 to M6 and M8 to M13 were merged into `main` on
  2026-12-24. The user has not decided on the 3-D subject (object,
  scene or body). Next: the release, try-outs by the user and 3–5 others, then M7.

- **Server and GUI separated** (2026-12-27, merged into `main`): decision D52. Core packages no longer import `server` or `cli`
  (`inference` → `engine`, `cvlib eval` → `evaluation.py`, practice scene → `scene`), rules per task in `cvlib/projects.py`, queueing
  checks in `annotate/queue.py`, one HTTP layer in the GUI, `web/src/contract.json` checked from both sides, `cvlib serve --no-gui`,
  development server with the key. Found on the way: `cvlib annotate train` did not check weights and outlines as the GUI does;
  `POST …/pending` with `item_ids` answered for the whole dataset in box and class projects. Not covered: the fields of answers.
  Checked: `pytest` 1414 passed, 2 skipped; Vitest 339 passed; Playwright 27 passed; the development server and `--no-gui` with a
  key by hand.

- **Faster start, transfer, data and CI** (2026-12-27, merged into `main`): decision D53. Commands that only look and the start of the server load
  no PyTorch; GUI pages load one by one (first page 1840 KB to 639 KB, 216 KB as gzip); text answers are compressed; dataset statistics
  and checks read rows without ORM objects (20,000 images, 100,000 boxes: 3.0 s to 1.4 s); mosaic + mixup 22 ms to 16 ms per image with the
  same bytes. CI: 3 + 3 + 6 test shards with new times, the keypoint test
  model trained once per shard, browser flows on two machines (only `flows.spec.ts` needs trained models): 412 s before, 257 s at 7ad53f5.
  Fixed: an edit made while "Load theirs" was still loading was lost without a word (all annotation editors). Checked: `pytest` 1422 passed, 2 skipped; Vitest
  339 passed; Playwright 27 passed. Disk: a full test run needs several GB free.

- **Annotation canvas with thousands of shapes** (2026-12-27): decision D54, `web/src/components/Shapes.tsx`. 5000 boxes: zoom
  251 to 35 ms, mouse move 63 to 23 ms. Measured without a GPU in headless Chromium, images and box videos only; the skeleton and mask
  editors were not measured. Checked: Vitest 342 passed; Playwright 27 passed.

- **Bug hunt and documentation in two languages** (2026-12-27): random requests to the API (2030, no 5xx), 618 command lines, a crawl of 59
  GUI pages; fixed: files and recipes of another kind now give a message instead of a traceback (9d400f4), statements in the
  documents that no longer held. `docs/en/` and `docs/zh-TW/` hold the same documents (D55), compared by `tests/test_docs.py`; pictures
  stay in `docs/images/`. Messages of the backend stay English by the user's choice.
  Merged into `main`. Checked: `pytest` 1508 passed, 2 skipped and one failure (a test that read the old path of a document), fixed and
  repeated; Vitest 342 passed; Playwright 27 passed; CI green at 0d60add.
- **What could be done without a GPU** (2026-12-27, merged into `main`): mask and keypoint editors draw only what changed (D56); the start page of the
  desktop app has a language button; a workflow checks the documents when only they change; the server's answers are held against
  the GUI's types in all tests (D57, `tests/answers.py`, `npm run answers`), which showed that the tracking page never listed the metrics
  of the chosen sequence; every kit but `vos`, and Mask R-CNN, export to ONNX and run with NumPy alone (D58, `tests/test_kit_tasks.py`,
  `tests/test_export.py`: small models with random or barely trained weights, no statement on accuracy; the published Mask R-CNN gave the same three
  objects as PyTorch on one photo). Bug hunt after it: published MiDaS, EasyOCR and RAFT weights give the same results from a file with a free
  size; a dynamic batch of Mask R-CNN is refused with a reason; a panoptic file without class names runs. A file with a fixed size
  changes the depth of a photo (correlation 0.96 to 1.00); other ways to pad were no better.

## Where things are
Module map, architecture and one document per feature: [docs/en/DEVELOPMENT.md](docs/en/DEVELOPMENT.md).

P1 (hyouka0904/cvlib#1) and instance segmentation (hyouka0904/cvlib#2) are merged into `main`.

## Multi-object tracking + pipelines (merged in hyouka0904/cvlib#4)
Plan (phases): 1 tracker core + synthetic data · 2 tracking inference, CLI, evaluation · 3 pipeline runtime + YAML ·
4 pipeline editor · 5 video annotation track tools · 6 benchmark, error analysis, scheduling · 7 tests, browser walkthrough, docs.

- Phase 1 done: `cvlib/tracking/` (base, kalman, matching, sort, bytetrack, synthetic, mot, metrics),
  `scripts/check_trackeval.py`, fixture `tests/data/trackeval/`. Metrics equal TrackEval (commit 12c8791) on
  9 sequences + combined, 25 metrics. TrackEval needs numpy < 1.24: run it from a separate Python 3.10 venv.
- Phase 2 done: `cvlib/tracking/errors.py` (ID switch, lost, fragmentation, FP, FN, localisation),
  `cvlib/engine/predictor.py`, CLI `cvlib track run|eval|compare`, MOT import in annotation formats.
- Phase 3 done: `cvlib/pipeline/` (runtime, nodes, cache, templates, runner), CLI `cvlib pipeline`,
  scheduler kinds `pipeline` and `track_eval`, server `cvlib/server/pipeline_api.py`.
- Phase 4 done: web `PipelineEditor.tsx` (React Flow, typed ports, live + deep validation, YAML, run dialog),
  `Pipelines.tsx`, `Tracking.tsx` viewer (metrics, errors that jump to the frame, send to annotation).
  Shared form component `SchemaForm.tsx`; generic undo history in `lib/editor.ts`.
- Phase 5 done: track edits in `web/src/lib/video.ts` (id change, merge with same-frame conflict check,
  split, delete frame range, swap ids from a frame, accept/reject track, trails) and the track tools panel
  in `Annotate.tsx`. Browser-checked on job output: rename → merge refused (98 shared frames) → split → undo →
  accept → reload keeps the edits. Re-sending tracker output replaces only pending tracker keys.
- Phase 6 done: SORT vs ByteTrack with trained YOLOX-Tiny weights on synth-000..002 (CPU), recorded in
  `benchmarks/tracking_synthetic.md` (synthetic only, kept apart from official results); those outputs match
  TrackEval on 25 metrics (`scripts/check_trackeval.py --files`). Error analysis unit tests; queued pipeline
  job cancel / restart from frame 0 / failure through the real scheduler and worker.
- Phase 7: README (en, zh-TW), USAGE (tracking + pipelines section), PLAN updated; GUI walkthrough in en and
  zh-TW with no page errors (below). Merged into main after the user confirmed (hyouka0904/cvlib#4).
- Bug hunt (after phase 7), each fix with a test that failed before it:
  - pipeline: malformed version, position and overrides; a strided or trimmed run was evaluated against GT of
    frames it never read; videos sharing a stem wrote the same files; official weights without a hash shared a
    cache key; cached detections were read O(frames²) and a damaged entry raised; progress could pass 100 %;
    a start past the video's end ran 0 frames silently; output names checked with Windows path rules too.
  - server: duplicate / run of a hand-broken pipeline, Windows reserved names, moved GT and negative frame
    numbers no longer give 500 / a wrong frame; queued snapshots could be written outside `pipelines/.runs`.
  - tracking: an id repeated on a frame made conflicting keyframes; nan / inf MOT rows are refused.
  - CLI / scheduler: `track compare` with two checkpoints of one recipe, `--no-cache` ignored, `track eval`
    with a missing predictions path; track-eval predictions queued with a relative path.
  - web: swapping ids with an ended track left a duplicate box (property test now covers split / delete /
    swap / merge); `parseSpec` accepted malformed nodes; a broken saved pipeline left the editor loading
    forever; two raw locale keys (a test now checks every key the code names).
  - Known and left as is: ByteTrack keeps the height velocity of lost tracks (the reference zeroes it; the
    benchmark numbers depend on it); the detection cache key has no device.

## Image classification (merged into `main`)
Single-label, multi-class classification of still images, wired into annotation, training, the GUI and pipelines.
Design: [docs/en/features/classification.md](docs/en/features/classification.md); decisions D12 (class map) and D13
(`best.pt` = top-1, still images and single labels first).

- Core: `classify` task, `GlobalPool` / `ClassifierHead`, `ClassificationCriterion` / `ClassificationPostprocess`,
  `ClassificationDataset` (COCO-style tags or class folders), `ClassificationTrainer` (`classification.json`),
  `ClassifierPredictor`; ResNet-18 baseline graph and recipes, torchvision converter (outputs equal torchvision).
- Class map `[{id, name}]` in checkpoint, `recipe.yaml`, `run_info.json` and the report; `check_class_map`
  fails with the first differing index (resume, eval exit 2, pipeline nodes, pre-label mapping).
- Annotation: projects with task `classify` (classes = image tags); readiness counts (labeled / unlabeled /
  pending / multiple / not done / videos); per-class snapshot split; `prelabel_classify` (pending tags, keeps
  accepted classes, replaces earlier predictions; `analyze` refused). Item listings carry each image's tags.
- Pipelines: `crop`, `classification_model` (image or crops), `image_output`; templates `classify-images`,
  `detect-classify`; `objects` JSON links each detection (original coordinates) to its class or skip reason.
- GUI: task choice and class chips (Data), readiness card and training dialog (Dataset), class panel with
  1–9 / A / X / Enter (Annotate), Top-1 / macro F1 / val loss / clickable confusion matrix / per-class table /
  misclassified samples with truth, prediction and confidence (Experiment), crop / classifier nodes and
  pickers (Pipeline editor), still-image result page with box ↔ class table (Tracking route), image class on
  the Inference page.
- Commits: `git log --oneline main..claude` (from 957a3a4, the optimizer refactor, to the docs commit).
- Bug hunt after the feature (each fix with a test that failed before it, unless noted):
  - training: `last.pt` was written before the epoch's evaluation, so a resumed run (detection too) could
    overwrite `best.pt` with a worse epoch; an empty validation set failed after a whole epoch; one class failed
    inside graph building; detection keys under `augment` gave a TypeError; hidden folders became classes.
  - inference: checkpoints that do not fit the recipe's graph were loaded partially (random head) in predict,
    pre-label, GUI inference and `cvlib eval`; a classify recipe without `input.resize` predicted with
    letterbox but trained / evaluated with center_crop; `check_recipe` now refuses keep_ratio for classifiers
    and center_crop for box models; `cvlib predict` overwrote overlays of same-named files in sub-folders.
  - pipelines: NaN / infinite boxes crashed the overlay and wrote invalid JSON; same-named images showed the
    first image twice on the result page (web); video runs without a tracker fell into the still-image view.
  - annotation: tags of a removed class counted as labelled in readiness but not in snapshots; COCO export of a
    classification project lost every class (now the classification layout, import maps classes by name);
    Enter finished images without exactly one class; pre-label jobs with a model of the wrong task, without
    weights or with unknown classes are refused when queued; job pickers list only jobs of the right task.
  - server: `GET /jobs/{id}` carries the recipe's `task`, so the experiment page stops polling reports a job
    never writes (404s for errors.json / classification.json).
  - Left as is (by design, same as detection): with nothing held out, the snapshot validates on the training
    images.

## Semantic segmentation + faster CI (merged into `main`)
Per-pixel classes for still images, wired into annotation, training, the GUI and pipelines. Design:
[docs/en/features/semantic-segmentation.md](docs/en/features/semantic-segmentation.md); decisions D14 (mask encoding,
0 = ignore) and D15 (mIoU rule, `best.pt` = mIoU).

- CI: pytest runs in duration-balanced shards (`CVLIB_SHARD=i/n`, `tests/durations.json`; at first two on Ubuntu, three on
  Windows); CI wall time 3.1 min before this round, 2.2 min at 6fd1af9 (Ubuntu shards 1.3–1.7 min, Windows 1.4–2.1 min); pushes run CI
  only on `main` / `claude` (feature branches run through their PR); a slow pipeline test uses 40 frames.
- Core: `semantic_seg` task, `SegHead` (FPN decoder), `SegmentationCriterion` (ignore 255, safe all-ignore batch),
  `SegmentationDataset` / joint resize (nearest masks, pad with ignore), `SegmentationTrainer` (mIoU, pixel acc,
  per-class IoU on the original size, `segmentation.json`, `seg_preds/`), `SegmentationPredictor`; `resnet18_seg`
  graph and recipes; `scripts/make_synthetic_seg.py`.
- Annotation: `semantic_seg` projects, label + pending masks per image, readiness (valid / all-ignore / partial /
  unlabelled / pending / invalid), snapshots with `include_partial`, `masks` import / export (VOC 255 → 0, classes
  matched by name), `prelabel_segment` (pending only on unlabelled pixels, low confidence stays unlabelled).
- Server / pipeline: mask routes, segmentation report and sample PNGs, `artifacts` on the job view, segmenter in
  `/predict`; nodes `segmentation_model` and `mask_output`, template `segment-images`.
- GUI: mask editor, readiness card, training dialog, experiment report with sample viewer, inference overlay,
  pipeline nodes and mask results; Model Editor offers the `semantic_seg` task.
- Fixes found on the way: pre-label jobs wrote masks to the default annotation folder instead of the server's;
  the Experiment page requested `errors.json` / reports a job never wrote (now follows `artifacts`); the Model
  Editor saved segmentation graphs as detection; editor shortcuts died after clicking a radio or slider; the
  CLI could not create `semantic_seg` projects or move masks.
- Bug hunt after the PR (each fix has a test that failed before it):
  - masks: palette (mode P, VOC), grey+alpha and 16-bit PNGs read as class ids (`decode_mask`); VOC void 255 is
    no longer counted invalid by the mask scan; `#rgb` / bad class colours no longer crash palettes;
  - import: every mask is checked before anything is written; class id 255 refused; a mask for a video item refused;
  - classes: a new class never reuses a deleted class's id while masks still hold it (its pixels would have
    become the new class); accept drops pending pixels of deleted classes (server and editor) instead of failing;
  - pre-label skips images whose file changed size (`size_changed`) instead of stopping; saving a mask for an
    unreadable (0×0) image is refused instead of a 500;
  - mask editor: an edit made during a save is no longer marked saved; saves are queued in order; browser
    back / forward saves the image it leaves; closing the tab with unsaved edits asks first;
  - CLI `predict`: images sharing a stem (`a.jpg`, `a.png`) no longer overwrite each other's mask (`a-2.png`).
- Commits: `git log --oneline b506f09..claude`.

## Keypoint estimation (merged into `main`)
Top-down 2D keypoints for still images, wired into annotation, training, the GUI and pipelines. Design:
[docs/en/features/keypoint-estimation.md](docs/en/features/keypoint-estimation.md); decisions D16 (top-down, continuous
pixel coordinates, skeleton order as label format) and D17 (PCK normaliser, OKS only with sigmas, `best.pt` = PCK).

- Core: `keypoint` task, `Skeleton` (names, edges, flip pairs, sigmas; templates `coco_person`, `kite5`) and
  `compare_skeletons`, crop affine + inverse, heatmap encode / decode, `KeypointHead`, `KeypointCriterion`,
  `KeypointTrainer` (PCK, per-keypoint error, OKS AP with sigmas, `keypoints.json`), `KeypointPredictor`,
  `resnet18_kpt` graph and recipes, `scripts/make_synthetic_kpt.py`; CLI eval `--det-boxes`, predict `--boxes` /
  `--det-recipe`.
- Annotation: `keypoint` projects with one skeleton; instances as `shape_type: keypoints` (box + `[x, y, v]`,
  `kp_state`, `kp_conf`); skeleton edits refuse reorder / removal once instances exist; COCO keypoints import /
  export with checks; readiness; snapshots (also give `num_classes`, so a detector trains on the same snapshot);
  `prelabel_keypoints` keeps confirmed / corrected / rejected points.
- Server / pipeline: `/jobs/{id}/keypoints`, sample images, skeleton templates, `/predict` with boxes; node
  `keypoint_model`, template `detect-keypoints`, JSON records with skeleton, edges, `det_box`, per-point scores.
- GUI: skeleton editor (templates, order, edges, flip pairs, sigmas), keypoint editor (boxes, points, drag,
  visibility, pending review, undo, autosave), readiness card, Edit skeleton dialog, training dialog (keypoint and
  detection recipes for keypoint projects), experiment report with GT / prediction / error viewer, inference
  overlay, pipeline keypoint table.
- Bug found by the GUI flow: detectors trained on a keypoint snapshot lacked `num_classes`, so the pipeline check
  failed with a head shape mismatch; fixed in `snapshot_overrides`.

## Bug hunt after keypoints (on `claude`, `git log --oneline 5f820e7..claude`)
- Keypoint data / eval: annotations of unknown images are skipped (`no_image`); detection matching takes only the
  keypoint category and skips crowd boxes; CLI `--boxes` drops degenerate, crowd and unknown-image boxes.
- Annotation: unlabelled points (v = 0) may carry `null` coordinates; YOLO segmentation lines import as polygons and
  malformed label lines / VOC objects without a box are refused with the line; keypoint exports are named
  `<category>_keypoints.json`; each mask save writes its own temporary file.
- Server: `/predict` validates keypoint boxes (422).
- Web: keypoint boxes stay valid when resized / moved; skeleton pairs with hyphenated names parse; the shape editor
  sends saves one at a time.
- Engine: training reports (`*.json`) are written atomically.
- Images are read / written through bytes (`cvlib/imageio.py`), so non-ASCII paths work on Windows; thumbnail and
  frame caches write their own temporary files.

## Skeleton action recognition (merged into `main`)
Label segments of pose tracks → snapshot split by video → temporal CNN → report → offline recognition on another pose
job. Design: [docs/en/features/action-recognition.md](docs/en/features/action-recognition.md); decisions D18 and D19.

- Done: task `action`, `cvlib/data/action.py`, `cvlib/engine/action.py`, `modules/temporal.py`, `pose_tcn` graph and
  recipes, `annotate/actions.py` + API, nodes `pose_input` / `action_model` / `action_output`, template
  `recognize-actions`, CLI, GUI (tracking page panels, action dataset page, report with links, pipeline pickers), docs.
- Key decisions: both ends of a segment are included; no overlap on a track; unit of the metrics is the window,
  `best.pt` = macro F1; a changed pose file blocks the labels until accepted.
- Debug round afterwards, fixed: single frames without a window when stride = window; a stride above the window was
  accepted; accepting a changed pose result kept the old video hash, frame rate and frame count; `recording N` group
  names collided between snapshots; a refused first segment could remove one saved at the same moment; the recognise
  dialog stayed on "queued" after its close button; the tracking page showed empty frames for a link into a video read
  with a stride; `cvlib eval` without `data.val` ended in a traceback (every task).
- Unfinished: nothing of the requested scope. Not tested: real footage, GPU training. Roadmap: RGB action models,
  interactions, live inference.

## Video pose tracking (merged into `main`)
Keypoints per track over a video. Design and conventions: [docs/en/features/video-pose-tracking.md](docs/en/features/video-pose-tracking.md).
The task spec asked for branch `feat/video-pose-tracking` and a PR; per CLAUDE.md the work is on `claude`, no PR.

- Done:
  - `crop` takes `tracks` (only tracks matched on the frame; box = matched detection, or `track_box: track`);
  - `KeypointResult` records per track, with `skip_reason` for lost / skipped tracks; the visualization draws
    skeletons in track colours; `json_output` writes `<file>.meta.json` through the new `Node.finish` hook;
  - template `track-keypoints`; checks for mismatched trackers / sources;
  - `cvlib/pipeline/pose.py` (series reader, NaN array, CSV, `evaluate_pose`);
  - server `/tracking/poses`, `/poses/series`, `/poses/export`;
  - result page: skeletons, picking a track on the canvas, a keypoint panel read from the JSONL, CSV / zip
    downloads, a skeleton toggle and a threshold; frame stepping keeps the selected track;
  - synthetic pose videos (`cvlib/tracking/synthetic_pose.py`, `scripts/make_synthetic_pose.py`) and the
    `yolox_tiny_pose_synthetic` recipe; `pipeline template --ground-truth`.
- Found while verifying: lost tracks repeated the predicted box as `det_box` (now `null`); the GUI cleared the
  selected track on every frame step.
- ID behaviour (documented in the feature doc):
  - kept after 3 hidden frames;
  - new ID after a gap longer than the buffer;
  - kept when leaving through the border;
  - an object entering through the top edge can switch ID once (Kalman aspect overshoot, exact boxes);
  - with the trained detector, a merged box at the crossing made an extra track, and a partial occlusion gave a
    new ID.
- Not done (roadmap): video keypoint editing, temporal smoothing, skeleton-assisted association, 3D pose,
  action recognition; real video data; GPU timings.

## Overall debugging, refactoring and optimisation round (merged into `main`)
Goal: go through the whole code base until no worthwhile bug, refactoring or optimisation is left. The Python
packages, scripts and web pages were read through. Commits: `git log --oneline 50f61e4..claude`.

- Trainers: one `BaseTrainer` (`cvlib/engine/base.py`) for every task. Fixed on the way: small datasets under DDP
  gave no batch; numpy's RNG position was lost on resume; a `best.pt` of an earlier run was reloaded in the no-aug
  phase; unknown `amp` modes passed on CPU; extremely long images crashed the resize.
- Config: `1e-4` is a number; `mask_dir` / `root` resolve against the recipe.
- Scheduler: sweeps are queued whole or not at all; a job's last metric lines, damaged lines and NaN values; a job
  that finishes while being stopped is done.
- Annotation: shared snapshot code (`annotate/snapshot.py`), masks go with their dataset, snapshots never write into
  an older folder, pre-labelling leaves items edited during the run alone.
- Inference: the detection cache key covers the recipe's `input` (old cache entries are computed anew once);
  `cvlib train --weights` exists (the GUI's initial weights made the job fail).
- Graphs: an even kernel at stride 1 is refused by validation instead of failing while running.
- Web: page commands ran with an old state; result files named with `#`, `?` or `%`; long videos in the track list;
  tracking progress; several dialogs that kept an old result.
- The dialog resets and the pipeline editor's validation race are tested in `web/src/pages/dialogs.test.tsx`; the
  DDP fixes by a real two-process training run on CPU (gloo) in `tests/test_dist.py`. Each test fails without its
  fix. NCCL on several GPUs is still not run here.
- Left as is on purpose: the order in which pending masks are resolved; label files of same-named images in YOLO /
  VOC exports (a limit of those formats).

## Developer documentation (branch `docs/development-docs`)
- Added `AGENTS.md` (documentation rules, responsibilities, definition of done) and `@AGENTS.md` in `CLAUDE.md`.
- Added `docs/en/DEVELOPMENT.md` (entry point), `docs/en/architecture.md`, `docs/en/design/decisions.md`,
  `docs/en/guides/{setup,testing}.md` and ten `docs/en/features/*.md`; README (en, zh-TW) link to them.
- Developer docs are in English like the code and USAGE.md; AGENTS.md rules are in Chinese (the standard template).
- Code examples in the feature docs were run on CPU (synthetic data, cached `yolox_s` weights); links and source
  paths are checked with a script. No code changed.

## Unfinished / unverified
- **Keypoint estimation:** verified on the synthetic kite set only (CPU). Not done: COCO keypoints (host blocked;
  the ImageNet-initialised `resnet18_kpt` recipe needs download.pytorch.org); bottom-up models, several skeletons per
  project; GPU timings.
- **Semantic segmentation:** verified on the synthetic shapes set only (CPU). Not done: VOC / Cityscapes or another
  public benchmark (the ImageNet-initialised `resnet18_seg` recipe needs download.pytorch.org, blocked here);
  semantic segmentation of videos, multi-label pixels; GPU timings.
- **Image classification:** verified on synthetic colour images only (CPU). Not done: ImageNet or another public
  benchmark (the `resnet18_imagenet_tv` download from download.pytorch.org is blocked, so the ImageNet-initialised
  recipe has not been trained here); GPU timings.
- **Tracking:** verified only on synthetic videos (CPU). Not done: MOT17 / MOT20 / DanceTrack (downloads
  blocked); GPU timings; appearance-based trackers (DeepSORT, BoT-SORT); mask IoU matching (seg tracks match
  on boxes); resuming a pipeline half way (it restarts from frame 0 and says so); per-frame track edits in the
  tracking viewer itself (edits happen in the annotation editor).
- **No COCO accuracy verified yet.** Official checkpoints load tensor for tensor (YOLOX, RT-DETR, D-FINE) and give the right detections on `dog.jpg`, but COCO val2017 is blocked here. GPU speed numbers and TensorRT are not done (no GPU).
- FCOS (`download.pytorch.org`) and RTMDet (`download.openmmlab.com`) weights could not be fetched: sources are checked only by the hash prefix in their file names; FCOS matches torchvision numerically with random weights; the RTMDet converter is tested on keys written from MMDetection's layout. The CSPNeXt ImageNet backbones have no hash; tiny / s recipes load them from `$CVLIB_HOME/weights/`. RTMDet-X-P6 is not implemented.
- Not registered: Objects365 checkpoints (RT-DETR, D-FINE); D-FINE `layer_scale` > 1 (no COCO model uses it).
- Scheduler not yet run on a real GPU or a real Windows machine (CI covers Windows with CPU / fake jobs).
- Annotation editor not tried with hundreds of boxes per image; SAM 2 is not built in. Browser playback of annotated videos depends on OpenCV having avc1 (else mp4v, which browsers will not play; the page offers a download).
- No dependency-licence check in CI yet.
- **Instance segmentation (merged in hyouka0904/cvlib#2):** verified only on the synthetic set (CPU). Not done:
  - COCO training / Mask AP of `yolox_s_seg_coco` (no paper number to compare; cvlib baseline);
  - GPU speed and AMP;
  - mosaic / mixup / multi-scale for masks (refused);
  - masks on videos (videos are pre-labelled with boxes);
  - polygons with holes or several parts: pre-labelling keeps the largest part and fills holes.

## Action recognition on real footage, round 1 (merged into `main`)
Goal: a repeatable run from real video to recognised actions, tested on a separate recording.

- Done: official human keypoint weights (SimpleBaseline from GluonCV); six public videos labelled in the GUI (33
  `walking`, 13 `standing` segments); `pose_tcn_action` trained from the dataset page; two test videos recognised in the
  GUI and compared with CSV / JSONL; end-to-end score; guide `docs/en/guides/real-action-check.md`.
- Test (MEVA, two cameras): macro F1 0.820, 1684 / 291 / 68 / 80 of 2123 person-frames correct / wrong / unknown / no
  track, 25 of 28 segments. Failures and timing: `benchmarks/real_action/RESULTS.md`.
- Problems fixed on the way: the pipeline check refused official keypoint weights; a plain COCO keypoint file was refused
  for a COCO model (no `flip_pairs`); with a frame step, a recognised segment could lie between two read frames, where the
  page could not show it.
- Not done: GPU training and inference (no GPU); more footage with `standing` seen from the front; that people in different
  Intel locations are different persons is only judged by eye. The two test videos have been looked at: a next round
  needs a new test recording.

Bug hunt after round 1 (merged into `main`):
- CI of `de6ed89` failed once on Windows in `test_simultaneous_saves_of_one_mask_do_not_collide`: opening a file at the moment
  it is replaced is refused there, and the mask reader took that for a damaged file. `cvlib/core/files.py` now retries
  reads, replaces and deletes. The same cause could end a training (saving `best.pt` while the GUI reads it) and a video
  pipeline (preview image).
- A mask save reads and writes both layers and the counters; saves of one server now take turns (lock). Pre-labelling no
  longer sets an item back to the status it had when the run started.
- `cvlib bench` measured keypoint models at 640x640 and failed on action models; `cvlib export` of a keypoint or action
  model ended in a traceback.
- `evaluate_action_runs` refuses a video that the recognition run left out; `real_action.py track` keeps the job IDs
  queued before a failure; `result.json` and `errors.json` are replaced in one step.
- Random checks: 11,025 generated tracks through windows and segments, 20,000 damaged `.params` files: no violation. Full suite: 599 passed.
- API, all 88 operations with random and hostile input on projects of every type (about 18,700 requests in the last round):
  numbers beyond 64 bits, a NUL in the address and the mask PNG of an unreadable image gave a 500; now 422, none left.
- Pages, 40 addresses in English, Traditional Chinese and at phone width (Playwright): the mask editor went blank on an
  unreadable image; any error while drawing now shows a message in the page's place (`ErrorBoundary`). Three pages were wider
  than a phone. Web tests: 188 passed.

## Direction (set by the user)
cvlib is a GUI tool that implements published models. Paper numbers are reproduced once a GPU machine is available, as a
reference for users' own models. No own models, no tuning for better scores; without a GPU a feature only has to run.
The purpose, restated by the user: in one visual interface, make a dataset (import and label your own images and videos), choose a
model (built-in components and models, or your own code), queue the training on the scheduler and judge it on a benchmark. Annotation and the scheduler are core parts.
Order of work: [docs/en/PLAN.md](docs/en/PLAN.md), "開發計畫". Everything that needs a GPU:
[docs/en/guides/gpu-verification.md](docs/en/guides/gpu-verification.md).

- The real-footage check of action recognition is closed. An independent recount of the saved files gave the same numbers
  (239 exported segments, 28 truth segments, 2123 person-frames, coverage 0.930, macro F1 0.820). Weak on `standing`
  seen from the front and on people walking straight away: a known limit, see `benchmarks/real_action/RESULTS.md`.
- The overview's project card and the model page's subtitle no longer say "comes later".

- Benchmark trial run (24 COCO images, CPU): every model whose weights can be downloaded here evaluates, every family trains
  one epoch; table in the GPU guide. It showed that a record of a subset looked like full val2017 and could count as
  "verified" on the leaderboard: records now carry the image count.

The steps below are those of the previous plan; the current plan starts at "Next steps".

### Step 1 of the development plan: benchmark tools (done on `claude`)
- Leaderboard for detection, instance segmentation, classification, semantic segmentation and keypoints, fed by saved
  records and by finished GUI jobs; batch queue (trial run / full evaluation / speed) on the Compare page; `cvlib eval --limit N`.
- Paper models added with official weights, all load completely: ResNet-18/34/50/101 (A1), Mask R-CNN R50-FPN, DeepLabV3-R50
  (ADE20K), DeepLabV3-R101 and FCN-R101 (VOC). Trial runs on a few images only; numbers wait for a GPU (G1, G8, G13, G14).
- Bug fixed: `postprocess.shift` was not applied by keypoint evaluation and prediction, so every point of the official human
  models was 2.75 px off since they were added (a test covers it now). Skeletons saved earlier keep the offset.
- Published numbers were checked by web search (GluonCV zoo page, timm model cards); the pages themselves are blocked here.

### Step 2: completing existing functions (done on `claude`)
- Done: ONNX export of every task (D22–D24); mask editor brush and Segment Anything selection (D25; the network
  was compared with Meta's code on random weights; the official ViT-B file loads completely and answers clicks and boxes on a
  drawn image, directly and through the API; accuracy not measured, ViT-L/H files not tried); keypoints in videos per frame and Track ID (D26), tried in a browser on a real pose-tracking result (732 frames).
- The GUI tour starts by itself on the overview page only; before, it took a first-time visitor away from a direct link.
- Done: skeleton-assisted association (`bytetrack_pose`) and keypoint smoothing (D27), template `track-keypoints-pose`; tested
  on synthetic data only.

### Step 3: automated acceptance (done on `claude`)
- Browser flows (`web/e2e`, `npm run e2e`) run in CI against a real server with small models; logs and screenshots are kept
  when they fail. A CPU pipeline job, its cancellation included, runs through the real scheduler on Windows.

### Step 4: new tasks (done on `claude`)
- Shared base for new tasks (D28): [docs/en/features/task-kits.md](docs/en/features/task-kits.md). One published model each:
  multi-label (ResNet-101 + ASL), retrieval (Proxy-Anchor), anomaly (PatchCore), depth (MiDaS v2.1 small), flow (RAFT), video
  (R(2+1)D), interaction (ST-GCN), rotated boxes (Rotated FCOS), panoptic (Panoptic-DeepLab), multi-task, OCR (CRAFT + CRNN),
  video objects (STCN), 3-D pose (lifting network). Live streams (D29): `cvlib stream`, GUI page *Live*.
- Only checked: every task trains, evaluates, predicts and benches on tiny synthetic data, and official weights load
  completely (CRAFT, CRNN, STCN, RAFT, MiDaS, R(2+1)D, backbones). CRAFT and CRNN give the outputs of the EasyOCR code.
- Not checked: any published number; Human3.6M, NTU, MVTec, DOTA, NYU, CUB, MJSynth and DAVIS files themselves (the readers
  follow the documented layouts); a physical camera or an RTSP server (an HTTP stream and a simulated camera were used).
- There are no published 3-D pose weights cvlib can load: that model must be trained before it can predict.
- Commands and data for the GPU runs: G12 and G15–G27 in the GPU guide.

### Bug hunt after step 4 (done on `claude`)
Rounds over every task: CLI with wrong, damaged and odd input, two-process training, all pages in English and Chinese,
predictions over videos and live pictures, random API requests. Fixed:
- PatchCore runs could not be resumed (the memory bank has another length).
- `cvlib bench` failed with a rectangular size; ONNX export of a kit named `NoneType` instead of the task.
- Random requests ended in a server error for NaN, half a character and too long paths.
- An unknown optimizer or schedule was only noticed when the job started.
- CPU jobs side by side each used every core: three RAFT predictions took 3 minutes, now 10 s.
- A damaged checkpoint, JSON or npz file ended in a traceback, or was reported as "the classes are unknown"; torch's
  message advised to switch the safe loading off. Every command now shows wrong input as one line; an error that cvlib
  did not raise on purpose keeps its traceback (`_is_wrong_input` in `cvlib/cli/main.py`).
- pytest kept the files of three runs (23 GB); it now keeps those of failed tests only.

The last round found nothing new.

## Key decisions
Technical decisions with reasons and trade-offs: [docs/en/design/decisions.md](docs/en/design/decisions.md);
product decisions: [docs/en/PLAN.md](docs/en/PLAN.md).

## Verification results
| Check | Result |
|---|---|
| Official checkpoints load | YOLOX nano–x 642 / 462 / 462 / 606 / 750 / 894 tensors; RT-DETR R18 / R34 / R50 / R50-M / R101 464 / 574 / 736 / 714 / 991; D-FINE N–X 670 / 790 / 1049 / 1169 / 1437; none missing or unexpected |
| `dog.jpg` detections | YOLOX-S matches the official demo (bicycle 0.95, dog 0.91, truck 0.61); every RT-DETR and D-FINE size finds dog, bicycle, truck |
| Parameters vs papers | RT-DETR 20.2 / 31.4 / 42.9 / 36.6 / 76.6M (paper 20 / 31 / 42 / 36 / 76); D-FINE 3.78 / 10.32 / 19.59 / 31.24 / 62.62M; RTMDet tiny–x 4.90 / 8.89 / 24.71 / 52.32 / 94.86M (zoo 4.8 / 8.89 / 24.71 / 52.3 / 94.86); FCOS 32,244,245 |
| GFLOPs vs official | within 3 % (e.g. YOLOX-S 26.69 vs 26.8, RT-DETR-R18 61.5 vs 60, D-FINE-L 93.6 vs 91); all in `benchmarks/TABLE.md` |
| FCOS vs torchvision (random weights) | anchors identical, head outputs within 5e-7, losses and detections match |
| ONNX vs PyTorch | YOLOX-S 0.0055 px; RT-DETR-R18 0.001 px; D-FINE-S 0.0014 px over 261 detections (use `--check-image`, noise gives tied scores) |
| RT-DETR fine-tune on the synthetic set | AP 0.32 / 0.95 / 0.99 at epoch 10 / 20 / 40 (overfit check) |
| YOLOX-Seg-tiny on the synthetic set (CPU, 64 train / 16 val, 256 px) | epoch 15 / 30 / 60: mask AP 0.021 / 0.489 / 0.675, box AP 0.015 / 0.448 / 0.642 (mask AP50 0.856) |
| Seg masks mapped to the original image | val images stretched to 400×240: median best mask IoU vs the scaled ground truth 0.735 (81 % ≥ 0.5) |
| SORT vs ByteTrack, trained YOLOX-Tiny, 3 synthetic videos (CPU) | HOTA 68.6 / 79.4, MOTA 86.8 / 89.9, IDF1 68.7 / 89.4, IDSW 40 / 20; equal to TrackEval on 25 metrics; detector 28–42 ms/frame, tracker 0.5–1.2 ms/frame |
| Tracking GUI walkthrough (Playwright, en and zh-TW) | upload synth-001 → template → detector recipe + weights → ByteTrack → Check → save → queue → tracked video (HOTA 78.5) → error list → ID switch at frame 50 → send to annotation (19 tracks) → ID changed to 50 → accept all → done → reopen (ID 50 kept, 0 pending) → export MOT (ID 50 in gt.txt; re-evaluated HOTA 78.9) → sweep SORT vs ByteTrack (68.9 / 78.5); no page errors, no failed requests |
| ResNet-18 classifier, synthetic colours (240 train / 60 val, 64 px, CPU) | smoke recipe 6 epochs in about 12 s: top-1 1.0; `classify-images` pipeline 60 / 60 correct |
| Detect → crop → classify, 40 synthetic scenes (YOLOX-tiny AP 0.90 / AP50 1.0 + the classifier above) | 91 / 91 ground-truth objects matched (IoU ≥ 0.5), colour correct 91 / 91, 3 extra detections; crop boxes equal the clipped detection boxes |
| Classification GUI flow 1 (Playwright) | classify project → 36 images registered → 27 labelled by keyboard (3 deliberately wrong) → readiness 27 / 36 (9 unlabeled) → `resnet18_cls` template edited (head dropout 0.2) → saved → recipe derived → training queued from the Dataset page: 10 epochs top-1 0.40 (confusion cell "red → blue" opens 2 images with truth / prediction / confidence; 3 misclassified listed), 60 epochs top-1 1.0 → pre-label with job #2: 9 / 9 suggestions correct → accept, change, reject → second pre-label keeps all three reviews; no page errors |
| Classification GUI flow 2 (Playwright) | `detect-classify` template → detector recipe + weights, classifier = training job #2 → Check (no issues) → saved → reopened (both weight choices kept) → queued → 40 overlays + `objects.jsonl`; table rows map to the numbered boxes; with this small GUI-trained classifier colour correct 65 / 91 (the 240-image classifier above: 91 / 91). `classify-images` template also run from the GUI |
| ResNet-18 segmenter, GUI-trained (24 train images of 4 sizes, 5 val, 96 px, width-64 head, 40 epochs, CPU, about 40 s) | mIoU 0.890, pixel acc 0.971, per-class IoU background 0.967 / square 0.851 / disc 0.851; `segment-images` pipeline on 6 val images: pixel accuracy vs ground truth 0.925–0.984 |
| Semantic segmentation GUI flow (Playwright) | project (background prefilled) → 30 images registered → 22 masks imported (ids 1, 2, 5 mapped to 1, 2, 3) → 2 images painted with polygons (overlap preview keep 0 / replace 400 px, erase strip back to unlabelled, saved, reloaded: 96×64, square 784 = GT) → readiness 24 valid / 6 unlabelled → `resnet18_seg` edited (head width 64) → saved → recipe derived → training queued from the Dataset page → report (mIoU, per-class table, rule) → sample viewer image / GT / prediction / error → no request for reports the job did not write, no failed API call → pre-label (conf 0.5) → accept left half, reject top-right quarter, paint a corner, save, reload → rerun on all at conf 0.95 keeps every confirmed pixel, 3 513 low-confidence pixels stay unlabelled → export: 25 masks at the original size, values within {0, 1, 2, 3}, imported masks round-trip → `segment-images` from the Pipeline Editor (saved, reopened, run): masks the image size, overlay = 0.5 blend aligned with the mask (residual 2.6 vs 3.6 when shifted 3 px) |
| ResNet-18 keypoints, GUI-trained (kites: 230 imported + 5 hand-labelled instances, 15 epochs, CPU) | GT boxes: PCK@0.1 0.912, PCK@0.05 0.860, PCK@0.2 0.938, PCK_visible 0.961, 2.24 px; detector boxes (GUI-trained YOLOX smoke, AP 0.46 / AP50 0.80, 46 / 52 matched): PCK@0.1 0.850 |
| Keypoint GUI flow (a) (Playwright) | kite5 template → project → 2 images hand-labelled (one occluded point) → reopen keeps them → COCO import 230 instances → reorder refused naming both points → rename + edge saved → readiness 235 usable → training queued → report and viewer → boxes only on 2 images → pre-label 5 pending → accept / reject / drag → rerun keeps reviews → accept all, done |
| Keypoint GUI flow (b) (Playwright) | `detect-keypoints` → detector job + keypoint job → Check (no problems) → saved → reopened (both kept) → run on 4 images (multi-instance, 120×160, 200×100, blank): 9 detections each with index, box, skeleton, 5 points in original pixels and scores; blank image listed with 0 detections; boxes beyond the image edge handled |
| Pose tracking, CPU, trained models (YOLOX-tiny 12 epochs, 4 min 53 s, val AP50 0.899; ResNet-18 keypoints 20 epochs, val PCK@0.1 0.995 on GT boxes; data seeds 100–111 / 200–202) on `pose-000` (seed 0, 90 frames, 9 s at 10 fps, 320×192, 4-core Xeon 2.1 GHz) | ByteTrack: IDF1 0.775, IDSW 4, HOTA 0.677, MOTA 0.842; coverage 0.898 (193 / 215), PCK@0.1 0.989 / PCK@0.05 0.960 on matched instances (det_box ↔ GT box IoU ≥ 0.5, normalised by max(w, h) of the GT box), 0.88 px; 15–20 fps end to end (detector 36 ms, keypoints 15 ms per frame). SORT: IDF1 0.581, IDSW 6, coverage 0.828, PCK@0.1 0.988 |
| Pose tracking GUI flow (Playwright) | Pipelines → *Track objects and their keypoints* → video uploaded → detector + keypoint recipes and weights → ground truth → Check: "checked: ready to run" → saved → reopened (both weights kept) → queued → done (IDF1 0.775 as on the CLI) → frame 5 (3 kites): clicked track #2's box, panel = JSONL (largest difference 0.0005, rounding), overlay pixel at each keypoint = the track colour → skeleton toggle → frame 22: track #1 lost, panel "no detection matched", JSONL `keypoints: null`, `skip_reason: no_detection` → CSV (47 rows, frame 22 empty points) and zip downloaded; no failed API call |
| Action model, generated synthetic tracks (24 / 8 source videos, 184 validation windows, 15 epochs, about 20 s CPU) | top-1, macro F1, segment top-1 1.000; `cvlib eval` gives the same |
| Action model on real pipeline tracks, all through the GUI (Playwright, zh-TW, run twice with equal numbers) | 8 synthetic mp4s tracked (YOLOX-tiny val AP50 1.0, keypoints PCK@0.1 1.0) → project → 36 segments labelled on 6 videos, overlap refused with the reason, reopened → `pose_tcn` edited, saved, recipe derived → 3 epochs (macro F1 0.349, 18 misclassified of 42) → link opens job 6, track 1, frames 30–35 → 30 epochs (4 / 2 videos: top-1 0.810, macro F1 0.744) → recognition on the 2 unlabelled videos: all 24 CSV rows equal the page's track, action and range; different actions on the same frame. Only failed request: the intended 422 |
| Those 2 videos, 609 tracked frames inside true actions | model of the 24-video set: 599 right, 0 wrong, 10 unknown; GUI-trained model (4 videos): 381 / 53 / 175 |
| GUI walkthrough (Playwright, synthetic data) | polygon drawn → `yolox_seg` template → edited (16 prototypes) → saved → recipe derived → snapshot training queued (30 epochs: mask AP 0.285, box AP 0.212) → charts labelled Mask AP / Box AP → pre-label job → 7 pending polygons → one accepted with a vertex moved, one rejected; no page errors |

## Gotchas
- Always work on `claude`: no feature branches and no pull requests, even when a task spec asks for them.
- Read / write images with `cvlib.imageio.imread` / `imwrite`, never `cv2.imread` / `cv2.imwrite` (non-ASCII paths).
- pytest under xdist: `tests/conftest.py` gives each worker one torch thread (N workers × N threads ran slower than serial).
- Starlette's `StaticFiles` hands over `os.path`-normalised paths (`api\x` on Windows).
- Windows CI: `test_upload_and_video_predict_job` failed once at a8bc87d. The predict job exited after its "no --weights" warning, with no traceback. It passed at c3686f1 with the same predict code. If it comes back, look at the OpenCV video writer on Windows first. It came back at e4a9a81 (the re-run of the same commit passed): the job log ends with `cap_ffmpeg_impl.hpp: Could not open codec libopenh264` and nothing after it, so the `avc1` attempt in `cvlib/viz.py:video_writer` probably kills the process natively before the `mp4v` fallback runs. Candidate fix (not verifiable without Windows): on Windows try the Media Foundation backend (`cv2.CAP_MSMF`, fourcc `H264`) or skip `avc1` there.
- React Flow (editor): keep `elevateEdgesOnSelect` off; node objects must not depend on measured sizes (a new object is re-measured and hides the nodes); measured sizes come from `useNodesStore`.
- SQLite tables have no AUTOINCREMENT: a deleted last row's id is reused, so caches are keyed by file, not by id.
- Reachable: COCO images through `https://s3.amazonaws.com/images.cocodataset.org/...`, GluonCV weights on `apache-mxnet.s3-accelerate.dualstack.amazonaws.com`, MEVA on `mevadata-public-01.s3.amazonaws.com`.
- Blocked hosts in the cloud container: images.cocodataset.org, download.pytorch.org, huggingface.co, download.openmmlab.com, cloudstor.aarnet.edu.au, www.dropbox.com (GitHub releases work).

## Test commands and results
- `uvx ruff check .` — passes.
- `uv run --no-sync pytest -n auto` — 810 passed on `claude` after the bug hunt that followed step 4; 663 passed on `claude` after skeleton-assisted tracking; 588 passed on `claude` after the real-footage round (`tests/test_simplepose.py`, `tests/test_action_eval.py`); 570 passed on `claude` after the action recognition debug round; 562 passed after action recognition (`tests/test_action.py`, `tests/test_action_pipeline.py`, `tests/test_action_api.py`); 526 passed on `claude` after the overall round; 502 passed on `claude` after video pose tracking (`tests/test_pose_tracking.py`); 492 passed after the post-keypoint bug hunt; 483 passed after keypoints (keypoints: `tests/test_keypoint.py`, `tests/test_keypoint_annotate.py`, `tests/test_keypoint_api.py`, `tests/test_pipeline_keypoint.py`); 437 passed (semantic segmentation branch after the bug hunt, about 2 min on 4 cores; 427 before the hunt; before the branch: 399) (about 2.5 min on 4 cores, CPU; export tests skip without onnxruntime). Semantic segmentation: `tests/test_semantic_seg.py`, `tests/test_semseg_annotate.py`, `tests/test_semseg_api.py`, `tests/test_pipeline_semseg.py`. Classification: `tests/test_classification.py`, `tests/test_classification_annotate.py`, `tests/test_pipeline_classify.py`, one flow in `tests/test_annotate_api.py`.
- `cd web && npm run typecheck && npm test && npm run build` — 234 passed on `claude` after step 4 and its bug hunt, and the 5 browser flows of `npm run e2e`; 208 passed on `claude` after skeleton-assisted tracking; 186 passed on `claude` after the real-footage round (no web change, build not repeated); 184 passed on `claude` after the action recognition debug round; 182 passed after action recognition; 166 passed on `claude` after the overall round; 158 passed on `claude` after video pose tracking; 156 after the bug hunt; 151 after keypoints; 136 passed (131 before the bug hunt; before semantic segmentation: 106).
- TrackEval cross-check (separate Python 3.10 venv with numpy < 1.24): `python scripts/check_trackeval.py --trackeval <TrackEval> --python <venv>/bin/python [--files name=gt,pred ...]` — matches.

## Next steps
The plan in [docs/en/PLAN.md](docs/en/PLAN.md) was rewritten at the user's request; details and acceptance per step: [docs/en/design/delivery-plan.md](docs/en/design/delivery-plan.md); none of its eight steps has started, and the user has
not approved its order yet. The user works on lab machines without a screen over SSH: `cvlib` alone should open a terminal interface
with text art and its own commands, and a desktop app should replace the browser as the graphical entry.
- Found while planning: the scheduler does not notice GPUs used by other people's processes (`detect_gpus`, `_free_gpus`), and the
  server has no login, so other users of a shared host can reach it on `127.0.0.1`. Both belong to step 1.
- Users cannot load their own `nn.Module` without editing `cvlib/modules/` (step 2), nor score a model from outside cvlib (step 5).
- Step 7 needs a GPU: [docs/en/guides/gpu-verification.md](docs/en/guides/gpu-verification.md). Merge `claude` into `main` when the user asks.
- The PyPI package named `cvlib` is an unrelated project. The user decided to ignore it and keep our name: release from GitHub.
- With `download.pytorch.org` / `download.openmmlab.com` reachable: fetch `fcos_r50_fpn_torchvision`, `resnet18_imagenet_tv`
  and `rtmdet_*`, record the full SHA-256 and check that every tensor loads.
- RT-DETR-R18: compare with 46.4 from `rtdetr_pytorch`, not 46.5 from the paper.
- **Release reminder (tell the user when this comes up):** once COCO AP is verified, suggest tagging `v0.1.0` (GitHub Release with the wheel, GUI prebuilt; no PyPI or standalone installer yet; `0.x` = no compatibility promise). Before that, check how the annotation database handles schema changes (add migrations if needed); recipe / graph YAML and `nodes.<id>.*` names also bind users.
- Doable at any time: export a graph as standalone PyTorch code, a licence check in CI.
