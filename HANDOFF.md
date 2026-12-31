# HANDOFF

The state now, not the history: `git log` keeps that. Rules for this file: *Task Handoff* in [CLAUDE.md](CLAUDE.md).

## Task goal
cvlib is a tool with which a computer-vision researcher, in one visual interface, makes a dataset (import and label own images and
videos), chooses a model (built in, or own code), queues the training on the scheduler and judges it on a benchmark next to published
models. Annotation and the scheduler are core parts. Set by the user:

- No models of our own and no tuning for better scores. Paper numbers are reproduced once a GPU is available; until then a feature only has to run.
- Lab machines have no screen and are reached over SSH: `cvlib` alone opens the terminal interface. The desktop app is the graphical entry.
- Keep the name `cvlib`; the PyPI package of that name is an unrelated project. Release from GitHub.
- No new task types for now.
- Messages of the backend stay English; the GUI has English and Traditional Chinese and follows the system's language until one is chosen.

Scope and plan: [PLAN.md](docs/en/PLAN.md), [delivery-plan.md](docs/en/design/delivery-plan.md). Module map and one document per
feature: [DEVELOPMENT.md](docs/en/DEVELOPMENT.md).

## Completed items
Milestones M1 to M6 and M8 to M13 of the [delivery plan](docs/en/design/delivery-plan.md) are merged into `main`; one document per feature: [DEVELOPMENT.md](docs/en/DEVELOPMENT.md).

On `claude`, not merged into `main` yet: the seven points of an architecture review, D66 to D70 and additions to D51 and D61.

## Unfinished items
**Waiting for a GPU (M7)**: commands and data per item in [gpu-verification.md](docs/en/guides/gpu-verification.md).
- No published number is reproduced yet, for any task; speed, AMP, NCCL and TensorRT are unmeasured.
- The readers of Human3.6M, NTU, MVTec AD, DOTA, NYU, CUB, MJSynth and DAVIS follow the documented layouts; the real files were never read.
- Tracking was checked on synthetic videos only (no MOT17, MOT20, DanceTrack).

**Waiting for the user**
- Release v0.1.0: prepared, postponed by the user. The cloud session may not push tags, so the user pushes `v0.1.0`
  ([how](docs/en/guides/install.md#making-a-release)). Afterwards remove the notes "from the first release on" in both READMEs and in `install.md`.
- Try-outs with 3 to 5 people, and two real people on one project.
- The 3-D subject (object, scene or body), and whether to buy a signature for the Windows installer.

**Needs a machine we do not have here**
- macOS; `cvlib-setup.exe`, the look and the notifications of the app on a real desktop; `--torch auto` with an NVIDIA card; large 3-D files in the app window.
- A physical camera or an RTSP server (only an HTTP stream and a simulated camera were used).
- COLMAP on real photos: only the practice scene was solved with it (3.9.1 on Linux). `replay` leaves it out, as it does a camera and a network stream.

**Needs blocked hosts** (`download.pytorch.org`, `download.openmmlab.com`)
- Fetch `fcos_r50_fpn_torchvision`, `resnet18_imagenet_tv` and `rtmdet_*`, record the full SHA-256 and check that every tensor loads. LPIPS with the published weights.

**Known limits**
- Action recognition is weak on `standing` seen from the front and on people who walk straight away
  ([results](benchmarks/real_action/RESULTS.md)). Both test videos have been looked at: another round needs a new recording.
- Zooming the keypoint editor with 300 persons takes about 450 ms per step.
- An ONNX file with a fixed input size changes results; `--dynamic size` avoids it where the task allows it.
- No licence check of the dependencies in CI.
- A queued `predict` of a folder ends with `done`, but its page has an empty result and a dead download link: `_predict` in `cvlib/job_kinds.py` names the
  output `output.jpg`, which becomes a folder. To see it: `cvlib queue add yolox_synthetic_smoke --kind predict -- FOLDER`. `cvlib predict FOLDER` is fine.
- Six routes of `cvlib/server/app.py` still parse the reports of a job themselves instead of asking `run_folder.read`.
- A job queued with the model of another job uses that job's recipe file as it is now ([D66](docs/en/design/decisions.md#d66-one-rule-says-which-model-a-job-is-about)).

## Key decisions
Technical, with reasons and trade-offs: [decisions.md](docs/en/design/decisions.md) (the last one is D70). Product: [PLAN.md](docs/en/PLAN.md).

## Verification results
CPU only. Comparisons with other code; numbers of papers wait for a GPU.

| Check | Result |
|---|---|
| Official checkpoints | YOLOX, RT-DETR and D-FINE in all sizes load without a missing or unexpected tensor and find the objects on `dog.jpg` |
| Parameters, GFLOPs | as published, GFLOPs within 3 %: `benchmarks/TABLE.md` |
| FCOS against torchvision (random weights) | same anchors; outputs within 5e-7 |
| Tracking metrics against TrackEval | equal on 25 metrics |
| ONNX against PyTorch | YOLOX-S 0.0055 px, RT-DETR-R18 0.001 px, D-FINE-S 0.0014 px; Mask R-CNN, MiDaS, EasyOCR and RAFT with published weights agree |
| Action recognition on two real videos | macro F1 0.820 |

## Test commands and results
Last full run on 2026-12-31 on the last change of code, all green (see the [testing guide](docs/en/guides/testing.md)).
CI last passed at 13c9183, before the changes on `claude`.

| Command | Result |
|---|---|
| `uv run --no-sync pytest -n 4 --dist worksteal` (about 6 min, several GB of disk) | 1604 passed, 4 skipped |
| `uvx ruff check .` | passed |
| `cd web && npm run typecheck && npm test && npm run build` | 357 passed |
| `cd web && npm run e2e` (after a build) | 27 passed |
| `pytest tests/test_docs.py` (after changing a document) | passed |

Tracking metrics against TrackEval need a separate Python 3.10 environment with numpy < 1.24: `scripts/check_trackeval.py`.

## Pitfalls
- An exporter that seems to hang is usually computing sizes: name the step of a free size (`size_step` of a kit).
- React Flow: keep `elevateEdgesOnSelect` off; node objects must not depend on measured sizes, which come from `useNodesStore`.
- SQLite reuses the id of a deleted last row, so caches are keyed by file, not by id.
- Windows CI: `test_upload_and_video_predict_job` fails now and then; the log ends with `Could not open codec libopenh264`. Probably the `avc1`
  attempt in `cvlib/viz.py` kills the process. Not proven; to try on Windows: `cv2.CAP_MSMF` with `H264`, or no `avc1` there.
- `tests/test_profile.py` measures time: next to other heavy work on the same machine it can fail.
- Blocked in the cloud container: images.cocodataset.org, download.pytorch.org, huggingface.co, download.openmmlab.com. Reachable: COCO images through
  `https://s3.amazonaws.com/images.cocodataset.org/`, GluonCV weights on `apache-mxnet.s3-accelerate.dualstack.amazonaws.com`, GitHub releases.

## Next steps
1. With the user: merge `claude` into `main`.
2. With a GPU: work through [gpu-verification.md](docs/en/guides/gpu-verification.md), G1 first.
3. With the user: the release, then try-outs.
4. At any time: export a graph as standalone PyTorch code; a licence check in CI.
