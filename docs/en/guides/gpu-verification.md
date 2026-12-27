# GPU verification and paper reproduction

The one list of everything that still needs a GPU. cvlib implements published models; a GPU machine then reproduces
their published numbers, so that users can compare their own models with them. Until such a machine is available, a
model only has to *run*: build, load the official weights, train a few steps, evaluate and save a record. No accuracy is
claimed from that, and nothing is tuned.

Rules for the numbers are in [PLAN.md](../PLAN.md#rules-for-reproduction-and-benchmarks), record files and tables in
[Evaluation and benchmarks](../features/evaluation-and-benchmarks.md).

## Preparation

| Part | State |
|---|---|
| Detection models with a paper number | 22 in [`benchmarks/paper.yaml`](../../../benchmarks/paper.yaml): YOLOX 6, RTMDet 5, RT-DETR 5, D-FINE 5, FCOS 1 |
| Other tasks with a paper number | instance segmentation 1 (Mask R-CNN), classification 4 (ResNet A1), semantic segmentation 3 (1 on ADE20K; 2 on VOC, whose number is of the hidden test set), keypoints 2 (SimpleBaseline) |
| Size table (parameters, GFLOPs) | done for the 22 models: [`benchmarks/TABLE.md`](../../../benchmarks/TABLE.md) |
| Recipes | COCO recipes for all of the above; VOC recipes for YOLOX-S, RT-DETR-R18 and RT-DETR-R50 only |
| Leaderboard | one table per task, with batch evaluation: [Leaderboard](../features/evaluation-and-benchmarks.md#leaderboard) |
| Speed in TensorRT | not implemented |
| No published number | `resnet18_seg`, `keypoint_r18`, YOLOX-Seg and `pose_tcn` are cvlib's own small models |

Hosts to reach: `github.com` (YOLOX, RT-DETR, D-FINE weights), `download.openmmlab.com` (RTMDet),
`download.pytorch.org` (FCOS, torchvision backbones), `s3.amazonaws.com` (COCO). For VOC and MOT17 also
`host.robots.ox.ac.uk` and `motchallenge.net`.

```bash
mkdir -p "$CVLIB_HOME/datasets/coco" && cd "$CVLIB_HOME/datasets/coco"
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip                              # 0.8 GB
curl -O https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip      # 0.25 GB
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip                            # training only
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip
```

Trial run on the CPU with 24 images of COCO val2017 (it only shows that everything runs; the AP means nothing):

| Checked | Result |
|---|---|
| Download official weights, evaluate, save a record | 18 of 24 models: YOLOX 6, RT-DETR 5, D-FINE 5, SimplePose 2 |
| Same, weights host blocked here | RTMDet 5 and FCOS 1: model, data and evaluation run with weights trained for one epoch (RTMDet tiny and S, FCOS); loading the official file is not checked |
| One epoch of training from the COCO recipe, then evaluate the checkpoint | YOLOX-Nano, RTMDet-Tiny, RTMDet-S, RT-DETR-R18, D-FINE-N, FCOS (4 images), YOLOX-S-Seg, SimplePose-R18 |
| `cvlib bench` and `cvlib report` | the same recipes except FCOS; the table is written |

## List

Every item needs Linux with an NVIDIA GPU, a CUDA build of PyTorch (`nvidia-smi` works and
`python -c "import torch; print(torch.cuda.is_available())"` prints `True`) and `uv sync`. Each record keeps the git
commit, recipe hash, GPU, driver, CUDA and PyTorch versions by itself.

| # | What | Hardware, data, weights | Command | Pass | Record |
|---|---|---|---|---|---|
| G1 | Official weights reach their published AP | 1 GPU; COCO val2017; official weights | `cvlib eval configs/recipes/<name>.yaml --weights <weights> --save benchmarks/results/coco/<name>.json --errors` for each detector of `paper.yaml` and `mask_rcnn_r50_fpn_coco` (mask AP); or GUI → Compare → Leaderboard → select all → *Full evaluation* | \|AP − published\| ≤ 0.3 | AP, AP50, AP75, APs/m/l |
| G2 | Inference speed | 1 GPU, nothing else running | `cvlib bench configs/recipes/<name>.yaml --half --warmup 100 --iters 1000 --save benchmarks/results/<gpu>/<name>.json`, and once without `--half` | runs; FP16 is not slower than FP32 | latency, FPS |
| G3 | FP16 and FP32 give the same AP | as G1 | G1 with `--amp fp16`, `--amp bf16` and `--amp fp32` on YOLOX-S and RT-DETR-R18 | AP differs by ≤ 0.1 | AP of each |
| G4 | One-GPU training with AMP | 1 GPU; COCO train2017; ImageNet backbone weights | `cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s --set schedule.epochs=1` | no NaN, `last.pt` resumes with `--resume` | loss curve, images/s, peak VRAM, time per epoch |
| G5 | DDP | 2 GPUs, Linux (NCCL) | `torchrun --standalone --nproc_per_node=2 -m cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s_ddp --set schedule.epochs=1` | validation counts 5000 images; both ranks end | images/s against G4, VRAM per GPU |
| G6 | VOC at one common setting | 1 GPU; VOC 07+12 | `cvlib train configs/recipes/<name>_voc.yaml` | finishes; same epochs, size and augmentation for every model | AP50, AP |
| G7 | Full reproduction | several GPUs; COCO train2017 | `cvlib train configs/recipes/<name>.yaml` as shipped (300 epochs for YOLOX-S) | \|AP − published\| ≤ 0.5 | AP, training time |
| G8 | Keypoints on COCO | 1 GPU; COCO val2017 | `cvlib eval configs/recipes/simplepose_r50_coco.yaml --weights simplepose_r50_coco --det-recipe configs/recipes/yolox_x_coco.yaml --det-weights yolox_x --save benchmarks/results/coco/simplepose_r50.json`, and R18 | \|AP − published\| ≤ 1.0 (published with another person detector) | OKS AP |
| G9 | Segmentation, classification, keypoint and action training | 1 GPU; the synthetic sets | the `*_synthetic_smoke` recipes with `--device cuda` | same metric as on the CPU within 0.02 | metric, time, VRAM |
| G10 | Pipelines on long videos | 1 GPU; a video of 30 minutes or more | GUI → Pipelines → *Track objects and their keypoints* | memory does not grow with time; outputs complete | ms per frame of each stage, VRAM, process memory |
| G11 | Scheduler with real GPUs | 2 GPUs | GUI: queue three training jobs; `cvlib serve --reserve 0` | one job per GPU, GPU 0 stays free with `--reserve 0`, cancel frees the memory | — |
| G11b | GPU panel and sharing | a shared machine with 2 GPUs | `cvlib`; start another program on GPU 1, queue two training jobs; `/gpu` | use, memory, temperature and owner as in `nvidia-smi`; GPU 1 gets no job until the program ends | — |
| G12 | Real-time streams | 1 GPU; a camera or an RTSP address | `cvlib stream <source> configs/recipes/dfine_s_coco.yaml --weights dfine_s --seconds 600` | delay does not grow; the stream survives unplugging the camera | latency, skipped frames, FPS |
| G13 | Classifiers on ImageNet | 1 GPU; ImageNet-1k val in class folders | `cvlib eval configs/recipes/resnet50_imagenet.yaml --weights resnet50_a1_in1k --save benchmarks/results/imagenet/resnet50.json`, and R18, R34, R101 | \|top-1 − published\| ≤ 0.3 | top-1, top-5 |
| G14 | Segmenters on ADE20K | 1 GPU; ADEChallengeData2016 through `scripts/seg_dataset.py ade20k` | `cvlib eval configs/recipes/deeplabv3_r50_ade20k.yaml --weights deeplabv3_r50_ade20k --save benchmarks/results/ade20k/deeplabv3_r50.json` | \|mIoU − 42.5\| ≤ 0.5; whole images instead of windows may cost more: record it | mIoU, pixel accuracy |
| G28 | Profile and LoRA on a GPU | 1 GPU | `cvlib analyze profile configs/recipes/yolox_s_coco.yaml --steps 50`, then with `--set train.batch=32`; `cvlib train configs/recipes/dinov2_vits14_cls.yaml` on any class folders | the steps per second are within 15 % of an ordinary training; the peak of the memory agrees with `nvidia-smi`; LoRA trains with AMP without NaN | stages, peak VRAM |

### Tasks added in step 4

One GPU each. `cvlib train configs/recipes/<recipe>.yaml --work-dir runs/<recipe>`, then `cvlib eval` with `best.pt` and
`--save`; the ones with official weights are evaluated directly. Take the number to compare with from the paper itself and
note its source in the record: none of these numbers is written down in cvlib yet. The recipes follow the papers' settings
as far as cvlib supports them; each recipe's header names what differs.

| # | What | Data | Recipe | Metric |
|---|---|---|---|---|
| G15 | Multi-label | COCO 2014 split as in the paper, or 2017 | `resnet101_multilabel_coco` | mAP |
| G16 | Image retrieval | CUB-200-2011 | `proxy_anchor_r50_cub` | R@1 |
| G17 | Anomaly detection | MVTec AD, one run per category (nothing is trained) | `patchcore_wrn50_mvtec` | image and pixel AUROC, mean over categories |
| G18 | Depth | NYU Depth v2 | `midas_small_nyu` | abs_rel, delta1 |
| G19 | Optical flow | Sintel or KITTI to evaluate `raft_things`; FlyingChairs / FlyingThings3D to train | `raft_things` | EPE |
| G20 | Video classification | Kinetics-400 val (evaluation of the official weights); UCF101 (training) | `r2plus1d_r18_k400` | top-1, top-5 |
| G21 | Two-person interaction | NTU RGB+D through `scripts/convert_ntu_skeletons.py` | `stgcn_interaction` | top-1 |
| G22 | Rotated boxes | DOTA v1.0 | `rotated_fcos_r50_dota` | AP50 |
| G23 | Panoptic segmentation | COCO panoptic | `panoptic_deeplab_r50_coco` | PQ |
| G24 | Segmentation and depth | NYU Depth v2 with 40 classes | `multitask_r50_nyu` | mIoU, abs_rel |
| G25 | Text recognition | MJSynth to train, IIIT5K / SVT / IC13 to evaluate | `crnn_mjsynth` | word accuracy |
| G26 | Video object segmentation | DAVIS 2017 val; weights `stcn`, no training | `stcn_davis` | JF |
| G27 | 3-D pose | Human3.6M through `scripts/convert_human36m.py` | `lifting_mlp_h36m` | MPJPE, P-MPJPE |

Peak VRAM: `nvidia-smi --query-gpu=memory.used --format=csv -l 1` while the job runs, or the GUI's system card.
Afterwards `cvlib report benchmarks/results --output benchmarks/TABLE.md`; the GUI leaderboard reads the same records.

## Already checked on a CPU

These are not on the list again: official YOLOX, RT-DETR and D-FINE files load tensor for tensor, parameters and GFLOPs agree with the
papers, FCOS agrees with torchvision, DDP logic (gloo, two processes), resume, scheduler with CPU jobs, all pipelines on
short videos. Figures: [HANDOFF.md](../../../HANDOFF.md#verification-results).
