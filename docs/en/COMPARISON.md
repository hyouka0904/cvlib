# cvlib compared with similar projects

> Survey of 2026-12-18; stars and states come from GitHub's search results of that day. On 2026-12-26 Geti and Ultralytics Platform, missed at first, were added, and the state of cvlib was updated.
> Only the public READMEs and documents of the projects were read; no code was run or copied. GPL / AGPL projects (X-AnyLabeling, Ultralytics, mmyolo) were consulted for features, not for implementation.

## Projects

| Kind | Project | Licence | Stars | Positioning |
| --- | --- | --- | --- | --- |
| Detection frameworks and benchmarks | open-mmlab/mmdetection | Apache-2.0 | 33k | modular detection toolbox with the largest model zoo |
| | facebookresearch/detectron2 | Apache-2.0 | — | Meta's framework for detection / segmentation |
| | PaddlePaddle/PaddleDetection | Apache-2.0 | 14.5k | detection toolbox of the Paddle ecosystem, with RT-DETR |
| | LibreYOLO/libreyolo | MIT | 1.1k | YOLO library under MIT |
| | lyuwenyu/RT-DETR | Apache-2.0 | — | official implementation of RT-DETR / RT-DETRv2 |
| From annotation to training | open-edge-platform/geti (Intel) | Apache-2.0 | — | annotation, training, optimisation and deployment in one program; Windows program or Docker |
| | Ultralytics Platform | cloud service | — | annotation, cloud GPU training, export and deployment on one website |
| Error analysis | dbolya/tide | MIT | 756 | splits the loss of AP into error types (ECCV 2020) |
| Annotation | cvat-ai/cvat | MIT | 17k | annotation platform on the web: images, videos, 3D, several people |
| | HumanSignal/label-studio | Apache-2.0 | 29k | multi-modal annotation platform |
| | CVHub520/X-AnyLabeling | GPL-3.0 | 11k | desktop annotation tool with many AI models |
| | microsoft/VoTT | MIT | 4.4k | Electron annotation tool, no longer maintained |
| Visual model editing | zaina-ml/ml_forge | MIT | 429 | node editor that generates and runs training code for classifiers |
| | dsgiitr/DL-Playground | MIT | 31 | neural-network design tool on the web |

## Who covers what

"Annotation and training in one program" is **not unique to cvlib**: Geti and Ultralytics Platform both do it, and are more mature. This document used to say "no project covers both"; that came from an incomplete survey.

The other projects do only one part:

- Frameworks (mmdetection, detectron2): training and evaluation, but no GUI, annotation or scheduler.
- Annotation tools (CVAT, Label Studio, X-AnyLabeling): annotation and AI pre-labelling, but training happens elsewhere, after exporting and moving the labels.
- Visual editors (ml_forge): classifiers only, no detection and no benchmark comparison.

### Differences from Geti and Ultralytics Platform

| | cvlib | Geti | Ultralytics Platform |
| --- | --- | --- | --- |
| For whom | researchers: change models, design experiments, compare with papers | people who bring models into production | people who want to train and ship a YOLO quickly |
| Where it runs | own computer or lab machine | own computer or machine | the vendor's cloud; records of local training can be uploaded |
| Tasks in the interface | detection, rotated boxes, semantic / instance / panoptic segmentation, keypoints, classification, text, defects, video classification, video object segmentation, actions | detection, instance segmentation, classification | detection, instance segmentation, semantic segmentation, classification, pose, rotated boxes |
| Models | edit the model graph; connect own PyTorch modules, losses and training procedures | choose finished models (for classification also timm's 1600 and more) | the YOLO family |
| Experiments | several seeds, ablations, next to published numbers | versions of models and data, training parameters | comparison of several trainings |
| Shared GPUs | built-in scheduler that avoids GPUs others are using | the README only says that several GPUs can train at once | uses the vendor's GPUs |
| Deployment | ONNX | OpenVINO optimisation and quantisation, live video sources and outputs | 26 export formats, cloud endpoints and monitoring |
| Maturity | no users yet, accuracy not verified on a GPU | used by companies and research institutes | commercial service |

What the table says about Geti and Ultralytics Platform comes from their own descriptions ([Geti](https://github.com/open-edge-platform/geti), [Ultralytics Platform](https://docs.ultralytics.com/platform/)); they were not tried out.

So these two suit better if one only wants to annotate, train and deploy a finished model. cvlib is **for research**: changing the structure of a model, connecting own code, queueing many experiments on machines a lab shares, and comparing with the numbers of papers.

## Point by point

### Frameworks and benchmarks (mmdetection / detectron2 / PaddleDetection)

| | cvlib | The others |
| --- | --- | --- |
| Number of models | 5 detector families (YOLOX, RTMDet, FCOS, RT-DETR, D-FINE), one to a few for each other task | dozens to hundreds |
| Dependencies | pure PyTorch, no packages that must be compiled such as mmcv | mmdetection depends on mmcv / mmengine, which often fails to install on Windows |
| Windows | training on one GPU, tested in the CI | mostly made for Linux |
| Model structure | YAML graphs that can be edited by dragging in the GUI | inherited Python configs that need reading the code |
| Trust in the numbers | records provenance, but **not verified on a GPU yet** | official model zoo with verified numbers |
| Error analysis | error breakdown in the manner of TIDE built in | TIDE must be installed separately |
| Deployment | ONNX | ONNX, TensorRT and various inference engines |

**Strengths**: easy to read and to change; works on Windows as it is; the structure can be edited visually; evaluation results carry their provenance.
**Weaknesses**: few models; numbers not verified on COCO yet (the greatest weakness); no TensorRT.

### Annotation (CVAT / Label Studio / X-AnyLabeling)

| | cvlib | The others |
| --- | --- | --- |
| Shapes | boxes, polygons, rotated boxes, masks, keypoints, text, tags | also cuboids and polylines |
| Video | tracks of keyframes, interpolation, pre-labels joined to tracks | CVAT the same; X-AnyLabeling has video tracking with SAM 2/3 |
| AI help | pre-labelling with own models, least certain first, selection by a click (SAM), FP / FN marked by the error analysis | many ready models (SAM, Grounding DINO and others) |
| Several people | sharing out work by name, a record of who labelled and reviewed, agreement of two people, deciding side by side whose labels count, a warning when two edit at once; no accounts or permissions | CVAT has organisations, roles, review and consensus |
| Formats | COCO, YOLO (with data.yaml), VOC, MOT, DOTA, ICDAR, MVTec AD, DAVIS, class masks, folders per class | CVAT supports more than 20 |
| Installation | `pip install`, one process | CVAT needs several services with Docker Compose |
| Distance to training | a snapshot is queued for training with one click | export, move the files, train elsewhere |

**Strengths**: light installation; annotation, training, pre-labelling and error analysis form a loop in one place; errors are marked right on the annotation page.
**Weaknesses**: no accounts and roles; two sets of labels must be decided one by one, no automatic majority; fewer formats.

### Visual editing (ml_forge)

| | cvlib | ml_forge |
| --- | --- | --- |
| Tasks | detection, segmentation, classification, keypoints and more | classification |
| Components | components of real architectures (CSPLayer, AIFI…), with channels, stride and parameters shown at once | basic layers (Conv, Linear…) |
| Output | a YAML graph that goes straight to the scheduler for training | generates and runs PyTorch code |
| Export as pure PyTorch code | no | yes |

## What comes next

Order and trade-offs are in the [development plan of PLAN.md](PLAN.md#development-plan-in-order).
