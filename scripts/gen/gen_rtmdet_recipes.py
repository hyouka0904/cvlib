"""Generate configs/recipes/rtmdet_*_coco.yaml from MMDetection's RTMDet configs (rtmdet_*_8xb32-300e_coco.py).

Usage: python scripts/gen/gen_rtmdet_recipes.py configs/recipes
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])

# resize ratio, mixup cache, random pop, exp on reg, ImageNet backbone, AP (official checkpoint)
SIZES = {
    "tiny": ((0.5, 2.0), 10, False, False, True, "41.1"),
    "s": ((0.5, 2.0), 20, True, False, True, "44.6"),
    "m": ((0.1, 2.0), 20, True, True, False, "49.4"),
    "l": ((0.1, 2.0), 20, True, True, False, "51.5"),
    "x": ((0.1, 2.0), 20, True, True, False, "52.8"),
}
for size, (ratio, cache, pop, exp_on_reg, imagenet, ap) in SIZES.items():
    init = "ImageNet-pretrained CSPNeXt backbone" if imagenet else "trained from scratch"
    lines = [
        f"# RTMDet-{size} (Lyu et al., 2022), MMDetection setting: COCO train2017, 300 epochs, batch 256 (8 x 32),",
        f"# AdamW, {init}. Mosaic + mixup until epoch 280, then large-scale jitter only.",
        f"# Reported AP (val2017): {ap} (official checkpoint).",
        "model: ../models/rtmdet.yaml",
        f"scale: {size}",
        "num_classes: 80",
    ]
    if imagenet:
        lines += [
            "# the CSPNeXt ImageNet weights are on download.openmmlab.com (rtmdet/cspnext_rsb_pretrain/",
            f"# cspnext-{size}_imagenet_600e.pth); their file name carries no hash, so load them from a local file",
            f"pretrained: {{path: \"${{CVLIB_HOME}}/weights/cspnext-{size}_imagenet_600e.pth\", "
            "converter: cspnext_imagenet}",
        ]
    if not exp_on_reg:
        lines.append("graph_overrides: {head: {exp_on_reg: false}}")
    lines += [
        "input: {color: bgr, scale: 1.0, mean: [103.53, 116.28, 123.675], std: [57.375, 57.12, 58.395]}",
        "criterion: {type: RTMDetCriterion, weight_cls: 1.0, weight_bbox: 2.0, topk: 13}",
        "postprocess: {type: RTMDetPostprocess, score_thr: 0.001, nms_iou: 0.65, nms_pre: 30000, max_det: 300}",
        "data:",
        "  img_size: 640",
        "  num_workers: 8",
        '  train: {ann_file: "${CVLIB_HOME}/datasets/coco/annotations/instances_train2017.json", '
        'img_dir: "${CVLIB_HOME}/datasets/coco/train2017"}',
        '  val: {ann_file: "${CVLIB_HOME}/datasets/coco/annotations/instances_val2017.json", '
        'img_dir: "${CVLIB_HOME}/datasets/coco/val2017"}',
        f"augment: {{pipeline: rtmdet, resize_ratio: [{ratio[0]}, {ratio[1]}], mixup_cache: {cache}, "
        f"cache_random_pop: {'true' if pop else 'false'}}}",
        "optim: {type: AdamW, lr: 0.004, base_batch: 256, weight_decay: 0.05}",
        "schedule: {type: flat_cosine, epochs: 300, flat_epochs: 150, warmup_steps: 1000, warmup_factor: 1.0e-5,",
        "           min_lr_ratio: 0.05, no_aug_epochs: 20}",
        "train: {batch: 256, amp: auto, ema: true, ema_decay: 0.9998, ema_ramp: 2000, eval_interval: 10, "
        "save_interval: 10}",
    ]
    (OUT / f"rtmdet_{size}_coco.yaml").write_text("\n".join(lines) + "\n")
