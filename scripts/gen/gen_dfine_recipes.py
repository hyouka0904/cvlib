"""Generate configs/recipes/dfine_*_coco.yaml from the official D-FINE training settings.

Usage: python scripts/gen/gen_dfine_recipes.py configs/recipes
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])


def scales(base, repeat):
    r = (base - int(base * 0.75 / 32) * 32) // 32
    s = [int(base * 0.75 / 32) * 32 + i * 32 for i in range(r)]
    s += [base] * repeat
    s += [int(base * 1.25 / 32) * 32 - i * 32 for i in range(r)]
    return s


# lr, backbone lr, wd, batch, epochs, stop epoch, base_size_repeat, ema restart, backbone, frozen, AP
SIZES = {
    "n": (8e-4, 4e-4, 1e-4, 128, 160, 148, None, 0.9999, "b0", False, "42.8"),
    "s": (2e-4, 1e-4, 1e-4, 32, 132, 120, 20, 0.9999, "b0", False, "48.5"),
    "m": (2e-4, 2e-5, 1e-4, 32, 132, 120, 6, 0.9999, "b2", False, "52.3"),
    "l": (2.5e-4, 1.25e-5, 1.25e-4, 32, 80, 72, 4, 0.9999, "b4", True, "54.0"),
    "x": (2.5e-4, 2.5e-6, 1.25e-4, 32, 80, 72, 3, 0.9998, "b5", True, "55.8"),
}
for size, (lr, blr, wd, batch, epochs, stop, rep, ema_restart, bb, frozen, ap) in SIZES.items():
    ms = f"[{', '.join(map(str, scales(640, rep)))}]" if rep else "[]"
    lines = [
        f"# D-FINE-{size.upper()} (Peng et al., ICLR 2025), paper setting: COCO train2017, {epochs} epochs, "
        f"batch {batch},",
        f"# AdamW, ImageNet-pretrained HGNetv2-{bb.upper()}. Strong augmentation and multi-scale stop after "
        f"epoch {stop};",
        "# training then restarts from the best stage-1 checkpoint with a fresh EMA.",
        f"# Reported AP (val2017): {ap} (official checkpoint).",
        f"model: ../models/dfine_{size}.yaml",
        "num_classes: 80",
        f"pretrained: {{source: hgnetv2_{bb}_imagenet}}",
        "input: {color: rgb, scale: 0.00392156862745098, resize: stretch}  # RGB / 255, no mean / std",
        "criterion:",
        "  type: DFINECriterion",
        "  weight_vfl: 1.0",
        "  weight_bbox: 5.0",
        "  weight_giou: 2.0",
        "  weight_fgl: 0.15",
        "  weight_ddf: 1.5",
        "  alpha: 0.75",
        "  gamma: 2.0",
        "  matcher: {cost_class: 2.0, cost_bbox: 5.0, cost_giou: 2.0, alpha: 0.25, gamma: 2.0}",
        "postprocess: {type: RTDETRPostprocess, num_top_queries: 300}",
        "data:",
        "  img_size: 640",
        "  num_workers: 4",
        '  train: {ann_file: "${CVLIB_HOME}/datasets/coco/annotations/instances_train2017.json", '
        'img_dir: "${CVLIB_HOME}/datasets/coco/train2017"}',
        '  val: {ann_file: "${CVLIB_HOME}/datasets/coco/annotations/instances_val2017.json", '
        'img_dir: "${CVLIB_HOME}/datasets/coco/val2017"}',
        "augment: {pipeline: detr, photometric_prob: 0.5, zoom_out_prob: 0.5, iou_crop_prob: 0.8, flip_prob: 0.5}",
        f"optim: {{type: AdamW, lr: {lr:g}, base_batch: {batch}, weight_decay: {wd:g}, "
        f"group_lr_mult: {{backbone: {blr / lr:g}}}}}",
        f"schedule: {{type: constant, epochs: {epochs}, warmup_steps: 500, no_aug_epochs: {epochs - stop}}}",
        "train:",
        "  find_unused_parameters: true",
        f"  batch: {batch}",
        "  amp: auto",
        "  ema: true",
        "  ema_decay: 0.9999",
        "  ema_ramp: 1000",
        f"  ema_restart_decay: {ema_restart}",
        "  no_aug_reload_best: true",
        "  clip_grad: 0.1",
        f"  multi_scale: {ms}",
        "  multi_scale_in_no_aug: false",
    ]
    if frozen:
        lines.append("  freeze_nodes: [stem]  # official freeze_at 0 with freeze_stem_only")
    lines += ["  eval_interval: 4", "  save_interval: 12"]
    (OUT / f"dfine_{size}_coco.yaml").write_text("\n".join(lines) + "\n")
