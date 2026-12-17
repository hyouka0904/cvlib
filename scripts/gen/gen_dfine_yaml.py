"""Generate configs/models/dfine_*.yaml from the official D-FINE size settings.

Usage: python scripts/gen/gen_dfine_yaml.py configs/models
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
B = {  # stem (mid, out); stages: mid, out, blocks, downsample, light, k, layers
    "B0": ((16, 16), [(16, 64, 1, False, False, 3, 3), (32, 256, 1, True, False, 3, 3),
                      (64, 512, 2, True, True, 5, 3), (128, 1024, 1, True, True, 5, 3)]),
    "B2": ((24, 32), [(32, 96, 1, False, False, 3, 4), (64, 384, 1, True, False, 3, 4),
                      (128, 768, 3, True, True, 5, 4), (256, 1536, 1, True, True, 5, 4)]),
    "B4": ((32, 48), [(48, 128, 1, False, False, 3, 6), (96, 512, 1, True, False, 3, 6),
                      (192, 1024, 3, True, True, 5, 6), (384, 2048, 1, True, True, 5, 6)]),
    "B5": ((32, 64), [(64, 128, 1, False, False, 3, 6), (128, 512, 2, True, False, 3, 6),
                      (256, 1024, 5, True, True, 5, 6), (512, 2048, 2, True, True, 5, 6)]),
}
SIZES = {
    # backbone, lab, frozen, levels, enc hidden, enc ffn, expansion, depth,
    # dec hidden, dec ffn, dec layers, points, reg_scale, AP
    "n": ("B0", True, False, [4, 5], 128, 512, 0.34, 0.5, 128, 512, 3, [6, 6], 4, "42.8"),
    "s": ("B0", True, False, [3, 4, 5], 256, 1024, 0.5, 0.34, 256, 1024, 3, [3, 6, 3], 4, "48.5"),
    "m": ("B2", True, False, [3, 4, 5], 256, 1024, 1.0, 0.67, 256, 1024, 4, [3, 6, 3], 4, "52.3"),
    "l": ("B4", False, True, [3, 4, 5], 256, 1024, 1.0, 1.0, 256, 1024, 6, [3, 6, 3], 4, "54.0"),
    "x": ("B5", False, True, [3, 4, 5], 384, 2048, 1.0, 1.0, 256, 1024, 6, [3, 6, 3], 8, "55.8"),
}


def flow(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(flow(x) for x in v) + "]"
    return str(v)


def node(i, t, inp, group, **args):
    a = ", ".join(f"{k}: {flow(v)}" for k, v in args.items())
    s = f"  - {{id: {i}, type: {t}, in: [{', '.join(inp)}]"
    if a:
        s += f", args: {{{a}}}"
    return s + f", group: {group}}}"


for size, (bb, lab, frozen, levels, h, effn, exp, depth, dh, dffn, dl, pts, rs, ap) in SIZES.items():
    (smid, sout), stages = B[bb]
    c4 = round(exp * h // 2)
    n = round(3 * depth)
    lines = [
        f"# D-FINE-{size.upper()} (Peng et al., ICLR 2025) with an HGNetv2-{bb} backbone.",
        "# HGNetv2 -> hybrid encoder (AIFI + GELAN-style fusion with SCDown) ->",
        f"# decoder with fine-grained distribution refinement ({dl} layers). COCO AP {ap} (official).",
        "# Generated from the official configs; edit sizes in one place by regenerating.",
        f"name: dfine_{size}",
        "task: detect",
        "inputs:",
        "  - {id: image, channels: 3}",
        "nodes:",
        f"  # ---------------------------------------------------------------- backbone (HGNetv2-{bb})",
    ]
    extra = {"use_lab": True} if lab else {}
    if frozen:
        extra["freeze_norm"] = True
    lines.append(node("stem", "HGStem", ["image"], "backbone", mid_ch=smid, out_ch=sout, **extra))
    prev = "stem"
    for i, (mid, out, nb, ds, light, k, layers) in enumerate(stages, 1):
        args = dict(mid_ch=mid, out_ch=out, n=nb, layers=layers, downsample=ds, light=light, k=k, **extra)
        lines.append(node(f"stage{i}", "HGStage", [prev], "backbone", **args))
        prev = f"stage{i}"
    stage_of = {3: "stage2", 4: "stage3", 5: "stage4"}
    lines.append("  # ---------------------------------------------------------------- hybrid encoder")
    for lvl in levels:
        lines.append(node(f"proj{lvl}", "ConvNorm", [stage_of[lvl]], "neck", out_ch=h))
    lines.append(node("aifi", "AIFI", ["proj5"], "neck", num_layers=1, nhead=8, ffn=effn, act="gelu"))
    elan = dict(out_ch=h, c3=2 * h, c4=c4, n=n)
    lines.append("  # top-down")
    top = "aifi"
    lat = {}
    for lvl in levels[::-1][:-1]:
        lines.append(node(f"lat{lvl}", "ConvNorm", [top], "neck", out_ch=h))
        lat[lvl] = f"lat{lvl}"
        lines.append(node(f"up{lvl}", "Upsample", [f"lat{lvl}"], "neck"))
        lines.append(node(f"cat{lvl - 1}", "Concat", [f"up{lvl}", f"proj{lvl - 1}"], "neck"))
        lines.append(node(f"fpn{lvl - 1}", "RepNCSPELAN4", [f"cat{lvl - 1}"], "neck", **elan))
        top = f"fpn{lvl - 1}"
    lines.append("  # bottom-up")
    low = f"fpn{levels[0]}"
    outs = [low]
    for lvl in levels[:-1]:
        lines.append(node(f"down{lvl}", "SCDown", [low], "neck", out_ch=h, k=3, s=2))
        lines.append(node(f"catn{lvl + 1}", "Concat", [f"down{lvl}", lat[lvl + 1]], "neck"))
        lines.append(node(f"pan{lvl + 1}", "RepNCSPELAN4", [f"catn{lvl + 1}"], "neck", **elan))
        low = f"pan{lvl + 1}"
        outs.append(low)
    lines += [
        "  # ---------------------------------------------------------------- decoder",
        "  - id: decoder",
        "    type: DFINEDecoder",
        f"    in: [{', '.join(outs)}]",
        f"    args: {{num_classes: 80, hidden: {dh}, ffn: {dffn}, num_queries: 300, num_layers: {dl}, "
        f"num_points: {flow(pts)}, num_denoising: 100, reg_max: 32, reg_scale: {rs}}}",
        "    group: head",
        "outputs: [decoder]",
    ]
    (OUT / f"dfine_{size}.yaml").write_text("\n".join(lines) + "\n")
    print("wrote", size)
