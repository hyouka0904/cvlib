"""Generate configs/models/rtdetr_{r34vd,r50vd,r50vd_m,r101vd}.yaml (R18 is hand-written).

Usage: python scripts/gen/gen_rtdetr_yaml.py configs/models
"""
import sys
from pathlib import Path

VARIANTS = {
    "rtdetr_r34vd": dict(title="ResNet-34-vd", block="basic", depths=[3, 4, 6, 3], freeze=False, hidden=256, ffn=1024,
                         expansion=0.5, layers=4, eval_idx=None),
    "rtdetr_r50vd": dict(title="ResNet-50-vd", block="bottleneck", depths=[3, 4, 6, 3], freeze=True, hidden=256,
                         ffn=1024, expansion=1.0, layers=6, eval_idx=None),
    "rtdetr_r50vd_m": dict(title="ResNet-50-vd (medium: encoder expansion 0.5, 3rd decoder layer at inference)",
                           block="bottleneck", depths=[3, 4, 6, 3], freeze=True, hidden=256, ffn=1024, expansion=0.5,
                           layers=6, eval_idx=2),
    "rtdetr_r101vd": dict(title="ResNet-101-vd", block="bottleneck", depths=[3, 4, 23, 3], freeze=True, hidden=384,
                          ffn=2048, expansion=1.0, layers=6, eval_idx=None),
}


def render(name, v):
    fz = ", freeze_norm: true" if v["freeze"] else ""
    h = v["hidden"]
    e = v["expansion"]
    lines = [
        f"# RT-DETR (Zhao et al., CVPR 2024) with a {v['title']} backbone.",
        f"# Same graph layout as rtdetr_r18vd.yaml; {v['layers']} decoder layers."
        + (" Backbone BatchNorm is frozen, as in the official recipe." if v["freeze"] else ""),
        f"name: {name}",
        "task: detect",
        "inputs:",
        "  - {id: image, channels: 3}",
        "nodes:",
        f"  # ---------------------------------------------------------------- backbone ({v['title'].split(' ')[0]})",
        f"  - {{id: stem, type: ResNetStem, in: [image], args: {{out_ch: 64, deep: true{fz}}}, group: backbone}}",
    ]
    prev = "stem"
    for i, (w, n) in enumerate(zip([64, 128, 256, 512], v["depths"])):
        nid = f"res{i + 2}"
        s = 1 if i == 0 else 2
        lines.append(f"  - {{id: {nid}, type: ResStage, in: [{prev}], args: {{block: {v['block']}, width: {w}, n: {n}, "
                     f"s: {s}{fz}}}, group: backbone}}")
        prev = nid
    dec = (f"{{num_classes: 80, hidden: 256, num_queries: 300, num_layers: {v['layers']}, num_points: 4, "
           f"num_denoising: 100" + (f", eval_idx: {v['eval_idx']}" if v["eval_idx"] is not None else "") + "}")
    lines += [
        "  # ---------------------------------------------------------------- hybrid encoder",
        f"  - {{id: proj3, type: ConvNorm, in: [res3], args: {{out_ch: {h}}}, group: neck}}",
        f"  - {{id: proj4, type: ConvNorm, in: [res4], args: {{out_ch: {h}}}, group: neck}}",
        f"  - {{id: proj5, type: ConvNorm, in: [res5], args: {{out_ch: {h}}}, group: neck}}",
        f"  - {{id: aifi, type: AIFI, in: [proj5], args: {{num_layers: 1, nhead: 8, ffn: {v['ffn']}, act: gelu}}, "
        "group: neck}",
        "  # top-down",
        f"  - {{id: lat5, type: ConvNorm, in: [aifi], args: {{out_ch: {h}, act: silu}}, group: neck}}",
        "  - {id: up5, type: Upsample, in: [lat5], group: neck}",
        "  - {id: cat4, type: Concat, in: [up5, proj4], group: neck}",
        f"  - {{id: fpn4, type: CSPRepLayer, in: [cat4], args: {{out_ch: {h}, n: 3, expansion: {e}}}, group: neck}}",
        f"  - {{id: lat4, type: ConvNorm, in: [fpn4], args: {{out_ch: {h}, act: silu}}, group: neck}}",
        "  - {id: up4, type: Upsample, in: [lat4], group: neck}",
        "  - {id: cat3, type: Concat, in: [up4, proj3], group: neck}",
        f"  - {{id: fpn3, type: CSPRepLayer, in: [cat3], args: {{out_ch: {h}, n: 3, expansion: {e}}}, group: neck}}",
        "  # bottom-up",
        f"  - {{id: down3, type: ConvNorm, in: [fpn3], args: {{out_ch: {h}, k: 3, s: 2, act: silu}}, group: neck}}",
        "  - {id: catn4, type: Concat, in: [down3, lat4], group: neck}",
        f"  - {{id: pan4, type: CSPRepLayer, in: [catn4], args: {{out_ch: {h}, n: 3, expansion: {e}}}, group: neck}}",
        f"  - {{id: down4, type: ConvNorm, in: [pan4], args: {{out_ch: {h}, k: 3, s: 2, act: silu}}, group: neck}}",
        "  - {id: catn5, type: Concat, in: [down4, lat5], group: neck}",
        f"  - {{id: pan5, type: CSPRepLayer, in: [catn5], args: {{out_ch: {h}, n: 3, expansion: {e}}}, group: neck}}",
        "  # ---------------------------------------------------------------- decoder",
        "  - id: decoder",
        "    type: RTDETRDecoder",
        "    in: [fpn3, pan4, pan5]",
        f"    args: {dec}",
        "    group: head",
        "outputs: [decoder]",
    ]
    return "\n".join(lines) + "\n"


out = Path(sys.argv[1])
for name, v in VARIANTS.items():
    (out / f"{name}.yaml").write_text(render(name, v))
