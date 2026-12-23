"""Text recognition (CRNN) and text detection (CRAFT)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape


class TextVGGArgs(Args):
    out_ch: int = width_field(512, description="Channels of the last layers (512 in the paper); the first have an "
                              "eighth of it")


@MODULES.register("TextVGG", category="backbone")
class TextVGG(nn.Module):
    """The convolutions of CRNN (Shi et al., TPAMI 2017): seven layers that shrink the height sixteen times but the
    width only four times. Names as in the reference: ``layers.<i>``."""

    Args = TextVGGArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: TextVGGArgs) -> list[Shape]:
        if args.out_ch % 8:
            raise ValueError("TextVGG: out_ch has to be a multiple of 8")
        return [Shape(args.out_ch, in_shapes[0].stride * 4)]  # along the text

    def __init__(self, in_shapes: list[Shape], args: TextVGGArgs):
        super().__init__()
        a, b, c, d = args.out_ch // 8, args.out_ch // 4, args.out_ch // 2, args.out_ch

        def conv(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True)]

        def norm(i: int, o: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.layers = nn.Sequential(
            *conv(in_shapes[0].channels, a), nn.MaxPool2d(2, 2), *conv(a, b), nn.MaxPool2d(2, 2), *conv(b, c),
            *conv(c, c), nn.MaxPool2d((2, 1)), *norm(c, d), *norm(d, d), nn.MaxPool2d((2, 1)), nn.Conv2d(d, d, 2),
            nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CTCHeadArgs(Args):
    num_classes: int = Field(37, ge=2, description="Characters and the blank, which is class 0 (set from the recipe's "
                             "charset)")
    hidden: int = Field(256, ge=8, description="Units per direction of the two LSTM layers")


@MODULES.register("CTCHead", category="head")
class CTCHead(nn.Module):
    """Two bidirectional LSTM layers over the columns of the map and a classifier per column. Output [B, T, classes],
    logits for the CTC loss."""

    Args = CTCHeadArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: CTCHeadArgs) -> list[Shape]:
        return [Shape(args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: CTCHeadArgs):
        super().__init__()
        h = args.hidden
        self.rnn = nn.ModuleList(nn.LSTM(c, h, bidirectional=True, batch_first=True)
                                 for c in (in_shapes[0].channels, h))
        self.project = nn.ModuleList(nn.Linear(2 * h, h) for _ in range(2))
        self.fc = nn.Linear(h, args.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(2).transpose(1, 2)
        for rnn, project in zip(self.rnn, self.project):
            rnn.flatten_parameters()
            x = project(rnn(x)[0])
        return self.fc(x)


class CRAFTArgs(Args):
    pass


@MODULES.register("CRAFT", category="head")
class CRAFT(nn.Module):
    """Character region awareness for text detection (Baek et al., CVPR 2019), after the authors' implementation
    (https://github.com/clovaai/CRAFT-pytorch, MIT License): VGG-16 with BatchNorm and a U-shaped decoder. Output [B, 2,
    H/2, W/2]: the score of a character at each place, and of a gap between two characters of a word."""

    Args = CRAFTArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: CRAFTArgs) -> list[Shape]:
        return [Shape(2, in_shapes[0].stride * 2, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: CRAFTArgs):
        super().__init__()
        layers: list[nn.Module] = []
        c = in_shapes[0].channels
        for w in (64, 64, 0, 128, 128, 0, 256, 256, 256, 0, 512, 512, 512, 0, 512, 512, 512):
            if w:
                layers += [nn.Conv2d(c, w, 3, 1, 1), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
                c = w
            else:
                layers.append(nn.MaxPool2d(2, 2))
        # each part ends with a BatchNorm; the ReLU that follows it opens the next one
        self.vgg = nn.ModuleList(nn.Sequential(*layers[a:b]) for a, b in ((0, 12), (12, 19), (19, 29), (29, 39)))
        self.context = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(512, 1024, 3, padding=6, dilation=6),
                                     nn.Conv2d(1024, 1024, 1))

        def up(i: int, m: int, o: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, m, 1), nn.BatchNorm2d(m), nn.ReLU(inplace=True),
                                 nn.Conv2d(m, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.up = nn.ModuleList([up(1536, 512, 256), up(768, 256, 128), up(384, 128, 64), up(192, 64, 32)])
        r = nn.ReLU(inplace=True)
        self.out = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), r, nn.Conv2d(32, 32, 3, padding=1), r,
                                 nn.Conv2d(32, 16, 3, padding=1), r, nn.Conv2d(16, 16, 1), r, nn.Conv2d(16, 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = []
        for part in self.vgg:
            x = part(x)
            maps.append(F.relu(x))  # in the reference the next part's ReLU works in place on the kept map
        y = self.up[0](torch.cat([self.context(x), x], 1))
        for block, m in zip(list(self.up)[1:], maps[-2::-1]):
            y = block(torch.cat([F.interpolate(y, size=m.shape[-2:], mode="bilinear", align_corners=False), m], 1))
        return self.out(y)
