"""Symbolic tensor shapes used for static graph validation.

A feature map is described by its channel count and its stride relative to the
input image, so validation does not depend on the input resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Shape:
    channels: int
    stride: Fraction = Fraction(1)
    kind: str = "feature"  # "feature" | "clip" (feature maps over time) | "tokens" (of a
    # transformer) | "vector" (pooled) | "head_output"

    @staticmethod
    def feature(channels: int, stride: int | Fraction = 1) -> Shape:
        return Shape(int(channels), Fraction(stride))

    def with_channels(self, channels: int) -> Shape:
        return Shape(int(channels), self.stride, self.kind)

    def scaled(self, factor: int | Fraction) -> Shape:
        return Shape(self.channels, self.stride * Fraction(factor), self.kind)

    def __str__(self) -> str:
        s = self.stride
        stride = str(s.numerator) if s.denominator == 1 else f"{s.numerator}/{s.denominator}"
        if self.kind == "vector":
            return f"(C={self.channels}, vector)"
        if self.kind == "clip":
            return f"(C={self.channels}, T, stride={stride})"
        if self.kind == "tokens":
            return f"(C={self.channels}, tokens, stride={stride})"
        if self.kind != "feature":
            return f"{self.kind}"
        return f"(C={self.channels}, stride={stride})"
