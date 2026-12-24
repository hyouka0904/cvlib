"""Scenes seen from many sides: photos with their cameras, 3-D files, and the scores of reconstructions."""

from __future__ import annotations


class SceneError(ValueError):
    """The photos, cameras or 3-D files cannot be used; the text says why and which file."""


__all__ = ["SceneError"]
