"""Annotation tool backend: projects, datasets, items and annotations (docs/en/features/annotation.md)."""

from cvlib.core.lazy import lazy

_NAMES = {
    "AnnotationStore": "cvlib.annotate.store",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "AnnotationStore",
]
