"""Models that help a person label images."""

from cvlib.core.lazy import lazy

_NAMES = {
    "Sam": "cvlib.assist.sam",
    "build_sam": "cvlib.assist.sam",
    "SamAssistant": "cvlib.assist.assistant",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "Sam", "build_sam", "SamAssistant",
]
