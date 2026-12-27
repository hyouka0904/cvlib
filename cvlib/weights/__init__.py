"""Published weights: download, conversion and loading."""

from cvlib.core.lazy import lazy

_NAMES = {
    "CONVERTERS": "cvlib.weights.convert",
    "convert_state_dict": "cvlib.weights.convert",
    "load_into": "cvlib.weights.convert",
    "cvlib_home": "cvlib.weights.download",
    "fetch": "cvlib.weights.download",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "CONVERTERS", "convert_state_dict", "load_into", "cvlib_home", "fetch",
]
