"""Training, evaluation, prediction and export."""

from cvlib.core.lazy import lazy

_NAMES = {
    "COCOEvaluator": "cvlib.engine.evaluator",
    "Trainer": "cvlib.engine.trainer",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "COCOEvaluator", "Trainer",
]
