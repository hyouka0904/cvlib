"""Datasets, transforms and loaders; a module of this package loads PyTorch only if it needs it."""

from cvlib.core.lazy import lazy

_NAMES = {
    "COCODetection": "cvlib.data.coco",
    "build_loader": "cvlib.data.loader",
    "collate": "cvlib.data.loader",
    "AugmentConfig": "cvlib.data.transforms",
    "DETRAugmentConfig": "cvlib.data.transforms",
    "DETRTrainTransform": "cvlib.data.transforms",
    "MosaicDataset": "cvlib.data.transforms",
    "RTMDetAugmentConfig": "cvlib.data.transforms",
    "RTMDetTrainDataset": "cvlib.data.transforms",
    "TrainTransform": "cvlib.data.transforms",
    "ValTransform": "cvlib.data.transforms",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "COCODetection", "build_loader", "collate", "AugmentConfig", "DETRAugmentConfig", "DETRTrainTransform",
    "MosaicDataset", "RTMDetAugmentConfig", "RTMDetTrainDataset", "TrainTransform", "ValTransform",
]
