"""Ready-made pipelines (also offered by the GUI). Each template is a complete pipeline whose input and
model still have to be chosen."""

from __future__ import annotations

from typing import Any

from cvlib.pipeline.spec import PipelineSpec

TEMPLATES: dict[str, dict[str, Any]] = {
    "track-video": {
        "description": "Video → Detection Model → ByteTrack → Visualization → Video / MOT / JSON outputs",
        "nodes": {
            "video": {"type": "video_input", "params": {"path": ""}, "position": [0, 120]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": ""},
                         "inputs": {"image": "video.frame"}, "position": [300, 0]},
            "tracker": {"type": "bytetrack", "inputs": {"detections": "detector.detections"}, "position": [620, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "video.frame", "tracks": "tracker.tracks"},
                    "position": [960, 170]},
            "video_out": {"type": "video_output", "inputs": {"frames": "viz.rendered"}, "position": [1300, 170]},
            "mot": {"type": "mot_output", "inputs": {"tracks": "tracker.tracks"}, "position": [960, -70]},
            "json": {"type": "json_output", "params": {"filename": "tracks.jsonl"},
                     "inputs": {"tracks": "tracker.tracks"}, "position": [1300, -70]},
        },
    },
    "track-video-seg": {
        "description": "Video → Instance Segmentation Model → ByteTrack → Visualization (masks) → outputs",
        "nodes": {
            "video": {"type": "video_input", "params": {"path": ""}, "position": [0, 120]},
            "segmenter": {"type": "instance_seg_model", "params": {"recipe": "", "weights": ""},
                          "inputs": {"image": "video.frame"}, "position": [300, 0]},
            "tracker": {"type": "bytetrack", "inputs": {"detections": "segmenter.detections"}, "position": [620, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "video.frame", "tracks": "tracker.tracks"},
                    "position": [960, 170]},
            "video_out": {"type": "video_output", "inputs": {"frames": "viz.rendered"}, "position": [1300, 170]},
            "mot": {"type": "mot_output", "inputs": {"tracks": "tracker.tracks"}, "position": [960, -70]},
            "json": {"type": "json_output", "params": {"filename": "tracks.jsonl"},
                     "inputs": {"tracks": "tracker.tracks"}, "position": [1300, -70]},
        },
    },
    "detect-images": {
        "description": "Images → Detection Model → JSON",
        "nodes": {
            "images": {"type": "image_input", "params": {"path": ""}, "position": [0, 0]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": "", "conf": 0.3},
                         "inputs": {"image": "images.image"}, "position": [300, 0]},
            "json": {"type": "json_output", "inputs": {"detections": "detector.detections"}, "position": [620, 0]},
        },
    },
}


def template(name: str, **params: Any) -> PipelineSpec:
    """A template, optionally filled: ``video=``, ``images=``, ``recipe=``, ``weights=``, ``job=``,
    ``tracker=`` (a tracker type), ``tracker_params=``, ``ground_truth=``, ``conf=``."""
    import copy

    if name not in TEMPLATES:
        raise KeyError(f"no template '{name}' (templates: {', '.join(TEMPLATES)})")
    t = copy.deepcopy(TEMPLATES[name])
    nodes = t["nodes"]
    model = next((k for k, v in nodes.items() if v["type"] in ("detection_model", "instance_seg_model")), None)
    for k, v in params.items():
        if v is None:
            continue
        if k == "video":
            nodes["video"]["params"]["path"] = str(v)
        elif k == "images":
            nodes["images"]["params"]["path"] = str(v)
        elif k in ("recipe", "weights", "job", "conf", "num_classes", "device") and model:
            nodes[model]["params"][k] = v
        elif k == "tracker" and "tracker" in nodes:
            nodes["tracker"]["type"] = v
        elif k == "tracker_params" and "tracker" in nodes:
            nodes["tracker"]["params"] = dict(v)
        elif k == "ground_truth" and "mot" in nodes:
            nodes["mot"].setdefault("params", {})["ground_truth"] = str(v)
        elif k == "class_names" and "mot" in nodes:
            nodes["mot"].setdefault("params", {})["class_names"] = list(v)
        else:
            raise KeyError(f"template '{name}' has nothing to fill with '{k}'")
    return PipelineSpec.from_dict({"name": name, **t})
