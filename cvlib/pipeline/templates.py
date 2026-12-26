"""Ready-made pipelines (also offered by the GUI). Each template is a complete pipeline whose input and
model still have to be chosen."""

from __future__ import annotations

from typing import Any

from cvlib.pipeline.spec import PipelineSpec

DETECTOR = {"recipe": "builtin/recipes/yolox_s_coco.yaml", "weights": "yolox_s"}  # unless another model is given
PERSON_POSE = {"recipe": "builtin/recipes/simplepose_r18_coco.yaml", "weights": "simplepose_r18_coco"}
PERSON = 0  # its class in COCO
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
    "classify-images": {
        "description": "Images → Classification Model → Visualization → Image / JSON outputs",
        "nodes": {
            "images": {"type": "image_input", "params": {"path": ""}, "position": [0, 0]},
            "classifier": {"type": "classification_model", "params": {"recipe": "", "weights": ""},
                           "inputs": {"image": "images.image"}, "position": [300, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "images.image",
                                                        "classifications": "classifier.classifications"},
                    "position": [620, 120]},
            "image_out": {"type": "image_output", "inputs": {"frames": "viz.rendered"}, "position": [940, 120]},
            "json": {"type": "json_output", "params": {"filename": "classes.jsonl"},
                     "inputs": {"classifications": "classifier.classifications"}, "position": [620, -80]},
        },
    },
    "detect-classify": {
        "description": "Images → Detection Model → Crop Detections → Classification Model → Visualization → "
                       "Image / JSON outputs (each box with its class)",
        "nodes": {
            "images": {"type": "image_input", "params": {"path": ""}, "position": [0, 100]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": "", "conf": 0.3},
                         "inputs": {"image": "images.image"}, "position": [280, 0]},
            "crop": {"type": "crop", "params": {"padding": 0.0},
                     "inputs": {"image": "images.image", "detections": "detector.detections"}, "position": [560, 0]},
            "classifier": {"type": "classification_model", "params": {"recipe": "", "weights": ""},
                           "inputs": {"crops": "crop.crops"}, "position": [840, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "images.image",
                                                        "classifications": "classifier.classifications"},
                    "position": [1120, 160]},
            "image_out": {"type": "image_output", "inputs": {"frames": "viz.rendered"}, "position": [1400, 160]},
            "json": {"type": "json_output", "params": {"filename": "objects.jsonl"},
                     "inputs": {"classifications": "classifier.classifications"}, "position": [1120, -100]},
        },
    },
    "segment-images": {
        "description": "Images → Segmentation Model → Mask Output (class-id masks, colour overlays, classes.json)",
        "nodes": {
            "images": {"type": "image_input", "params": {"path": ""}, "position": [0, 0]},
            "segmenter": {"type": "segmentation_model", "params": {"recipe": "", "weights": ""},
                          "inputs": {"image": "images.image"}, "position": [300, 0]},
            "masks": {"type": "mask_output", "inputs": {"mask": "segmenter.mask", "image": "images.image"},
                      "position": [620, 0]},
        },
    },
    "detect-keypoints": {
        "description": "Images → Detection Model → Crop Detections → Keypoint Model → Visualization (skeletons) "
                       "→ Image / JSON outputs (each detection with its keypoints in original pixels)",
        "nodes": {
            "images": {"type": "image_input", "params": {"path": ""}, "position": [0, 100]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": "", "conf": 0.3},
                         "inputs": {"image": "images.image"}, "position": [280, 0]},
            "crop": {"type": "crop", "params": {"padding": 0.0, "min_size": 2.0},
                     "inputs": {"image": "images.image", "detections": "detector.detections"}, "position": [560, 0]},
            "keypoints": {"type": "keypoint_model", "params": {"recipe": "", "weights": ""},
                          "inputs": {"image": "images.image", "crops": "crop.crops"}, "position": [840, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "images.image", "keypoints": "keypoints.keypoints"},
                    "position": [1120, 160]},
            "image_out": {"type": "image_output", "inputs": {"frames": "viz.rendered"}, "position": [1400, 160]},
            "json": {"type": "json_output", "params": {"filename": "keypoints.jsonl"},
                     "inputs": {"keypoints": "keypoints.keypoints"}, "position": [1120, -100]},
        },
    },
    "track-keypoints": {
        "description": "Video → Detection Model → ByteTrack → Crop (tracks matched on each frame) → Keypoint "
                       "Model → Visualization (skeletons with track IDs) → Video / JSON (keypoints per track and "
                       "frame) / MOT outputs",
        "nodes": {
            "video": {"type": "video_input", "params": {"path": ""}, "position": [0, 120]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": "", "conf": 0.05},
                         "inputs": {"image": "video.frame"}, "position": [280, 0]},
            "tracker": {"type": "bytetrack", "inputs": {"detections": "detector.detections"}, "position": [560, 0]},
            "crop": {"type": "crop", "params": {"padding": 0.0, "min_size": 2.0, "track_box": "detection"},
                     "inputs": {"image": "video.frame", "tracks": "tracker.tracks"}, "position": [840, 0]},
            "keypoints": {"type": "keypoint_model", "params": {"recipe": "", "weights": "", "min_score": 0.3},
                          "inputs": {"image": "video.frame", "crops": "crop.crops"}, "position": [1120, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "video.frame", "tracks": "tracker.tracks",
                                                        "keypoints": "keypoints.keypoints"},
                    "position": [1400, 170]},
            "video_out": {"type": "video_output", "inputs": {"frames": "viz.rendered"}, "position": [1680, 170]},
            "json": {"type": "json_output", "params": {"filename": "poses.jsonl"},
                     "inputs": {"tracks": "tracker.tracks", "keypoints": "keypoints.keypoints"},
                     "position": [1400, -100]},
            "mot": {"type": "mot_output", "inputs": {"tracks": "tracker.tracks"}, "position": [840, -170]},
        },
    },
    "track-keypoints-pose": {
        "description": "Video → Detection Model → Crop → Keypoint Model → ByteTrack + keypoints (boxes and skeletons "
                       "matched together) → Keypoint Smoothing → Visualization → Video / JSON (smoothed and original "
                       "points) / MOT outputs",
        "nodes": {
            "video": {"type": "video_input", "params": {"path": ""}, "position": [0, 120]},
            "detector": {"type": "detection_model", "params": {"recipe": "", "weights": "", "conf": 0.05},
                         "inputs": {"image": "video.frame"}, "position": [280, 0]},
            "crop": {"type": "crop", "params": {"padding": 0.0, "min_size": 2.0},
                     "inputs": {"image": "video.frame", "detections": "detector.detections"}, "position": [560, 0]},
            "keypoints": {"type": "keypoint_model", "params": {"recipe": "", "weights": "", "min_score": 0.3},
                          "inputs": {"image": "video.frame", "crops": "crop.crops"}, "position": [840, 0]},
            "tracker": {"type": "bytetrack_pose", "inputs": {"keypoints": "keypoints.keypoints"},
                        "position": [1120, 0]},
            "smoothing": {"type": "keypoint_smoothing", "inputs": {"keypoints": "tracker.keypoints"},
                          "position": [1400, 0]},
            "viz": {"type": "visualization", "inputs": {"image": "video.frame", "tracks": "tracker.tracks",
                                                        "keypoints": "smoothing.keypoints"},
                    "position": [1680, 170]},
            "video_out": {"type": "video_output", "inputs": {"frames": "viz.rendered"}, "position": [1960, 170]},
            "json": {"type": "json_output", "params": {"filename": "poses.jsonl"},
                     "inputs": {"tracks": "tracker.tracks", "keypoints": "smoothing.keypoints"},
                     "position": [1680, -100]},
            "mot": {"type": "mot_output", "inputs": {"tracks": "tracker.tracks"}, "position": [1400, -170]},
        },
    },
    "recognize-actions": {
        "description": "Pose tracks of a finished track-keypoints run → Action Model (sliding windows, each track on "
                       "its own) → action segments per track (JSON Lines / CSV)",
        "nodes": {
            "poses": {"type": "pose_input", "params": {}, "position": [0, 0]},
            "action": {"type": "action_model", "params": {"recipe": "", "weights": "", "threshold": 0.6},
                       "inputs": {"poses": "poses.poses"}, "position": [320, 0]},
            "actions": {"type": "action_output", "inputs": {"actions": "action.actions"}, "position": [640, 0]},
        },
    },
}

KEYPOINT_KEYS = {"keypoint_recipe": "recipe", "keypoint_weights": "weights", "keypoint_job": "job",
                 "keypoint_device": "device"}
CLASSIFIER_KEYS = {"classifier_recipe": "recipe", "classifier_weights": "weights", "classifier_job": "job",
                   "classifier_device": "device"}
ACTION_KEYS = {"action_recipe": "recipe", "action_weights": "weights", "action_job": "job", "action_device": "device",
               "threshold": "threshold"}
POSE_KEYS = {"pose_job": "job", "pose_path": "path", "pose_node": "node", "pose_sequence": "sequence"}


def template(name: str, **params: Any) -> PipelineSpec:
    """A template, optionally filled: ``video=``, ``images=``, ``recipe=``, ``weights=``, ``job=``,
    ``tracker=`` (a tracker type), ``tracker_params=``, ``ground_truth=``, ``conf=``. Templates with a
    classifier take ``classifier_recipe=``, ``classifier_weights=``, ``classifier_job=`` for it (in
    ``classify-images`` the classifier is the only model, so ``recipe=`` etc. fill it too). ``detect-keypoints``
    and ``track-keypoints`` take ``keypoint_recipe=``, ``keypoint_weights=``, ``keypoint_job=`` for their keypoint
    model; ``recipe=`` etc. fill the detector. ``recognize-actions`` takes ``pose_job=`` (a finished pose-tracking
    job) or ``pose_path=`` (its JSON Lines file), ``pose_node=``, ``pose_sequence=`` and ``action_recipe=``,
    ``action_weights=``, ``action_job=``, ``threshold=``; a video classification or interaction model puts its own node
    in the place of the Action Model. Without a model, a detector is YOLOX-S and a keypoint model SimplePose-R18, both
    with their published weights; without both, only people are detected, as the points are those of a person."""
    import copy

    if name not in TEMPLATES:
        raise KeyError(f"no template '{name}' (templates: {', '.join(TEMPLATES)})")
    t = copy.deepcopy(TEMPLATES[name])
    nodes = t["nodes"]
    model = next((k for k, v in nodes.items()
                  if v["type"] in ("detection_model", "instance_seg_model", "segmentation_model")), None)
    classifier = next((k for k, v in nodes.items() if v["type"] == "classification_model"), None)
    kpt = next((k for k, v in nodes.items() if v["type"] == "keypoint_model"), None)
    model = model or classifier
    for k, v in params.items():
        if v is None:
            continue
        if k == "video":
            nodes["video"]["params"]["path"] = str(v)
        elif k == "images":
            nodes["images"]["params"]["path"] = str(v)
        elif k in KEYPOINT_KEYS and kpt:
            nodes[kpt]["params"][KEYPOINT_KEYS[k]] = v
        elif k in ACTION_KEYS and "action" in nodes:
            nodes["action"]["params"][ACTION_KEYS[k]] = v
        elif k in POSE_KEYS and "poses" in nodes:
            nodes["poses"]["params"][POSE_KEYS[k]] = v
        elif k in CLASSIFIER_KEYS and classifier:
            nodes[classifier]["params"][CLASSIFIER_KEYS[k]] = v
        elif k in ("recipe", "weights", "job", "device") and model:
            nodes[model]["params"][k] = v
        elif k == "conf" and model and nodes[model]["type"] == "segmentation_model":
            nodes[model]["params"]["conf"] = v
        elif k in ("conf", "num_classes") and model and model != classifier and \
                nodes[model]["type"] != "segmentation_model":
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
    if model and nodes[model]["type"] == "detection_model" and not any(
            params.get(k) for k in ("recipe", "weights", "job")):
        nodes[model]["params"].update(DETECTOR)
        if kpt and not any(params.get(k) for k in ("keypoint_recipe", "keypoint_weights", "keypoint_job")):
            nodes[model]["params"]["classes"] = [PERSON]
    if kpt and not any(params.get(k) for k in ("keypoint_recipe", "keypoint_weights", "keypoint_job")):
        nodes[kpt]["params"].update(PERSON_POSE)
    if name == "recognize-actions":
        nodes["action"]["type"] = _action_node(nodes["action"]["params"])
    return PipelineSpec.from_dict({"name": name, **t})


def _action_node(params: dict[str, Any]) -> str:
    """The node that runs the chosen action model: skeleton, clip or interaction."""
    from cvlib.core.config import load_recipe
    from cvlib.pipeline.nodes import ModelParams, resolve_model
    from cvlib.tasks import recipe_task

    kinds = {"video": "clip_action_model", "interaction": "interaction_model"}
    try:
        path, _, overrides = resolve_model(ModelParams(**{k: params[k] for k in ("recipe", "weights", "job")
                                                          if params.get(k)}))
        return kinds.get(recipe_task(load_recipe(path, overrides)).name, "action_model")
    except Exception:  # noqa: BLE001  (nothing chosen yet, or the node's check says what is wrong)
        return "action_model"
