"""3-D human pose: the 2-D keypoints of one person are lifted to positions in space.

**Model.** The fully connected network of Martinez et al. (ICCV 2017). It sees keypoints only, never the picture.

**Data.** ``ann_file`` is an ``.npz`` with ``pose2d`` [N, K, 2] in pixels, ``pose3d`` [N, K, 3] in millimetres in the
camera's axes (x right, y down, z away), ``size`` [N, 2] (width, height), ``action`` [N], an index into ``actions``
(names), and ``keypoints`` (names), ``edges`` [E, 2] and ``flip_pairs`` [P, 2]. Keypoint 0 is the root (the hip): every
position is measured from it. ``scripts/convert_human36m.py`` writes this file from Human3.6M.

**Metrics.** ``MPJPE``, the mean distance to the true joints in millimetres with the roots aligned (protocol 1), and
``P_MPJPE``, the same after the best rotation, scale and shift (protocol 2). Both are averaged per action first.

**Pictures.** ``person`` in the recipe names a detector and a 2-D keypoint model, whose keypoints are lifted. COCO
keypoints are turned into those of Human3.6M by :func:`coco_to_h36m`, which has to guess the spine and the top of the
head.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import cv2
import numpy as np
import torch
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.keypoints import Skeleton, compare_skeletons
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, side_by_side
from cvlib.viz import draw_keypoints

ARRAYS = ("pose2d", "pose3d", "size", "action", "actions", "keypoints", "edges", "flip_pairs")
H36M = ["hip", "right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle", "spine", "thorax",
        "nose", "head", "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist"]
H36M_EDGES = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6], [0, 7], [7, 8], [8, 9], [9, 10], [8, 11], [11, 12],
              [12, 13], [8, 14], [14, 15], [15, 16]]
H36M_FLIP = [[1, 4], [2, 5], [3, 6], [14, 11], [15, 12], [16, 13]]


@CRITERIA.register("LiftingCriterion")
class LiftingCriterion(nn.Module):
    """Mean squared error of the normalised positions."""

    def forward(self, out: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        loss = (out.float() - torch.stack([t["pose"] for t in targets]).to(out.device)).square().mean()
        return {"loss": loss, "loss_pose": loss.detach()}


class PoseFile:
    """The arrays of a dataset file; see the module's description."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            raise ValueError(f"no dataset file {p}")
        try:
            with np.load(p, allow_pickle=False) as f:
                missing = [k for k in ARRAYS if k not in f]
                a = {k: f[k] for k in ARRAYS if k in f}
        except (OSError, ValueError, EOFError, KeyError, BadZipFile) as e:
            raise ValueError(f"{p} is not a dataset file of 3-D poses ({e})") from None
        if missing:
            raise ValueError(f"{p} has no {', '.join(missing)}")
        self.skeleton = Skeleton([str(v) for v in a["keypoints"]], a["edges"].reshape(-1, 2).tolist(),
                                 a["flip_pairs"].reshape(-1, 2).tolist())
        n, k = len(a["pose2d"]), self.skeleton.num_keypoints
        for name, shape in (("pose2d", (n, k, 2)), ("pose3d", (n, k, 3)), ("size", (n, 2)), ("action", (n,))):
            if a[name].shape != shape:
                raise ValueError(f"{p}: {name} has the shape {a[name].shape}, expected {shape}")
        self.actions = [str(v) for v in a["actions"]]
        self.action = a["action"].astype(np.int64)
        if n and not 0 <= self.action.min() <= self.action.max() < len(self.actions):
            raise ValueError(f"{p}: action refers to a name that is not in actions")
        self.pose2d, self.size = a["pose2d"].astype(np.float32), a["size"].astype(np.float32)
        self.root = a["pose3d"][:, 0].astype(np.float32)
        self.pose3d = (a["pose3d"] - a["pose3d"][:, :1]).astype(np.float32)
        if not (np.isfinite(self.pose2d).all() and np.isfinite(self.pose3d).all()):
            raise ValueError(f"{p}: a position is not a number")


def screen(pose: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Pixels -> -1..1 over the width of the picture, 0 in its middle."""
    size = np.asarray(size, np.float32)[..., None, :]
    return ((pose - size / 2) / (size[..., :1] / 2)).astype(np.float32)


class Norm:
    """Mean and deviation of every coordinate of the training set."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.values = [v.astype(np.float32) for v in (x.mean(0), x.std(0), y.mean(0), y.std(0))]
        self.fix()

    def fix(self) -> None:
        for i in (1, 3):  # the root never moves
            self.values[i] = np.where(self.values[i] < 1e-6, 1, self.values[i]).astype(np.float32)

    def x(self, v: np.ndarray) -> np.ndarray:
        return (v - self.values[0]) / self.values[1]

    def y(self, v: np.ndarray) -> np.ndarray:
        return (v - self.values[2]) / self.values[3]

    def pose(self, v: np.ndarray) -> np.ndarray:
        return v * self.values[3] + self.values[2]

    def to_list(self) -> list[Any]:
        return [v.tolist() for v in self.values]

    @staticmethod
    def from_list(values: list[Any]) -> Norm:
        n = Norm.__new__(Norm)
        n.values = [np.asarray(v, np.float32) for v in values]
        return n


class LiftingDataset:
    def __init__(self, data: PoseFile, kit: Pose3DKit) -> None:
        self.data, self.kit = data, kit

    def __len__(self) -> int:
        return len(self.data.pose2d)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        d, norm = self.data, self.kit.norm
        assert norm is not None
        x = norm.x(screen(d.pose2d[i], d.size[i]))
        return (torch.from_numpy(x.T[..., None].copy()),
                {"pose": torch.from_numpy(norm.y(d.pose3d[i]).T[..., None].copy())}, {"index": i})


# ---------------------------------------------------------------------------- metrics


def align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """``pred`` [N, K, 3] under the rotation, scale and shift that bring it closest to ``gt``."""
    mp, mg = pred.mean(1, keepdims=True), gt.mean(1, keepdims=True)
    p, g = pred - mp, gt - mg
    u, s, vt = np.linalg.svd(p.transpose(0, 2, 1) @ g)
    sign = np.sign(np.linalg.det(u @ vt))
    s[:, -1] *= sign
    u[:, :, -1] *= sign[:, None]
    scale = s.sum(1) / np.maximum((p ** 2).sum((1, 2)), 1e-9)
    return scale[:, None, None] * p @ (u @ vt) + mg


def joint_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Mean distance per pose."""
    return np.linalg.norm(pred - gt, axis=-1).mean(-1)


# ---------------------------------------------------------------------------- pictures


def coco_to_h36m(points: np.ndarray, names: list[str]) -> np.ndarray:
    """[17, 2] in the order of :data:`H36M` from COCO keypoints [17, 2+]."""
    p = {n: points[i, :2] for i, n in enumerate(names)}
    made = {"hip", "thorax", "spine", "head"}
    if missing := sorted(({n for n in H36M if n not in made} | {"left_ear", "right_ear"}) - p.keys()):
        raise ValueError(f"the 2-D keypoint model has no keypoint {', '.join(missing)}")
    out = {n: p[n] for n in H36M if n in p}
    out["hip"] = (p["left_hip"] + p["right_hip"]) / 2
    out["thorax"] = (p["left_shoulder"] + p["right_shoulder"]) / 2
    out["spine"] = (out["hip"] + out["thorax"]) / 2
    ears = (p["left_ear"] + p["right_ear"]) / 2
    out["head"] = out["thorax"] + 1.6 * (ears - out["thorax"])
    return np.stack([out[n] for n in H36M]).astype(np.float32)


def default_person() -> dict[str, Any]:
    """Who is in a picture, for a recipe without a ``person`` section: published models, downloaded at the first use."""
    from cvlib.catalog import resolve_config

    return {k: {"recipe": str(resolve_config(f"builtin/recipes/{r}.yaml")), "weights": w} for k, r, w in (
        ("detector", "rtdetr_r18vd_coco", "rtdetr_r18vd"), ("keypoints", "simplepose_r18_coco", "simplepose_r18_coco"))}


class PersonKeypoints:
    """The ``person`` section: ``detector`` and ``keypoints``, each with ``recipe`` and ``weights``, and ``class`` (the
    detector's class of people), ``score`` and ``max``."""

    def __init__(self, cfg: dict[str, Any], device: torch.device) -> None:
        from cvlib.engine.predictor import KeypointPredictor, Predictor, check_whole_load

        for k in ("detector", "keypoints"):
            if not all((cfg.get(k) or {}).get(v) for v in ("recipe", "weights")):
                raise ValueError(f"person.{k} needs a recipe and weights")
        d, k = cfg["detector"], cfg["keypoints"]
        self.detector = Predictor(d["recipe"], d["weights"], device=str(device), conf=float(cfg.get("score", 0.5)))
        check_whole_load(self.detector.report, Path(d["recipe"]).name, "detector")
        self.model = KeypointPredictor(k["recipe"], k["weights"], device=str(device))
        self.cls, self.max = int(cfg.get("class", 0)), int(cfg.get("max", 20))

    def __call__(self, image: np.ndarray) -> list[tuple[list[float], np.ndarray]]:
        """``(box [x, y, w, h], keypoints [K, 3])`` per person, best first."""
        d, _ = self.detector(image)
        keep = (d.labels == self.cls).nonzero()[:, 0]
        keep = keep[d.scores[keep].argsort(descending=True)][:self.max]
        boxes = [[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in d.boxes[keep].tolist()]
        return list(zip(boxes, self.model.predict(image, boxes)))


def draw_pose(pose: np.ndarray, skeleton: Skeleton, side: int, truth: np.ndarray | None = None) -> np.ndarray:
    """The pose from the camera, and turned by 60 degrees about the vertical; the true one in gray."""
    all_ = np.concatenate([pose, truth]) if truth is not None else pose
    f = side * 0.45 / max(float(np.abs(all_).max()), 1.0)
    pairs = [v for p in skeleton.flip_pairs for v in p[:1]]
    tiles = []
    for turn in (0.0, np.pi / 3):
        im = np.full((side, side, 3), 24, np.uint8)
        c, s = np.cos(turn), np.sin(turn)
        for p, gray in ((truth, True), (pose, False)):
            if p is None:
                continue
            q = np.stack([c * p[:, 0] + s * p[:, 2], p[:, 1]], 1) * f + side / 2
            for a, b in skeleton.edges:
                color = (110, 110, 110) if gray else (90, 200, 255) if a in pairs or b in pairs else (255, 170, 90)
                cv2.line(im, tuple(map(int, q[a])), tuple(map(int, q[b])), color, 2, cv2.LINE_AA)
        tiles.append(im)
    return np.concatenate(tiles, 1)


class Pose3DKit(Kit):
    task = "pose3d"
    onnx_outputs = ("poses",)
    onnx_input = "keypoints"
    best = "MPJPE"
    sample_score = ("MPJPE of the pose", "lower")
    metric_info = {"MPJPE": Metric("lower", False), "P_MPJPE": Metric("lower", False)}
    has_classes = False

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self.skeleton: Skeleton | None = None
        self.norm: Norm | None = None
        self._person: PersonKeypoints | None = None

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        from cvlib.engine.predictor import weights_spec

        for k in ("detector", "keypoints"):
            part = (recipe.get("person") or {}).get(k) or {}
            path = weights_spec(str(part.get("weights"))).get("path")
            if recipe.get("person") and (not part.get("recipe") or not part.get("weights")):
                return [f"person.{k} needs a recipe and weights"], []
            if path and part and not Path(path).is_file():
                return [f"person.{k}.weights: '{path}' is neither a file nor the name of official weights"], []
        return [], []

    def dataset(self, cfg: dict[str, Any], train: bool) -> LiftingDataset:
        if not cfg.get("ann_file"):
            raise ValueError("data needs ann_file, an .npz with 2-D and 3-D keypoints")
        data = PoseFile(cfg["ann_file"])
        if train and len(data.pose2d) and self.norm is None:
            self.norm = Norm(screen(data.pose2d, data.size), data.pose3d)
        return LiftingDataset(data, self)

    def adopt(self, train: LiftingDataset, val: LiftingDataset | None) -> None:
        self.set_skeleton(train.data.skeleton, "the dataset")
        if val is not None:
            self.set_skeleton(val.data.skeleton, "the validation set")
        if self.norm is None:
            raise ValueError("the model has no statistics of a training set: use a checkpoint from cvlib training")

    def set_skeleton(self, skeleton: Skeleton, what: str) -> None:
        if self.skeleton is not None:
            errors, _ = compare_skeletons(self.skeleton, skeleton, "the model", what)
            if errors:
                raise ValueError("; ".join(errors))
            return
        self.skeleton = skeleton
        self.override("LiftingMLP", {"num_keypoints": skeleton.num_keypoints})

    def state(self) -> dict[str, Any]:
        if self.skeleton is None or self.norm is None:
            return {}
        return {"skeleton": self.skeleton.to_dict(), "pose_norm": self.norm.to_list()}

    def load_state(self, ckpt: dict[str, Any]) -> None:
        if ckpt.get("skeleton"):
            self.set_skeleton(Skeleton.from_dict(ckpt["skeleton"]), "the checkpoint")
        if ckpt.get("pose_norm"):
            self.norm = Norm.from_list(ckpt["pose_norm"])

    def example(self) -> torch.Tensor:
        k = self.skeleton.num_keypoints if self.skeleton else self.node_args("LiftingMLP").get("num_keypoints", 17)
        return torch.rand(1, 2, k, 1)

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        assert self.norm is not None and self.skeleton is not None
        d = (loader.dataset.dataset if hasattr(loader.dataset, "indices") else loader.dataset).data
        preds, index = [], []
        for x, _, metas in loader:
            preds.append(torch.stack(self.run(model, x, device, amp)).numpy()[..., 0].transpose(0, 2, 1))
            index += [m["index"] for m in metas]
        pred, idx = self.norm.pose(np.concatenate(preds)), np.asarray(index)
        pred -= pred[:, :1]
        gt, action = d.pose3d[idx], d.action[idx]
        e1, e2 = joint_error(pred, gt), joint_error(align(pred, gt), gt)
        rows = [[d.actions[a], int((action == a).sum()), float(e1[action == a].mean()), float(e2[action == a].mean())]
                for a in np.unique(action).tolist()]
        worst = BestSoFar()
        for i in range(len(e1)):
            worst.add(Sample(f"{d.actions[action[i]]} {idx[i]}", float(e1[i]), float(e1[i]),
                             lambda i=i: draw_pose(pred[i], self.skeleton, 300, gt[i]), f"{e1[i]:.0f} mm",
                             panels=lambda i=i: (None, draw_pose(gt[i], self.skeleton, 300),
                                                 (draw_pose(pred[i], self.skeleton, 300), f"{e1[i]:.0f} mm"))))
        joints = np.linalg.norm(pred - gt, axis=-1).mean(0)
        metrics = {"MPJPE": float(np.mean([r[2] for r in rows])), "P_MPJPE": float(np.mean([r[3] for r in rows]))}
        return self.report(metrics, worst, len(idx), out, [
            {"title": "per_action", "columns": ["action", "images", "MPJPE", "P_MPJPE"], "rows": rows},
            {"title": "per_joint", "columns": ["joint", "MPJPE"],
             "rows": [[n, float(v)] for n, v in zip(self.skeleton.keypoints, joints)]}])

    def lift(self, model: nn.Module, points: np.ndarray, size: tuple[int, int], device: torch.device) -> np.ndarray:
        """2-D keypoints [N, K, 2] of people in a picture of ``size`` (width, height) -> [N, K, 3] in millimetres."""
        assert self.norm is not None
        x = self.norm.x(screen(points, np.tile(np.float32(size), (len(points), 1))))
        y = torch.stack(self.run(model, torch.from_numpy(x.transpose(0, 2, 1)[..., None].copy()), device, None))
        pose = self.norm.pose(y.numpy()[..., 0].transpose(0, 2, 1))
        return pose - pose[:, :1]

    def deploy(self, y: torch.Tensor) -> torch.Tensor:
        assert self.norm is not None
        mean, std = (torch.from_numpy(self.norm.values[i].T[None, ..., None]).to(y) for i in (2, 3))
        pose = y * std + mean
        return (pose - pose[:, :, :1])[..., 0].transpose(1, 2)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        if self.norm is None or self.skeleton is None:
            raise ValueError("the model has no statistics of a training set: export a checkpoint from cvlib training")
        return {"mean": self.norm.values[0].tolist(), "std": self.norm.values[1].tolist(),
                "skeleton": self.skeleton.to_dict()}

    def predict(self, model, image, device) -> Prediction:  # noqa: ANN001
        if self.norm is None or self.skeleton is None:
            raise ValueError("the model has no statistics of a training set: use a checkpoint from cvlib training")
        if self._person is None:
            self._person = PersonKeypoints(self.recipe.get("person") or default_person(), device)
        found, names = self._person(image), self._person.model.names
        h, w = image.shape[:2]
        sk = self.skeleton
        if names != sk.keypoints and sk.keypoints != H36M:
            raise ValueError("the 2-D keypoint model has other keypoints than the dataset the model was trained on")
        flat = [p[:, :2].astype(np.float32) if names == sk.keypoints else coco_to_h36m(p, names) for _, p in found]
        poses = self.lift(model, np.stack(flat), (w, h), device) if flat else []
        people = [{"box": [round(float(v), 2) for v in box], "score": round(float(p[:, 2].mean()), 4),
                   "keypoints": [{"name": n, "x": round(float(a[0]), 2), "y": round(float(a[1]), 2),
                                  "position": [round(float(v), 1) for v in b]}
                                 for n, a, b in zip(sk.keypoints, q, pose)]}
                  for (box, p), q, pose in zip(found, flat, poses)]
        drawn = draw_keypoints(image, [{"keypoints": [[*map(float, v), 1.0] for v in q], "box": box,
                                        "label": str(i + 1)} for i, ((box, _), q) in enumerate(zip(found, flat))],
                               sk.edges)
        side = max(h // 2, 120)  # always two rows, so that every frame of a video has one size
        rows = [draw_pose(poses[i], sk, side) if i < len(poses) else np.full((side, 2 * side, 3), 24, np.uint8)
                for i in range(2)]
        return Prediction({"people": people}, side_by_side(drawn, np.concatenate(rows)))
